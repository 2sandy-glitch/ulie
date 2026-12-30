// SPDX-License-Identifier: Apache-2.0
// gpu_gemm.cu: the GEMM op on the GPU: the vendor BLAS (cuBLAS / hipBLAS, loaded at run time,
// RFC-0003) and ULIE's generic tiled kernel. One source, two builds (D31).

#include <climits>
#include <cstddef>
#include <mutex>
#include <string>
#include <string_view>
#include <unordered_map>

#include "blas/blas_loader.h"
#include "gpu_device.h"
#include "gpu_errors.h"
#include "gpu_ops.h"
#include "ops/device.h"
#include "ops/gemm_args.h"
#include "ops/ops_registry.h"
#include "ops/q4_pick.h"
#include "ulie/dtype.h"
#include "ulie/status.h"
#include "vendor.h"

namespace ulie::gpu {

namespace {

#if defined(ULIE_HIP)
constexpr ops::DeviceKind kKind = ops::DeviceKind::kHip;
#else
constexpr ops::DeviceKind kKind = ops::DeviceKind::kCuda;
#endif

constexpr int kTile = 16;  // the generic kernel computes one kTile x kTile block of C per block

// Checks shared by both implementations; sets `ordinal` to the device's vendor ordinal.
Status check_args(const ops::Device& device, const ops::GemmArgs& g, int& ordinal) {
    ordinal = device_ordinal(device);
    if (ordinal < 0) {
        return Status::invalid_argument(device.id() + ": gemm needs a device of the " +
                                        std::string(ops::device_kind_name(kKind)) + " backend");
    }
    const size_t min_lda = g.trans_a ? g.m : g.k;
    const size_t min_ldb = g.trans_b ? g.k : g.n;
    if (g.lda < min_lda || g.ldb < min_ldb || g.ldc < g.n) {
        return Status::invalid_argument(device.id() + ": gemm leading dimension too small");
    }
    for (const size_t v : {g.m, g.n, g.k, g.lda, g.ldb, g.ldc}) {
        if (v > static_cast<size_t>(INT_MAX)) {
            return Status::invalid_argument(device.id() + ": gemm size over INT_MAX");
        }
    }
    return {};
}

// One block of kTile x kTile threads computes one kTile x kTile block of C, staging tiles of
// op(A) and op(B) in shared memory. Indices are size_t, so large matrices do not overflow.
__global__ void gemm_generic_kernel(bool trans_a, bool trans_b, int m, int n, int k, float alpha,
                                    const float* a, size_t lda, const float* b, size_t ldb,
                                    float beta, float* c, size_t ldc) {
    __shared__ float a_tile[kTile][kTile + 1];
    __shared__ float b_tile[kTile][kTile + 1];
    const int tx = static_cast<int>(threadIdx.x);
    const int ty = static_cast<int>(threadIdx.y);
    const int row = static_cast<int>(blockIdx.y) * kTile + ty;
    const int col = static_cast<int>(blockIdx.x) * kTile + tx;
    float acc = 0.0F;
    for (int k0 = 0; k0 < k; k0 += kTile) {
        const int ka = k0 + tx;  // column of op(A) this thread loads
        const int kb = k0 + ty;  // row of op(B) this thread loads
        float av = 0.0F;
        if (row < m && ka < k) {
            av = trans_a ? a[static_cast<size_t>(ka) * lda + row]
                         : a[static_cast<size_t>(row) * lda + ka];
        }
        float bv = 0.0F;
        if (kb < k && col < n) {
            bv = trans_b ? b[static_cast<size_t>(col) * ldb + kb]
                         : b[static_cast<size_t>(kb) * ldb + col];
        }
        a_tile[ty][tx] = av;
        b_tile[ty][tx] = bv;
        __syncthreads();
#pragma unroll
        for (int i = 0; i < kTile; ++i) {
            acc += a_tile[ty][i] * b_tile[i][tx];
        }
        __syncthreads();
    }
    if (row < m && col < n) {
        float* out = c + static_cast<size_t>(row) * ldc + col;
        *out = beta == 0.0F ? alpha * acc : alpha * acc + beta * *out;  // beta 0: C is not read
    }
}

}  // namespace

// One BLAS handle per device ordinal, created on first use and kept for the process lifetime.
Result<BlasHandle> blas_handle_for(const BlasApi& api, int ordinal) {
    static std::mutex mutex;
    static auto* handles = new std::unordered_map<int, BlasHandle>();  // NOLINT(*-owning-memory)
    const std::scoped_lock lock(mutex);
    if (const auto it = handles->find(ordinal); it != handles->end()) {
        return it->second;
    }
    BlasHandle h = nullptr;
    if (const int st = api.create(&h); st != 0) {
        return Status::device_error(api.name + " create failed (status " + std::to_string(st) +
                                    ")");
    }
    handles->emplace(ordinal, h);
    return h;
}

Status gemm_vendor(ops::Device& device, const ops::GemmArgs& g, ops::Stream& stream) {
    const BlasApi* api = blas_api();
    if (api == nullptr) {
        return Status::unsupported(device.id() +
                                   ": vendor gemm unavailable: " + std::string(blas_note()));
    }
    int ordinal = -1;
    ULIE_RETURN_IF_ERROR(check_args(device, g, ordinal));
    if (g.m == 0 || g.n == 0) {
        return {};
    }
    ULIE_RETURN_IF_ERROR(
        to_status(static_cast<cudaError_t>(use_device(ordinal)), device.id() + ": cudaSetDevice"));
    ULIE_ASSIGN_OR_RETURN(const BlasHandle handle, blas_handle_for(*api, ordinal));
    if (const int st = api->set_stream(handle, stream.native_handle()); st != 0) {
        return Status::device_error(device.id() + ": " + api->name + " set stream failed (status " +
                                    std::to_string(st) + ")");
    }
    // Row-major C = op(A) op(B) is column-major C^T = op(B)^T op(A)^T: swap A/B and m/n.
    const int st =
        api->sgemm(handle, g.trans_b ? api->op_t : api->op_n, g.trans_a ? api->op_t : api->op_n,
                   static_cast<int>(g.n), static_cast<int>(g.m), static_cast<int>(g.k), &g.alpha,
                   g.b, static_cast<int>(g.ldb), g.a, static_cast<int>(g.lda), &g.beta, g.c,
                   static_cast<int>(g.ldc));
    if (st != 0) {
        return Status::device_error(device.id() + ": " + api->name + " sgemm failed (status " +
                                    std::to_string(st) + ")");
    }
    return {};
}

Status gemm_generic(ops::Device& device, const ops::GemmArgs& g, ops::Stream& stream) {
    int ordinal = -1;
    ULIE_RETURN_IF_ERROR(check_args(device, g, ordinal));
    if (g.m == 0 || g.n == 0) {
        return {};
    }
    ULIE_RETURN_IF_ERROR(
        to_status(static_cast<cudaError_t>(use_device(ordinal)), device.id() + ": cudaSetDevice"));
    const dim3 block(kTile, kTile);
    const dim3 grid(static_cast<unsigned>((g.n + kTile - 1) / kTile),
                    static_cast<unsigned>((g.m + kTile - 1) / kTile));
    gemm_generic_kernel<<<grid, block, 0, static_cast<cudaStream_t>(stream.native_handle())>>>(
        g.trans_a, g.trans_b, static_cast<int>(g.m), static_cast<int>(g.n), static_cast<int>(g.k),
        g.alpha, g.a, g.lda, g.b, g.ldb, g.beta, g.c, g.ldc);
    return to_status(cudaGetLastError(), device.id() + ": gemm_generic launch");
}

void register_gpu_ops(ops::OpsRegistry& registry) {
    if (const BlasApi* api = blas_api(); api != nullptr) {
        registry.add({.op = ops::OpKind::kGemm,
                      .device = kKind,
                      .dtype = DType::kF32,
                      .name = api->name,
                      .rank = ops::kRankFastPath,
                      .needs = {}});
    }
    // 16-bit weights (#59): the GEMM (vendor GemmEx when present, else generic) and the embedding.
    for (const DType w16 : {DType::kBF16, DType::kF16}) {
        if (const BlasApi* api = blas_api(); api != nullptr && api->gemm_ex != nullptr) {
            registry.add({.op = ops::OpKind::kGemm,
                          .device = kKind,
                          .dtype = w16,
                          .name = api->name,
                          .rank = ops::kRankFastPath,
                          // The vendor GEMM does 16-bit maths, so the device must have it; the
                          // generic kernel only widens bits and runs anywhere.
                          .needs = {.fp16 = w16 == DType::kF16, .bf16 = w16 == DType::kBF16}});
        }
        for (const ops::OpKind op : {ops::OpKind::kGemm, ops::OpKind::kEmbedding}) {
            registry.add({.op = op,
                          .device = kKind,
                          .dtype = w16,
                          .name = "generic",
                          .rank = ops::kRankGeneric,
                          .needs = {}});
        }
    }
    // INT8 weights (T39): ULIE's own kernel only.
    registry.add({.op = ops::OpKind::kGemm,
                  .device = kKind,
                  .dtype = DType::kI8,
                  .name = "generic",
                  .rank = ops::kRankGeneric,
                  .needs = {}});
    // INT4 weights (T47): the kernel for many rows of A comes first (ops/q4_pick.h).
    for (const std::string_view name : {ops::kQ4Widen, ops::kQ4Direct}) {
        registry.add({.op = ops::OpKind::kGemm,
                      .device = kKind,
                      .dtype = DType::kI4,
                      .name = name,
                      .rank = ops::kRankGeneric,
                      .needs = {}});
    }
    for (const ops::OpKind op : {ops::OpKind::kGemm, ops::OpKind::kEmbedding, ops::OpKind::kRmsNorm,
                                 ops::OpKind::kAdd, ops::OpKind::kSiluMul, ops::OpKind::kRope}) {
        registry.add({.op = op,
                      .device = kKind,
                      .dtype = DType::kF32,
                      .name = "generic",
                      .rank = ops::kRankGeneric,
                      .needs = {}});
    }
}

}  // namespace ulie::gpu
