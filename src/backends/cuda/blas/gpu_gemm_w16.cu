// SPDX-License-Identifier: Apache-2.0
// gpu_gemm_w16.cu: the linear-layer GEMM with 16-bit weights (#59, ST8). C = A * W^T + beta * C
// with A and C in FP32 and W in BF16 or FP16. Two implementations: the vendor GemmEx (A rounded
// to 16 bits, tensor cores) and ULIE's own tiled kernel (A kept in FP32). One source, two builds.

#include <algorithm>
#include <climits>
#include <cstddef>
#include <cstdint>
#include <string>

#include "blas/blas_loader.h"
#include "gpu_device.h"
#include "gpu_errors.h"
#include "gpu_ops.h"
#include "kernels/half_bits.cuh"
#include "ops/device.h"
#include "ulie/dtype.h"
#include "ulie/status.h"
#include "vendor.h"

namespace ulie::gpu {

namespace {

constexpr int kTile = 16;  // one kTile x kTile block of C per thread block, as the FP32 kernel

cudaStream_t native(ops::Stream& stream) {
    return static_cast<cudaStream_t>(stream.native_handle());
}

// Checks shared by both implementations; sets `ordinal` to the device's vendor ordinal.
Status check_args(const ops::Device& device, const GemmW16Args& g, int& ordinal) {
    ordinal = device_ordinal(device);
    if (ordinal < 0) {
        return Status::invalid_argument(device.id() + ": gemm_w16 needs a GPU device");
    }
    if (g.w_dtype != DType::kBF16 && g.w_dtype != DType::kF16) {
        return Status::invalid_argument(device.id() + ": gemm_w16 weights must be bf16 or f16, not " +
                                        std::string(dtype_name(g.w_dtype)));
    }
    if (g.lda < g.k || g.ldw < g.k || g.ldc < g.n) {
        return Status::invalid_argument(device.id() + ": gemm_w16 leading dimension too small");
    }
    for (const size_t v : {g.m, g.n, g.k, g.lda, g.ldw, g.ldc}) {
        if (v > static_cast<size_t>(INT_MAX)) {
            return Status::invalid_argument(device.id() + ": gemm_w16 size over INT_MAX");
        }
    }
    return {};
}

// One block of kTile x kTile threads computes one kTile x kTile block of C. A tile of A (FP32)
// and a tile of W (16-bit, widened to FP32 on load) are staged in shared memory.
template <bool kBf16>
__global__ void gemm_w16_kernel(int m, int n, int k, const float* a, size_t lda, const uint16_t* w,
                                size_t ldw, float beta, float* c, size_t ldc) {
    __shared__ float a_tile[kTile][kTile + 1];
    __shared__ float w_tile[kTile][kTile + 1];
    const int tx = static_cast<int>(threadIdx.x);
    const int ty = static_cast<int>(threadIdx.y);
    const int row = static_cast<int>(blockIdx.y) * kTile + ty;
    const int col = static_cast<int>(blockIdx.x) * kTile + tx;
    // The W tile is loaded with threads swapped so that neighbouring threads read neighbouring
    // elements of a W row (coalesced): thread (ty, tx) loads W[col0 + ty][k0 + tx].
    const int w_row = static_cast<int>(blockIdx.x) * kTile + ty;
    float acc = 0.0F;
    for (int k0 = 0; k0 < k; k0 += kTile) {
        const int kk = k0 + tx;
        a_tile[ty][tx] = (row < m && kk < k) ? a[static_cast<size_t>(row) * lda + kk] : 0.0F;
        w_tile[tx][ty] = (w_row < n && kk < k)
                             ? w16_to_f32<kBf16>(w[static_cast<size_t>(w_row) * ldw + kk])
                             : 0.0F;
        __syncthreads();
#pragma unroll
        for (int i = 0; i < kTile; ++i) {
            acc += a_tile[ty][i] * w_tile[i][tx];
        }
        __syncthreads();
    }
    if (row < m && col < n) {
        float* out = c + static_cast<size_t>(row) * ldc + col;
        *out = beta == 0.0F ? acc : acc + beta * *out;  // beta 0: C is not read
    }
}

// a16[r, c] = round(a[r, c]) to the 16-bit format, packed (row stride k), grid-stride.
template <bool kBf16>
__global__ void round_rows_kernel(const float* a, size_t lda, size_t m, size_t k, uint16_t* a16) {
    const size_t total = m * k;
    for (size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < total;
         i += static_cast<size_t>(gridDim.x) * blockDim.x) {
        const size_t r = i / k;
        const size_t c = i - r * k;
        a16[i] = f32_to_w16<kBf16>(a[r * lda + c]);
    }
}

}  // namespace

Status gemm_w16_vendor(ops::Device& device, const GemmW16Args& g, ops::Stream& stream) {
    const BlasApi* api = blas_api();
    if (api == nullptr || api->gemm_ex == nullptr) {
        return Status::unsupported(device.id() + ": vendor 16-bit gemm unavailable: " +
                                   (api == nullptr ? std::string(blas_note())
                                                   : api->name + " has no GemmEx"));
    }
    int ordinal = -1;
    ULIE_RETURN_IF_ERROR(check_args(device, g, ordinal));
    if (g.m == 0 || g.n == 0) {
        return {};
    }
    if (g.a16 == nullptr) {
        return Status::invalid_argument(device.id() + ": gemm_w16_vendor needs the a16 scratch");
    }
    ULIE_RETURN_IF_ERROR(to_status(static_cast<cudaError_t>(use_device(ordinal)), device.id() + ": cudaSetDevice"));
    const bool bf16 = g.w_dtype == DType::kBF16;
    if (g.k > 0) {
        constexpr unsigned kThreads = 256;
        const size_t blocks = std::min<size_t>((g.m * g.k + kThreads - 1) / kThreads, 4096);
        if (bf16) {
            round_rows_kernel<true><<<static_cast<unsigned>(blocks), kThreads, 0, native(stream)>>>(
                g.a, g.lda, g.m, g.k, g.a16);
        } else {
            round_rows_kernel<false><<<static_cast<unsigned>(blocks), kThreads, 0, native(stream)>>>(
                g.a, g.lda, g.m, g.k, g.a16);
        }
        ULIE_RETURN_IF_ERROR(
            to_status(cudaGetLastError(), device.id() + ": gemm_w16_vendor round launch"));
    }
    ULIE_ASSIGN_OR_RETURN(const BlasHandle handle, blas_handle_for(*api, ordinal));
    if (const int st = api->set_stream(handle, stream.native_handle()); st != 0) {
        return Status::device_error(device.id() + ": " + api->name + " set stream failed (status " +
                                    std::to_string(st) + ")");
    }
    // Row-major C = A W^T is column-major C^T = W A^T: the vendor sees W (k x n, column-major,
    // ldw) transposed and the packed A16 (k x m, column-major, ld k) as is.
    const float alpha = 1.0F;
    const int type = bf16 ? api->type_bf16 : api->type_f16;
    const auto ld_a16 = static_cast<int>(std::max<size_t>(g.k, 1));
    const int st = api->gemm_ex(handle, api->op_t, api->op_n, static_cast<int>(g.n),
                                static_cast<int>(g.m), static_cast<int>(g.k), &alpha, g.w, type,
                                static_cast<int>(g.ldw), g.a16, type, ld_a16, &g.beta, g.c,
                                api->type_f32, static_cast<int>(g.ldc), api->compute_f32,
                                api->algo_default);
    if (st != 0) {
        return Status::device_error(device.id() + ": " + api->name + " GemmEx failed (status " +
                                    std::to_string(st) + ")");
    }
    return {};
}

Status gemm_w16_generic(ops::Device& device, const GemmW16Args& g, ops::Stream& stream) {
    int ordinal = -1;
    ULIE_RETURN_IF_ERROR(check_args(device, g, ordinal));
    if (g.m == 0 || g.n == 0) {
        return {};
    }
    ULIE_RETURN_IF_ERROR(to_status(static_cast<cudaError_t>(use_device(ordinal)), device.id() + ": cudaSetDevice"));
    const dim3 block(kTile, kTile);
    const dim3 grid(static_cast<unsigned>((g.n + kTile - 1) / kTile),
                    static_cast<unsigned>((g.m + kTile - 1) / kTile));
    const auto m = static_cast<int>(g.m);
    const auto n = static_cast<int>(g.n);
    const auto k = static_cast<int>(g.k);
    if (g.w_dtype == DType::kBF16) {
        gemm_w16_kernel<true><<<grid, block, 0, native(stream)>>>(m, n, k, g.a, g.lda, g.w, g.ldw,
                                                                  g.beta, g.c, g.ldc);
    } else {
        gemm_w16_kernel<false><<<grid, block, 0, native(stream)>>>(m, n, k, g.a, g.lda, g.w,
                                                                   g.ldw, g.beta, g.c, g.ldc);
    }
    return to_status(cudaGetLastError(), device.id() + ": gemm_w16_generic launch");
}

}  // namespace ulie::gpu
