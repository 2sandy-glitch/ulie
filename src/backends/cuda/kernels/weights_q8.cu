// SPDX-License-Identifier: Apache-2.0
// weights_q8.cu: linear layers with INT8 weights (#50, T39, RFC-0007): 32-value groups of int8 with
// one FP16 scale each. gemm_q8 multiplies straight from the packed weights, for decode and small
// batches; dequant_q8 widens rows to FP32 for the FP32 GEMM, for prefill. One source, two builds.

#include <climits>
#include <cstddef>
#include <cstdint>
#include <string>

#include "gpu_compat.h"
#include "gpu_device.h"
#include "gpu_errors.h"
#include "gpu_ops.h"
#include "kernels/half_bits.cuh"
#include "ops/device.h"
#include "ulie/status.h"
#include "vendor.h"

namespace ulie::gpu {

namespace {

constexpr int kBlock = 128;  // a multiple of every warp size (32, 64)
constexpr int kRowsOfA = 8;  // rows of A one block takes, sharing the weight reads
constexpr int kWord = 4;     // int8 values per 32-bit load

Status begin(const ops::Device& device, const char* op) {
    const int ordinal = device_ordinal(device);
    if (ordinal < 0) {
        return Status::invalid_argument(device.id() + ": " + op + " needs a GPU device");
    }
    return to_status(static_cast<cudaError_t>(use_device(ordinal)),
                     device.id() + ": cudaSetDevice");
}

__device__ __forceinline__ float q8_at(uint32_t word, int i) {
    return static_cast<float>(static_cast<int8_t>((word >> (8 * i)) & 0xFFU));
}

// Block (x, y): weight row x times rows [8 y, 8 y + 8) of A. Each thread takes every 128th 32-bit
// word of the weight row, keeps one FP32 sum per row of A, and the block adds the sums up.
__global__ void gemm_q8_kernel(int m, int k, size_t stride, const float* a, size_t lda,
                               const int8_t* w, const uint16_t* scale, float beta, float* c,
                               size_t ldc) {
    __shared__ float scratch[ULIE_MAX_WARP];
    const size_t n = blockIdx.x;
    const int row0 = static_cast<int>(blockIdx.y) * kRowsOfA;
    const int rows = m - row0 < kRowsOfA ? m - row0 : kRowsOfA;
    const auto* words = reinterpret_cast<const uint32_t*>(w + n * stride);
    const uint16_t* scales = scale + n * (stride / kQ8Group);
    const int n_words = static_cast<int>(stride) / kWord;
    float acc[kRowsOfA];
#pragma unroll
    for (int r = 0; r < kRowsOfA; ++r) {
        acc[r] = 0.0F;
    }
    for (int j = static_cast<int>(threadIdx.x); j < n_words; j += kBlock) {
        const uint32_t word = words[j];
        const float s = f16_bits_to_f32_dev(scales[j / (static_cast<int>(kQ8Group) / kWord)]);
        const int col = j * kWord;
        for (int r = 0; r < rows; ++r) {
            const float* ar = a + static_cast<size_t>(row0 + r) * lda + col;
            float part = 0.0F;
#pragma unroll
            for (int i = 0; i < kWord; ++i) {
                if (col + i < k) {  // the padding of the last group has no column in A
                    part += q8_at(word, i) * ar[i];
                }
            }
            acc[r] += s * part;
        }
    }
    for (int r = 0; r < rows; ++r) {
        const float sum = block_reduce<false>(acc[r], scratch);
        if (threadIdx.x == 0) {
            float* out = c + static_cast<size_t>(row0 + r) * ldc + n;
            *out = beta == 0.0F ? sum : sum + beta * *out;  // beta 0: C is not read
        }
    }
}

// out[r, col] = q * scale, packed (row stride k), one block per weight row.
__global__ void dequant_q8_kernel(const int8_t* w, const uint16_t* scale, size_t stride, size_t k,
                                  float* out) {
    const size_t r = blockIdx.x;
    for (size_t c = threadIdx.x; c < k; c += blockDim.x) {
        const float s = f16_bits_to_f32_dev(scale[(r * stride + c) / kQ8Group]);
        out[r * k + c] = static_cast<float>(w[r * stride + c]) * s;
    }
}

}  // namespace

Status gemm_q8(ops::Device& device, const GemmQ8Args& g, ops::Stream& stream) {
    if (g.m == 0 || g.n == 0) {
        return {};
    }
    if (g.a == nullptr || g.w == nullptr || g.scale == nullptr || g.c == nullptr) {
        return Status::invalid_argument(device.id() + ": gemm_q8: null buffer");
    }
    if (g.k == 0 || g.lda < g.k || g.ldc < g.n) {
        return Status::invalid_argument(device.id() + ": gemm_q8: bad sizes");
    }
    const size_t stride = (g.k + kQ8Group - 1) / kQ8Group * kQ8Group;
    for (const size_t v : {g.m, g.n, stride}) {
        if (v > static_cast<size_t>(INT_MAX)) {
            return Status::invalid_argument(device.id() + ": gemm_q8: size over INT_MAX");
        }
    }
    const size_t groups = (g.m + kRowsOfA - 1) / kRowsOfA;
    if (groups > 65535U) {
        return Status::invalid_argument(device.id() + ": gemm_q8: too many rows");
    }
    ULIE_RETURN_IF_ERROR(begin(device, "gemm_q8"));
    const dim3 grid(static_cast<unsigned>(g.n), static_cast<unsigned>(groups));
    gemm_q8_kernel<<<grid, kBlock, 0, static_cast<cudaStream_t>(stream.native_handle())>>>(
        static_cast<int>(g.m), static_cast<int>(g.k), stride, g.a, g.lda, g.w, g.scale, g.beta, g.c,
        g.ldc);
    return to_status(cudaGetLastError(), device.id() + ": gemm_q8 launch");
}

Status dequant_q8(ops::Device& device, const int8_t* w, const uint16_t* scale, size_t rows,
                  size_t k, float* out, ops::Stream& stream) {
    if (rows == 0 || k == 0) {
        return {};
    }
    if (w == nullptr || scale == nullptr || out == nullptr || rows > 0x7FFFFFFFU) {
        return Status::invalid_argument(device.id() + ": dequant_q8: null buffer or too many rows");
    }
    ULIE_RETURN_IF_ERROR(begin(device, "dequant_q8"));
    const size_t stride = (k + kQ8Group - 1) / kQ8Group * kQ8Group;
    dequant_q8_kernel<<<static_cast<unsigned>(rows), kBlock, 0,
                        static_cast<cudaStream_t>(stream.native_handle())>>>(w, scale, stride, k,
                                                                             out);
    return to_status(cudaGetLastError(), device.id() + ": dequant_q8 launch");
}

}  // namespace ulie::gpu
