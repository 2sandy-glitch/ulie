// SPDX-License-Identifier: Apache-2.0
// basic_ops.cu: ULIE's first own GPU kernels (T22), FP32, one source for CUDA and HIP (D31):
// embedding, RMSNorm, residual add, SiLU-mul and RoPE. Each matches its CPU twin in
// src/backends/cpu/*_ref.cpp (checked by tests/unit/backend_gpu/gpu_kernels_test.cpp). Warp-level
// work goes through gpu_compat.h only: no literal warp size, no raw shuffles.

#include <cstddef>
#include <cstdint>
#include <string>

#include "gpu_compat.h"
#include "gpu_device.h"
#include "gpu_errors.h"
#include "gpu_ops.h"
#include "ops/device.h"
#include "ulie/status.h"
#include "vendor.h"

namespace ulie::gpu {

namespace {

constexpr int kBlock = 256;        // a multiple of every warp size (32, 64)
constexpr size_t kMaxGrid = 4096;  // grid-stride loops cover the rest

cudaStream_t native(ops::Stream& stream) {
    return static_cast<cudaStream_t>(stream.native_handle());
}

unsigned grid_for(size_t n) {
    const size_t blocks = (n + kBlock - 1) / kBlock;
    return static_cast<unsigned>(blocks < kMaxGrid ? (blocks == 0 ? 1 : blocks) : kMaxGrid);
}

Status begin(const ops::Device& device, const char* op) {
    const int ordinal = device_ordinal(device);
    if (ordinal < 0) {
        return Status::invalid_argument(device.id() + ": " + op + " needs a GPU device");
    }
    return to_status(static_cast<cudaError_t>(use_device(ordinal)),
                     device.id() + ": cudaSetDevice");
}

Status launched(const ops::Device& device, const char* op) {
    return to_status(cudaGetLastError(), device.id() + ": " + op + " launch");
}

// One block per token: copies row ids[t] of the table. An id outside [0, vocab) gives a zero
// row and increments *bad_ids (when not null), as the GPU cannot return a Status per token.
__global__ void embedding_kernel(const float* table, size_t vocab, size_t dim, const int32_t* ids,
                                 float* out, unsigned* bad_ids) {
    const size_t t = blockIdx.x;
    const int32_t id = ids[t];
    const bool ok = id >= 0 && static_cast<size_t>(id) < vocab;
    if (!ok && threadIdx.x == 0 && bad_ids != nullptr) {
        atomicAdd(bad_ids, 1U);
    }
    const float* row = ok ? table + static_cast<size_t>(id) * dim : nullptr;
    float* dst = out + t * dim;
    for (size_t i = threadIdx.x; i < dim; i += blockDim.x) {
        dst[i] = ok ? row[i] : 0.0F;
    }
}

// One block per row: y = x / sqrt(mean(x^2) + eps) * w, with the sum of squares reduced in
// FP32 across the block (the CPU twin sums in double; the test bounds the difference).
__global__ void rms_norm_kernel(const float* x, const float* w, float* y, size_t n, float eps) {
    __shared__ float scratch[ULIE_MAX_WARP];
    const float* xr = x + static_cast<size_t>(blockIdx.x) * n;
    float* yr = y + static_cast<size_t>(blockIdx.x) * n;
    float sum_sq = 0.0F;
    for (size_t i = threadIdx.x; i < n; i += blockDim.x) {
        sum_sq += xr[i] * xr[i];
    }
    sum_sq = block_reduce<false>(sum_sq, scratch);
    const float mean = sum_sq / static_cast<float>(n);
    const float inv_rms = 1.0F / sqrtf(mean + eps);
    for (size_t i = threadIdx.x; i < n; i += blockDim.x) {
        yr[i] = (xr[i] * inv_rms) * w[i];
    }
}

__global__ void add_kernel(const float* a, const float* b, float* out, size_t n) {
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    for (size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n;
         i += stride) {
        out[i] = a[i] + b[i];
    }
}

__global__ void silu_mul_kernel(const float* gate, const float* up, float* out, size_t n) {
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    for (size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n;
         i += stride) {
        const float g = gate[i];
        out[i] = (g / (1.0F + expf(-g))) * up[i];
    }
}

// One block per token, threads over the rotation pairs i in [0, head_dim / 2). As in the CPU twin
// and Hugging Face: the angle is a float product, cos and sin are taken in double and rounded
// once, and the half-rotation (neox) layout pairs i with i + head_dim / 2 in every head.
__global__ void rope_kernel(float* x, size_t n_heads, size_t head_dim, const int32_t* positions,
                            const float* inv_freq) {
    const size_t t = blockIdx.x;
    const size_t half = head_dim / 2;
    const auto pos = static_cast<float>(positions[t]);
    for (size_t i = threadIdx.x; i < half; i += blockDim.x) {
        const float angle = pos * inv_freq[i];
        const auto c = static_cast<float>(cos(static_cast<double>(angle)));
        const auto s = static_cast<float>(sin(static_cast<double>(angle)));
        for (size_t h = 0; h < n_heads; ++h) {
            float* head = x + (t * n_heads + h) * head_dim;
            const float x0 = head[i];
            const float x1 = head[i + half];
            head[i] = __fsub_rn(__fmul_rn(x0, c), __fmul_rn(x1, s));
            head[i + half] = __fadd_rn(__fmul_rn(x1, c), __fmul_rn(x0, s));
        }
    }
}

}  // namespace

Status embedding(ops::Device& device, const float* table, size_t vocab, size_t dim,
                 const int32_t* ids, size_t n_ids, float* out, unsigned* bad_ids,
                 ops::Stream& stream) {
    ULIE_RETURN_IF_ERROR(begin(device, "embedding"));
    if (n_ids == 0 || dim == 0) {
        return {};
    }
    embedding_kernel<<<static_cast<unsigned>(n_ids), kBlock, 0, native(stream)>>>(
        table, vocab, dim, ids, out, bad_ids);
    return launched(device, "embedding");
}

Status rms_norm(ops::Device& device, const float* x, const float* w, float* y, size_t rows,
                size_t n, float eps, ops::Stream& stream) {
    ULIE_RETURN_IF_ERROR(begin(device, "rms_norm"));
    if (rows == 0 || n == 0) {
        return {};
    }
    rms_norm_kernel<<<static_cast<unsigned>(rows), kBlock, 0, native(stream)>>>(x, w, y, n, eps);
    return launched(device, "rms_norm");
}

Status copy_device(ops::Device& device, void* dst, const void* src, size_t bytes,
                   ops::Stream& stream) {
    ULIE_RETURN_IF_ERROR(begin(device, "copy_device"));
    if (bytes == 0) {
        return {};
    }
    return to_status(cudaMemcpyAsync(dst, src, bytes, cudaMemcpyDeviceToDevice, native(stream)),
                     device.id() + ": cudaMemcpyAsync");
}

Status add(ops::Device& device, const float* a, const float* b, float* out, size_t n,
           ops::Stream& stream) {
    ULIE_RETURN_IF_ERROR(begin(device, "add"));
    if (n == 0) {
        return {};
    }
    add_kernel<<<grid_for(n), kBlock, 0, native(stream)>>>(a, b, out, n);
    return launched(device, "add");
}

Status silu_mul(ops::Device& device, const float* gate, const float* up, float* out, size_t n,
                ops::Stream& stream) {
    ULIE_RETURN_IF_ERROR(begin(device, "silu_mul"));
    if (n == 0) {
        return {};
    }
    silu_mul_kernel<<<grid_for(n), kBlock, 0, native(stream)>>>(gate, up, out, n);
    return launched(device, "silu_mul");
}

Status rope(ops::Device& device, float* x, size_t n_tokens, size_t n_heads, size_t head_dim,
            const int32_t* positions, const float* inv_freq, ops::Stream& stream) {
    if (head_dim % 2 != 0) {
        return Status::invalid_argument(device.id() + ": rope: head_dim must be even");
    }
    ULIE_RETURN_IF_ERROR(begin(device, "rope"));
    if (n_tokens == 0 || n_heads == 0 || head_dim == 0) {
        return {};
    }
    rope_kernel<<<static_cast<unsigned>(n_tokens), kBlock, 0, native(stream)>>>(
        x, n_heads, head_dim, positions, inv_freq);
    return launched(device, "rope");
}

}  // namespace ulie::gpu
