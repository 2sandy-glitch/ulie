// SPDX-License-Identifier: Apache-2.0
// gpu_ops.h: the maths ops of the GPU backend (CUDA or HIP build), callable from outside
// src/backends/: no vendor headers. Every pointer in the arguments is device memory of `device`;
// work is queued on `stream` and is done when the stream is synchronized.
#pragma once

#include <cstddef>
#include <cstdint>

#include "ops/device.h"
#include "ops/gemm_args.h"
#include "ops/ops_registry.h"
#include "ulie/status.h"

namespace ulie::gpu {

// C = alpha * op(A) * op(B) + beta * C, row-major (ops/gemm_args.h), through the vendor BLAS
// loaded at run time (RFC-0003). kUnsupported when no BLAS was loaded; kInvalidArgument for a
// device of another backend, a leading dimension too small, or sizes over INT_MAX.
Status gemm_vendor(ops::Device& device, const ops::GemmArgs& g, ops::Stream& stream);

// The same with ULIE's own tiled FP32 kernel: always available, correct, not tuned.
Status gemm_generic(ops::Device& device, const ops::GemmArgs& g, ops::Stream& stream);

// ---- Kernels of T22 (kernels/basic_ops.cu), FP32, each the GPU form of its CPU twin -------------

// out[t, :] = table[ids[t], :]. An id outside [0, vocab) gives a zero row and adds 1 to *bad_ids
// (device memory; may be null), because a kernel cannot fail one token at a time.
Status embedding(ops::Device& device, const float* table, size_t vocab, size_t dim,
                 const int32_t* ids, size_t n_ids, float* out, unsigned* bad_ids,
                 ops::Stream& stream);

// y = x / sqrt(mean(x^2) + eps) * w per row of n.
Status rms_norm(ops::Device& device, const float* x, const float* w, float* y, size_t rows,
                size_t n, float eps, ops::Stream& stream);

// out = a + b.
Status add(ops::Device& device, const float* a, const float* b, float* out, size_t n,
           ops::Stream& stream);

// out = silu(gate) * up = gate / (1 + exp(-gate)) * up.
Status silu_mul(ops::Device& device, const float* gate, const float* up, float* out, size_t n,
                ops::Stream& stream);

// Rotary embedding in place, half-rotation (neox) layout; x is [n_tokens, n_heads, head_dim],
// positions[n_tokens], inv_freq[head_dim / 2] (from rope_inv_freq). head_dim must be even.
Status rope(ops::Device& device, float* x, size_t n_tokens, size_t n_heads, size_t head_dim,
            const int32_t* positions, const float* inv_freq, ops::Stream& stream);

// Adds this backend's entries to `registry`: gemm "cublas" / "hipblas" at rank 1 when the vendor
// BLAS loaded, and "generic" at rank 3 for gemm, embedding, rms_norm, add, silu_mul and rope.
void register_gpu_ops(ops::OpsRegistry& registry);

}  // namespace ulie::gpu
