// SPDX-License-Identifier: Apache-2.0
// gpu_ops.h: the maths ops of the GPU backend (CUDA or HIP build), callable from outside
// src/backends/: no vendor headers. Every pointer in the arguments is device memory of `device`;
// work is queued on `stream` and is done when the stream is synchronized.
#pragma once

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

// Adds this backend's entries to `registry`: gemm "cublas" / "hipblas" at rank 1 when the vendor
// BLAS loaded, and gemm "generic" at rank 3 always.
void register_gpu_ops(ops::OpsRegistry& registry);

}  // namespace ulie::gpu
