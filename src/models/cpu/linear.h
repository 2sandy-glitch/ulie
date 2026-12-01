// SPDX-License-Identifier: Apache-2.0
// models/cpu/linear.h: y = x W^T (+ b), the projection of a PyTorch nn.Linear, on the CPU GEMM.
#pragma once

#include <cstddef>

#include "backends/cpu/cpu_kernels.h"

namespace ulie::models::cpu {

// x is [rows, in], weight is [out, in] (PyTorch layout), bias is [out] or nullptr, y is
// [rows, out]. With a bias, y is first filled with it and the GEMM adds x W^T (beta = 1), the
// order of torch's addmm. y must not alias x.
void linear(const ulie::cpu::CpuKernels& kernels, const float* x, std::size_t rows, std::size_t in,
            const float* weight, const float* bias, std::size_t out, float* y);

}  // namespace ulie::models::cpu
