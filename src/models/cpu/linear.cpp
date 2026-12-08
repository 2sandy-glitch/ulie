// SPDX-License-Identifier: Apache-2.0
// linear.cpp: nn.Linear on the dispatch table's GEMM.

#include "models/cpu/linear.h"

#include <algorithm>
#include <cstddef>

#include "backends/cpu/cpu_kernels.h"

namespace ulie::models::cpu {

void linear(const ulie::cpu::CpuKernels& kernels, const float* x, std::size_t rows, std::size_t in,
            const float* weight, const float* bias, std::size_t out, float* y) {
    if (rows == 0 || out == 0) {
        return;
    }
    if (bias != nullptr) {
        for (std::size_t r = 0; r < rows; ++r) {
            std::copy_n(bias, out, y + (r * out));
        }
    }
    ulie::cpu::GemmArgs g;
    g.trans_b = true;
    g.m = rows;
    g.n = out;
    g.k = in;
    g.alpha = 1.0F;
    g.a = x;
    g.lda = in;
    g.b = weight;
    g.ldb = in;
    g.beta = bias != nullptr ? 1.0F : 0.0F;
    g.c = y;
    g.ldc = out;
    kernels.gemm(g);
}

}  // namespace ulie::models::cpu
