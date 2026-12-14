// SPDX-License-Identifier: Apache-2.0
// gemm_ref.cpp: naive triple-loop GEMM, the oracle for gemm_blocked and BLAS. Sums in double.

#include <cstddef>

#include "backends/cpu/cpu_kernels.h"
#include "backends/cpu/gemm/gemm_check.h"

namespace ulie::cpu {

void gemm_ref(const GemmArgs& g) {
    detail::check_gemm_args(g);
    for (size_t i = 0; i < g.m; ++i) {
        for (size_t j = 0; j < g.n; ++j) {
            double sum = 0.0;
            for (size_t p = 0; p < g.k; ++p) {
                sum += static_cast<double>(detail::gemm_at(g.a, g.lda, g.trans_a, i, p)) *
                       static_cast<double>(detail::gemm_at(g.b, g.ldb, g.trans_b, p, j));
            }
            float& c = g.c[(i * g.ldc) + j];
            const float prior = g.beta == 0.0F ? 0.0F : g.beta * c;
            c = (g.alpha * static_cast<float>(sum)) + prior;
        }
    }
}

}  // namespace ulie::cpu
