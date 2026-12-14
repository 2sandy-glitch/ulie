// SPDX-License-Identifier: Apache-2.0
// backends/cpu/gemm/gemm_check.h: argument checks shared by the GEMM variants (private).
#pragma once

#include <cstddef>

#include "backends/cpu/cpu_kernels.h"
#include "ulie/check.h"

namespace ulie::cpu::detail {

// Element (row, col) of op(A) or op(B) as stored row-major with row stride ld.
inline float gemm_at(const float* x, size_t ld, bool trans, size_t row, size_t col) noexcept {
    return trans ? x[(col * ld) + row] : x[(row * ld) + col];
}

// Stops on a leading dimension smaller than the stored row, or a null buffer that is read.
inline void check_gemm_args(const GemmArgs& g) {
    if (g.m == 0 || g.n == 0) {
        return;
    }
    ULIE_CHECK(g.c != nullptr && g.ldc >= g.n, "gemm: null C or ldc < n");
    if (g.k == 0) {
        return;
    }
    ULIE_CHECK(g.a != nullptr && g.lda >= (g.trans_a ? g.m : g.k), "gemm: null A or lda too small");
    ULIE_CHECK(g.b != nullptr && g.ldb >= (g.trans_b ? g.k : g.n), "gemm: null B or ldb too small");
}

// C = beta * C, writing zeros (not reading C) when beta == 0.
inline void gemm_scale_c(const GemmArgs& g) {
    for (size_t i = 0; i < g.m; ++i) {
        float* row = g.c + (i * g.ldc);
        for (size_t j = 0; j < g.n; ++j) {
            row[j] = g.beta == 0.0F ? 0.0F : g.beta * row[j];
        }
    }
}

}  // namespace ulie::cpu::detail
