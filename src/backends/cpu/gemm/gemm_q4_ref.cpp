// SPDX-License-Identifier: Apache-2.0
// gemm_q4_ref.cpp: scalar references of the INT4 kernels: widening, and a GEMM that reads the
// packed weights, summed in double like gemm_ref.

#include <cstddef>
#include <cstdint>

#include "backends/cpu/cpu_kernels.h"
#include "ops/gemm_q4_args.h"
#include "ulie/check.h"
#include "ulie/dtype.h"

namespace ulie::cpu {

namespace {

// W[row][col]. Exact: a scale has at most 11 significant bits and code - zero has four.
float q4_at(const ops::Q4Weights& w, size_t row, size_t col) {
    const uint8_t pair = w.codes[(row * (w.stride / 2)) + (col / 2)];
    const int code = col % 2 == 0 ? pair & 0xF : pair >> 4;
    const size_t g = (row * w.groups()) + (col / w.group);
    const int zero = w.zeros == nullptr ? ops::kQ4SymmetricZero : w.zeros[g];
    const float scale =
        w.scale_type == DType::kBF16 ? bf16_bits_to_f32(w.scales[g]) : f16_bits_to_f32(w.scales[g]);
    return scale * static_cast<float>(code - zero);
}

}  // namespace

void dequant_q4_ref(const ops::Q4Weights& w, size_t first_row, size_t rows, float* out) {
    if (rows == 0) {
        return;
    }
    ULIE_CHECK(ops::q4_problem(w).empty(), "dequant_q4: bad weights");
    ULIE_CHECK(out != nullptr && first_row + rows <= w.n, "dequant_q4: null output or bad rows");
    for (size_t r = 0; r < rows; ++r) {
        for (size_t c = 0; c < w.k; ++c) {
            out[(r * w.k) + c] = q4_at(w, first_row + r, c);
        }
    }
}

void gemm_q4_ref(const ops::GemmQ4Args& g) {
    if (g.m == 0 || g.w.n == 0) {
        return;
    }
    ULIE_CHECK(ops::q4_problem(g.w).empty(), "gemm_q4: bad weights");
    ULIE_CHECK(g.a != nullptr && g.lda >= g.w.k, "gemm_q4: null A or lda too small");
    ULIE_CHECK(g.c != nullptr && g.ldc >= g.w.n, "gemm_q4: null C or ldc < n");
    for (size_t i = 0; i < g.m; ++i) {
        for (size_t j = 0; j < g.w.n; ++j) {
            double sum = 0.0;
            for (size_t p = 0; p < g.w.k; ++p) {
                sum += static_cast<double>(g.a[(i * g.lda) + p]) *
                       static_cast<double>(q4_at(g.w, j, p));
            }
            float& c = g.c[(i * g.ldc) + j];
            const float prior = g.beta == 0.0F ? 0.0F : g.beta * c;
            c = static_cast<float>(sum) + prior;
        }
    }
}

}  // namespace ulie::cpu
