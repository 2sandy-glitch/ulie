// SPDX-License-Identifier: Apache-2.0
// gemm_blocked.cpp: plain C++ GEMM for builds without BLAS. Cache blocking in the style of
// Goto and van de Geijn ("Anatomy of high-performance matrix multiplication", 2008), without the
// hand-written micro-kernel: op(B) is packed in kKc x kNc panels and alpha * op(A) in kMc x kKc
// blocks, so every transpose case becomes the same unit-stride inner loop
// (c_row[j] += a * b_row[j]) that the compiler vectorises for the base ISA.

#include <algorithm>
#include <cstddef>
#include <vector>

#include "cpu_kernels.h"
#include "gemm_check.h"

namespace ulie::cpu {

namespace {

// Panel sizes: a 64 x 256 A block (64 KiB) and a 256 x 512 B panel (512 KiB) fit L2 and L3 on
// common CPUs; measured choice is a later tuning step.
constexpr size_t kMc = 64;
constexpr size_t kKc = 256;
constexpr size_t kNc = 512;

}  // namespace

void gemm_blocked(const GemmArgs& g) {
    detail::check_gemm_args(g);
    if (g.m == 0 || g.n == 0) {
        return;
    }
    detail::gemm_scale_c(g);
    if (g.k == 0 || g.alpha == 0.0F) {
        return;
    }
    std::vector<float> a_pack(std::min(g.m, kMc) * std::min(g.k, kKc));
    std::vector<float> b_pack(std::min(g.k, kKc) * std::min(g.n, kNc));

    for (size_t jc = 0; jc < g.n; jc += kNc) {
        const size_t nb = std::min(kNc, g.n - jc);
        for (size_t pc = 0; pc < g.k; pc += kKc) {
            const size_t kb = std::min(kKc, g.k - pc);
            for (size_t p = 0; p < kb; ++p) {
                for (size_t j = 0; j < nb; ++j) {
                    b_pack[(p * nb) + j] = detail::gemm_at(g.b, g.ldb, g.trans_b, pc + p, jc + j);
                }
            }
            for (size_t ic = 0; ic < g.m; ic += kMc) {
                const size_t mb = std::min(kMc, g.m - ic);
                for (size_t i = 0; i < mb; ++i) {
                    for (size_t p = 0; p < kb; ++p) {
                        a_pack[(i * kb) + p] =
                            g.alpha * detail::gemm_at(g.a, g.lda, g.trans_a, ic + i, pc + p);
                    }
                }
                for (size_t i = 0; i < mb; ++i) {
                    float* c_row = g.c + ((ic + i) * g.ldc) + jc;
                    const float* a_row = a_pack.data() + (i * kb);
                    for (size_t p = 0; p < kb; ++p) {
                        const float a = a_row[p];
                        const float* b_row = b_pack.data() + (p * nb);
                        for (size_t j = 0; j < nb; ++j) {
                            c_row[j] += a * b_row[j];
                        }
                    }
                }
            }
        }
    }
}

}  // namespace ulie::cpu
