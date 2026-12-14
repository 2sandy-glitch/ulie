// SPDX-License-Identifier: Apache-2.0
// gemm_blocked.cpp: plain C++ GEMM for builds without BLAS. Cache blocking in the style of
// Goto and van de Geijn ("Anatomy of high-performance matrix multiplication", 2008), without the
// hand-written micro-kernel: op(B) is packed in kKc x kNc panels and op(A) in kMc x kKc blocks, so
// every transpose case becomes the same unit-stride inner loop (acc_row[j] += a * b_row[j]) that
// the compiler vectorises for the base ISA.
//
// Accumulation is in double, and C is rounded once at the end (C = beta * C + alpha * sum). A
// float running sum over k = 3072 (Qwen3-0.6B's MLP) without FMA drifted ~10x further from the
// Hugging Face goldens than OpenBLAS did (T11: 0.0156 vs 0.0015 on a residual-stream outlier of
// 6568). With double sums the result is close to the exact product on every CPU, so the fallback
// is also deterministic across ISAs.

#include <algorithm>
#include <cstddef>
#include <vector>

#include "backends/cpu/cpu_kernels.h"
#include "backends/cpu/gemm/gemm_check.h"

namespace ulie::cpu {

namespace {

// Panel sizes: a 64 x 256 A block (64 KiB), a 256 x 512 B panel (512 KiB) and a 64 x 512 double
// accumulator (256 KiB) fit L2 and L3 on common CPUs; measured choice is a later tuning step.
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
    std::vector<double> acc(std::min(g.m, kMc) * std::min(g.n, kNc));
    const auto alpha = static_cast<double>(g.alpha);

    for (size_t jc = 0; jc < g.n; jc += kNc) {
        const size_t nb = std::min(kNc, g.n - jc);
        for (size_t ic = 0; ic < g.m; ic += kMc) {
            const size_t mb = std::min(kMc, g.m - ic);
            std::fill_n(acc.begin(), mb * nb, 0.0);
            for (size_t pc = 0; pc < g.k; pc += kKc) {
                const size_t kb = std::min(kKc, g.k - pc);
                for (size_t p = 0; p < kb; ++p) {
                    for (size_t j = 0; j < nb; ++j) {
                        b_pack[(p * nb) + j] =
                            detail::gemm_at(g.b, g.ldb, g.trans_b, pc + p, jc + j);
                    }
                }
                for (size_t i = 0; i < mb; ++i) {
                    for (size_t p = 0; p < kb; ++p) {
                        a_pack[(i * kb) + p] =
                            detail::gemm_at(g.a, g.lda, g.trans_a, ic + i, pc + p);
                    }
                }
                for (size_t i = 0; i < mb; ++i) {
                    double* acc_row = acc.data() + (i * nb);
                    const float* a_row = a_pack.data() + (i * kb);
                    for (size_t p = 0; p < kb; ++p) {
                        const auto a = static_cast<double>(a_row[p]);
                        const float* b_row = b_pack.data() + (p * nb);
                        for (size_t j = 0; j < nb; ++j) {
                            acc_row[j] += a * static_cast<double>(b_row[j]);
                        }
                    }
                }
            }
            for (size_t i = 0; i < mb; ++i) {
                float* c_row = g.c + ((ic + i) * g.ldc) + jc;
                const double* acc_row = acc.data() + (i * nb);
                for (size_t j = 0; j < nb; ++j) {
                    c_row[j] =
                        static_cast<float>(static_cast<double>(c_row[j]) + (alpha * acc_row[j]));
                }
            }
        }
    }
}

}  // namespace ulie::cpu
