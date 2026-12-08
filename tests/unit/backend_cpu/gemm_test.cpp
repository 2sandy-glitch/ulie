// SPDX-License-Identifier: Apache-2.0
// gemm_test.cpp: the blocked C++ GEMM and the BLAS GEMM (when the build has one) against a naive
// triple loop in double, for every transpose case, padded leading dimensions (the strided rows
// attention uses), alpha and beta, and sizes that cross the blocking edges.
// Tolerance per element: |got - want| <= 1e-5 * (|alpha| * sum_k |a||b| + |beta * c|) + 1e-30.

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstring>
#include <limits>
#include <string>
#include <vector>

#include <gtest/gtest.h>

#include "backends/cpu/cpu_kernels.h"
#include "kernel_test_util.h"

namespace {

using ulie::cpu::GemmArgs;
using ulie::cpu::GemmFn;

struct Shape {
    size_t m;
    size_t n;
    size_t k;
};

// Small, odd, and across the 64 x 256 x 512 blocks of gemm_blocked.
constexpr Shape kShapes[] = {{.m = 1, .n = 1, .k = 1},      {.m = 1, .n = 17, .k = 3},
                             {.m = 3, .n = 7, .k = 5},      {.m = 16, .n = 16, .k = 16},
                             {.m = 17, .n = 65, .k = 63},   {.m = 64, .n = 64, .k = 64},
                             {.m = 65, .n = 129, .k = 257}, {.m = 33, .n = 600, .k = 300},
                             {.m = 130, .n = 9, .k = 520},  {.m = 1, .n = 1000, .k = 64}};

// Runs `fn` and the double-precision oracle on the same problem and compares.
void check_gemm(GemmFn fn, const Shape& s, bool trans_a, bool trans_b, float alpha, float beta,
                size_t pad, unsigned seed) {
    const size_t a_rows = trans_a ? s.k : s.m;
    const size_t a_cols = trans_a ? s.m : s.k;
    const size_t b_rows = trans_b ? s.n : s.k;
    const size_t b_cols = trans_b ? s.k : s.n;
    const size_t lda = a_cols + pad;
    const size_t ldb = b_cols + pad;
    const size_t ldc = s.n + pad;
    const auto a = ulie_test::random_vector(a_rows * lda, seed);
    const auto b = ulie_test::random_vector(b_rows * ldb, seed + 1);
    const auto c0 = ulie_test::random_vector(s.m * ldc, seed + 2);

    GemmArgs g{.trans_a = trans_a,
               .trans_b = trans_b,
               .m = s.m,
               .n = s.n,
               .k = s.k,
               .alpha = alpha,
               .a = a.data(),
               .lda = lda,
               .b = b.data(),
               .ldb = ldb,
               .beta = beta,
               .c = nullptr,
               .ldc = ldc};
    std::vector<float> got = c0;
    g.c = got.data();
    fn(g);

    for (size_t i = 0; i < s.m; ++i) {
        for (size_t j = 0; j < s.n; ++j) {
            double sum = 0.0;
            double magnitude = 0.0;
            for (size_t p = 0; p < s.k; ++p) {
                const auto av = static_cast<double>(trans_a ? a[(p * lda) + i] : a[(i * lda) + p]);
                const auto bv = static_cast<double>(trans_b ? b[(j * ldb) + p] : b[(p * ldb) + j]);
                sum += av * bv;
                magnitude += std::abs(av * bv);
            }
            const double prior =
                beta == 0.0F ? 0.0
                             : static_cast<double>(beta) * static_cast<double>(c0[(i * ldc) + j]);
            const double want = (static_cast<double>(alpha) * sum) + prior;
            const double bound =
                (1e-5 * (std::abs(static_cast<double>(alpha)) * magnitude + std::abs(prior))) +
                1e-30;
            ASSERT_LE(std::abs(static_cast<double>(got[(i * ldc) + j]) - want), bound)
                << "m=" << s.m << " n=" << s.n << " k=" << s.k << " ta=" << trans_a
                << " tb=" << trans_b << " alpha=" << alpha << " beta=" << beta << " pad=" << pad
                << " at (" << i << "," << j << ")";
        }
        // Padding columns of C are never written.
        for (size_t j = s.n; j < ldc; ++j) {
            ASSERT_EQ(got[(i * ldc) + j], c0[(i * ldc) + j]) << "padding written at row " << i;
        }
    }
}

void check_all_cases(GemmFn fn) {
    unsigned seed = 100;
    for (const Shape& s : kShapes) {
        for (const bool ta : {false, true}) {
            for (const bool tb : {false, true}) {
                check_gemm(fn, s, ta, tb, 1.0F, 0.0F, 0, seed++);
                check_gemm(fn, s, ta, tb, 0.5F, -0.75F, 3, seed++);
            }
        }
    }
}

TEST(Gemm, ReferenceMatchesDoubleLoop) {
    check_all_cases(ulie::cpu::gemm_ref);
}

TEST(Gemm, BlockedMatchesNaive) {
    check_all_cases(ulie::cpu::gemm_blocked);
}

TEST(Gemm, BlasMatchesNaive) {
    const GemmFn blas = ulie::cpu::blas_gemm();
    if (blas == nullptr) {
        GTEST_SKIP() << "this build has no BLAS (ULIE_USE_BLAS=OFF or none found)";
    }
    check_all_cases(blas);
}

TEST(Gemm, BetaZeroIgnoresNanInC) {
    for (const GemmFn fn :
         {GemmFn{ulie::cpu::gemm_ref}, GemmFn{ulie::cpu::gemm_blocked}, ulie::cpu::blas_gemm()}) {
        if (fn == nullptr) {
            continue;
        }
        const std::vector<float> a = {1.0F, 2.0F};  // 1 x 2
        const std::vector<float> b = {3.0F, 4.0F};  // 2 x 1
        std::vector<float> c = {std::numeric_limits<float>::quiet_NaN()};
        fn(GemmArgs{.m = 1,
                    .n = 1,
                    .k = 2,
                    .alpha = 1.0F,
                    .a = a.data(),
                    .lda = 2,
                    .b = b.data(),
                    .ldb = 1,
                    .beta = 0.0F,
                    .c = c.data(),
                    .ldc = 1});
        EXPECT_EQ(c[0], 11.0F);
    }
}

TEST(Gemm, ZeroKScalesC) {
    std::vector<float> c = {2.0F, 4.0F};
    ulie::cpu::gemm_blocked(
        GemmArgs{.m = 1, .n = 2, .k = 0, .alpha = 1.0F, .beta = 0.5F, .c = c.data(), .ldc = 2});
    EXPECT_EQ(c, (std::vector<float>{1.0F, 2.0F}));
}

TEST(GemmDeathTest, LeadingDimensionTooSmallStops) {
    const std::vector<float> a(4);
    const std::vector<float> b(4);
    std::vector<float> c(4);
    EXPECT_DEATH(ulie::cpu::gemm_blocked(GemmArgs{.m = 2,
                                                  .n = 2,
                                                  .k = 2,
                                                  .a = a.data(),
                                                  .lda = 1,
                                                  .b = b.data(),
                                                  .ldb = 2,
                                                  .c = c.data(),
                                                  .ldc = 2}),
                 "lda too small");
}

// T14: the batched forward is batch-invariant only if a row of C = A * B^T does not depend on how
// many other rows the call has. gemm_blocked sums each element in a fixed k order in double, so
// row r of an m-row call must equal the same row computed alone, bit for bit, for every m
// (including m across the 64-row block edge). OpenBLAS does not promise this, and on the laptop it
// does not hold (rows differ between m <= 5 and m >= 7), so it is not tested here.
TEST(Gemm, BlockedRowsDoNotDependOnTheRowCount) {
    const size_t k = 300;  // crosses the 256 k-block
    const size_t n = 70;
    const std::vector<float> a = ulie_test::random_vector(130 * k, 21);
    const std::vector<float> w = ulie_test::random_vector(n * k, 22);
    const std::vector<float> bias = ulie_test::random_vector(n, 23);
    for (const float beta : {0.0F, 1.0F}) {
        std::vector<float> alone(130 * n);
        for (size_t r = 0; r < 130; ++r) {
            std::copy_n(bias.begin(), n, alone.begin() + static_cast<std::ptrdiff_t>(r * n));
            GemmArgs g;
            g.trans_b = true;
            g.m = 1;
            g.n = n;
            g.k = k;
            g.a = a.data() + (r * k);
            g.lda = k;
            g.b = w.data();
            g.ldb = k;
            g.beta = beta;
            g.c = alone.data() + (r * n);
            g.ldc = n;
            ulie::cpu::gemm_blocked(g);
        }
        for (const size_t m : {2U, 5U, 7U, 63U, 64U, 65U, 130U}) {
            std::vector<float> c(m * n);
            for (size_t r = 0; r < m; ++r) {
                std::copy_n(bias.begin(), n, c.begin() + static_cast<std::ptrdiff_t>(r * n));
            }
            GemmArgs g;
            g.trans_b = true;
            g.m = m;
            g.n = n;
            g.k = k;
            g.a = a.data();
            g.lda = k;
            g.b = w.data();
            g.ldb = k;
            g.beta = beta;
            g.c = c.data();
            g.ldc = n;
            ulie::cpu::gemm_blocked(g);
            EXPECT_EQ(std::memcmp(c.data(), alone.data(), m * n * sizeof(float)), 0)
                << "m " << m << " beta " << beta;
        }
    }
}

}  // namespace
