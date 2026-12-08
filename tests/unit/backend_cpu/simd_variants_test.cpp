// SPDX-License-Identifier: Apache-2.0
// simd_variants_test.cpp: every SIMD variant of the hot ops against its scalar reference, over a
// grid of sizes with odd tails and seeded random data. One test instance per SIMD level; a level
// this build or CPU cannot run is skipped (GTEST_SKIP), never passed silently.
//
// Tolerances (|got - want| <= rtol * |want| + atol; the references sum in double):
//   add       exact (one IEEE add per element in both)
//   axpy      rtol 1e-6, atol 1e-6 * |alpha * x|    (FMA rounds once, the reference twice)
//   dot       |diff| <= 1e-5 * sum|a * b| + 1e-30   (float lanes vs a double sum)
//   rms_norm  rtol 1e-5, atol 1e-6                  (float lane sums vs a double sum)
//   silu_mul  rtol 1e-5, atol 1e-6                  (polynomial exp, ~2e-7 relative)
//   softmax   rtol 1e-5, atol 1e-7                  (polynomial exp; values in [0, 1])

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <string>
#include <vector>

#include <gtest/gtest.h>

#include "backends/cpu/cpu_kernels.h"
#include "kernel_test_util.h"
#include "ops/op_kind.h"
#include "ops/simd_level.h"

namespace {

using ulie::ops::OpKind;
using ulie::ops::SimdLevel;
using ulie_test::all_near;
using ulie_test::kSizes;
using ulie_test::random_vector;

class SimdVariant : public ::testing::TestWithParam<SimdLevel> {
protected:
    void SetUp() override {
        std::string why;
        if (!ulie_test::level_runs_here(GetParam(), &why)) {
            GTEST_SKIP() << why;
        }
        table_ = ulie_test::table_for(GetParam());
    }

    // The op must run the forced variant (scalar for the scalar level).
    void expect_variant(OpKind op) const {
        EXPECT_EQ(table_.variant(op), ulie::ops::simd_level_name(GetParam()))
            << ulie::ops::op_kind_name(op);
    }

    ulie::cpu::CpuKernels table_;
};

TEST_P(SimdVariant, AddIsExact) {
    expect_variant(OpKind::kAdd);
    for (const size_t n : kSizes) {
        const auto a = random_vector(n, 1);
        const auto b = random_vector(n, 2, -100.0F, 100.0F);
        std::vector<float> want(n);
        std::vector<float> got(n);
        ulie::cpu::add_ref(a.data(), b.data(), want.data(), n);
        table_.add(a.data(), b.data(), got.data(), n);
        EXPECT_EQ(got, want) << "n=" << n;
        // In place (out aliases a).
        std::vector<float> in_place = a;
        table_.add(in_place.data(), b.data(), in_place.data(), n);
        EXPECT_EQ(in_place, want) << "in place n=" << n;
    }
}

TEST_P(SimdVariant, AxpyMatchesReference) {
    expect_variant(OpKind::kAxpy);
    const float alpha = 0.37F;
    for (const size_t n : kSizes) {
        const auto x = random_vector(n, 3);
        const auto y0 = random_vector(n, 4);
        std::vector<float> want = y0;
        std::vector<float> got = y0;
        ulie::cpu::axpy_ref(alpha, x.data(), want.data(), n);
        table_.axpy(alpha, x.data(), got.data(), n);
        for (size_t i = 0; i < n; ++i) {
            const double bound = 1e-6 * (std::abs(static_cast<double>(alpha * x[i])) +
                                         std::abs(static_cast<double>(want[i])));
            ASSERT_LE(std::abs(static_cast<double>(got[i]) - static_cast<double>(want[i])), bound)
                << "n=" << n << " i=" << i;
        }
    }
}

TEST_P(SimdVariant, DotMatchesReference) {
    expect_variant(OpKind::kDot);
    for (const size_t n : kSizes) {
        const auto a = random_vector(n, 5);
        const auto b = random_vector(n, 6);
        double magnitude = 0.0;
        for (size_t i = 0; i < n; ++i) {
            magnitude += std::abs(static_cast<double>(a[i]) * static_cast<double>(b[i]));
        }
        const float want = ulie::cpu::dot_ref(a.data(), b.data(), n);
        const float got = table_.dot(a.data(), b.data(), n);
        EXPECT_LE(std::abs(static_cast<double>(got) - static_cast<double>(want)),
                  (1e-5 * magnitude) + 1e-30)
            << "n=" << n;
    }
}

TEST_P(SimdVariant, RmsNormMatchesReference) {
    expect_variant(OpKind::kRmsNorm);
    for (const size_t n : kSizes) {
        const size_t rows = 3;
        const auto x = random_vector(rows * n, 7, -4.0F, 4.0F);
        const auto w = random_vector(n, 8, 0.5F, 1.5F);
        std::vector<float> want(rows * n);
        std::vector<float> got(rows * n);
        ulie::cpu::rms_norm_ref(x.data(), w.data(), want.data(), rows, n, 1e-6F);
        table_.rms_norm(x.data(), w.data(), got.data(), rows, n, 1e-6F);
        EXPECT_TRUE(all_near(got, want, 1e-5, 1e-6)) << "n=" << n;
        std::vector<float> in_place = x;  // y aliases x
        table_.rms_norm(in_place.data(), w.data(), in_place.data(), rows, n, 1e-6F);
        EXPECT_TRUE(all_near(in_place, want, 1e-5, 1e-6)) << "in place n=" << n;
    }
}

TEST_P(SimdVariant, SiluMulMatchesReference) {
    expect_variant(OpKind::kSiluMul);
    for (const size_t n : kSizes) {
        const auto gate = random_vector(n, 9, -12.0F, 12.0F);
        const auto up = random_vector(n, 10, -3.0F, 3.0F);
        std::vector<float> want(n);
        std::vector<float> got(n);
        ulie::cpu::silu_mul_ref(gate.data(), up.data(), want.data(), n);
        table_.silu_mul(gate.data(), up.data(), got.data(), n);
        EXPECT_TRUE(all_near(got, want, 1e-5, 1e-6)) << "n=" << n;
    }
}

TEST_P(SimdVariant, SiluMulExtremeGates) {
    // Exp saturates on both sides; results must stay finite and close to the reference.
    const std::vector<float> gate = {-200.0F, -100.0F, -88.5F, -87.0F, -20.0F, -1e-8F, 0.0F,
                                     1e-8F,   20.0F,   87.0F,  88.5F,  100.0F, 200.0F};
    const std::vector<float> up(gate.size(), 1.5F);
    std::vector<float> want(gate.size());
    std::vector<float> got(gate.size());
    ulie::cpu::silu_mul_ref(gate.data(), up.data(), want.data(), gate.size());
    table_.silu_mul(gate.data(), up.data(), got.data(), gate.size());
    EXPECT_TRUE(all_near(got, want, 1e-5, 1e-6));
}

TEST_P(SimdVariant, SoftmaxMatchesReference) {
    expect_variant(OpKind::kSoftmax);
    for (const size_t n : kSizes) {
        // Full row, a causal prefix, and an additive mask that hides every third value.
        for (const size_t valid : {n, (n + 1) / 2}) {
            for (const bool with_mask : {false, true}) {
                const auto x = random_vector(n, 11, -30.0F, 30.0F);
                std::vector<float> mask(n, 0.0F);
                for (size_t i = 0; i < n; i += 3) {
                    mask[i] = -std::numeric_limits<float>::infinity();
                }
                const float* m = with_mask ? mask.data() : nullptr;
                std::vector<float> want = x;
                std::vector<float> got = x;
                ulie::cpu::softmax_ref(want.data(), n, valid, m);
                table_.softmax(got.data(), n, valid, m);
                EXPECT_TRUE(all_near(got, want, 1e-5, 1e-7))
                    << "n=" << n << " valid=" << valid << " mask=" << with_mask;
            }
        }
    }
}

TEST_P(SimdVariant, SoftmaxEdgeRows) {
    // Nothing visible, everything masked, and a single huge spread all give the reference result.
    std::vector<float> row(17, 3.0F);
    table_.softmax(row.data(), row.size(), 0, nullptr);
    EXPECT_EQ(row, std::vector<float>(17, 0.0F));

    std::vector<float> masked(9, 1.0F);
    const std::vector<float> all_hidden(9, -std::numeric_limits<float>::infinity());
    table_.softmax(masked.data(), masked.size(), masked.size(), all_hidden.data());
    EXPECT_EQ(masked, std::vector<float>(9, 0.0F));

    std::vector<float> spread = {-1e30F, 0.0F, 1e30F, 5.0F, -5.0F, 0.0F, 1.0F, 2.0F, 3.0F};
    std::vector<float> want = spread;
    ulie::cpu::softmax_ref(want.data(), want.size(), want.size(), nullptr);
    table_.softmax(spread.data(), spread.size(), spread.size(), nullptr);
    EXPECT_TRUE(all_near(spread, want, 1e-5, 1e-7));
}

INSTANTIATE_TEST_SUITE_P(Levels, SimdVariant, ::testing::ValuesIn(ulie_test::kAllLevels),
                         ulie_test::level_param_name);

}  // namespace
