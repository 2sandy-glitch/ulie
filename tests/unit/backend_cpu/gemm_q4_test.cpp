// SPDX-License-Identifier: Apache-2.0
// gemm_q4_test.cpp: the CPU references of the INT4 kernels (T47): weights packed by hand, widening
// against the formula of the layout, and the packed GEMM against widening and then gemm_ref.

#include <bit>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include <gtest/gtest.h>

#include "backends/cpu/cpu_kernels.h"
#include "kernel_test_util.h"
#include "ops/gemm_q4_args.h"
#include "q4_test_util.h"
#include "ulie/dtype.h"

namespace {

using ulie::DType;
using ulie::cpu::dequant_q4_ref;
using ulie::cpu::gemm_q4_ref;
using ulie::ops::Q4Weights;
using ulie_test::Q4;
using ulie_test::Q4Shape;

// Short and full last groups, one group for the row, both scale types, with and without zeros.
std::vector<Q4Shape> shapes() {
    std::vector<Q4Shape> out;
    for (const size_t k : {1U, 7U, 8U, 33U, 127U, 128U, 129U, 300U}) {
        for (const size_t group : {32U, 64U, 128U, 1000U}) {
            for (const DType type : {DType::kF16, DType::kBF16}) {
                for (const bool symmetric : {false, true}) {
                    out.push_back({.n = 5,
                                   .k = k,
                                   .group = group,
                                   .scale_type = type,
                                   .symmetric = symmetric});
                }
            }
        }
    }
    return out;
}

TEST(GemmQ4Ref, WeightsPackedByHand) {
    // Two rows of three columns, one group per row, padded to eight codes with junk.
    const std::vector<uint8_t> codes = {0x80, 0xFF, 0xFF, 0xFF, 0x2F, 0x03, 0x00, 0x00};
    const std::vector<uint16_t> scales = {0x3800, 0x4000};  // FP16 0.5 and 2.0
    const std::vector<uint8_t> zeros = {8, 3};
    const Q4Weights w{.codes = codes.data(),
                      .scales = scales.data(),
                      .zeros = zeros.data(),
                      .scale_type = DType::kF16,
                      .n = 2,
                      .k = 3,
                      .stride = 8,
                      .group = 3};
    std::vector<float> wide(6);
    dequant_q4_ref(w, 0, 2, wide.data());
    EXPECT_EQ(wide, (std::vector<float>{-4.0F, 0.0F, 3.5F, 24.0F, -2.0F, 0.0F}));

    const std::vector<float> a = {1.0F, 10.0F, 100.0F};
    std::vector<float> c = {1000.0F, 1000.0F};
    gemm_q4_ref({.m = 1, .a = a.data(), .lda = 3, .w = w, .beta = 1.0F, .c = c.data(), .ldc = 2});
    EXPECT_EQ(c, (std::vector<float>{1346.0F, 1004.0F}));
}

TEST(GemmQ4Ref, WideningFollowsTheLayout) {
    uint32_t seed = 470;
    for (const Q4Shape& s : shapes()) {
        SCOPED_TRACE(s.text());
        const Q4 w(s, seed++);
        std::vector<float> out(3 * s.k);
        dequant_q4_ref(w.view(), 1, 3, out.data());  // rows 1 to 3 of the five
        for (size_t i = 0; i < out.size(); ++i) {
            ASSERT_EQ(out[i], w.at(1 + (i / s.k), i % s.k)) << "element " << i;
        }
    }
}

TEST(GemmQ4Ref, EqualsWideningThenGemmBitForBit) {
    uint32_t seed = 4700;
    for (const Q4Shape& s : shapes()) {
        for (const float beta : {0.0F, 1.0F}) {
            SCOPED_TRACE(s.text() + " beta " + std::to_string(beta));
            constexpr size_t kRows = 3;
            const size_t lda = s.k + 2;
            const size_t ldc = s.n + 1;
            const Q4 w(s, seed);
            const auto a = ulie_test::random_vector(kRows * lda, seed + 1);
            const auto c0 = ulie_test::random_vector(kRows * ldc, seed + 2);
            seed += 3;

            std::vector<float> wide(s.n * s.k);
            dequant_q4_ref(w.view(), 0, s.n, wide.data());
            std::vector<float> want = c0;
            ulie::cpu::gemm_ref({.trans_a = false,
                                 .trans_b = true,
                                 .m = kRows,
                                 .n = s.n,
                                 .k = s.k,
                                 .alpha = 1.0F,
                                 .a = a.data(),
                                 .lda = lda,
                                 .b = wide.data(),
                                 .ldb = s.k,
                                 .beta = beta,
                                 .c = want.data(),
                                 .ldc = ldc});
            std::vector<float> got = c0;
            gemm_q4_ref({.m = kRows,
                         .a = a.data(),
                         .lda = lda,
                         .w = w.view(),
                         .beta = beta,
                         .c = got.data(),
                         .ldc = ldc});
            for (size_t i = 0; i < got.size(); ++i) {  // the padding of C too: it must not change
                ASSERT_EQ(std::bit_cast<uint32_t>(got[i]), std::bit_cast<uint32_t>(want[i]))
                    << "element " << i << ": " << got[i] << " and " << want[i];
            }
        }
    }
}

TEST(GemmQ4Ref, DescribesWeightsThatCannotBeUsed) {
    const Q4 good({.n = 2, .k = 100, .group = 32}, 1);
    EXPECT_EQ(ulie::ops::q4_problem(good.view()), "");
    Q4Weights w = good.view();
    w.group = 48;
    EXPECT_NE(ulie::ops::q4_problem(w), "");
    w.group = 100;  // the whole row
    EXPECT_EQ(ulie::ops::q4_problem(w), "");
    w.group = 0;
    EXPECT_NE(ulie::ops::q4_problem(w), "");
    w = good.view();
    w.stride = 96;  // shorter than k
    EXPECT_NE(ulie::ops::q4_problem(w), "");
    w.stride = 100;  // half a word at the end
    EXPECT_NE(ulie::ops::q4_problem(w), "");
    w = good.view();
    w.scale_type = DType::kF32;
    EXPECT_NE(ulie::ops::q4_problem(w), "");
    w = good.view();
    w.scales = nullptr;
    EXPECT_NE(ulie::ops::q4_problem(w), "");
    w = good.view();
    w.zeros = nullptr;  // allowed: symmetric
    EXPECT_EQ(ulie::ops::q4_problem(w), "");
}

}  // namespace
