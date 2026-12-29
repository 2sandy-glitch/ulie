// SPDX-License-Identifier: Apache-2.0
// quantize_q8_test.cpp: INT8 weight groups made at load time (#50, T39).

#include "models/quantize_q8.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <random>
#include <vector>

#include <gtest/gtest.h>

#include "ulie/dtype.h"
#include "ulie/status.h"

namespace {

using ulie::models::kQ8GroupSize;
using ulie::models::q8_stride;
using ulie::models::quantize_q8;

TEST(QuantizeQ8, StrideIsWholeGroups) {
    EXPECT_EQ(q8_stride(1), 32U);
    EXPECT_EQ(q8_stride(32), 32U);
    EXPECT_EQ(q8_stride(33), 64U);
    EXPECT_EQ(q8_stride(4096), 4096U);
}

// Every value comes back within half a step (plus FP32 rounding), the largest
// value of a group maps to +-127, and each group has its own scale.
TEST(QuantizeQ8, RoundTripStaysWithinHalfAStep) {
    std::mt19937 rng(50);
    std::normal_distribution<float> dist(0.0F, 0.02F);
    for (const std::size_t cols : {std::size_t{1}, std::size_t{32}, std::size_t{45}}) {
        constexpr std::size_t kRows = 9;
        std::vector<float> x(kRows * cols);
        for (std::size_t i = 0; i < x.size(); ++i) {
            const float v = dist(rng);
            x[i] = (v < 0.0F ? v - 0.01F : v + 0.01F) * (i % 64 < 32 ? 1.0F : 50.0F);
        }
        const std::size_t stride = q8_stride(cols);
        std::vector<int8_t> q(kRows * stride, 99);
        std::vector<uint16_t> scales(kRows * stride / kQ8GroupSize, 0xFFFF);
        ASSERT_TRUE(quantize_q8(x, kRows, cols, q, scales).ok());
        for (std::size_t r = 0; r < kRows; ++r) {
            for (std::size_t c0 = 0; c0 < stride; c0 += kQ8GroupSize) {
                const float scale = ulie::f16_bits_to_f32(scales[(r * stride + c0) / kQ8GroupSize]);
                int top = 0;
                for (std::size_t c = c0; c < c0 + kQ8GroupSize; ++c) {
                    const int v = q[r * stride + c];
                    top = std::max(top, std::abs(v));
                    if (c >= cols) {
                        EXPECT_EQ(v, 0) << "padding";
                        continue;
                    }
                    const float back = static_cast<float>(v) * scale;
                    EXPECT_NEAR(back, x[r * cols + c], 0.5F * scale * 1.001F) << r << "," << c;
                }
                EXPECT_EQ(top, 127) << r << "," << c0;
            }
        }
    }
}

TEST(QuantizeQ8, ZeroGroupsStayZero) {
    const std::vector<float> x(40, 0.0F);
    std::vector<int8_t> q(64, 5);
    std::vector<uint16_t> scales(2, 1);
    ASSERT_TRUE(quantize_q8(x, 1, 40, q, scales).ok());
    EXPECT_EQ(q, std::vector<int8_t>(64, 0));
    EXPECT_EQ(scales, std::vector<uint16_t>(2, 0));
}

TEST(QuantizeQ8, RefusesBadSizesAndValues) {
    std::vector<float> x(32, 1.0F);
    std::vector<int8_t> q(32);
    std::vector<uint16_t> scales(1);
    EXPECT_EQ(quantize_q8(x, 1, 31, q, scales).code(), ulie::ErrorCode::kInvalidArgument);
    EXPECT_EQ(quantize_q8(x, 2, 32, q, scales).code(), ulie::ErrorCode::kInvalidArgument);
    for (const float bad :
         {std::numeric_limits<float>::quiet_NaN(), std::numeric_limits<float>::infinity(), 1e30F}) {
        x[7] = bad;
        EXPECT_EQ(quantize_q8(x, 1, 32, q, scales).code(), ulie::ErrorCode::kOutOfRange) << bad;
    }
}

}  // namespace
