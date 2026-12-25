// SPDX-License-Identifier: Apache-2.0
// paged_kv_int8_test.cpp: the int8 KV format (ST2, #70): known rows, the rounding bound, rows that
// have no usable scale, and the paged write and read-back.

#include "backends/cpu/attention/paged_kv_int8.h"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <random>
#include <vector>

#include <gtest/gtest.h>

#include "ulie/status.h"

namespace {

using ulie::cpu::PagedKvInt8Layer;
using ulie::cpu::quantize_kv_row;

TEST(KvInt8, KnownRow) {
    const std::vector<float> x{254.0F, -254.0F, 0.0F, 2.0F, 3.0F, 5.0F, -127.0F};
    std::vector<int8_t> q(x.size());
    EXPECT_EQ(quantize_kv_row(x.data(), x.size(), q.data()), 2.0F);
    EXPECT_EQ(q, (std::vector<int8_t>{127, -127, 0, 1, 2, 2, -64}));  // halves go to even
}

TEST(KvInt8, ErrorIsAtMostHalfAStep) {
    std::mt19937 rng(70);
    std::normal_distribution<float> normal(0.0F, 3.0F);
    for (const std::size_t n : {1U, 7U, 64U, 128U, 256U}) {
        std::vector<float> x(n);
        for (float& v : x) {
            v = normal(rng);
        }
        std::vector<int8_t> q(n);
        const float scale = quantize_kv_row(x.data(), n, q.data());
        for (std::size_t i = 0; i < n; ++i) {
            EXPECT_LE(std::fabs((static_cast<float>(q[i]) * scale) - x[i]), scale * 0.50001F);
        }
    }
}

TEST(KvInt8, RowsWithoutAUsableScale) {
    std::vector<int8_t> q(3, 9);
    const std::vector<int8_t> zeros(3, 0);
    const std::vector<float> zero(3, 0.0F);
    EXPECT_EQ(quantize_kv_row(zero.data(), 3, q.data()), 0.0F);
    EXPECT_EQ(q, zeros);
    for (const float bad :
         {std::numeric_limits<float>::infinity(), std::numeric_limits<float>::quiet_NaN()}) {
        const std::vector<float> x{1.0F, bad, 2.0F};
        q.assign(3, 9);
        const float scale = quantize_kv_row(x.data(), 3, q.data());
        EXPECT_EQ(q, zeros);
        EXPECT_TRUE(std::isnan(static_cast<float>(q[0]) * scale));  // the error stays visible
    }
    // The smallest denormal: its scale underflows to 0, so the row reads back as zeros.
    const std::vector<float> tiny(3, std::numeric_limits<float>::denorm_min());
    EXPECT_EQ(quantize_kv_row(tiny.data(), 3, q.data()), 0.0F);
    EXPECT_EQ(q, zeros);
}

TEST(KvInt8, PagedWriteTouchesOnlyItsSlots) {
    constexpr std::size_t kHeads = 2;
    constexpr std::size_t kDim = 4;
    constexpr std::size_t kSlots = 6;  // 3 blocks of 2
    std::vector<uint16_t> k(kSlots * kHeads * kDim, 99);
    std::vector<int8_t> v(k.size(), 99);
    std::vector<float> vs(kSlots * kHeads, -1.0F);
    const PagedKvInt8Layer layer{.k = k.data(),
                                 .v = v.data(),
                                 .v_scale = vs.data(),
                                 .num_blocks = 3,
                                 .block_size = 2,
                                 .kv_heads = kHeads,
                                 .head_dim = kDim};
    std::vector<float> rows(2 * kHeads * kDim);
    for (std::size_t i = 0; i < rows.size(); ++i) {
        rows[i] = static_cast<float>(i) - 7.5F;
    }
    const std::vector<int64_t> slots{4, 1};
    ASSERT_TRUE(
        ulie::cpu::paged_kv_write_int8(layer, slots.data(), 2, rows.data(), rows.data()).ok());
    for (std::size_t s = 0; s < kSlots; ++s) {
        const bool written = s == 4 || s == 1;
        for (std::size_t h = 0; h < kHeads; ++h) {
            EXPECT_EQ(vs[(s * kHeads) + h] >= 0.0F, written) << "slot " << s;
            EXPECT_EQ(k[((s * kHeads) + h) * kDim] != 99, written) << "slot " << s;
            EXPECT_EQ(v[((s * kHeads) + h) * kDim] != 99, written) << "slot " << s;
        }
    }
    std::vector<float> k_back(k.size());
    std::vector<float> v_back(k.size());
    ulie::cpu::dequantize_kv(layer, k_back.data(), v_back.data());
    for (std::size_t i = 0; i < kHeads * kDim; ++i) {
        const std::size_t row = kHeads * kDim;
        EXPECT_EQ(k_back[(4 * row) + i], rows[i]);  // these numbers are exact in FP16
        EXPECT_NEAR(v_back[(1 * row) + i], rows[row + i], 7.5F / 254.0F);
    }
    const std::vector<int64_t> bad{6};
    EXPECT_EQ(ulie::cpu::paged_kv_write_int8(layer, bad.data(), 1, rows.data(), rows.data()).code(),
              ulie::ErrorCode::kOutOfRange);
}

TEST(KvInt8, TokenBytes) {
    // Qwen3-0.6B: 8 KV heads of 128. 3,104 bytes instead of 8,192 per layer and token.
    EXPECT_EQ(PagedKvInt8Layer::token_bytes(8, 128), 3104U);
}

}  // namespace
