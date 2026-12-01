// SPDX-License-Identifier: Apache-2.0
// contiguous_kv_cache_test.cpp: writes, reads, length and capacity of ContiguousKvCache.

#include "models/cpu/contiguous_kv_cache.h"

#include <cstddef>
#include <vector>

#include <gtest/gtest.h>

#include "ulie/status.h"

namespace {

using ulie::models::cpu::ContiguousKvCache;

std::vector<float> rows(std::size_t n, std::size_t row, float base) {
    std::vector<float> out(n * row);
    for (std::size_t i = 0; i < out.size(); ++i) {
        out[i] = base + static_cast<float>(i);
    }
    return out;
}

TEST(ContiguousKvCache, AppendsPrefillThenDecodeRows) {
    ContiguousKvCache cache(/*layers=*/2, /*capacity=*/6, /*kv_heads=*/2, /*head_dim=*/3);
    EXPECT_EQ(cache.row_size(), 6U);
    EXPECT_EQ(cache.length(), 0U);
    const auto k0 = rows(4, 6, 100.0F);
    const auto v0 = rows(4, 6, 200.0F);
    for (std::size_t layer = 0; layer < 2; ++layer) {
        ASSERT_TRUE(cache.write(layer, 0, k0.data(), v0.data(), 4).ok());
    }
    ASSERT_TRUE(cache.advance(4).ok());
    const auto k1 = rows(1, 6, 300.0F);
    const auto v1 = rows(1, 6, 400.0F);
    ASSERT_TRUE(cache.write(1, cache.length(), k1.data(), v1.data(), 1).ok());
    ASSERT_TRUE(cache.advance(1).ok());
    EXPECT_EQ(cache.length(), 5U);

    const float* keys = cache.keys(1);
    const float* vals = cache.values(1);
    EXPECT_EQ(std::vector<float>(keys, keys + 24), k0);
    EXPECT_EQ(std::vector<float>(vals, vals + 24), v0);
    EXPECT_EQ(std::vector<float>(keys + 24, keys + 30), k1);
    EXPECT_EQ(std::vector<float>(vals + 24, vals + 30), v1);
    EXPECT_EQ(std::vector<float>(cache.keys(0), cache.keys(0) + 24), k0);

    cache.clear();
    EXPECT_EQ(cache.length(), 0U);
}

TEST(ContiguousKvCache, RefusesRowsPastCapacityOrBadLayer) {
    ContiguousKvCache cache(1, 3, 1, 2);
    const auto k = rows(4, 2, 0.0F);
    EXPECT_EQ(cache.write(0, 0, k.data(), k.data(), 4).code(), ulie::ErrorCode::kOutOfRange);
    EXPECT_EQ(cache.write(0, 2, k.data(), k.data(), 2).code(), ulie::ErrorCode::kOutOfRange);
    EXPECT_EQ(cache.write(1, 0, k.data(), k.data(), 1).code(), ulie::ErrorCode::kOutOfRange);
    EXPECT_TRUE(cache.write(0, 2, k.data(), k.data(), 1).ok());
    EXPECT_TRUE(cache.advance(3).ok());
    EXPECT_EQ(cache.advance(1).code(), ulie::ErrorCode::kOutOfRange);
}

}  // namespace
