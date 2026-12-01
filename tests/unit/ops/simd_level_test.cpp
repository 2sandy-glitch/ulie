// SPDX-License-Identifier: Apache-2.0
// simd_level_test.cpp: SimdLevel names and parsing, ULIE_CPU_SIMD requests, SimdSet.

#include "ops/simd_level.h"

#include <optional>

#include <gtest/gtest.h>

#include "ops/op_kind.h"
#include "ulie/status.h"

namespace {

using ulie::ops::SimdLevel;
using ulie::ops::SimdSet;

TEST(SimdLevel, NamesRoundTrip) {
    for (const SimdLevel level :
         {SimdLevel::kScalar, SimdLevel::kAvx2, SimdLevel::kAvx512, SimdLevel::kNeon}) {
        const auto parsed = ulie::ops::parse_simd_level(ulie::ops::simd_level_name(level));
        ASSERT_TRUE(parsed.ok());
        EXPECT_EQ(*parsed, level);
    }
    // A value outside the enum on purpose.
    // NOLINTNEXTLINE(clang-analyzer-optin.core.EnumCastOutOfRange)
    const auto bad = static_cast<SimdLevel>(99);
    EXPECT_EQ(ulie::ops::simd_level_name(bad), "unknown");
}

TEST(SimdLevel, ParseRejectsOtherNames) {
    for (const char* text : {"", "AVX2", "sse", "avx-512", " scalar"}) {
        const auto parsed = ulie::ops::parse_simd_level(text);
        ASSERT_FALSE(parsed.ok()) << text;
        EXPECT_EQ(parsed.status().code(), ulie::ErrorCode::kParseError);
    }
}

TEST(SimdLevel, RequestAutoIsNoRequest) {
    for (const char* text : {"", "auto"}) {
        const auto request = ulie::ops::parse_simd_request(text);
        ASSERT_TRUE(request.ok()) << text;
        EXPECT_FALSE(request->has_value()) << text;
    }
    const auto forced = ulie::ops::parse_simd_request("avx512");
    ASSERT_TRUE(forced.ok());
    EXPECT_EQ(*forced, std::optional<SimdLevel>(SimdLevel::kAvx512));
    EXPECT_FALSE(ulie::ops::parse_simd_request("fast").ok());
}

TEST(SimdSet, ScalarAlwaysPresent) {
    SimdSet set;
    EXPECT_TRUE(set.has(SimdLevel::kScalar));
    EXPECT_FALSE(set.has(SimdLevel::kAvx2));
    EXPECT_EQ(set.to_string(), "scalar");
    set.add(SimdLevel::kNeon);
    set.add(SimdLevel::kAvx2);
    EXPECT_TRUE(set.has(SimdLevel::kAvx2));
    EXPECT_TRUE(set.has(SimdLevel::kNeon));
    EXPECT_FALSE(set.has(SimdLevel::kAvx512));
    EXPECT_EQ(set.to_string(), "scalar,avx2,neon");
}

TEST(OpKind, EveryOpHasAName) {
    for (const ulie::ops::OpKind op : ulie::ops::kAllOpKinds) {
        EXPECT_NE(ulie::ops::op_kind_name(op), "unknown");
    }
    EXPECT_EQ(ulie::ops::op_kind_name(ulie::ops::OpKind::kRmsNorm), "rms_norm");
}

}  // namespace
