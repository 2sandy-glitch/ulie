// SPDX-License-Identifier: Apache-2.0
// checked_math_test.cpp: overflow-checked add and multiply, both the builtin and portable paths.

#include "checked_math.h"

#include <cstddef>
#include <cstdint>
#include <limits>

#include <gtest/gtest.h>

namespace {

namespace core = ulie::core;

constexpr int64_t kMax64 = std::numeric_limits<int64_t>::max();
constexpr int64_t kMin64 = std::numeric_limits<int64_t>::min();
constexpr size_t kMaxSize = std::numeric_limits<size_t>::max();

TEST(CheckedMath, AddInt64) {
    EXPECT_EQ(core::checked_add<int64_t>(2, 3), 5);
    EXPECT_EQ(core::checked_add<int64_t>(kMax64 - 1, 1), kMax64);
    EXPECT_FALSE(core::checked_add<int64_t>(kMax64, 1).has_value());
    EXPECT_EQ(core::checked_add<int64_t>(kMin64 + 1, -1), kMin64);
    EXPECT_FALSE(core::checked_add<int64_t>(kMin64, -1).has_value());
    EXPECT_EQ(core::checked_add<int64_t>(kMax64, kMin64), -1);
}

TEST(CheckedMath, MulInt64) {
    EXPECT_EQ(core::checked_mul<int64_t>(6, 7), 42);
    EXPECT_EQ(core::checked_mul<int64_t>(0, kMax64), 0);
    EXPECT_EQ(core::checked_mul<int64_t>(-1, kMax64), -kMax64);
    EXPECT_FALSE(core::checked_mul<int64_t>(-1, kMin64).has_value());
    EXPECT_FALSE(core::checked_mul<int64_t>(int64_t{1} << 32, int64_t{1} << 31).has_value());
    EXPECT_EQ(core::checked_mul<int64_t>(int64_t{1} << 31, int64_t{1} << 31), int64_t{1} << 62);
    EXPECT_FALSE(core::checked_mul<int64_t>((kMax64 / 2) + 1, 2).has_value());
    EXPECT_FALSE(core::checked_mul<int64_t>((kMin64 / 2) - 1, 2).has_value());
}

TEST(CheckedMath, AddMulSizeT) {
    EXPECT_EQ(core::checked_add<size_t>(kMaxSize - 1, 1), kMaxSize);
    EXPECT_FALSE(core::checked_add<size_t>(kMaxSize, 1).has_value());
    EXPECT_EQ(core::checked_mul<size_t>(kMaxSize, 1), kMaxSize);
    EXPECT_FALSE(core::checked_mul<size_t>((kMaxSize / 2) + 1, 2).has_value());
    EXPECT_EQ(core::checked_mul<size_t>(0, kMaxSize), 0U);
}

// The portable fallback (used on MSVC) must give the same answers as the builtins.
TEST(CheckedMath, PortableFallbackMatchesBuiltin) {
    const int64_t vals[] = {0,
                            1,
                            -1,
                            2,
                            -2,
                            3,
                            kMax64,
                            kMin64,
                            kMax64 / 2,
                            kMin64 / 2,
                            int64_t{1} << 31,
                            -(int64_t{1} << 31),
                            int64_t{1} << 32,
                            3037000499,
                            -3037000499,
                            3037000500};
    for (const int64_t a : vals) {
        for (const int64_t b : vals) {
            EXPECT_EQ(core::detail::portable_checked_add(a, b), core::checked_add(a, b))
                << a << " + " << b;
            EXPECT_EQ(core::detail::portable_checked_mul(a, b), core::checked_mul(a, b))
                << a << " * " << b;
        }
    }
    const size_t uvals[] = {
        0, 1, 2, 3, kMaxSize, kMaxSize / 2, (kMaxSize / 2) + 1, size_t{1} << 32};
    for (const size_t a : uvals) {
        for (const size_t b : uvals) {
            EXPECT_EQ(core::detail::portable_checked_add(a, b), core::checked_add(a, b));
            EXPECT_EQ(core::detail::portable_checked_mul(a, b), core::checked_mul(a, b));
        }
    }
}

TEST(CheckedMath, IsConstexpr) {
    static_assert(core::checked_mul<int64_t>(3, 4) == 12);
    static_assert(!core::checked_add<int64_t>(kMax64, 1).has_value());
    static_assert(core::detail::portable_checked_mul<int64_t>(3, 4) == 12);
}

}  // namespace
