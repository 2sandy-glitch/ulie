// SPDX-License-Identifier: Apache-2.0
// philox_test.cpp: Philox4x32-10 against the Random123 known-answer vectors, and the draw-key
// mapping of D29 (stateless, reproducible, streams and positions independent).

#include "sampler/philox.h"

#include <cstddef>
#include <cstdint>
#include <set>
#include <vector>

#include <gtest/gtest.h>

namespace {

using ulie::sampler::DrawKey;
using ulie::sampler::philox4x32_10;
using ulie::sampler::philox_block;
using ulie::sampler::PhiloxBlock;
using ulie::sampler::uniform_double;

// Random123 kat_vectors, "philox4x32 10" lines: counter, key, expected output.
TEST(Philox, KnownAnswerZeros) {
    const PhiloxBlock expected = {0x6627e8d5U, 0xe169c58dU, 0xbc57ac4cU, 0x9b00dbd8U};
    EXPECT_EQ(philox4x32_10({0U, 0U, 0U, 0U}, {0U, 0U}), expected);
}

TEST(Philox, KnownAnswerOnes) {
    const PhiloxBlock expected = {0x408f276dU, 0x41c83b0eU, 0xa20bc7c6U, 0x6d5451fdU};
    EXPECT_EQ(philox4x32_10({0xffffffffU, 0xffffffffU, 0xffffffffU, 0xffffffffU},
                            {0xffffffffU, 0xffffffffU}),
              expected);
}

TEST(Philox, KnownAnswerPi) {
    const PhiloxBlock expected = {0xd16cfe09U, 0x94fdccebU, 0x5001e420U, 0x24126ea1U};
    EXPECT_EQ(philox4x32_10({0x243f6a88U, 0x85a308d3U, 0x13198a2eU, 0x03707344U},
                            {0xa4093822U, 0x299f31d0U}),
              expected);
}

TEST(Philox, DrawKeyMapsSeedToKeyAndPositionStreamToCounter) {
    const DrawKey key{.seed = 0x299f31d0a4093822ULL,
                      .stream = 0x0370734413198a2eULL,
                      .position = 0x85a308d3243f6a88ULL};
    const PhiloxBlock expected = {0xd16cfe09U, 0x94fdccebU, 0x5001e420U, 0x24126ea1U};
    EXPECT_EQ(philox_block(key), expected);
}

TEST(Philox, UniformUsesTheFirstTwoWords) {
    const DrawKey key{};
    const double expected =
        static_cast<double>(((uint64_t{0x6627e8d5U} << 32U) | 0xe169c58dU) >> 11U) /
        9007199254740992.0;
    EXPECT_EQ(uniform_double(key), expected);
}

TEST(Philox, SameKeySameDrawAndAlwaysInUnitInterval) {
    for (uint64_t pos = 0; pos < 1000; ++pos) {
        const DrawKey key{.seed = 42, .stream = 3, .position = pos};
        const double u = uniform_double(key);
        EXPECT_EQ(u, uniform_double(key));
        EXPECT_GE(u, 0.0);
        EXPECT_LT(u, 1.0);
    }
}

TEST(Philox, SeedsStreamsAndPositionsGiveDistinctDraws) {
    std::set<double> seen;
    for (uint64_t seed = 0; seed < 8; ++seed) {
        for (uint64_t stream = 0; stream < 8; ++stream) {
            for (uint64_t pos = 0; pos < 64; ++pos) {
                seen.insert(uniform_double({.seed = seed, .stream = stream, .position = pos}));
            }
        }
    }
    EXPECT_EQ(seen.size(), 8U * 8U * 64U);
}

TEST(Philox, UniformMeanIsAboutOneHalf) {
    constexpr std::size_t kN = 100000;
    double sum = 0.0;
    for (std::size_t i = 0; i < kN; ++i) {
        sum += uniform_double({.seed = 7, .stream = 0, .position = i});
    }
    // Standard error of the mean is sqrt(1/12 / N) ~ 0.0009; 5 sigma.
    EXPECT_NEAR(sum / kN, 0.5, 0.0046);
}

}  // namespace
