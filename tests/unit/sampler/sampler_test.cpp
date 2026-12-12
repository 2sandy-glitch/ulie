// SPDX-License-Identifier: Apache-2.0
// sampler_test.cpp: the whole chain: greedy equals the T11 arg-max, seeded determinism,
// independence from call and batch order, chi-square goodness of fit for temperature, top-k,
// top-p and min-p, mask and logit bias, and NaN/Inf errors.

#include "sampler/sampler.h"

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <random>
#include <span>
#include <string>
#include <vector>

#include <gtest/gtest.h>

#include "backends/cpu/cpu_kernels.h"
#include "sampler/philox.h"
#include "sampler/sampling_params.h"
#include "sampler_test_util.h"
#include "ulie/status.h"

namespace {

using ulie::ErrorCode;
using ulie::sampler::DrawKey;
using ulie::sampler::Sampler;
using ulie::sampler::SamplingParams;
using ulie::sampler::testing::chi_square_p;
using ulie::sampler::testing::softmax;

std::vector<float> random_logits(uint32_t seed, std::size_t n) {
    std::mt19937 rng(seed);
    std::normal_distribution<float> dist(0.0F, 3.0F);
    std::vector<float> out(n);
    for (float& v : out) {
        v = dist(rng);
    }
    return out;
}

SamplingParams sampled(float temperature, int32_t top_k = 0, float top_p = 1.0F,
                       float min_p = 0.0F) {
    SamplingParams p;
    p.temperature = temperature;
    p.top_k = top_k;
    p.top_p = top_p;
    p.min_p = min_p;
    return p;
}

int32_t draw(Sampler& s, std::span<const float> logits, const SamplingParams& p,
             const DrawKey& key) {
    auto r = s.sample(logits, p, key);
    EXPECT_TRUE(r.ok()) << r.status().to_string();
    return r.value_or(-1);
}

TEST(Sampler, TemperatureZeroEqualsArgmaxKernel) {
    Sampler s;
    const SamplingParams greedy = sampled(0.0F);
    for (uint32_t seed = 0; seed < 50; ++seed) {
        const std::vector<float> logits = random_logits(seed, 1000);
        const auto expected = static_cast<int32_t>(ulie::cpu::argmax_ref(logits.data(), 1000));
        EXPECT_EQ(draw(s, logits, greedy, {.seed = seed, .stream = 0, .position = 3}), expected);
    }
}

TEST(Sampler, GreedyTiesPickTheLowestId) {
    Sampler s;
    const std::vector<float> logits = {0.0F, 5.0F, 1.0F, 5.0F, 5.0F};
    EXPECT_EQ(draw(s, logits, sampled(0.0F), {}), 1);
}

TEST(Sampler, SameKeySameTokenDifferentSeedsDiffer) {
    Sampler s;
    const std::vector<float> logits = random_logits(1, 512);
    const SamplingParams p = sampled(1.0F);
    std::vector<int32_t> a;
    std::vector<int32_t> b;
    std::vector<int32_t> a_again;
    for (uint64_t pos = 0; pos < 64; ++pos) {
        a.push_back(draw(s, logits, p, {.seed = 42, .stream = 0, .position = pos}));
        b.push_back(draw(s, logits, p, {.seed = 43, .stream = 0, .position = pos}));
    }
    Sampler fresh;
    a_again.reserve(64);
    for (uint64_t pos = 0; pos < 64; ++pos) {
        a_again.push_back(draw(fresh, logits, p, {.seed = 42, .stream = 0, .position = pos}));
    }
    EXPECT_EQ(a, a_again);
    EXPECT_NE(a, b);
}

TEST(Sampler, StreamsInsideOneRequestDiffer) {
    Sampler s;
    const std::vector<float> logits = random_logits(2, 512);
    std::vector<int32_t> s0;
    std::vector<int32_t> s1;
    for (uint64_t pos = 0; pos < 64; ++pos) {
        s0.push_back(draw(s, logits, sampled(1.0F), {.seed = 5, .stream = 0, .position = pos}));
        s1.push_back(draw(s, logits, sampled(1.0F), {.seed = 5, .stream = 1, .position = pos}));
    }
    EXPECT_NE(s0, s1);
}

// Three requests, each with its own seed and settings, stepped in two different batch orders by
// one shared Sampler: every request gets the same tokens either way (FR-D04, D29).
TEST(Sampler, IndependentOfBatchOrder) {
    struct Req {
        SamplingParams params;
        DrawKey key;
        std::vector<float> logits;
    };

    std::vector<Req> reqs = {
        {sampled(0.8F, 50), {.seed = 1, .stream = 0, .position = 0}, random_logits(10, 300)},
        {sampled(1.2F, 0, 0.9F), {.seed = 2, .stream = 0, .position = 0}, random_logits(11, 300)},
        {sampled(0.5F, 0, 1.0F, 0.05F),
         {.seed = 1, .stream = 1, .position = 0},
         random_logits(12, 300)},
    };
    const auto run = [&](const std::vector<std::size_t>& order) {
        Sampler s;
        std::vector<std::vector<int32_t>> out(reqs.size());
        for (uint64_t step = 0; step < 40; ++step) {
            for (const std::size_t r : order) {
                DrawKey key = reqs[r].key;
                key.position = 100 + step;
                out[r].push_back(draw(s, reqs[r].logits, reqs[r].params, key));
            }
        }
        return out;
    };
    EXPECT_EQ(run({0, 1, 2}), run({2, 0, 1}));
    // Alone (a batch of one) equals inside the batch.
    const auto all = run({0, 1, 2});
    Sampler alone;
    for (uint64_t step = 0; step < 40; ++step) {
        DrawKey key = reqs[1].key;
        key.position = 100 + step;
        EXPECT_EQ(draw(alone, reqs[1].logits, reqs[1].params, key), all[1][step]);
    }
}

// Draws 10k tokens at positions 0..9999 with a fixed seed and checks the counts against
// `expected` with Pearson's chi-square test. Seeded, so the p-value is the same on every run.
double fit_p(std::span<const float> logits, const SamplingParams& p,
             const std::vector<double>& expected) {
    Sampler s;
    std::vector<std::size_t> counts(logits.size(), 0);
    for (uint64_t pos = 0; pos < 10000; ++pos) {
        const int32_t t = draw(s, logits, p, {.seed = 20261201, .stream = 0, .position = pos});
        ++counts[static_cast<std::size_t>(t)];
    }
    return chi_square_p(counts, expected);
}

constexpr std::array<float, 8> kFitLogits = {1.0F, 0.5F, 0.0F, -0.5F, 2.0F, -1.0F, 1.5F, 0.25F};

TEST(SamplerChiSquare, PlainTemperature) {
    const std::vector<bool> all(kFitLogits.size(), true);
    for (const float t : {0.5F, 1.0F, 1.7F}) {
        const double p =
            fit_p(kFitLogits, sampled(t), softmax(kFitLogits, static_cast<double>(t), all));
        EXPECT_GT(p, 0.01) << "temperature " << t;
    }
}

TEST(SamplerChiSquare, TopKRenormalised) {
    // The 3 largest logits are ids 4 (2.0), 6 (1.5) and 0 (1.0).
    std::vector<bool> keep(kFitLogits.size(), false);
    keep[4] = keep[6] = keep[0] = true;
    const double p = fit_p(kFitLogits, sampled(0.9F, 3), softmax(kFitLogits, 0.9, keep));
    EXPECT_GT(p, 0.01);
}

TEST(SamplerChiSquare, TopPRenormalised) {
    // At temperature 1 the ranked probabilities are about 0.379, 0.230, 0.139, 0.085, ... so
    // top_p 0.7 keeps ids 4, 6, 0 (0.609 < 0.7 <= 0.749).
    const std::vector<bool> all(kFitLogits.size(), true);
    const std::vector<double> full = softmax(kFitLogits, 1.0, all);
    ASSERT_LT(full[4] + full[6], 0.7);
    ASSERT_GE(full[4] + full[6] + full[0], 0.7);
    std::vector<bool> keep(kFitLogits.size(), false);
    keep[4] = keep[6] = keep[0] = true;
    const double p = fit_p(kFitLogits, sampled(1.0F, 0, 0.7F), softmax(kFitLogits, 1.0, keep));
    EXPECT_GT(p, 0.01);
}

TEST(SamplerChiSquare, MinPRenormalised) {
    // min_p 0.3 keeps tokens with logit >= 2.0 + ln(0.3) = 0.796: ids 4, 6, 0.
    std::vector<bool> keep(kFitLogits.size(), false);
    keep[4] = keep[6] = keep[0] = true;
    const double p =
        fit_p(kFitLogits, sampled(1.0F, 0, 1.0F, 0.3F), softmax(kFitLogits, 1.0, keep));
    EXPECT_GT(p, 0.01);
}

TEST(SamplerChiSquare, TopKThenTopPChain) {
    // top_k 4 keeps ids 4, 6, 0, 1; renormalised at T=1 they are about 0.455, 0.276, 0.167,
    // 0.102 (0.731 < 0.8 <= 0.898), so top_p 0.8 keeps ids 4, 6, 0.
    std::vector<bool> keep(kFitLogits.size(), false);
    keep[4] = keep[6] = keep[0] = true;
    const double p = fit_p(kFitLogits, sampled(1.0F, 4, 0.8F), softmax(kFitLogits, 1.0, keep));
    EXPECT_GT(p, 0.01);
}

TEST(SamplerChiSquare, TestDetectsAWrongDistribution) {
    // Sanity check of the test itself: samples at T=1 against the T=0.5 distribution must fail.
    const std::vector<bool> all(kFitLogits.size(), true);
    EXPECT_LT(fit_p(kFitLogits, sampled(1.0F), softmax(kFitLogits, 0.5, all)), 0.01);
}

TEST(Sampler, NanOrInfFailsWithTheTokenId) {
    Sampler s;
    std::vector<float> logits(10, 0.0F);
    logits[7] = std::numeric_limits<float>::quiet_NaN();
    auto r = s.sample(logits, sampled(1.0F), {.seed = 1, .stream = 0, .position = 12});
    ASSERT_FALSE(r.ok());
    EXPECT_EQ(r.status().code(), ErrorCode::kInvalidArgument);
    EXPECT_NE(r.status().message().find("NaN at token id 7 (position 12)"), std::string::npos)
        << r.status().to_string();
    logits[7] = std::numeric_limits<float>::infinity();
    auto g = s.sample(logits, sampled(0.0F), {});
    ASSERT_FALSE(g.ok());
    EXPECT_NE(g.status().message().find("infinite"), std::string::npos);
    // The same sampler keeps working for the next (healthy) request.
    logits[7] = 0.5F;
    EXPECT_EQ(draw(s, logits, sampled(0.0F), {}), 7);
}

TEST(Sampler, MaskForcesTheOnlyAllowedToken) {
    Sampler s;
    const std::vector<float> logits = random_logits(3, 64);
    std::vector<uint8_t> mask(64, 0);
    mask[17] = 1;
    for (uint64_t pos = 0; pos < 20; ++pos) {
        auto r = s.sample(logits, sampled(1.0F), {.seed = 9, .stream = 0, .position = pos}, mask);
        ASSERT_TRUE(r.ok());
        EXPECT_EQ(*r, 17);
    }
    auto g = s.sample(logits, sampled(0.0F), {}, mask);
    ASSERT_TRUE(g.ok());
    EXPECT_EQ(*g, 17);
}

TEST(Sampler, AllAllowedMaskEqualsNoMask) {
    Sampler s;
    const std::vector<float> logits = random_logits(4, 64);
    const std::vector<uint8_t> mask(64, 1);
    for (uint64_t pos = 0; pos < 50; ++pos) {
        const DrawKey key{.seed = 3, .stream = 0, .position = pos};
        auto masked = s.sample(logits, sampled(0.9F, 10, 0.9F), key, mask);
        ASSERT_TRUE(masked.ok());
        EXPECT_EQ(*masked, draw(s, logits, sampled(0.9F, 10, 0.9F), key));
    }
}

TEST(Sampler, BadMasksAreErrors) {
    Sampler s;
    const std::vector<float> logits(8, 0.0F);
    const std::vector<uint8_t> short_mask(7, 1);
    EXPECT_EQ(s.sample(logits, sampled(1.0F), {}, short_mask).status().code(),
              ErrorCode::kInvalidArgument);
    const std::vector<uint8_t> none(8, 0);
    auto r = s.sample(logits, sampled(1.0F), {}, none);
    ASSERT_FALSE(r.ok());
    EXPECT_NE(r.status().message().find("allows no token"), std::string::npos);
    EXPECT_FALSE(s.sample({}, sampled(1.0F), {}).ok());
}

TEST(Sampler, LogitBiasRunsBeforeGreedy) {
    Sampler s;
    const std::vector<float> logits = {3.0F, 1.0F, 2.0F};
    SamplingParams p = sampled(0.0F);
    p.logit_bias = {{1, 5.0F}};
    EXPECT_EQ(draw(s, logits, p, {}), 1);
    p.logit_bias = {{0, -100.0F}};
    EXPECT_EQ(draw(s, logits, p, {}), 2);
}

TEST(Sampler, TopKOneIsGreedy) {
    Sampler s;
    const std::vector<float> logits = random_logits(5, 200);
    const auto expected = static_cast<int32_t>(ulie::cpu::argmax_ref(logits.data(), 200));
    for (uint64_t pos = 0; pos < 30; ++pos) {
        EXPECT_EQ(draw(s, logits, sampled(1.5F, 1), {.seed = 8, .stream = 0, .position = pos}),
                  expected);
    }
}

}  // namespace
