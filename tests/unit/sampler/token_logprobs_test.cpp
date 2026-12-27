// SPDX-License-Identifier: Apache-2.0
// token_logprobs_test.cpp: log-probabilities of one row of raw logits (ST4): known values, the
// top list's order and ties, and values that need the largest logit subtracted first.

#include "sampler/token_logprobs.h"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <vector>

#include <gtest/gtest.h>

#include "sampler/sampling_params.h"

namespace {

using ulie::sampler::SamplingParams;
using ulie::sampler::token_logprobs;
using ulie::sampler::TokenLogprobs;

TEST(TokenLogprobs, KnownProbabilities) {
    // Logits ln(1), ln(2), ln(5): probabilities 1/8, 2/8, 5/8.
    const std::vector<float> logits = {0.0F, std::log(2.0F), std::log(5.0F)};
    const TokenLogprobs r = token_logprobs(logits, 1, 3);
    EXPECT_NEAR(r.logprob, std::log(0.25), 1e-6);
    ASSERT_EQ(r.top.size(), 3U);
    EXPECT_EQ(r.top[0].id, 2);
    EXPECT_NEAR(r.top[0].logprob, std::log(0.625), 1e-6);
    EXPECT_EQ(r.top[1].id, 1);
    EXPECT_EQ(r.top[2].id, 0);
    EXPECT_NEAR(r.top[2].logprob, std::log(0.125), 1e-6);
}

TEST(TokenLogprobs, AllProbabilitiesSumToOne) {
    std::vector<float> logits;
    for (int i = 0; i < 1000; ++i) {
        logits.push_back(static_cast<float>(std::sin(i * 0.7) * 9.0));
    }
    const TokenLogprobs r = token_logprobs(logits, 0, 1000);
    ASSERT_EQ(r.top.size(), logits.size());
    double sum = 0.0;
    for (const auto& t : r.top) {
        sum += std::exp(t.logprob);
    }
    EXPECT_NEAR(sum, 1.0, 1e-12);
}

TEST(TokenLogprobs, TiesGoToTheLowerIdAndZeroMeansNoList) {
    const std::vector<float> logits = {1.0F, 3.0F, 3.0F, 1.0F, 3.0F};
    const TokenLogprobs r = token_logprobs(logits, 3, 4);
    ASSERT_EQ(r.top.size(), 4U);
    EXPECT_EQ(r.top[0].id, 1);
    EXPECT_EQ(r.top[1].id, 2);
    EXPECT_EQ(r.top[2].id, 4);
    EXPECT_EQ(r.top[3].id, 0);
    EXPECT_EQ(r.top[3].logprob, r.logprob);  // ids 0 and 3 are tied
    EXPECT_TRUE(token_logprobs(logits, 3, 0).top.empty());
    EXPECT_EQ(token_logprobs(logits, 3, 20).top.size(), logits.size());  // more than the vocabulary
}

TEST(TokenLogprobs, LargeLogitsStayFinite) {
    const std::vector<float> logits = {5000.0F, 4999.0F, -5000.0F};
    const TokenLogprobs r = token_logprobs(logits, 2, 1);
    EXPECT_NEAR(r.top[0].logprob, -std::log1p(std::exp(-1.0)), 1e-6);
    EXPECT_NEAR(r.logprob, -10000.3133, 1e-2);
}

TEST(TokenLogprobs, TheRequestedCountIsValidated) {
    SamplingParams p;
    EXPECT_FALSE(p.logprobs.has_value());  // off unless asked for
    p.logprobs = 20;
    EXPECT_TRUE(ulie::sampler::validate(p, 100).ok());
    p.logprobs = 21;
    EXPECT_FALSE(ulie::sampler::validate(p, 100).ok());
    p.logprobs = -1;
    EXPECT_FALSE(ulie::sampler::validate(p, 100).ok());
}

}  // namespace
