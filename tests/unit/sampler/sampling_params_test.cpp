// SPDX-License-Identifier: Apache-2.0
// sampling_params_test.cpp: SamplingParams range checks, the greedy rule and seed resolution.

#include "sampler/sampling_params.h"

#include <cmath>
#include <cstdint>
#include <string>
#include <utility>

#include <gtest/gtest.h>

#include "ulie/status.h"

namespace {

using ulie::ErrorCode;
using ulie::sampler::is_greedy;
using ulie::sampler::resolve_seed;
using ulie::sampler::SamplingParams;
using ulie::sampler::validate;

constexpr int32_t kVocab = 100;

// The error message of validate(p), or "" when it passes.
std::string error_of(const SamplingParams& p) {
    const ulie::Status s = validate(p, kVocab);
    if (s.ok()) {
        return "";
    }
    EXPECT_EQ(s.code(), ErrorCode::kInvalidArgument);
    return std::string(s.message());
}

TEST(SamplingParams, DefaultsAreValid) {
    EXPECT_EQ(error_of(SamplingParams{}), "");
}

TEST(SamplingParams, RangesAreChecked) {
    const auto with = [](auto&& set) {
        SamplingParams p;
        set(p);
        return error_of(p);
    };
    EXPECT_NE(with([](auto& p) { p.temperature = -0.1F; }).find("temperature"), std::string::npos);
    EXPECT_NE(with([](auto& p) { p.temperature = 2.5F; }).find("temperature"), std::string::npos);
    EXPECT_NE(with([](auto& p) { p.temperature = std::nanf(""); }).find("temperature"),
              std::string::npos);
    EXPECT_NE(with([](auto& p) { p.top_k = -1; }).find("top_k"), std::string::npos);
    EXPECT_NE(with([](auto& p) { p.top_p = 0.0F; }).find("top_p"), std::string::npos);
    EXPECT_NE(with([](auto& p) { p.top_p = 1.01F; }).find("top_p"), std::string::npos);
    EXPECT_NE(with([](auto& p) { p.min_p = -0.1F; }).find("min_p"), std::string::npos);
    EXPECT_NE(with([](auto& p) { p.min_p = 1.5F; }).find("min_p"), std::string::npos);
    EXPECT_NE(with([](auto& p) { p.max_tokens = 0; }).find("max_tokens"), std::string::npos);
    EXPECT_NE(with([](auto& p) { p.stop_token_ids = {5, kVocab}; }).find("stop_token_ids"),
              std::string::npos);
    EXPECT_NE(with([](auto& p) { p.stop = {""}; }).find("stop"), std::string::npos);
    EXPECT_NE(with([](auto& p) { p.stop = {std::string(257, 'x')}; }).find("stop"),
              std::string::npos);
    EXPECT_NE(with([](auto& p) { p.stop.assign(17, "x"); }).find("stop"), std::string::npos);
    EXPECT_NE(with([](auto& p) { p.logit_bias = {{-1, 1.0F}}; }).find("logit_bias"),
              std::string::npos);
    EXPECT_NE(with([](auto& p) { p.logit_bias = {{3, 101.0F}}; }).find("logit_bias"),
              std::string::npos);
}

TEST(SamplingParams, EdgesThatAreAllowed) {
    SamplingParams p;
    p.temperature = 0.0F;
    p.top_k = 1000;  // above the vocabulary: no filter
    p.top_p = 1.0F;
    p.min_p = 1.0F;
    p.max_tokens = 1;
    p.stop_token_ids = {0, kVocab - 1};
    p.stop.assign(16, std::string(256, 'y'));
    p.logit_bias = {{0, -100.0F}, {kVocab - 1, 100.0F}};
    EXPECT_EQ(error_of(p), "");
}

TEST(SamplingParams, MessageNamesValueAndRange) {
    SamplingParams p;
    p.top_p = 1.5F;
    EXPECT_NE(error_of(p).find("(0, 1]"), std::string::npos) << error_of(p);
}

TEST(SamplingParams, BadVocabIsAnError) {
    EXPECT_EQ(validate(SamplingParams{}, 0).code(), ErrorCode::kInvalidArgument);
}

TEST(SamplingParams, GreedyBelowTheThreshold) {
    SamplingParams p;
    p.temperature = 0.0F;
    EXPECT_TRUE(is_greedy(p));
    p.temperature = 1e-6F;
    EXPECT_TRUE(is_greedy(p));
    p.temperature = 0.01F;
    EXPECT_FALSE(is_greedy(p));
}

TEST(SamplingParams, ResolveSeedKeepsAGivenSeed) {
    SamplingParams p;
    p.seed = 1234;
    EXPECT_EQ(resolve_seed(p), 1234U);
    p.seed.reset();
    // Two random seeds are equal with probability 2^-64.
    EXPECT_NE(resolve_seed(p), resolve_seed(p));
}

}  // namespace
