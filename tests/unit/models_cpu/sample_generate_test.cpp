// SPDX-License-Identifier: Apache-2.0
// sample_generate_test.cpp: sampled generation on a tiny random Qwen3-style checkpoint:
// temperature 0 equals greedy_generate (T11), the same seed gives the same tokens, a new seed
// differs, the draw is keyed by sequence position, stop ids end with kStop and max_tokens with
// kLength, bad params are refused.

#include "engine/generate/sample_generate.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

#include <gtest/gtest.h>

#include "engine/generate/greedy_generate.h"
#include "loader_test_util.h"
#include "models/cpu/llama_cpu_model.h"
#include "sampler/sampling_params.h"
#include "sampler/stop_checker.h"
#include "tiny_model_util.h"
#include "ulie/model_config.h"
#include "ulie/status.h"

namespace {

using ulie::engine::greedy_generate;
using ulie::engine::GreedyOptions;
using ulie::engine::KvCacheKind;
using ulie::engine::sample_generate;
using ulie::engine::SampleOptions;
using ulie::engine::SampleStep;
using ulie::loader::testing::TempDir;
using ulie::loader::testing::write_text;
using ulie::models::cpu::LlamaCpuModel;
using ulie::sampler::FinishReason;
using ulie::sampler::SamplingParams;
using ulie::sampler::StopChecker;

// vocab 48, hidden 16, 2 layers, 4 heads of 8 over 2 KV heads, MLP 24, QK-norm (Qwen3).
constexpr const char* kConfig = R"({
  "architectures": ["Qwen3ForCausalLM"], "model_type": "qwen3",
  "vocab_size": 48, "hidden_size": 16, "intermediate_size": 24, "num_hidden_layers": 2,
  "num_attention_heads": 4, "num_key_value_heads": 2, "head_dim": 8,
  "max_position_embeddings": 64, "rms_norm_eps": 1e-6, "rope_theta": 10000.0,
  "tie_word_embeddings": false, "torch_dtype": "float32", "eos_token_id": 2
})";

constexpr std::array<int32_t, 5> kPrompt = {5, 17, 3, 40, 9};

class TinySampled : public ::testing::Test {
protected:
    void SetUp() override {
        write_text(dir_ / "config.json", kConfig);
        auto config = ulie::models::parse_model_config(kConfig);
        ASSERT_TRUE(config.ok()) << config.status().to_string();
        ulie::models::cpu::testing::write_model(*config, dir_ / "model.safetensors", true);
        auto model = LlamaCpuModel::load(dir_.path(), nullptr);
        ASSERT_TRUE(model.ok()) << model.status().to_string();
        model_ = std::make_unique<LlamaCpuModel>(std::move(model).value());
    }

    // Generated ids with no EOS (ignore_eos) and no stop strings.
    std::vector<int32_t> run(const SamplingParams& params, uint64_t seed,
                             const SampleOptions& options = {}) {
        StopChecker stop(params, {});
        auto r = sample_generate(*model_, kPrompt, params, seed, stop, {}, options);
        EXPECT_TRUE(r.ok()) << r.status().to_string();
        return r.ok() ? r->tokens : std::vector<int32_t>{};
    }

    TempDir dir_;
    std::unique_ptr<LlamaCpuModel> model_;
};

SamplingParams params(float temperature, int64_t max_tokens) {
    SamplingParams p;
    p.temperature = temperature;
    p.max_tokens = max_tokens;
    p.ignore_eos = true;
    return p;
}

TEST_F(TinySampled, TemperatureZeroEqualsGreedy) {
    GreedyOptions options;
    options.max_new_tokens = 12;
    auto greedy = greedy_generate(*model_, kPrompt, options);
    ASSERT_TRUE(greedy.ok());
    EXPECT_EQ(run(params(0.0F, 12), 1), greedy->tokens);
    EXPECT_EQ(run(params(0.0F, 12), 999), greedy->tokens);  // the seed plays no part
}

TEST_F(TinySampled, SameSeedSameTokensNewSeedDiffers) {
    const SamplingParams p = params(1.5F, 24);
    const std::vector<int32_t> a = run(p, 42);
    EXPECT_EQ(a.size(), 24U);
    EXPECT_EQ(run(p, 42), a);
    EXPECT_NE(run(p, 43), a);
}

// T14 + T16: the paged cache (default; block sizes that split the prompt differently) gives the
// same sampled tokens as the contiguous reference for the same seed.
TEST_F(TinySampled, PagedAndContiguousGiveTheSameTokens) {
    const SamplingParams p = params(1.2F, 20);
    const std::vector<int32_t> ref = run(p, 7, SampleOptions{.kv_cache = KvCacheKind::kContiguous});
    ASSERT_EQ(ref.size(), 20U);
    for (const std::size_t bs : {std::size_t{1}, std::size_t{3}, std::size_t{16}}) {
        EXPECT_EQ(run(p, 7, SampleOptions{.kv_cache = KvCacheKind::kPaged, .block_size = bs}), ref)
            << "block size " << bs;
    }
    StopChecker stop(p, {});
    EXPECT_FALSE(
        sample_generate(*model_, kPrompt, p, 7, stop, {}, SampleOptions{.block_size = 0}).ok());
}

TEST_F(TinySampled, StepsSeeTheEmitFlagAndLogits) {
    const SamplingParams p = params(1.0F, 8);
    StopChecker stop(p, {});
    std::size_t calls = 0;
    auto r = sample_generate(*model_, kPrompt, p, 7, stop, [&](const SampleStep& s) {
        EXPECT_EQ(s.step, calls++);
        EXPECT_TRUE(s.emit);
        EXPECT_EQ(s.logits.size(), 48U);
        return ulie::Status{};
    });
    ASSERT_TRUE(r.ok());
    EXPECT_EQ(calls, 8U);
    EXPECT_EQ(stop.reason(), FinishReason::kLength);
    EXPECT_EQ(r->decode_forwards, 7U);
}

TEST_F(TinySampled, StopIdEndsWithStopAndIsNotEmitted) {
    SamplingParams p = params(1.0F, 16);
    const std::vector<int32_t> free_run = run(p, 5);
    p.stop_token_ids = {free_run[3]};
    StopChecker stop(p, {});
    bool last_emit = true;
    auto r = sample_generate(*model_, kPrompt, p, 5, stop, [&](const SampleStep& s) {
        last_emit = s.emit;
        return ulie::Status{};
    });
    ASSERT_TRUE(r.ok());
    EXPECT_EQ(stop.reason(), FinishReason::kStop);
    EXPECT_FALSE(last_emit);
    EXPECT_LE(r->tokens.size(), 4U);
    EXPECT_EQ(r->tokens.back(), free_run[3]);
}

TEST_F(TinySampled, EosStopsUnlessIgnored) {
    // Find a seed whose free run hits EOS id 2, then check that EOS ends the sequence.
    const SamplingParams p = params(2.0F, 40);
    for (uint64_t seed = 0; seed < 200; ++seed) {
        const std::vector<int32_t> free_run = run(p, seed);
        const auto at = std::ranges::find(free_run, 2);
        if (at == free_run.end()) {
            continue;
        }
        SamplingParams q = p;
        q.ignore_eos = false;
        const std::vector<int32_t> eos = {2};
        StopChecker stop(q, eos);
        auto r = sample_generate(*model_, kPrompt, q, seed, stop);
        ASSERT_TRUE(r.ok());
        EXPECT_EQ(r->tokens, std::vector<int32_t>(free_run.begin(), at + 1));
        EXPECT_EQ(stop.reason(), FinishReason::kStop);
        return;
    }
    GTEST_SKIP() << "no seed in 0..199 reached EOS on this tiny model";
}

TEST_F(TinySampled, RefusesBadParams) {
    SamplingParams p = params(1.0F, 4);
    p.top_p = 0.0F;
    StopChecker stop(p, {});
    EXPECT_EQ(sample_generate(*model_, kPrompt, p, 1, stop).status().code(),
              ulie::ErrorCode::kInvalidArgument);
    const SamplingParams ok = params(1.0F, 4);
    StopChecker stop2(ok, {});
    EXPECT_EQ(sample_generate(*model_, std::vector<int32_t>{}, ok, 1, stop2).status().code(),
              ulie::ErrorCode::kInvalidArgument);
}

}  // namespace
