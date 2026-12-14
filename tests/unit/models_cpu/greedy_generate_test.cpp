// SPDX-License-Identifier: Apache-2.0
// greedy_generate_test.cpp: LlamaCpuModel::load and greedy_generate on a tiny random Qwen3-style
// checkpoint written to a temp folder: prefill + KV-cache decode equals recomputing the whole
// sequence every step; stop ids; argument and data errors; the trace hook.

#include "engine/generate/greedy_generate.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <iterator>
#include <memory>
#include <span>
#include <string>
#include <vector>

#include <gtest/gtest.h>

#include "loader_test_util.h"
#include "models/cpu/llama_cpu_model.h"
#include "tiny_model_util.h"
#include "ulie/model_config.h"
#include "ulie/status.h"

namespace {

using ulie::engine::greedy_generate;
using ulie::engine::GreedyOptions;
using ulie::engine::GreedyStep;
using ulie::loader::testing::TempDir;
using ulie::loader::testing::write_text;
using ulie::models::cpu::LlamaCpuModel;
using ulie::models::cpu::TracePoint;

// vocab 48, hidden 16, 2 layers, 4 heads of 8 over 2 KV heads, MLP 24, QK-norm (Qwen3).
constexpr const char* kConfig = R"({
  "architectures": ["Qwen3ForCausalLM"], "model_type": "qwen3",
  "vocab_size": 48, "hidden_size": 16, "intermediate_size": 24, "num_hidden_layers": 2,
  "num_attention_heads": 4, "num_key_value_heads": 2, "head_dim": 8,
  "max_position_embeddings": 64, "rms_norm_eps": 1e-6, "rope_theta": 10000.0,
  "tie_word_embeddings": false, "torch_dtype": "float32", "eos_token_id": 2
})";

class TinyModel : public ::testing::Test {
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

    // Logits of the last token after running all of `ids` in one prefill with a fresh cache.
    [[nodiscard]] std::vector<float> full_recompute(const std::vector<int32_t>& ids) const {
        auto cache = model_->new_cache(ids.size());
        std::vector<float> logits(static_cast<std::size_t>(model_->config().vocab_size));
        EXPECT_TRUE(model_->forward(ids, cache, logits).ok());
        return logits;
    }

    TempDir dir_;
    std::unique_ptr<LlamaCpuModel> model_;
};

TEST_F(TinyModel, KvCacheDecodeEqualsFullRecompute) {
    const std::vector<int32_t> prompt = {5, 17, 3, 40, 9};
    GreedyOptions options;
    options.max_new_tokens = 10;
    std::vector<std::vector<float>> step_logits;
    auto result = greedy_generate(*model_, prompt, options, [&](const GreedyStep& s) {
        step_logits.emplace_back(s.logits.begin(), s.logits.end());
        return ulie::Status{};
    });
    ASSERT_TRUE(result.ok()) << result.status().to_string();
    ASSERT_EQ(result->tokens.size(), 10U);
    EXPECT_FALSE(result->stopped);
    EXPECT_EQ(result->decode_forwards, 9U);

    std::vector<int32_t> seq = prompt;
    for (std::size_t s = 0; s < result->tokens.size(); ++s) {
        const std::vector<float> want = full_recompute(seq);
        ASSERT_EQ(want.size(), step_logits[s].size());
        for (std::size_t i = 0; i < want.size(); ++i) {
            EXPECT_NEAR(step_logits[s][i], want[i], 1e-4F * (1.0F + std::fabs(want[i])))
                << "step " << s << " logit " << i;
        }
        const auto best =
            static_cast<int32_t>(std::distance(want.begin(), std::ranges::max_element(want)));
        EXPECT_EQ(result->tokens[s], best) << "step " << s;
        seq.push_back(result->tokens[s]);
    }
}

TEST_F(TinyModel, StopsAfterAStopId) {
    const std::vector<int32_t> prompt = {1, 2, 3};
    GreedyOptions options;
    options.max_new_tokens = 6;
    auto free_run = greedy_generate(*model_, prompt, options);
    ASSERT_TRUE(free_run.ok());
    options.stop_ids = {free_run->tokens[2]};
    auto stopped = greedy_generate(*model_, prompt, options);
    ASSERT_TRUE(stopped.ok());
    // Stops at the first occurrence of that id, which is emitted.
    const auto first = std::ranges::find(free_run->tokens, free_run->tokens[2]);
    const auto expected_len =
        static_cast<std::size_t>(std::distance(free_run->tokens.begin(), first)) + 1;
    EXPECT_TRUE(stopped->stopped);
    EXPECT_EQ(stopped->tokens.size(), expected_len);
    EXPECT_EQ(stopped->tokens, std::vector<int32_t>(free_run->tokens.begin(),
                                                    free_run->tokens.begin() +
                                                        static_cast<std::ptrdiff_t>(expected_len)));
}

TEST_F(TinyModel, TraceSeesEmbeddingEveryLayerAndFinalNorm) {
    const std::vector<int32_t> ids = {4, 8, 15};
    std::vector<std::string> seen;
    const ulie::models::cpu::TraceFn trace = [&](TracePoint point, int layer,
                                                 std::span<const float> rows, std::size_t n) {
        EXPECT_EQ(n, ids.size());
        EXPECT_EQ(rows.size(), n * 16U);
        seen.push_back(std::to_string(static_cast<int>(point)) + ":" + std::to_string(layer));
    };
    auto cache = model_->new_cache(8);
    std::vector<float> logits(48);
    ASSERT_TRUE(model_->forward(ids, cache, logits, &trace).ok());
    EXPECT_EQ(seen, (std::vector<std::string>{"0:-1", "1:0", "1:1", "2:-1"}));
    EXPECT_EQ(cache.length(), 3U);
}

TEST_F(TinyModel, RefusesBadArgumentsAndIds) {
    GreedyOptions options;
    options.max_new_tokens = 4;
    EXPECT_EQ(greedy_generate(*model_, std::vector<int32_t>{}, options).status().code(),
              ulie::ErrorCode::kInvalidArgument);
    options.max_new_tokens = 0;
    EXPECT_EQ(greedy_generate(*model_, std::vector<int32_t>{1}, options).status().code(),
              ulie::ErrorCode::kInvalidArgument);
    options.max_new_tokens = 2;
    EXPECT_EQ(greedy_generate(*model_, std::vector<int32_t>{1, 48}, options).status().code(),
              ulie::ErrorCode::kOutOfRange);

    auto cache = model_->new_cache(2);
    std::vector<float> logits(48);
    EXPECT_EQ(model_->forward(std::vector<int32_t>{1, 2, 3}, cache, logits).code(),
              ulie::ErrorCode::kOutOfRange);
    std::vector<float> small(47);
    EXPECT_EQ(model_->forward(std::vector<int32_t>{1}, cache, small).code(),
              ulie::ErrorCode::kInvalidArgument);
}

}  // namespace
