// SPDX-License-Identifier: Apache-2.0
// paged_forward_test.cpp: the paged CPU forward (T14) on a tiny random Qwen3-style checkpoint.
// - greedy generation on the paged cache gives the same tokens and bit-identical logits and
//   prefill activations as on the T11 contiguous cache (block sizes 1, 3, 16; any GEMM);
// - a batch of prompts run together (mixed prefill chunks and decode tokens, several admission
//   orders, chunk sizes and step budgets) gives every prompt bit-identical logits to running it
//   alone (with the row-invariant gemm_blocked);
// - forward_paged refuses bad batches.

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <memory>
#include <span>
#include <string>
#include <vector>

#include <gtest/gtest.h>

#include "backends/cpu/cpu_kernels.h"
#include "engine/generate/batch_generate.h"
#include "engine/generate/greedy_generate.h"
#include "loader_test_util.h"
#include "models/cpu/llama_cpu_model.h"
#include "tiny_model_util.h"
#include "ulie/model_config.h"
#include "ulie/status.h"

namespace {

using ulie::engine::BatchGreedyOptions;
using ulie::engine::BatchToken;
using ulie::engine::greedy_generate;
using ulie::engine::greedy_generate_batch;
using ulie::engine::GreedyOptions;
using ulie::engine::GreedyStep;
using ulie::engine::KvCacheKind;
using ulie::loader::testing::TempDir;
using ulie::loader::testing::write_text;
using ulie::models::cpu::LlamaCpuModel;
using ulie::models::cpu::PagedBatch;
using ulie::models::cpu::TracePoint;

// vocab 48, hidden 16, 2 layers, 4 heads of 8 over 2 KV heads, MLP 24, QK-norm (Qwen3).
constexpr const char* kConfig = R"({
  "architectures": ["Qwen3ForCausalLM"], "model_type": "qwen3",
  "vocab_size": 48, "hidden_size": 16, "intermediate_size": 24, "num_hidden_layers": 2,
  "num_attention_heads": 4, "num_key_value_heads": 2, "head_dim": 8,
  "max_position_embeddings": 64, "rms_norm_eps": 1e-6, "rope_theta": 10000.0,
  "tie_word_embeddings": false, "torch_dtype": "float32", "eos_token_id": 2
})";

bool same_bits(std::span<const float> a, std::span<const float> b) {
    return a.size() == b.size() && std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0;
}

struct GenRun {
    std::vector<int32_t> tokens;
    std::vector<std::vector<float>> logits;       // per step
    std::vector<std::vector<float>> activations;  // prefill trace, in call order
};

class TinyPaged : public ::testing::Test {
protected:
    void SetUp() override {
        write_text(dir_ / "config.json", kConfig);
        auto config = ulie::models::parse_model_config(kConfig);
        ASSERT_TRUE(config.ok()) << config.status().to_string();
        ulie::models::cpu::testing::write_model(*config, dir_ / "model.safetensors", true);
        auto model = LlamaCpuModel::load(dir_.path(), nullptr);
        ASSERT_TRUE(model.ok()) << model.status().to_string();
        model_ = std::make_unique<LlamaCpuModel>(std::move(model).value());
        blocked_ = ulie::cpu::cpu_kernels();
        blocked_.gemm = ulie::cpu::gemm_blocked;
        auto invariant = LlamaCpuModel::load(dir_.path(), nullptr, blocked_);
        ASSERT_TRUE(invariant.ok()) << invariant.status().to_string();
        invariant_ = std::make_unique<LlamaCpuModel>(std::move(invariant).value());
    }

    static GenRun generate(const LlamaCpuModel& model, const std::vector<int32_t>& prompt,
                           GreedyOptions options) {
        GenRun run;
        const ulie::models::cpu::TraceFn trace = [&](TracePoint, int, std::span<const float> rows,
                                                     std::size_t) {
            run.activations.emplace_back(rows.begin(), rows.end());
        };
        options.prefill_trace = &trace;
        auto result = greedy_generate(model, prompt, options, [&](const GreedyStep& s) {
            run.logits.emplace_back(s.logits.begin(), s.logits.end());
            return ulie::Status{};
        });
        EXPECT_TRUE(result.ok()) << result.status().to_string();
        if (result.ok()) {
            run.tokens = result->tokens;
        }
        return run;
    }

    TempDir dir_;
    ulie::cpu::CpuKernels blocked_;
    std::unique_ptr<LlamaCpuModel> model_;      // the process table (BLAS when linked)
    std::unique_ptr<LlamaCpuModel> invariant_;  // gemm_blocked
};

TEST_F(TinyPaged, PagedEqualsContiguousBitwise) {
    const std::vector<int32_t> prompt = {5, 17, 3, 40, 9, 11, 30};
    for (const LlamaCpuModel* model : {model_.get(), invariant_.get()}) {
        GreedyOptions contiguous;
        contiguous.max_new_tokens = 20;
        contiguous.kv_cache = KvCacheKind::kContiguous;
        const GenRun want = generate(*model, prompt, contiguous);
        ASSERT_EQ(want.logits.size(), 20U);
        for (const std::size_t bs : {1U, 3U, 16U}) {
            SCOPED_TRACE("block size " + std::to_string(bs));
            GreedyOptions paged = contiguous;
            paged.kv_cache = KvCacheKind::kPaged;
            paged.block_size = bs;
            const GenRun got = generate(*model, prompt, paged);
            EXPECT_EQ(got.tokens, want.tokens);
            ASSERT_EQ(got.logits.size(), want.logits.size());
            for (std::size_t s = 0; s < want.logits.size(); ++s) {
                EXPECT_TRUE(same_bits(got.logits[s], want.logits[s])) << "step " << s;
            }
            ASSERT_EQ(got.activations.size(), want.activations.size());
            for (std::size_t i = 0; i < want.activations.size(); ++i) {
                EXPECT_TRUE(same_bits(got.activations[i], want.activations[i]))
                    << "trace point " << i;
            }
        }
    }
}

TEST_F(TinyPaged, DefaultIsPaged) {
    EXPECT_EQ(GreedyOptions{}.kv_cache, KvCacheKind::kPaged);
    GreedyOptions bad;
    bad.block_size = 0;
    const std::vector<int32_t> prompt = {1, 2};
    EXPECT_EQ(greedy_generate(*model_, prompt, bad).status().code(),
              ulie::ErrorCode::kInvalidArgument);
}

TEST_F(TinyPaged, BatchEqualsAloneBitwise) {
    const std::vector<std::vector<int32_t>> prompts = {
        {5, 17, 3, 40, 9},
        {1},
        {7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 2},
        {44, 2, 31},
        {12, 13, 14, 15, 16, 17, 18, 19, 20}};
    const std::size_t steps = 9;
    std::vector<GenRun> alone;
    for (const auto& p : prompts) {
        GreedyOptions o;
        o.max_new_tokens = steps;
        alone.push_back(generate(*invariant_, p, o));
    }
    std::vector<BatchGreedyOptions> schedules(5);
    schedules[1].order = {4, 2, 0, 3, 1};
    schedules[1].admit_per_step = 1;  // one new prefill per step next to running decodes
    schedules[2].max_prefill_chunk = 3;
    schedules[2].block_size = 4;
    schedules[3].max_step_tokens = 7;
    schedules[3].order = {2, 1, 4, 0, 3};
    schedules[3].block_size = 1;
    schedules[4].admit_per_step = 2;
    schedules[4].max_prefill_chunk = 5;
    schedules[4].max_step_tokens = 6;
    schedules[4].order = {3, 4, 0, 1, 2};
    for (std::size_t c = 0; c < schedules.size(); ++c) {
        SCOPED_TRACE("schedule " + std::to_string(c));
        BatchGreedyOptions o = schedules[c];
        o.max_new_tokens = steps;
        std::vector<std::vector<std::vector<float>>> logits(prompts.size());
        auto result = greedy_generate_batch(*invariant_, prompts, o, [&](const BatchToken& t) {
            logits[t.seq].emplace_back(t.logits.begin(), t.logits.end());
            return ulie::Status{};
        });
        ASSERT_TRUE(result.ok()) << result.status().to_string();
        for (std::size_t s = 0; s < prompts.size(); ++s) {
            EXPECT_EQ(result->tokens[s], alone[s].tokens) << "prompt " << s;
            ASSERT_EQ(logits[s].size(), steps);
            for (std::size_t k = 0; k < steps; ++k) {
                EXPECT_TRUE(same_bits(logits[s][k], alone[s].logits[k]))
                    << "prompt " << s << " step " << k;
            }
        }
    }
}

TEST_F(TinyPaged, BatchRefusesBadOptions) {
    const std::vector<std::vector<int32_t>> prompts = {{1, 2}, {3}};
    BatchGreedyOptions o;
    o.order = {0, 0};
    EXPECT_EQ(greedy_generate_batch(*model_, prompts, o).status().code(),
              ulie::ErrorCode::kInvalidArgument);
    o.order = {};
    o.block_size = 0;
    EXPECT_EQ(greedy_generate_batch(*model_, prompts, o).status().code(),
              ulie::ErrorCode::kInvalidArgument);
    const std::vector<std::vector<int32_t>> empty = {{}};
    EXPECT_EQ(greedy_generate_batch(*model_, empty, BatchGreedyOptions{}).status().code(),
              ulie::ErrorCode::kInvalidArgument);
}

TEST_F(TinyPaged, ForwardPagedRefusesBadBatches) {
    auto kv = model_->new_paged_cache(4, 2);
    ASSERT_TRUE(kv.ok());
    const std::vector<int32_t> ids = {1, 2, 3};
    const std::vector<int32_t> positions = {0, 1, 2};
    const std::vector<int32_t> seq = {0, 0, 0};
    const std::vector<int32_t> indptr = {0, 2};
    const std::vector<int32_t> indices = {3, 1};
    const std::vector<int32_t> last = {2};
    std::vector<float> logits(48);
    PagedBatch b{.token_ids = ids,
                 .positions = positions,
                 .token_seq = seq,
                 .indptr = indptr,
                 .indices = indices,
                 .logit_tokens = last};
    EXPECT_TRUE(model_->forward_paged(b, *kv, logits).ok());
    std::vector<float> short_logits(47);
    EXPECT_EQ(model_->forward_paged(b, *kv, short_logits).code(),
              ulie::ErrorCode::kInvalidArgument);
    const std::vector<int32_t> far = {0, 1, 4};  // a third block is not in the table
    b.positions = far;
    EXPECT_EQ(model_->forward_paged(b, *kv, logits).code(), ulie::ErrorCode::kOutOfRange);
    b.positions = positions;
    const std::vector<int32_t> bad_seq = {0, 1, 0};
    b.token_seq = bad_seq;
    EXPECT_EQ(model_->forward_paged(b, *kv, logits).code(), ulie::ErrorCode::kOutOfRange);
    b.token_seq = seq;
    const std::vector<int32_t> bad_last = {3};
    b.logit_tokens = bad_last;
    EXPECT_EQ(model_->forward_paged(b, *kv, logits).code(), ulie::ErrorCode::kOutOfRange);
    b.logit_tokens = last;
    const std::vector<int32_t> bad_id = {1, 99, 3};
    b.token_ids = bad_id;
    EXPECT_EQ(model_->forward_paged(b, *kv, logits).code(), ulie::ErrorCode::kOutOfRange);
}

// Sliding window (T37) on the same tiny weights. `max_window_layers` 0 windows both layers (old
// blocks are then freed after every paged step); 1 windows only layer 1 (nothing is freed).
class TinyWindowed : public ::testing::Test {
protected:
    static std::unique_ptr<LlamaCpuModel> load(TempDir& dir, int window, int max_window_layers) {
        std::string config(kConfig);
        config.insert(config.rfind('}'), R"(, "use_sliding_window": true, "sliding_window": )" +
                                             std::to_string(window) + R"(, "max_window_layers": )" +
                                             std::to_string(max_window_layers));
        write_text(dir / "config.json", config);
        auto parsed = ulie::models::parse_model_config(config);
        EXPECT_TRUE(parsed.ok()) << parsed.status().to_string();
        ulie::models::cpu::testing::write_model(*parsed, dir / "model.safetensors", true);
        auto model = LlamaCpuModel::load(dir.path(), nullptr);
        EXPECT_TRUE(model.ok()) << model.status().to_string();
        return model.ok() ? std::make_unique<LlamaCpuModel>(std::move(model).value()) : nullptr;
    }

    static std::unique_ptr<LlamaCpuModel> model_full() {
        static TempDir dir;
        write_text(dir / "config.json", kConfig);
        auto parsed = ulie::models::parse_model_config(kConfig);
        EXPECT_TRUE(parsed.ok());
        ulie::models::cpu::testing::write_model(*parsed, dir / "model.safetensors", true);
        auto model = LlamaCpuModel::load(dir.path(), nullptr);
        EXPECT_TRUE(model.ok()) << model.status().to_string();
        return std::make_unique<LlamaCpuModel>(std::move(model).value());
    }

    static std::vector<std::vector<float>> logits(const LlamaCpuModel& model, KvCacheKind kind,
                                                  std::size_t block_size) {
        const std::vector<int32_t> prompt = {5, 17, 3, 40, 9, 11, 30};
        GreedyOptions options;
        options.max_new_tokens = 20;
        options.kv_cache = kind;
        options.block_size = block_size;
        std::vector<std::vector<float>> out;
        auto result = greedy_generate(model, prompt, options, [&](const GreedyStep& s) {
            out.emplace_back(s.logits.begin(), s.logits.end());
            return ulie::Status{};
        });
        EXPECT_TRUE(result.ok()) << result.status().to_string();
        return out;
    }

    static bool all_same(const std::vector<std::vector<float>>& a,
                         const std::vector<std::vector<float>>& b) {
        if (a.size() != b.size()) {
            return false;
        }
        for (std::size_t i = 0; i < a.size(); ++i) {
            if (!same_bits(a[i], b[i])) {
                return false;
            }
        }
        return true;
    }
};

TEST_F(TinyWindowed, PagedWithFreedBlocksEqualsContiguousBitwise) {
    for (const int max_window_layers : {0, 1}) {
        TempDir dir;
        const auto model = load(dir, 4, max_window_layers);
        ASSERT_NE(model, nullptr);
        EXPECT_EQ(model->kv_free_window(), max_window_layers == 0 ? 4U : 0U);
        EXPECT_EQ(model->layer_windows()[1], 4U);
        EXPECT_EQ(model->layer_windows()[0], max_window_layers == 0 ? 4U : 0U);
        const auto want = logits(*model, KvCacheKind::kContiguous, 16);
        ASSERT_EQ(want.size(), 20U);
        for (const std::size_t bs : {1U, 3U, 16U}) {
            EXPECT_TRUE(all_same(logits(*model, KvCacheKind::kPaged, bs), want))
                << "max_window_layers " << max_window_layers << ", block size " << bs;
        }
    }
}

TEST_F(TinyWindowed, AWindowCoveringEveryPositionIsFullAttention) {
    TempDir dir;
    const auto model = load(dir, 64, 0);  // 7 + 20 positions < 64
    ASSERT_NE(model, nullptr);
    const auto full = logits(*model_full(), KvCacheKind::kContiguous, 16);
    EXPECT_TRUE(all_same(logits(*model, KvCacheKind::kContiguous, 16), full));
    EXPECT_TRUE(all_same(logits(*model, KvCacheKind::kPaged, 4), full));
}

TEST_F(TinyWindowed, ASmallWindowChangesTheOutput) {
    TempDir dir;
    const auto model = load(dir, 4, 0);
    ASSERT_NE(model, nullptr);
    const auto full = logits(*model_full(), KvCacheKind::kContiguous, 16);
    const auto windowed = logits(*model, KvCacheKind::kContiguous, 16);
    ASSERT_EQ(windowed.size(), full.size());
    // The prompt has 7 tokens: its last token (step 0) already misses keys 0-2.
    EXPECT_FALSE(same_bits(windowed[0], full[0]));
}

}  // namespace
