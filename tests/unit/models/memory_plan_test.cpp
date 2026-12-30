// SPDX-License-Identifier: Apache-2.0
// memory_plan_test.cpp: the device memory of a model, calculated before it is loaded (T49, D32).
// The expected numbers do not come from the code under test: they were logged by `ulie serve` on an
// RTX 3050 ("model on gpu"), read from published checkpoints, or are added up by hand here.

#include "models/memory_plan.h"

#include <cstddef>
#include <cstdint>
#include <string>

#include <gtest/gtest.h>
#include <nlohmann/json.hpp>

#include "models_test_util.h"
#include "ulie/dtype.h"
#include "ulie/model_config.h"
#include "ulie/status.h"

namespace {

using ulie::DType;
using ulie::ErrorCode;
using ulie::models::BufferSum;
using ulie::models::kv_block_bytes;
using ulie::models::MemoryPlan;
using ulie::models::MemorySettings;
using ulie::models::ModelConfig;
using ulie::models::plan_memory;

constexpr uint64_t kMiB = uint64_t{1} << 20U;

ModelConfig config_of(const std::string& json) {
    auto config = ulie::models::parse_model_config(json);
    EXPECT_TRUE(config.ok()) << config.status().to_string();
    return config.ok() ? *config : ModelConfig{};
}

ModelConfig qwen3_06b() {
    return config_of(ulie::models::testing::read_sample("qwen3-0.6b.config.json"));
}

// One layer with every optional tensor, small enough to add up by hand.
ModelConfig tiny() {
    ModelConfig c;
    c.vocab_size = 10;
    c.hidden_size = 8;
    c.intermediate_size = 12;
    c.num_hidden_layers = 1;
    c.num_attention_heads = 2;
    c.num_key_value_heads = 1;
    c.head_dim = 4;
    c.max_position_embeddings = 64;
    c.attention_bias = true;
    c.o_proj_bias = true;
    c.qk_norm = true;
    return c;
}

MemoryPlan plan_of(const ModelConfig& config, const MemorySettings& settings) {
    const auto plan = plan_memory(config, settings);
    EXPECT_TRUE(plan.ok()) << plan.status().to_string();
    return plan.ok() ? *plan : MemoryPlan{};
}

uint64_t weights(const ModelConfig& config, DType dtype) {
    return plan_of(config, {.weight_dtype = dtype}).weights;
}

TEST(MemoryPlan, WeightsEqualWhatTheProgramLogged) {
    const ModelConfig config = qwen3_06b();
    EXPECT_EQ(weights(config, DType::kF32), 2'384'199'936U);
    EXPECT_EQ(weights(config, DType::kBF16), 1'192'231'168U);
    EXPECT_EQ(weights(config, DType::kF16), 1'192'231'168U);
    EXPECT_EQ(weights(config, DType::kI8), 779'354'368U);
}

TEST(MemoryPlan, WeightsOfALargerModelEqualItsCheckpoint) {
    // Qwen2.5-3B-Instruct: 6,171,877,376 bytes of BF16 by its index file. ULIE keeps the 241,664
    // norm and bias values in FP32 (2 bytes more each) and adds the 64 RoPE frequencies.
    nlohmann::json json = ulie::models::testing::sample_json("qwen2.5-0.5b-instruct.config.json");
    json.update({{"hidden_size", 2048},
                 {"intermediate_size", 11008},
                 {"num_attention_heads", 16},
                 {"num_hidden_layers", 36}});
    EXPECT_EQ(weights(config_of(json.dump()), DType::kBF16),
              6'171'877'376U + (2U * 241'664U) + (64U * 4U));
}

TEST(MemoryPlan, WeightsCountEveryOptionalTensor) {
    // FP32 in every case: three norms of 8, 2 RoPE frequencies, bias 8 + 4 + 4 + 8, QK-norm 4 + 4.
    constexpr uint64_t kSmall = ((3 * 8) + 2 + 24 + 8) * 4;
    constexpr uint64_t kTable = 10 * 8;  // embedding, LM head
    // q [8, 8], k and v [4, 8], o [8, 8], gate and up [12, 8], down [8, 12].
    constexpr uint64_t kProjections = 64 + 32 + 32 + 64 + 96 + 96 + 96;
    EXPECT_EQ(weights(tiny(), DType::kF32), kSmall + ((2 * kTable + kProjections) * 4));
    EXPECT_EQ(weights(tiny(), DType::kBF16), kSmall + ((2 * kTable + kProjections) * 2));
    // INT8: every row (8 + 4 + 4 + 8 + 12 + 12 + 8) is padded to one group: 32 values, one scale.
    EXPECT_EQ(weights(tiny(), DType::kI8), kSmall + (2 * kTable * 2) + (56U * 34U));

    ModelConfig tied = tiny();
    tied.tie_word_embeddings = true;
    EXPECT_EQ(weights(tied, DType::kBF16), weights(tiny(), DType::kBF16) - (kTable * 2));
}

TEST(MemoryPlan, KvCacheEqualsWhatTheProgramLogged) {
    const ModelConfig config = qwen3_06b();
    EXPECT_EQ(kv_block_bytes(config, DType::kF32, 16), 3'670'016U);
    EXPECT_EQ(kv_block_bytes(config, DType::kI8, 16), 1'390'592U);
    const auto kv = [&](DType dtype, std::size_t blocks) {
        return plan_of(config, {.kv_dtype = dtype, .num_blocks = blocks, .block_size = 16}).kv;
    };
    EXPECT_EQ(kv(DType::kF32, 146), 535'822'336U);  // kv-cache-mib 512
    EXPECT_EQ(kv(DType::kF32, 585), 2'146'959'360U);
    EXPECT_EQ(kv(DType::kI8, 386), 536'768'512U);
    EXPECT_EQ(kv(DType::kI8, 1544), 2'147'074'048U);
}

TEST(MemoryPlan, WorkspaceAddsUpEveryStepBuffer) {
    MemorySettings s{.weight_dtype = DType::kF32,
                     .max_tokens = 40,
                     .max_seqs = 2,
                     .max_blocks_per_seq = 3,
                     .num_blocks = 5,
                     .block_size = 4,
                     .split_kv_chunk = 4};
    // Per token: hidden, normed, proj [8]; q, attn [8]; k, v [4]; gate, up [12]; a zero id.
    constexpr uint64_t kPerToken = (3 * 8) + (2 * 8) + (2 * 4) + (2 * 12) + 1;
    constexpr uint64_t kRows = 2 * (8 + 10);  // per sequence: picked [8], logits [10]
    // Inputs start on 256 bytes: ids, positions, token_seq (160 bytes each), logit_tokens, indptr,
    // indices, split_len, counters (under 256 each); slots and tiles (320 bytes each).
    constexpr uint64_t kInputs = (8 * 256) + (2 * 512);
    // 12 keys in ranges of 4: 3 ranges for each of 2 sequences and 2 heads, head_dim + 2 floats.
    constexpr uint64_t kSplit = uint64_t{3} * 2 * 2 * 6 * 4;
    constexpr uint64_t kF32 = ((40 * kPerToken) + kRows) * 4 + kInputs + kSplit;
    EXPECT_EQ(plan_of(tiny(), s).workspace, kF32);

    // Without ranges, or with a context that needs only one, there is no split-KV workspace.
    s.split_kv_chunk = 0;
    EXPECT_EQ(plan_of(tiny(), s).workspace, kF32 - kSplit);
    s.split_kv_chunk = 12;
    EXPECT_EQ(plan_of(tiny(), s).workspace, kF32 - kSplit);

    // 16-bit weights: the widest GEMM input (12) of a step, rounded to 16 bits.
    s.weight_dtype = DType::kBF16;
    EXPECT_EQ(plan_of(tiny(), s).workspace, kF32 - kSplit + (40U * 12U * 2U));
    // INT8: only the LM head's input rows, and 2^23 floats to widen weights for steps over 32
    // tokens.
    s.weight_dtype = DType::kI8;
    EXPECT_EQ(plan_of(tiny(), s).workspace, kF32 - kSplit + (2U * 8U * 2U) + (32U * kMiB));
    s.max_tokens = 32;
    EXPECT_LT(plan_of(tiny(), s).workspace, kF32);
}

TEST(MemoryPlan, TotalIsTheSumAndPagesAreMore) {
    const MemorySettings s{.weight_dtype = DType::kI8,
                           .kv_dtype = DType::kI8,
                           .max_tokens = 2048,
                           .max_seqs = 64,
                           .max_blocks_per_seq = 387,
                           .num_blocks = 386,
                           .block_size = 16,
                           .split_kv_chunk = 256};
    const MemoryPlan p = plan_of(qwen3_06b(), s);
    EXPECT_EQ(p.total(), p.weights + p.kv + p.workspace);
    EXPECT_GT(p.in_pages, p.total());
    EXPECT_EQ(p.in_pages % (2 * kMiB), 0U);
}

TEST(MemoryPlan, RefusesWhatTheGpuModelDoesNotStore) {
    EXPECT_EQ(plan_memory(tiny(), {.weight_dtype = DType::kI32}).status().code(),
              ErrorCode::kInvalidArgument);
    EXPECT_EQ(plan_memory(tiny(), {.kv_dtype = DType::kBF16}).status().code(),
              ErrorCode::kInvalidArgument);
    EXPECT_EQ(plan_memory(tiny(), {.num_blocks = SIZE_MAX / 2, .block_size = 16}).status().code(),
              ErrorCode::kOutOfRange);
}

TEST(BufferSum, LargeBuffersGetTheirOwnPagesAndSmallOnesShare) {
    // As measured on the RTX 3050: 1 MiB shares a 2 MiB page, one byte more does not.
    BufferSum sum;
    EXPECT_EQ(sum.in_pages(), 0U);
    sum.add(kMiB);
    sum.add(kMiB);
    EXPECT_EQ(sum.in_pages(), 2 * kMiB);
    sum.add(kMiB + 1);
    EXPECT_EQ(sum.in_pages(), 4 * kMiB);
    sum.add(3 * kMiB);
    EXPECT_EQ(sum.in_pages(), 8 * kMiB);
    sum.add(33 * kMiB);
    EXPECT_EQ(sum.in_pages(), 42 * kMiB);
    sum.add(1);
    EXPECT_EQ(sum.in_pages(), 44 * kMiB);
    EXPECT_EQ(sum.bytes(), (39 * kMiB) + 2);
}

}  // namespace
