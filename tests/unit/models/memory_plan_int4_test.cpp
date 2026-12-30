// SPDX-License-Identifier: Apache-2.0
// memory_plan_int4_test.cpp: the size of INT4 weights after RFC-0008 (in review), against the
// tensors of published checkpoints. Nothing loads such weights yet; T47 sets MemorySettings::int4.

#include "models/memory_plan_int4.h"

#include <cstdint>
#include <string>

#include <gtest/gtest.h>
#include <nlohmann/json.hpp>

#include "models/memory_plan.h"
#include "models_test_util.h"
#include "ulie/dtype.h"
#include "ulie/model_config.h"

namespace {

using ulie::DType;
using ulie::models::int4_weight_bytes;
using ulie::models::Int4Layout;
using ulie::models::MemoryPlan;
using ulie::models::MemorySettings;
using ulie::models::ModelConfig;
using ulie::models::plan_memory;

struct Checkpoint {
    std::string name;  // on Hugging Face, all with groups of 128 columns
    std::string family;
    nlohmann::json sizes;  // what differs from the family's config sample
    bool symmetric;
    // The file's tensors as section 2 keeps them: codes and scales as they are, zero points
    // widened from 4 to 8 bits (none when symmetric), embedding and LM head in 16 bits, norms and
    // biases in FP32, and the 64 RoPE frequencies.
    uint64_t bytes;
    // Section 6: tokens in an int8 KV cache on a card with 15.35 GB usable.
    double rfc_tokens;
};

const Checkpoint kCheckpoints[] = {
    {"Qwen3-14B-AWQ",
     "qwen3-0.6b.config.json",
     {{"hidden_size", 5120},
      {"intermediate_size", 17408},
      {"num_hidden_layers", 40},
      {"num_attention_heads", 40},
      {"tie_word_embeddings", false}},
     false,
     10'029'035'776U,
     37'700},
    {"Qwen3-8B-AWQ",
     "qwen3-0.6b.config.json",
     {{"hidden_size", 4096},
      {"intermediate_size", 12288},
      {"num_hidden_layers", 36},
      {"num_attention_heads", 32},
      {"tie_word_embeddings", false}},
     false,
     6'126'227'712U,
     77'100},
    {"Qwen3-4B-AWQ",
     "qwen3-0.6b.config.json",
     {{"hidden_size", 2560},
      {"intermediate_size", 9728},
      {"num_hidden_layers", 36},
      {"num_attention_heads", 32}},
     false,
     2'680'510'720U,
     108'000},
    {"Qwen2.5-7B-Instruct-GPTQ-Int4",
     "qwen2.5-0.5b-instruct.config.json",
     {{"vocab_size", 152064},
      {"hidden_size", 3584},
      {"intermediate_size", 18944},
      {"num_hidden_layers", 28},
      {"num_attention_heads", 28},
      {"num_key_value_heads", 4},
      {"tie_word_embeddings", false}},
     true,
     5'545'924'864U,
     210'000},
};

ModelConfig config_of(const Checkpoint& c) {
    nlohmann::json json = ulie::models::testing::sample_json(c.family);
    json.update(c.sizes);
    const auto config = ulie::models::parse_model_config(json.dump());
    EXPECT_TRUE(config.ok()) << c.name << ": " << config.status().to_string();
    return config.ok() ? *config : ModelConfig{};
}

TEST(MemoryPlanInt4, WeightsEqualThePublishedCheckpoints) {
    for (const Checkpoint& c : kCheckpoints) {
        const auto plan = plan_memory(
            config_of(c), {.int4 = Int4Layout{.group_size = 128, .symmetric = c.symmetric}});
        ASSERT_TRUE(plan.ok()) << plan.status().to_string();
        EXPECT_EQ(plan->weights, c.bytes) << c.name;
    }
}

TEST(MemoryPlanInt4, ContextAgreesWithTheRfc) {
    // tokens = (usable - weights - workspace - 0.5 GB) / KV bytes per token, for steps of 512
    // tokens and 8 sequences. The RFC rounds, so 2% apart is the same answer.
    for (const Checkpoint& c : kCheckpoints) {
        const ModelConfig config = config_of(c);
        const MemorySettings s{.kv_dtype = DType::kI8,
                               .max_tokens = 512,
                               .max_seqs = 8,
                               .max_blocks_per_seq = 2048,
                               .block_size = 16,
                               .int4 = Int4Layout{.group_size = 128, .symmetric = c.symmetric}};
        const auto plan = plan_memory(config, s);
        ASSERT_TRUE(plan.ok()) << plan.status().to_string();
        const double per_token =
            static_cast<double>(ulie::models::kv_block_bytes(config, DType::kI8, 16)) / 16;
        const double tokens = (15.35e9 - static_cast<double>(plan->total()) - 0.5e9) / per_token;
        EXPECT_NEAR(tokens / c.rfc_tokens, 1.0, 0.02) << c.name << ": " << tokens;
    }
}

TEST(MemoryPlanInt4, PadsRowsAsTheyArePacked) {
    // 130 columns in groups of 128: two whole groups.
    const auto grouped = int4_weight_bytes(3, 130, {.group_size = 128, .symmetric = false});
    EXPECT_EQ(grouped.codes, 3U * 128U);
    EXPECT_EQ(grouped.scales, 3U * 2U * 2U);
    EXPECT_EQ(grouped.zeros, 3U * 2U);
    // A row that is one group ends at a multiple of 32 codes, also when the group is wider.
    const auto whole = int4_weight_bytes(3, 129, {.group_size = 0, .symmetric = true});
    EXPECT_EQ(whole.codes, 3U * 80U);
    EXPECT_EQ(whole.scales, 3U * 2U);
    EXPECT_EQ(whole.zeros, 0U);
    const auto narrow = int4_weight_bytes(3, 64, {.group_size = 128, .symmetric = false});
    EXPECT_EQ(narrow.codes, 3U * 32U);
    EXPECT_EQ(narrow.scales, 3U * 2U);
    EXPECT_EQ(narrow.zeros, 3U);
}

}  // namespace
