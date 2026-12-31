// SPDX-License-Identifier: Apache-2.0
// memory_plan_int4_test.cpp: the memory of a GPTQ or AWQ checkpoint on a GPU (RFC-0008, in review):
// its weights against the tensors of published checkpoints and against what the packer makes, and
// the scratch memory of the INT4 kernels. GpuInt4Model.TheMemoryPlanEqualsWhatIsAllocated compares
// the whole plan with a real card.

#include "models/memory_plan_int4.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <string>

#include <gtest/gtest.h>
#include <nlohmann/json.hpp>

#include "models/int4_weights.h"
#include "models/memory_plan.h"
#include "models/pack_q4.h"
#include "models_test_util.h"
#include "ulie/dtype.h"
#include "ulie/model_config.h"
#include "ulie/status.h"

namespace {

using ulie::DType;
using ulie::models::int4_tile_values;
using ulie::models::int4_weight_bytes;
using ulie::models::Int4Layout;
using ulie::models::Int4Weights;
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

// The same sizes from the packer, which makes the arrays that are uploaded.
TEST(MemoryPlanInt4, EqualsWhatThePackerMakes) {
    struct Shape {
        std::size_t cols;
        std::size_t group;  // of the checkpoint; 0: the whole row
    };

    for (const Shape shape : {Shape{128, 32}, Shape{136, 64}, Shape{256, 128}, Shape{130, 128},
                              Shape{72, 0}, Shape{33, 0}, Shape{48, 128}}) {
        for (const bool symmetric : {false, true}) {
            SCOPED_TRACE(std::to_string(shape.cols) + " columns, group " +
                         std::to_string(shape.group) + (symmetric ? ", symmetric" : ""));
            Int4Weights w;
            w.name = "m";
            w.rows = 3;
            w.cols = shape.cols;
            w.group_size = shape.group == 0 ? shape.cols : std::min(shape.group, shape.cols);
            w.codes.assign(w.rows * w.row_stride(), 0x21);
            w.scales.assign(w.rows * w.groups(), 0.5F);
            w.zeros.assign(w.rows * w.groups(), symmetric ? 8 : 3);
            const auto packed = ulie::models::pack_q4(w);
            ASSERT_TRUE(packed.ok()) << packed.status().to_string();
            const auto bytes = int4_weight_bytes(
                w.rows, w.cols, {.group_size = shape.group, .symmetric = symmetric});
            EXPECT_EQ(bytes.codes, packed->codes.size());
            EXPECT_EQ(bytes.scales, packed->scales.size() * sizeof(uint16_t));
            EXPECT_EQ(bytes.zeros, packed->zeros.size());
            EXPECT_EQ(bytes.total(), bytes.codes + bytes.scales + bytes.zeros);
        }
    }
}

// Codes, scales and zero points of a weight share one buffer. One Qwen3 layer worked by hand in
// pages of 2 MiB: q and o (1 MiB + 48 KiB each) take one page, gate, up and down (2 MiB + 96 KiB
// each) two, the embedding (2 MiB) one; k, v, the norms and the step buffers share the last one.
TEST(MemoryPlanInt4, EachWeightIsOneBuffer) {
    const ModelConfig config = config_of({"one layer",
                                          "qwen3-0.6b.config.json",
                                          {{"vocab_size", 1024},
                                           {"intermediate_size", 4096},
                                           {"num_hidden_layers", 1},
                                           {"eos_token_id", 2},
                                           {"bos_token_id", 1}},
                                          false,
                                          0,
                                          0});
    const auto plan =
        plan_memory(config, {.max_tokens = 1,
                             .max_seqs = 1,
                             .int4 = Int4Layout{.group_size = 128, .symmetric = false}});
    ASSERT_TRUE(plan.ok()) << plan.status().to_string();
    EXPECT_EQ(plan->in_pages, uint64_t{10} * (uint64_t{2} << 20U));
}

// q4_direct reads the packed weights; q4_widen writes 2^23 FP32 values at a time to scratch memory.
// Which one a step uses depends on its rows, the device and ULIE_FORCE_IMPL (ops/q4_pick.h).
TEST(MemoryPlanInt4, OnlyAStepThatWidensNeedsScratchMemory) {
    const ModelConfig config = config_of(kCheckpoints[2]);
    const auto workspace = [&config](std::size_t tokens, std::size_t widen_over) {
        const auto plan = plan_memory(config, {.max_tokens = tokens,
                                               .max_seqs = 8,
                                               .int4 = Int4Layout{.group_size = 128},
                                               .widen_over = widen_over});
        EXPECT_TRUE(plan.ok()) << plan.status().to_string();
        return plan.ok() ? plan->workspace : 0;
    };
    constexpr std::size_t kNever = std::numeric_limits<std::size_t>::max();
    constexpr uint64_t kScratch = uint64_t{32} << 20U;
    for (const std::size_t tokens : {1U, 32U, 33U, 512U}) {
        const uint64_t direct = workspace(tokens, kNever);
        EXPECT_EQ(workspace(tokens, 32), direct + (tokens > 32 ? kScratch : 0)) << tokens;
        EXPECT_EQ(workspace(tokens, 0), direct + kScratch) << tokens;
    }
}

// On tensor cores a step does not widen the weights: it rounds its activations to BF16 in whole
// tiles of 16 rows and 32 columns (q4_tile_values). q4_widen_bf16 needs both, its activations
// without tiles.
TEST(MemoryPlanInt4, TensorCoresNeedTheActivationsInTiles) {
    const ModelConfig config = config_of(kCheckpoints[2]);  // Qwen3-4B, widest input 9728
    constexpr std::size_t kNever = std::numeric_limits<std::size_t>::max();
    constexpr uint64_t kSeqs = 8;
    constexpr uint64_t kHidden = 2560;
    constexpr uint64_t kWidest = 9728;
    const auto workspace = [&config](std::size_t tokens, const MemorySettings& kernels) {
        MemorySettings s = kernels;
        s.max_tokens = tokens;
        s.max_seqs = kSeqs;
        s.int4 = Int4Layout{.group_size = 128};
        const auto plan = plan_memory(config, s);
        EXPECT_TRUE(plan.ok()) << plan.status().to_string();
        return plan.ok() ? plan->workspace : 0;
    };
    const MemorySettings none{.widen_over = kNever};
    const MemorySettings tiles{.widen_over = kNever, .q4_tiles_over = 32};
    const MemorySettings all{.widen_over = 512, .q4_tiles_over = 32, .q4_bf16_over = 512};
    constexpr uint64_t kHead = kSeqs * kHidden * 2;  // the rows of the LM head, in the same buffer
    constexpr uint64_t kScratch = uint64_t{32} << 20U;
    EXPECT_EQ(workspace(32, tiles), workspace(32, none));
    EXPECT_EQ(workspace(33, tiles), workspace(33, none) - kHead + (48 * kWidest * 2));
    EXPECT_EQ(workspace(2048, tiles), workspace(2048, none) - kHead + (2048 * kWidest * 2));
    EXPECT_EQ(workspace(512, all), workspace(512, tiles));
    EXPECT_EQ(workspace(513, all), workspace(513, tiles) + kScratch);
    const MemorySettings forced{.widen_over = 0, .q4_bf16_over = 0};
    EXPECT_EQ(workspace(33, forced), workspace(33, none) - kHead + (33 * kWidest * 2) + kScratch);
    // Whole tiles also for few rows and columns.
    EXPECT_EQ(int4_tile_values(1, 1), 16U * 32U);
    EXPECT_EQ(int4_tile_values(16, 33), 16U * 64U);
}

// Quantisers may leave a projection as it was. It takes 16 bits per weight, and the vendor GEMM
// rounds its input, up to a whole step of the widest one, in scratch memory.
TEST(MemoryPlanInt4, AProjectionMayStayFloat) {
    const ModelConfig config = config_of(kCheckpoints[2]);  // Qwen3-4B
    MemorySettings s{
        .max_tokens = 64, .max_seqs = 8, .int4 = Int4Layout{.group_size = 128, .symmetric = false}};
    const auto packed = plan_memory(config, s);
    s.int4->floats = {"model.layers.3.mlp.down_proj.weight"};
    const auto mixed = plan_memory(config, s);
    ASSERT_TRUE(packed.ok() && mixed.ok());
    constexpr uint64_t kRows = 2560;
    constexpr uint64_t kCols = 9728;
    EXPECT_EQ(mixed->weights, packed->weights - int4_weight_bytes(kRows, kCols, *s.int4).total() +
                                  (kRows * kCols * 2));
    // Without it only the LM head has a 16-bit input: 8 rows of 2560.
    EXPECT_EQ(mixed->workspace, packed->workspace - (uint64_t{8} * 2560 * 2) + (64 * kCols * 2));
}

// The storage type alone does not say how large a group is.
TEST(MemoryPlanInt4, NeedsTheLayoutOfTheCheckpoint) {
    const ModelConfig config = config_of(kCheckpoints[2]);
    MemorySettings s{.weight_dtype = DType::kI4};
    EXPECT_EQ(plan_memory(config, s).status().code(), ulie::ErrorCode::kInvalidArgument);
    s.int4 = Int4Layout{.group_size = 128};
    const auto plan = plan_memory(config, s);
    EXPECT_TRUE(plan.ok()) << plan.status().to_string();
}

}  // namespace
