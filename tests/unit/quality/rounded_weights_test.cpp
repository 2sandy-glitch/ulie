// SPDX-License-Identifier: Apache-2.0
// rounded_weights_test.cpp: the FP32 view of BF16, FP16, INT8 and INT4 weights holds what a GPU
// would hold (T50).

#include "rounded_weights.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstring>
#include <string>
#include <vector>

#include <gtest/gtest.h>

#include "int4_test_util.h"
#include "loader_test_util.h"
#include "tiny_model_util.h"
#include "ulie/dtype.h"
#include "ulie/loader.h"
#include "ulie/model_config.h"

namespace {

using ulie::DType;
using ulie::loader::WeightSource;
using ulie::loader::testing::TempDir;
using ulie::quality::RoundedWeights;

constexpr const char* kConfig = R"({"architectures": ["Qwen3ForCausalLM"], "model_type": "qwen3",
  "vocab_size": 64, "hidden_size": 32, "intermediate_size": 48, "num_hidden_layers": 1,
  "num_attention_heads": 4, "num_key_value_heads": 2, "head_dim": 8,
  "max_position_embeddings": 64, "rms_norm_eps": 1e-6, "rope_theta": 10000.0,
  "tie_word_embeddings": false, "torch_dtype": "float32", "eos_token_id": 2})";

TEST(RoundedWeights, HoldsWhatTheGpuTypesHold) {
    const TempDir dir;
    const auto config = ulie::models::parse_model_config(kConfig);
    ASSERT_TRUE(config.ok());
    const auto path = dir / "model.safetensors";
    ulie::models::cpu::testing::write_model(*config, path, true, 1.0F / 3.0F);
    const std::string proj = "model.layers.0.self_attn.q_proj.weight";
    const auto floats = [&](DType dtype, const std::string& name) {
        auto w = RoundedWeights::create(WeightSource::open_safetensors(path).value(), dtype);
        EXPECT_TRUE(w.ok());
        const auto* t = (*w)->find(name);
        const auto bytes = (*w)->bytes(*t);
        EXPECT_TRUE((*w)->error().ok()) << (*w)->error().to_string();
        std::vector<float> v(bytes.size() / 4);
        std::memcpy(v.data(), bytes.data(), bytes.size());
        return v;
    };
    const std::vector<float> f16 = floats(DType::kF16, proj);
    const std::vector<float> bf16 = floats(DType::kBF16, proj);
    const std::vector<float> int8 = floats(DType::kI8, proj);
    ASSERT_EQ(f16.size(), 32U * 32U);
    std::size_t changed = 0;
    for (std::size_t i = 0; i < f16.size(); ++i) {
        EXPECT_NEAR(bf16[i], f16[i], std::fabs(f16[i]) / 256.0F);
        EXPECT_EQ(bf16[i], ulie::bf16_bits_to_f32(ulie::f32_to_bf16_bits(bf16[i])));
        // Half a step of a group whose largest value is at most 2/3.
        EXPECT_NEAR(int8[i], f16[i], 0.67F / 127.0F * 0.51F);
        changed += static_cast<std::size_t>(int8[i] != f16[i]);
    }
    EXPECT_GT(changed, f16.size() / 2);
    // INT8 leaves the embedding in BF16.
    EXPECT_EQ(floats(DType::kI8, "model.embed_tokens.weight"),
              floats(DType::kBF16, "model.embed_tokens.weight"));
}

// A GPTQ or AWQ checkpoint: the packed projections stay as they are; the embedding, the LM head and
// a projection that the file left as floats are held in BF16.
TEST(RoundedWeights, LeavesPackedWeightsAlone) {
    namespace st = ulie::models::testing;
    const TempDir dir;
    const std::vector<float> thirds(64, 1.0F / 3.0F);
    std::vector<st::StTensor> tensors =
        st::gptq_tensors("model.layers.0.mlp.up_proj", st::random_int4(8, 8, 8, 1, 1, false), 1);
    for (const char* name : {"model.embed_tokens.weight", "model.layers.0.mlp.down_proj.weight"}) {
        tensors.push_back(st::f16(name, {8, 8}, thirds));
    }
    st::write_st(dir / "model.safetensors", tensors);
    const auto open = [&] {
        return WeightSource::open_safetensors(dir / "model.safetensors").value();
    };
    const auto file = open();
    const auto w = RoundedWeights::create(open(), DType::kI4);
    ASSERT_TRUE(w.ok()) << w.status().to_string();
    for (const auto& stored : file->tensors()) {
        SCOPED_TRACE(stored.name);
        const auto* t = (*w)->find(stored.name);
        ASSERT_NE(t, nullptr);
        const auto got = (*w)->bytes(*t);
        if (stored.name.find("up_proj") != std::string::npos) {
            const auto want = file->bytes(stored);
            EXPECT_EQ(t->dtype, stored.dtype);
            EXPECT_TRUE(std::ranges::equal(got, want));
            continue;
        }
        ASSERT_EQ(got.size(), 64 * sizeof(float));
        float first = 0.0F;
        std::memcpy(&first, got.data(), sizeof(first));
        EXPECT_EQ(first, 171.0F / 512.0F);  // 1/3 in the 8 significant bits of BF16
    }
}

}  // namespace
