// SPDX-License-Identifier: Apache-2.0
// weight_validator_test.cpp: the weight-name map and validate_weights on synthetic safetensors.

#include <algorithm>
#include <cstdint>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

#include <gtest/gtest.h>

#include "loader_test_util.h"
#include "ulie/loader.h"
#include "ulie/model_config.h"
#include "ulie/model_weights.h"
#include "ulie/status.h"

namespace {

using ulie::ErrorCode;
using ulie::loader::WeightSource;
using ulie::loader::testing::TempDir;
using ulie::loader::testing::TestTensor;
using ulie::loader::testing::valid_file;
using ulie::loader::testing::write_file;
using ulie::models::check_weights;
using ulie::models::expected_weights;
using ulie::models::ExpectedTensor;
using ulie::models::ModelConfig;
using ulie::models::validate_weights;
using ulie::models::WeightReport;

// A tiny Qwen3-style config: hidden 8, 2 heads of 4 (head_dim 4), 1 KV head, MLP 16, vocab 10.
ModelConfig tiny_config() {
    ModelConfig c;
    c.architecture = "Qwen3ForCausalLM";
    c.vocab_size = 10;
    c.hidden_size = 8;
    c.intermediate_size = 16;
    c.num_hidden_layers = 2;
    c.num_attention_heads = 2;
    c.num_key_value_heads = 1;
    c.head_dim = 4;
    c.max_position_embeddings = 64;
    c.qk_norm = true;
    c.tie_word_embeddings = false;
    return c;
}

TestTensor bf16(std::string name, std::vector<int64_t> shape) {
    int64_t n = 1;
    for (const int64_t d : shape) {
        n *= d;
    }
    return {.name = std::move(name),
            .dtype = "BF16",
            .shape = std::move(shape),
            .nbytes = static_cast<size_t>(n) * 2};
}

// The tensors of tiny_config(), written out by hand (not from expected_weights) so the map is
// tested against an independent list.
std::vector<TestTensor> tiny_tensors() {
    std::vector<TestTensor> t = {bf16("model.embed_tokens.weight", {10, 8}),
                                 bf16("model.norm.weight", {8}), bf16("lm_head.weight", {10, 8})};
    for (int i = 0; i < 2; ++i) {
        const std::string p = "model.layers." + std::to_string(i) + ".";
        t.push_back(bf16(p + "self_attn.q_proj.weight", {8, 8}));
        t.push_back(bf16(p + "self_attn.k_proj.weight", {4, 8}));
        t.push_back(bf16(p + "self_attn.v_proj.weight", {4, 8}));
        t.push_back(bf16(p + "self_attn.o_proj.weight", {8, 8}));
        t.push_back(bf16(p + "self_attn.q_norm.weight", {4}));
        t.push_back(bf16(p + "self_attn.k_norm.weight", {4}));
        t.push_back(bf16(p + "input_layernorm.weight", {8}));
        t.push_back(bf16(p + "post_attention_layernorm.weight", {8}));
        t.push_back(bf16(p + "mlp.gate_proj.weight", {16, 8}));
        t.push_back(bf16(p + "mlp.up_proj.weight", {16, 8}));
        t.push_back(bf16(p + "mlp.down_proj.weight", {8, 16}));
    }
    return t;
}

void remove(std::vector<TestTensor>& t, std::string_view name) {
    std::erase_if(t, [&](const TestTensor& x) { return x.name == name; });
}

TestTensor& at(std::vector<TestTensor>& t, std::string_view name) {
    return *std::ranges::find_if(t, [&](const TestTensor& x) { return x.name == name; });
}

class WeightValidator : public ::testing::Test {
protected:
    std::unique_ptr<WeightSource> open(const std::vector<TestTensor>& tensors) {
        write_file(dir_ / "model.safetensors", valid_file(tensors));
        auto src = WeightSource::open_safetensors(dir_ / "model.safetensors");
        EXPECT_TRUE(src.ok()) << src.status().to_string();
        return src.ok() ? std::move(src).value() : nullptr;
    }

    TempDir dir_;
};

TEST(WeightMap, ListsEveryTensorOfTheLayout) {
    const auto expected = expected_weights(tiny_config());
    EXPECT_EQ(expected.size(), 3U + (2U * 11U));
    const auto find = [&](std::string_view name) {
        return std::ranges::find_if(expected,
                                    [&](const ExpectedTensor& e) { return e.name == name; });
    };
    ASSERT_NE(find("model.layers.1.self_attn.k_proj.weight"), expected.end());
    EXPECT_EQ(find("model.layers.1.self_attn.k_proj.weight")->shape, (std::vector<int64_t>{4, 8}));
    EXPECT_EQ(find("model.layers.0.mlp.down_proj.weight")->shape, (std::vector<int64_t>{8, 16}));
    EXPECT_TRUE(find("lm_head.weight")->required);
}

TEST(WeightMap, BiasNormAndTieSwitches) {
    ModelConfig c = tiny_config();
    c.qk_norm = false;
    c.attention_bias = true;
    c.tie_word_embeddings = true;
    const auto expected = expected_weights(c);
    const auto find = [&](std::string_view name) {
        return std::ranges::find_if(expected,
                                    [&](const ExpectedTensor& e) { return e.name == name; });
    };
    EXPECT_EQ(find("model.layers.0.self_attn.q_norm.weight"), expected.end());
    ASSERT_NE(find("model.layers.0.self_attn.q_proj.bias"), expected.end());
    EXPECT_EQ(find("model.layers.0.self_attn.v_proj.bias")->shape, std::vector<int64_t>{4});
    EXPECT_EQ(find("model.layers.0.self_attn.o_proj.bias"), expected.end());
    ASSERT_NE(find("lm_head.weight"), expected.end());
    EXPECT_FALSE(find("lm_head.weight")->required);  // tied: optional

    c.o_proj_bias = true;
    const auto with_o = expected_weights(c);
    EXPECT_NE(std::ranges::find_if(with_o,
                                   [](const ExpectedTensor& e) {
                                       return e.name == "model.layers.1.self_attn.o_proj.bias";
                                   }),
              with_o.end());
}

TEST(WeightMap, IgnorableNames) {
    EXPECT_TRUE(ulie::models::is_ignorable_weight("model.layers.0.self_attn.rotary_emb.inv_freq"));
    EXPECT_TRUE(ulie::models::is_ignorable_weight("model.rotary_emb.inv_freq"));
    EXPECT_FALSE(ulie::models::is_ignorable_weight("model.layers.0.mlp.inv_freq_bias"));
    EXPECT_FALSE(ulie::models::is_ignorable_weight("model.norm.weight"));
}

TEST_F(WeightValidator, CompleteCheckpointPasses) {
    const auto src = open(tiny_tensors());
    ASSERT_NE(src, nullptr);
    const ulie::Status s = validate_weights(tiny_config(), *src);
    EXPECT_TRUE(s.ok()) << s.to_string();
}

TEST_F(WeightValidator, TiedCheckpointMayOmitOrCarryLmHead) {
    ModelConfig c = tiny_config();
    c.tie_word_embeddings = true;
    auto tensors = tiny_tensors();
    auto with = open(tensors);
    ASSERT_NE(with, nullptr);
    EXPECT_TRUE(validate_weights(c, *with).ok());
    with.reset();
    remove(tensors, "lm_head.weight");
    const auto without = open(tensors);
    ASSERT_NE(without, nullptr);
    EXPECT_TRUE(validate_weights(c, *without).ok());
}

TEST_F(WeightValidator, IgnorableExtrasPass) {
    auto tensors = tiny_tensors();
    tensors.push_back({.name = "model.layers.0.self_attn.rotary_emb.inv_freq",
                       .dtype = "F32",
                       .shape = {2},
                       .nbytes = 8});
    const auto src = open(tensors);
    ASSERT_NE(src, nullptr);
    EXPECT_TRUE(validate_weights(tiny_config(), *src).ok());
}

TEST_F(WeightValidator, ListsEveryProblemNotJustTheFirst) {
    auto tensors = tiny_tensors();
    remove(tensors, "model.layers.1.mlp.up_proj.weight");
    remove(tensors, "model.norm.weight");
    at(tensors, "model.layers.0.self_attn.k_proj.weight") =
        bf16("model.layers.0.self_attn.k_proj.weight", {8, 8});
    at(tensors, "model.layers.1.input_layernorm.weight") = {
        .name = "model.layers.1.input_layernorm.weight",
        .dtype = "I32",
        .shape = {8},
        .nbytes = 32};
    tensors.push_back(bf16("model.layers.2.mlp.up_proj.weight", {16, 8}));
    tensors.push_back(bf16("model.layers.0.self_attn.q_proj.bias", {8}));
    const auto src = open(tensors);
    ASSERT_NE(src, nullptr);

    const WeightReport r = check_weights(tiny_config(), *src);
    EXPECT_FALSE(r.ok());
    EXPECT_EQ(r.missing,
              (std::vector<std::string>{"model.layers.1.mlp.up_proj.weight", "model.norm.weight"}));
    ASSERT_EQ(r.wrong_shape.size(), 1U);
    EXPECT_NE(r.wrong_shape[0].find("model.layers.0.self_attn.k_proj.weight: shape [8, 8], "
                                    "expected [4, 8]"),
              std::string::npos)
        << r.wrong_shape[0];
    ASSERT_EQ(r.wrong_dtype.size(), 1U);
    EXPECT_NE(r.wrong_dtype[0].find("model.layers.1.input_layernorm.weight: i32"),
              std::string::npos)
        << r.wrong_dtype[0];
    EXPECT_EQ(r.unexpected, (std::vector<std::string>{"model.layers.0.self_attn.q_proj.bias",
                                                      "model.layers.2.mlp.up_proj.weight"}));

    const ulie::Status s = validate_weights(tiny_config(), *src);
    ASSERT_FALSE(s.ok());
    EXPECT_EQ(s.code(), ErrorCode::kInvalidArgument);
    for (const char* name :
         {"model.layers.1.mlp.up_proj.weight", "model.norm.weight",
          "model.layers.0.self_attn.k_proj.weight", "model.layers.1.input_layernorm.weight",
          "model.layers.2.mlp.up_proj.weight", "model.layers.0.self_attn.q_proj.bias"}) {
        EXPECT_NE(s.message().find(name), std::string_view::npos) << name << "\n" << s.to_string();
    }
    EXPECT_NE(s.message().find("6 problems"), std::string_view::npos) << s.to_string();
}

TEST_F(WeightValidator, MixedFloatDtypesAreAccepted) {
    auto tensors = tiny_tensors();
    at(tensors, "model.norm.weight") = {
        .name = "model.norm.weight", .dtype = "F32", .shape = {8}, .nbytes = 32};
    at(tensors, "lm_head.weight") = {
        .name = "lm_head.weight", .dtype = "F16", .shape = {10, 8}, .nbytes = 160};
    const auto src = open(tensors);
    ASSERT_NE(src, nullptr);
    EXPECT_TRUE(validate_weights(tiny_config(), *src).ok());
}

}  // namespace
