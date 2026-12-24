// SPDX-License-Identifier: Apache-2.0
// model_config_test.cpp: config.json normalisation of real samples, defaults and refusals.

#include "ulie/model_config.h"

#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

#include <gtest/gtest.h>
#include <nlohmann/json.hpp>

#include "models/attention_window.h"
#include "models_test_util.h"
#include "ulie/dtype.h"
#include "ulie/log.h"
#include "ulie/status.h"

namespace {

using nlohmann::json;
using ulie::DType;
using ulie::ErrorCode;
using ulie::models::ArchFamily;
using ulie::models::ModelConfig;
using ulie::models::parse_model_config;
using ulie::models::RopeScalingType;
using ulie::models::testing::read_sample;
using ulie::models::testing::sample_json;

ModelConfig parse_ok(std::string_view text) {
    auto cfg = parse_model_config(text);
    EXPECT_TRUE(cfg.ok()) << cfg.status().to_string();
    return cfg.ok() ? std::move(cfg).value() : ModelConfig{};
}

ModelConfig parse_sample(std::string_view name) {
    return parse_ok(read_sample(name));
}

// Expects an error with `code` whose message contains every one of `needles`.
void expect_error(const json& j, ErrorCode code, const std::vector<std::string>& needles) {
    const auto cfg = parse_model_config(j.dump());
    ASSERT_FALSE(cfg.ok()) << "accepted: " << j.dump();
    EXPECT_EQ(cfg.status().code(), code) << cfg.status().to_string();
    for (const std::string& n : needles) {
        EXPECT_NE(cfg.status().message().find(n), std::string_view::npos)
            << "missing \"" << n << "\" in: " << cfg.status().to_string();
    }
}

// ---- Real samples --------------------------------------------------------------------------

TEST(ModelConfigSample, Qwen3_0_6B) {
    const ModelConfig c = parse_sample("qwen3-0.6b.config.json");
    EXPECT_EQ(c.family, ArchFamily::kLlamaLayout);
    EXPECT_EQ(c.architecture, "Qwen3ForCausalLM");
    EXPECT_EQ(c.model_type, "qwen3");
    EXPECT_EQ(c.vocab_size, 151936);
    EXPECT_EQ(c.hidden_size, 1024);
    EXPECT_EQ(c.intermediate_size, 3072);
    EXPECT_EQ(c.num_hidden_layers, 28);
    EXPECT_EQ(c.num_attention_heads, 16);
    EXPECT_EQ(c.num_key_value_heads, 8);
    EXPECT_EQ(c.head_dim, 128);  // explicit; not hidden / heads (64)
    EXPECT_EQ(c.max_position_embeddings, 40960);
    EXPECT_DOUBLE_EQ(c.rms_norm_eps, 1e-6);
    EXPECT_DOUBLE_EQ(c.rope_theta, 1000000.0);
    EXPECT_EQ(c.rope_scaling.type, RopeScalingType::kNone);
    EXPECT_TRUE(c.tie_word_embeddings);
    EXPECT_FALSE(c.attention_bias);
    EXPECT_FALSE(c.o_proj_bias);
    EXPECT_TRUE(c.qk_norm);
    EXPECT_EQ(c.torch_dtype, DType::kBF16);
    EXPECT_EQ(c.bos_token_id, 151643);
    EXPECT_EQ(c.eos_token_ids, std::vector<int64_t>{151645});
    EXPECT_FALSE(c.use_sliding_window);
    EXPECT_FALSE(c.sliding_window.has_value());
    EXPECT_EQ(c.max_window_layers, 28);
    EXPECT_FALSE(c.generation.present);
}

TEST(ModelConfigSample, Qwen2_5_0_5B_InstructHasQkvBiasAndDefaultHeadDim) {
    const ModelConfig c = parse_sample("qwen2.5-0.5b-instruct.config.json");
    EXPECT_EQ(c.architecture, "Qwen2ForCausalLM");
    EXPECT_EQ(c.hidden_size, 896);
    EXPECT_EQ(c.num_attention_heads, 14);
    EXPECT_EQ(c.num_key_value_heads, 2);
    EXPECT_EQ(c.head_dim, 64);  // no head_dim key: 896 / 14
    EXPECT_EQ(c.num_hidden_layers, 24);
    EXPECT_EQ(c.intermediate_size, 4864);
    EXPECT_TRUE(c.attention_bias);  // Qwen2 has q/k/v bias without an attention_bias key
    EXPECT_FALSE(c.o_proj_bias);
    EXPECT_FALSE(c.qk_norm);
    EXPECT_TRUE(c.tie_word_embeddings);
    EXPECT_FALSE(c.use_sliding_window);
    EXPECT_EQ(c.sliding_window, 32768);  // recorded, not enabled
    EXPECT_EQ(c.max_window_layers, 21);
    EXPECT_EQ(c.torch_dtype, DType::kBF16);
}

TEST(ModelConfigSample, Llama3_2_1B_InstructHasLlama3RopeScaling) {
    const ModelConfig c = parse_sample("llama-3.2-1b-instruct.config.json");
    EXPECT_EQ(c.architecture, "LlamaForCausalLM");
    EXPECT_EQ(c.hidden_size, 2048);
    EXPECT_EQ(c.num_hidden_layers, 16);
    EXPECT_EQ(c.num_attention_heads, 32);
    EXPECT_EQ(c.num_key_value_heads, 8);
    EXPECT_EQ(c.head_dim, 64);
    EXPECT_EQ(c.vocab_size, 128256);
    EXPECT_DOUBLE_EQ(c.rms_norm_eps, 1e-5);
    EXPECT_DOUBLE_EQ(c.rope_theta, 500000.0);
    EXPECT_EQ(c.rope_scaling.type, RopeScalingType::kLlama3);
    EXPECT_DOUBLE_EQ(c.rope_scaling.factor, 32.0);
    EXPECT_DOUBLE_EQ(c.rope_scaling.low_freq_factor, 1.0);
    EXPECT_DOUBLE_EQ(c.rope_scaling.high_freq_factor, 4.0);
    EXPECT_EQ(c.rope_scaling.original_max_position_embeddings, 8192);
    EXPECT_EQ(c.max_position_embeddings, 131072);
    EXPECT_FALSE(c.attention_bias);
    EXPECT_FALSE(c.qk_norm);
    EXPECT_TRUE(c.tie_word_embeddings);
    EXPECT_EQ(c.pad_token_id, 128004);
    EXPECT_EQ(c.eos_token_ids, std::vector<int64_t>{128009});
}

TEST(ModelConfigSample, TinyQwen3ReadsDtypeKeyAndExplicitHeadDim) {
    const ModelConfig c = parse_sample("tiny-qwen3.config.json");
    EXPECT_EQ(c.hidden_size, 8);
    EXPECT_EQ(c.num_attention_heads, 4);
    EXPECT_EQ(c.num_key_value_heads, 2);
    EXPECT_EQ(c.head_dim, 16);
    EXPECT_EQ(c.num_hidden_layers, 2);
    EXPECT_TRUE(c.qk_norm);
    EXPECT_FALSE(c.tie_word_embeddings);
    EXPECT_EQ(c.torch_dtype, DType::kBF16);  // newer "dtype" spelling
}

TEST(ModelConfigSample, TinyQwen2_5AcceptsFullAttentionLayerTypes) {
    const ModelConfig c = parse_sample("tiny-qwen2.5.config.json");
    EXPECT_EQ(c.architecture, "Qwen2ForCausalLM");
    EXPECT_TRUE(c.attention_bias);
    EXPECT_EQ(c.vocab_size, 152064);
    EXPECT_FALSE(c.tie_word_embeddings);
}

TEST(ModelConfigSample, TinyLlama3_2ReadsEosList) {
    const ModelConfig c = parse_sample("tiny-llama-3.2.config.json");
    EXPECT_EQ(c.rope_scaling.type, RopeScalingType::kLlama3);
    EXPECT_EQ(c.eos_token_ids, (std::vector<int64_t>{128001, 128008, 128009}));
    EXPECT_EQ(c.head_dim, 8);
}

// ---- Mistral (ST6): the Llama layout plus transformers' Mistral window rule ------------------
// transformers' MistralConfig: sliding_window defaults to 4096 when the key is absent; null means
// no window; a number windows every layer. Mistral has no attention bias, no QK norm and no
// use_sliding_window / max_window_layers keys.

// Every layer of `c` has window `w` (0: full attention).
void expect_window_on_every_layer(const ModelConfig& c, int64_t w) {
    for (int64_t l = 0; l < c.num_hidden_layers; ++l) {
        EXPECT_EQ(ulie::models::attention_window(c, l), w) << "layer " << l;
    }
}

void expect_mistral_7b_shape(const ModelConfig& c) {
    EXPECT_EQ(c.family, ArchFamily::kLlamaLayout);
    EXPECT_EQ(c.architecture, "MistralForCausalLM");
    EXPECT_EQ(c.model_type, "mistral");
    EXPECT_EQ(c.hidden_size, 4096);
    EXPECT_EQ(c.intermediate_size, 14336);
    EXPECT_EQ(c.num_hidden_layers, 32);
    EXPECT_EQ(c.num_attention_heads, 32);
    EXPECT_EQ(c.num_key_value_heads, 8);
    EXPECT_EQ(c.head_dim, 128);  // no head_dim key: 4096 / 32
    EXPECT_EQ(c.max_position_embeddings, 32768);
    EXPECT_DOUBLE_EQ(c.rms_norm_eps, 1e-5);
    EXPECT_EQ(c.rope_scaling.type, RopeScalingType::kNone);
    EXPECT_FALSE(c.attention_bias);
    EXPECT_FALSE(c.o_proj_bias);
    EXPECT_FALSE(c.qk_norm);
    EXPECT_FALSE(c.tie_word_embeddings);
    EXPECT_EQ(c.torch_dtype, DType::kBF16);
    EXPECT_EQ(c.bos_token_id, 1);
    EXPECT_EQ(c.eos_token_ids, std::vector<int64_t>{2});
}

TEST(ModelConfigSample, Mistral7Bv0_1WindowsEveryLayer) {
    const ModelConfig c = parse_sample("mistral-7b-v0.1.config.json");
    expect_mistral_7b_shape(c);
    EXPECT_EQ(c.vocab_size, 32000);
    EXPECT_DOUBLE_EQ(c.rope_theta, 10000.0);
    EXPECT_TRUE(c.use_sliding_window);
    EXPECT_EQ(c.sliding_window, 4096);
    EXPECT_FALSE(c.max_window_layers.has_value());  // not a Mistral key
    expect_window_on_every_layer(c, 4096);
}

TEST(ModelConfigSample, Mistral7BInstructV0_2HasNoWindow) {
    const ModelConfig c = parse_sample("mistral-7b-instruct-v0.2.config.json");
    expect_mistral_7b_shape(c);
    EXPECT_EQ(c.vocab_size, 32000);
    EXPECT_DOUBLE_EQ(c.rope_theta, 1000000.0);
    EXPECT_FALSE(c.use_sliding_window);
    EXPECT_FALSE(c.sliding_window.has_value());  // null: no window
    expect_window_on_every_layer(c, 0);
}

TEST(ModelConfigSample, Mistral7BInstructV0_3HasNoWindowAndALargerVocab) {
    const ModelConfig c = parse_sample("mistral-7b-instruct-v0.3.config.json");
    expect_mistral_7b_shape(c);
    EXPECT_EQ(c.vocab_size, 32768);
    EXPECT_DOUBLE_EQ(c.rope_theta, 1000000.0);
    EXPECT_FALSE(c.use_sliding_window);
    expect_window_on_every_layer(c, 0);
}

TEST(ModelConfigSample, TinyMistralHasExplicitHeadDimAndNoWindow) {
    const ModelConfig c = parse_sample("tiny-mistral.config.json");
    EXPECT_EQ(c.architecture, "MistralForCausalLM");
    EXPECT_EQ(c.model_type, "mistral");
    EXPECT_EQ(c.vocab_size, 32000);
    EXPECT_EQ(c.hidden_size, 8);
    EXPECT_EQ(c.intermediate_size, 32);
    EXPECT_EQ(c.num_hidden_layers, 2);
    EXPECT_EQ(c.num_attention_heads, 4);
    EXPECT_EQ(c.num_key_value_heads, 2);
    EXPECT_EQ(c.head_dim, 8);  // explicit; not hidden / heads (2)
    EXPECT_DOUBLE_EQ(c.rope_theta, 1000000.0);
    EXPECT_DOUBLE_EQ(c.rms_norm_eps, 1e-5);
    EXPECT_FALSE(c.attention_bias);
    EXPECT_FALSE(c.qk_norm);
    EXPECT_EQ(c.torch_dtype, DType::kBF16);  // "dtype" spelling
    EXPECT_FALSE(c.use_sliding_window);
    expect_window_on_every_layer(c, 0);
}

TEST(ModelConfigMistral, SlidingWindowNumberWindowsEveryLayer) {
    json j = sample_json("tiny-mistral.config.json");
    j["sliding_window"] = 3;
    const ModelConfig c = parse_ok(j.dump());
    EXPECT_TRUE(c.use_sliding_window);
    EXPECT_EQ(c.sliding_window, 3);
    expect_window_on_every_layer(c, 3);
}

TEST(ModelConfigMistral, AbsentSlidingWindowTakesTheTransformersDefault) {
    json j = sample_json("tiny-mistral.config.json");
    j.erase("sliding_window");
    const ModelConfig c = parse_ok(j.dump());
    EXPECT_TRUE(c.use_sliding_window);
    EXPECT_EQ(c.sliding_window, 4096);
    expect_window_on_every_layer(c, 4096);
}

TEST(ModelConfigMistral, WindowKeysThatAgreeAreAccepted) {
    json j = sample_json("tiny-mistral.config.json");
    j["sliding_window"] = 4;
    j["use_sliding_window"] = true;
    j["max_window_layers"] = 0;
    j["layer_types"] = {"sliding_attention", "sliding_attention"};
    expect_window_on_every_layer(parse_ok(j.dump()), 4);
    j["sliding_window"] = nullptr;
    j["use_sliding_window"] = false;
    j["layer_types"] = {"full_attention", "full_attention"};
    expect_window_on_every_layer(parse_ok(j.dump()), 0);
}

TEST(ModelConfigMistral, MaxWindowLayersWithoutAWindowIsHarmless) {
    // No window: there is no layer the ignored key could change.
    json j = sample_json("tiny-mistral.config.json");
    j["sliding_window"] = nullptr;
    j["max_window_layers"] = 28;
    expect_window_on_every_layer(parse_ok(j.dump()), 0);
}

TEST(ModelConfigMistral, KeyValueHeadsFollowTheTransformersDefault) {
    // MistralConfig: an absent key means 8 key/value heads, null means one per attention head.
    json j = sample_json("mistral-7b-v0.1.config.json");
    j.erase("num_key_value_heads");
    EXPECT_EQ(parse_ok(j.dump()).num_key_value_heads, 8);
    j["num_key_value_heads"] = nullptr;
    EXPECT_EQ(parse_ok(j.dump()).num_key_value_heads, 32);
}

TEST(ModelConfigMistral, BadSlidingWindowValuesAreRefused) {
    json j = sample_json("tiny-mistral.config.json");
    for (const int64_t bad : {int64_t{0}, int64_t{-1}}) {
        j["sliding_window"] = bad;
        expect_error(j, ErrorCode::kInvalidArgument, {"sliding_window", std::to_string(bad)});
    }
    j["sliding_window"] = "4096";
    expect_error(j, ErrorCode::kParseError, {"sliding_window"});
    j["sliding_window"] = 4.5;
    expect_error(j, ErrorCode::kParseError, {"sliding_window"});
}

TEST(ModelConfigMistral, WindowKeysThatDisagreeWithTransformersAreRefused) {
    // transformers' Mistral ignores use_sliding_window, max_window_layers and layer_types and
    // windows every layer by sliding_window alone; a config that says otherwise is refused, not
    // run differently from transformers.
    json j = sample_json("tiny-mistral.config.json");
    j["sliding_window"] = 4;
    j["use_sliding_window"] = false;
    expect_error(j, ErrorCode::kUnsupported, {"use_sliding_window", "MistralForCausalLM"});
    j.erase("use_sliding_window");
    j["max_window_layers"] = 1;
    expect_error(j, ErrorCode::kUnsupported, {"max_window_layers", "MistralForCausalLM"});
    j.erase("max_window_layers");
    j["layer_types"] = {"full_attention", "sliding_attention"};
    expect_error(j, ErrorCode::kUnsupported, {"layer_types\"[0]"});
    j.erase("layer_types");
    j["sliding_window"] = nullptr;
    j["use_sliding_window"] = true;
    expect_error(j, ErrorCode::kUnsupported, {"use_sliding_window", "MistralForCausalLM"});
}

TEST(ModelConfigMistral, AttentionBiasIsRefused) {
    // transformers' Mistral builds q/k/v/o without bias whatever attention_bias says.
    json j = sample_json("tiny-mistral.config.json");
    j["attention_bias"] = true;
    expect_error(j, ErrorCode::kUnsupported, {"attention_bias", "MistralForCausalLM"});
    j["attention_bias"] = false;
    EXPECT_FALSE(parse_ok(j.dump()).attention_bias);
}

TEST(ModelConfigMistral, OtherRefusalsStillApply) {
    json j = sample_json("mistral-7b-v0.1.config.json");
    j["hidden_act"] = "gelu";
    expect_error(j, ErrorCode::kUnsupported, {"hidden_act"});
    j = sample_json("mistral-7b-v0.1.config.json");
    j["rope_scaling"] = {{"rope_type", "yarn"}, {"factor", 4.0}};
    expect_error(j, ErrorCode::kUnsupported, {"yarn"});
    j = sample_json("mistral-7b-v0.1.config.json");
    j["quantization_config"] = {{"quant_method", "awq"}};
    expect_error(j, ErrorCode::kUnsupported, {"quantization_config"});
    j = sample_json("mistral-7b-v0.1.config.json");
    j["num_key_value_heads"] = 7;
    expect_error(j, ErrorCode::kOutOfRange, {"num_key_value_heads"});
}

// ---- Defaults -------------------------------------------------------------------------------

TEST(ModelConfigDefaults, KvHeadsDefaultToHeadsAndHeadDimToHiddenOverHeads) {
    json j = sample_json("qwen3-0.6b.config.json");
    j.erase("num_key_value_heads");
    j.erase("head_dim");
    const ModelConfig c = parse_ok(j.dump());
    EXPECT_EQ(c.num_key_value_heads, 16);
    EXPECT_EQ(c.head_dim, 64);
}

TEST(ModelConfigDefaults, NullValuesMeanDefaults) {
    json j = sample_json("qwen3-0.6b.config.json");
    j["num_key_value_heads"] = nullptr;
    j["head_dim"] = nullptr;
    j["eos_token_id"] = nullptr;
    const ModelConfig c = parse_ok(j.dump());
    EXPECT_EQ(c.num_key_value_heads, 16);
    EXPECT_EQ(c.head_dim, 64);
    EXPECT_TRUE(c.eos_token_ids.empty());
}

TEST(ModelConfigDefaults, OptionalKeysTakeHuggingFaceDefaults) {
    json j = sample_json("qwen3-0.6b.config.json");
    for (const char* key : {"tie_word_embeddings", "rope_theta", "rms_norm_eps", "hidden_act",
                            "torch_dtype", "attention_bias", "use_sliding_window"}) {
        j.erase(key);
    }
    const ModelConfig c = parse_ok(j.dump());
    EXPECT_FALSE(c.tie_word_embeddings);
    EXPECT_DOUBLE_EQ(c.rope_theta, 10000.0);
    EXPECT_DOUBLE_EQ(c.rms_norm_eps, 1e-6);
    EXPECT_FALSE(c.torch_dtype.has_value());
    EXPECT_FALSE(c.attention_bias);
}

TEST(ModelConfigDefaults, IntegerRopeThetaIsAccepted) {
    json j = sample_json("qwen3-0.6b.config.json");
    j["rope_theta"] = 500000;
    EXPECT_DOUBLE_EQ(parse_ok(j.dump()).rope_theta, 500000.0);
}

// ---- Attention bias and QK norm ---------------------------------------------------------------

TEST(ModelConfigBias, Qwen2IgnoresAttentionBiasKey) {
    json j = sample_json("qwen2.5-0.5b-instruct.config.json");
    j["attention_bias"] = false;  // HF Qwen2 always builds q/k/v with bias
    const ModelConfig c = parse_ok(j.dump());
    EXPECT_TRUE(c.attention_bias);
    EXPECT_FALSE(c.o_proj_bias);
}

TEST(ModelConfigBias, LlamaAttentionBiasSwitchesQkvAndO) {
    json j = sample_json("llama-3.2-1b-instruct.config.json");
    j["attention_bias"] = true;
    const ModelConfig c = parse_ok(j.dump());
    EXPECT_TRUE(c.attention_bias);
    EXPECT_TRUE(c.o_proj_bias);
}

TEST(ModelConfigBias, MlpBiasIsRefused) {
    json j = sample_json("llama-3.2-1b-instruct.config.json");
    j["mlp_bias"] = true;
    expect_error(j, ErrorCode::kUnsupported, {"mlp_bias"});
}

// ---- RoPE ---------------------------------------------------------------------------------------

TEST(ModelConfigRope, DefaultRopeTypeMeansNone) {
    json j = sample_json("qwen3-0.6b.config.json");
    j["rope_scaling"] = {{"rope_type", "default"}};
    EXPECT_EQ(parse_ok(j.dump()).rope_scaling.type, RopeScalingType::kNone);
}

TEST(ModelConfigRope, OldTypeSpellingIsRead) {
    json j = sample_json("llama-3.2-1b-instruct.config.json");
    j["rope_scaling"].erase("rope_type");
    j["rope_scaling"]["type"] = "llama3";
    EXPECT_EQ(parse_ok(j.dump()).rope_scaling.type, RopeScalingType::kLlama3);
}

TEST(ModelConfigRope, RopeParametersSpellingIsRead) {
    // transformers v5 moves rope_theta and the scaling into "rope_parameters".
    json j = sample_json("llama-3.2-1b-instruct.config.json");
    json params = j["rope_scaling"];
    params["rope_theta"] = 500000.0;
    j.erase("rope_scaling");
    j.erase("rope_theta");
    j["rope_parameters"] = params;
    const ModelConfig c = parse_ok(j.dump());
    EXPECT_EQ(c.rope_scaling.type, RopeScalingType::kLlama3);
    EXPECT_DOUBLE_EQ(c.rope_theta, 500000.0);
    EXPECT_DOUBLE_EQ(c.rope_scaling.factor, 32.0);
}

TEST(ModelConfigRope, UnbuiltScalingTypesAreRefusedByName) {
    for (const char* type : {"linear", "dynamic", "yarn", "longrope", "made_up"}) {
        SCOPED_TRACE(type);
        json j = sample_json("qwen3-0.6b.config.json");
        j["rope_scaling"] = {{"rope_type", type}, {"factor", 2.0}};
        expect_error(j, ErrorCode::kUnsupported, {"rope_scaling", type, "llama3"});
    }
}

TEST(ModelConfigRope, Llama3FieldsAreChecked) {
    json j = sample_json("llama-3.2-1b-instruct.config.json");
    j["rope_scaling"].erase("low_freq_factor");
    expect_error(j, ErrorCode::kParseError, {"low_freq_factor"});

    j = sample_json("llama-3.2-1b-instruct.config.json");
    j["rope_scaling"]["factor"] = "32";
    expect_error(j, ErrorCode::kParseError, {"factor"});

    j = sample_json("llama-3.2-1b-instruct.config.json");
    j["rope_scaling"]["high_freq_factor"] = 1.0;  // equal bands divide by zero in the formula
    expect_error(j, ErrorCode::kOutOfRange, {"high_freq_factor"});
}

TEST(ModelConfigRope, PartialRotaryIsRefused) {
    json j = sample_json("qwen3-0.6b.config.json");
    j["partial_rotary_factor"] = 0.5;
    expect_error(j, ErrorCode::kUnsupported, {"partial_rotary_factor"});
}

// ---- Refusals -------------------------------------------------------------------------------

TEST(ModelConfigRefuse, UnknownArchitectureListsSupportedOnes) {
    json j = sample_json("qwen3-0.6b.config.json");
    j["architectures"] = {"T5ForConditionalGeneration"};
    expect_error(j, ErrorCode::kUnsupported,
                 {"T5ForConditionalGeneration", "Qwen3ForCausalLM", "Qwen2ForCausalLM",
                  "LlamaForCausalLM", "MistralForCausalLM"});
}

TEST(ModelConfigRefuse, MissingOrEmptyArchitectures) {
    json j = sample_json("qwen3-0.6b.config.json");
    j.erase("architectures");
    expect_error(j, ErrorCode::kParseError, {"architectures"});
    j["architectures"] = json::array();
    expect_error(j, ErrorCode::kParseError, {"architectures"});
    j["architectures"] = "Qwen3ForCausalLM";
    expect_error(j, ErrorCode::kParseError, {"architectures"});
}

TEST(ModelConfigRefuse, NonSiluActivation) {
    json j = sample_json("qwen3-0.6b.config.json");
    j["hidden_act"] = "gelu";
    expect_error(j, ErrorCode::kUnsupported, {"hidden_act", "gelu", "silu"});
}

// Sliding window (T37), the transformers rule for Qwen2 and Qwen3: with use_sliding_window, layer
// i uses the window when i >= max_window_layers. Absent keys take transformers' defaults
// (sliding_window 4096, max_window_layers 28); a null sliding_window means no window.
TEST(ModelConfigSliding, Qwen2LayersFromMaxWindowLayers) {
    json j = sample_json("tiny-qwen2.5.config.json");  // 2 layers
    j["use_sliding_window"] = true;
    j["sliding_window"] = 4;
    j["max_window_layers"] = 1;
    j.erase("layer_types");
    const ModelConfig c = parse_ok(j.dump());
    EXPECT_TRUE(c.use_sliding_window);
    EXPECT_EQ(ulie::models::attention_window(c, 0), 0);
    EXPECT_EQ(ulie::models::attention_window(c, 1), 4);
    j["layer_types"] = {"full_attention", "sliding_attention"};  // the same, spelled out
    EXPECT_EQ(ulie::models::attention_window(parse_ok(j.dump()), 1), 4);
    j["max_window_layers"] = 0;
    j["layer_types"] = {"sliding_attention", "sliding_attention"};
    const ModelConfig all = parse_ok(j.dump());
    EXPECT_EQ(ulie::models::attention_window(all, 0), 4);
    EXPECT_EQ(ulie::models::attention_window(all, 1), 4);
}

TEST(ModelConfigSliding, TransformersDefaults) {
    json j = sample_json("qwen2.5-0.5b-instruct.config.json");  // 24 layers
    j["use_sliding_window"] = true;
    j.erase("sliding_window");
    j.erase("max_window_layers");
    const ModelConfig c = parse_ok(j.dump());
    EXPECT_EQ(c.sliding_window, 4096);
    EXPECT_EQ(c.max_window_layers, 28);
    EXPECT_EQ(ulie::models::attention_window(c, 23), 0);  // 28 > 23: every layer full
    j["sliding_window"] = nullptr;  // null: transformers uses no window at all
    j["max_window_layers"] = 0;
    EXPECT_EQ(ulie::models::attention_window(parse_ok(j.dump()), 5), 0);
}

TEST(ModelConfigSliding, OffMeansFullAttention) {
    const ModelConfig c = parse_ok(sample_json("qwen2.5-0.5b-instruct.config.json").dump());
    EXPECT_FALSE(c.use_sliding_window);
    EXPECT_EQ(ulie::models::attention_window(c, 23), 0);
}

TEST(ModelConfigRefuse, BadSlidingWindow) {
    json j = sample_json("tiny-qwen2.5.config.json");
    j["use_sliding_window"] = true;
    j["max_window_layers"] = 0;
    j.erase("layer_types");
    j["sliding_window"] = 0;
    expect_error(j, ErrorCode::kInvalidArgument, {"sliding_window"});
    j["sliding_window"] = 4;
    j["max_window_layers"] = -1;
    expect_error(j, ErrorCode::kInvalidArgument, {"max_window_layers"});
}

TEST(ModelConfigRefuse, LayerTypesThatDisagreeWithTheWindowRule) {
    json j = sample_json("tiny-qwen2.5.config.json");  // use_sliding_window false
    j["layer_types"] = {"full_attention", "sliding_attention"};
    expect_error(j, ErrorCode::kUnsupported, {"layer_types\"[1]", "sliding_attention"});
    j["layer_types"] = {"full_attention", "linear_attention"};
    expect_error(j, ErrorCode::kUnsupported, {"layer_types", "linear_attention"});
    j["layer_types"] = {"full_attention"};
    expect_error(j, ErrorCode::kOutOfRange, {"layer_types"});
}

TEST(ModelConfigRefuse, SlidingWindowOnLlama) {
    json j = sample_json("tiny-llama-3.2.config.json");
    j["sliding_window"] = 4;  // transformers' Llama has no window; refuse rather than ignore
    expect_error(j, ErrorCode::kUnsupported, {"sliding_window"});
}

TEST(ModelConfigRefuse, QuantizedCheckpoint) {
    json j = sample_json("qwen3-0.6b.config.json");
    j["quantization_config"] = {{"quant_method", "gptq"}, {"bits", 4}};
    expect_error(j, ErrorCode::kUnsupported, {"quantization_config", "v0.3"});
}

TEST(ModelConfigRefuse, UnsupportedDtype) {
    json j = sample_json("qwen3-0.6b.config.json");
    j["torch_dtype"] = "float64";
    expect_error(j, ErrorCode::kUnsupported, {"torch_dtype", "float64"});
    j["torch_dtype"] = "int8";
    expect_error(j, ErrorCode::kUnsupported, {"torch_dtype"});
}

TEST(ModelConfigRefuse, MalformedJson) {
    for (const char* text : {"", "{", R"({"architectures": ["Qwen3ForCausalLM"],})", "[]", "42",
                             R"({"a": 1, "a": 2})"}) {
        SCOPED_TRACE(text);
        const auto cfg = parse_model_config(text);
        ASSERT_FALSE(cfg.ok());
        EXPECT_EQ(cfg.status().code(), ErrorCode::kParseError) << cfg.status().to_string();
    }
}

TEST(ModelConfigRefuse, OversizedText) {
    const std::string text = R"({"x": ")" + std::string(2U << 20U, 'a') + R"("})";
    const auto cfg = parse_model_config(text);
    ASSERT_FALSE(cfg.ok());
    EXPECT_EQ(cfg.status().code(), ErrorCode::kParseError);
}

TEST(ModelConfigRefuse, WrongTypesNameTheField) {
    struct Case {
        const char* key;
        json value;
    };

    const std::vector<Case> cases = {
        {"hidden_size", "1024"},    {"num_hidden_layers", 28.5},
        {"vocab_size", true},       {"rms_norm_eps", "1e-6"},
        {"tie_word_embeddings", 1}, {"eos_token_id", "x"},
        {"eos_token_id", {1, "2"}}, {"rope_scaling", 3},
        {"hidden_act", 7},          {"num_key_value_heads", json::array()},
        {"bos_token_id", 1.5},      {"use_sliding_window", "false"},
        {"layer_types", "full"},    {"torch_dtype", 16},
    };
    for (const Case& c : cases) {
        SCOPED_TRACE(std::string(c.key) + " = " + c.value.dump());
        json j = sample_json("qwen3-0.6b.config.json");
        j[c.key] = c.value;
        expect_error(j, ErrorCode::kParseError, {c.key});
    }
}

TEST(ModelConfigRefuse, MissingRequiredFieldIsNamed) {
    for (const char* key : {"vocab_size", "hidden_size", "intermediate_size", "num_hidden_layers",
                            "num_attention_heads", "max_position_embeddings"}) {
        SCOPED_TRACE(key);
        json j = sample_json("qwen3-0.6b.config.json");
        j.erase(key);
        expect_error(j, ErrorCode::kParseError, {key, "missing"});
    }
}

TEST(ModelConfigRefuse, BadSizes) {
    json j = sample_json("qwen3-0.6b.config.json");
    j["hidden_size"] = 0;
    expect_error(j, ErrorCode::kOutOfRange, {"hidden_size"});

    j = sample_json("qwen3-0.6b.config.json");
    j["num_key_value_heads"] = 3;  // 16 % 3 != 0
    expect_error(j, ErrorCode::kOutOfRange, {"num_key_value_heads"});

    j = sample_json("qwen3-0.6b.config.json");
    j.erase("head_dim");
    j["num_attention_heads"] = 24;  // 1024 % 24 != 0 and no head_dim
    j["num_key_value_heads"] = 8;
    expect_error(j, ErrorCode::kOutOfRange, {"head_dim"});

    j = sample_json("qwen3-0.6b.config.json");
    j["vocab_size"] = int64_t{1} << 40;
    expect_error(j, ErrorCode::kOutOfRange, {"vocab_size"});

    j = sample_json("qwen3-0.6b.config.json");
    j["rms_norm_eps"] = -1.0;
    expect_error(j, ErrorCode::kOutOfRange, {"rms_norm_eps"});
}

// ---- Unknown keys -----------------------------------------------------------------------------

TEST(ModelConfigUnknown, UnknownKeysAreIgnoredAndLoggedAtDebug) {
    std::string lines;
    ulie::LogOptions options;
    options.level = ulie::LogLevel::kDebug;
    options.sink = [&](std::string_view line) {
        lines += line;
    };
    ulie::global_logger().configure(options);

    json j = sample_json("qwen3-0.6b.config.json");
    j["some_future_key"] = {{"nested", 1}};
    const ModelConfig c = parse_ok(j.dump());
    ulie::global_logger().configure(ulie::LogOptions{});

    EXPECT_EQ(c.hidden_size, 1024);
    EXPECT_NE(lines.find("some_future_key"), std::string::npos) << lines;
    EXPECT_NE(lines.find("\"level\":\"debug\""), std::string::npos) << lines;
}

TEST(ModelConfigNames, EnumNames) {
    EXPECT_EQ(ulie::models::arch_family_name(ArchFamily::kLlamaLayout), "llama_layout");
    EXPECT_EQ(ulie::models::rope_scaling_type_name(RopeScalingType::kNone), "none");
    EXPECT_EQ(ulie::models::rope_scaling_type_name(RopeScalingType::kLlama3), "llama3");
    // A value outside the enum on purpose: the name function must not fail on it.
    // NOLINTNEXTLINE(clang-analyzer-optin.core.EnumCastOutOfRange)
    EXPECT_EQ(ulie::models::arch_family_name(static_cast<ArchFamily>(99)), "unknown");
}

}  // namespace
