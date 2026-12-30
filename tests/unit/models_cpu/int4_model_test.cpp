// SPDX-License-Identifier: Apache-2.0
// int4_model_test.cpp: whole INT4 checkpoints on the CPU: a tiny model packed as GPTQ or AWQ gives
// the same logits and tokens as its FP32 twin, and broken checkpoints are refused (T46).

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

#include <gtest/gtest.h>
#include <nlohmann/json.hpp>

#include "engine/generate/greedy_generate.h"
#include "int4_test_util.h"
#include "loader_test_util.h"
#include "models/cpu/llama_cpu_model.h"
#include "models/int4_checkpoint.h"
#include "tiny_model_util.h"
#include "ulie/loader.h"
#include "ulie/model_config.h"
#include "ulie/model_weights.h"
#include "ulie/status.h"

namespace {

using nlohmann::json;
using ulie::ErrorCode;
using ulie::loader::testing::TempDir;
using ulie::loader::testing::write_text;
using ulie::models::cpu::LlamaCpuModel;
using ulie::models::testing::awq_tensors;
using ulie::models::testing::f16;
using ulie::models::testing::f32;
using ulie::models::testing::gptq_tensors;
using ulie::models::testing::i32;
using ulie::models::testing::PlainInt4;
using ulie::models::testing::random_int4;
using ulie::models::testing::StTensor;
using ulie::models::testing::write_st;

// vocab 48, hidden 16, 2 layers, 4 heads of 8 over 2 KV heads, MLP 24, QK-norm (Qwen3).
json base_config() {
    return json::parse(R"({
      "architectures": ["Qwen3ForCausalLM"], "model_type": "qwen3",
      "vocab_size": 48, "hidden_size": 16, "intermediate_size": 24, "num_hidden_layers": 2,
      "num_attention_heads": 4, "num_key_value_heads": 2, "head_dim": 8,
      "max_position_embeddings": 64, "rms_norm_eps": 1e-6, "rope_theta": 10000.0,
      "tie_word_embeddings": false, "torch_dtype": "float16", "eos_token_id": 2})");
}

enum class Kind : uint8_t { kFloat, kGptq, kGptqActOrder, kGptqV2, kAwq };

json config_for(Kind kind) {
    json c = base_config();
    if (kind == Kind::kAwq) {
        c["quantization_config"] = {{"quant_method", "awq"},
                                    {"version", "gemm"},
                                    {"bits", 4},
                                    {"group_size", 8},
                                    {"zero_point", true}};
    } else if (kind != Kind::kFloat) {
        c["quantization_config"] = {{"quant_method", "gptq"},
                                    {"bits", 4},
                                    {"group_size", 8},
                                    {"sym", false},
                                    {"desc_act", kind == Kind::kGptqActOrder}};
        if (kind == Kind::kGptqV2) {
            c["quantization_config"]["checkpoint_format"] = "gptq_v2";
        }
    }
    return c;
}

// The same random model in the given form: every projection from the same codes, everything else
// from the same floats. `act_order` picks the column groups, so a float twin exists for both.
std::vector<StTensor> tensors_for(Kind kind, bool act_order) {
    const auto config = ulie::models::parse_model_config(base_config().dump());
    EXPECT_TRUE(config.ok()) << config.status().to_string();
    std::vector<StTensor> out;
    uint32_t seed = 1;
    for (const auto& t : ulie::models::expected_weights(*config)) {
        ++seed;
        if (!t.name.ends_with("_proj.weight")) {
            std::size_t n = 1;
            for (const int64_t d : t.shape) {
                n *= static_cast<std::size_t>(d);
            }
            out.push_back(f16(t.name, t.shape, ulie::models::cpu::testing::values(n, seed)));
            continue;
        }
        const PlainInt4 p =
            random_int4(static_cast<std::size_t>(t.shape[0]), static_cast<std::size_t>(t.shape[1]),
                        8, seed, 1, act_order);
        const std::string module = t.name.substr(0, t.name.size() - 7);
        std::vector<StTensor> packed;
        if (kind == Kind::kFloat) {
            packed = {f32(t.name, t.shape, p.weight())};
        } else if (kind == Kind::kAwq) {
            packed = awq_tensors(module, p);
        } else {
            packed = gptq_tensors(module, p, kind == Kind::kGptqV2 ? 0 : 1);
        }
        out.insert(out.end(), packed.begin(), packed.end());
    }
    return out;
}

void write_checkpoint(const TempDir& dir, const json& config, const std::vector<StTensor>& t) {
    write_text(dir / "config.json", config.dump());
    write_st(dir / "model.safetensors", t);
}

struct Output {
    std::vector<int32_t> tokens;
    std::vector<float> logits;  // of every step
};

Output run(Kind kind, bool act_order) {
    const TempDir dir;
    write_checkpoint(dir, config_for(kind), tensors_for(kind, act_order));
    const auto model = LlamaCpuModel::load(dir.path(), nullptr);
    if (!model.ok()) {
        ADD_FAILURE() << model.status().to_string();
        return {};
    }
    Output out;
    const std::vector<int32_t> prompt = {5, 17, 3, 40, 9};
    ulie::engine::GreedyOptions options;
    options.max_new_tokens = 12;
    const auto result = ulie::engine::greedy_generate(
        *model, prompt, options, [&](const ulie::engine::GreedyStep& s) {
            out.logits.insert(out.logits.end(), s.logits.begin(), s.logits.end());
            return ulie::Status{};
        });
    EXPECT_TRUE(result.ok()) << result.status().to_string();
    if (result.ok()) {
        out.tokens = result->tokens;
    }
    return out;
}

TEST(Int4Model, EveryFormatEqualsItsFloatTwin) {
    const Output natural = run(Kind::kFloat, false);
    const Output reordered = run(Kind::kFloat, true);
    ASSERT_EQ(natural.tokens.size(), 12U);
    EXPECT_NE(natural.logits, reordered.logits);  // the group index matters
    for (const Kind kind : {Kind::kGptq, Kind::kGptqV2, Kind::kAwq}) {
        SCOPED_TRACE(static_cast<int>(kind));
        const Output got = run(kind, false);
        EXPECT_EQ(got.tokens, natural.tokens);
        EXPECT_EQ(got.logits, natural.logits);
    }
    const Output got = run(Kind::kGptqActOrder, true);
    EXPECT_EQ(got.tokens, reordered.tokens);
    EXPECT_EQ(got.logits, reordered.logits);
}

// Tools leave chosen layers unquantised: those are plain float weights under the usual name.
std::vector<StTensor> tensors_with_float(const std::string& module) {
    std::vector<StTensor> t = tensors_for(Kind::kAwq, false);
    std::erase_if(t, [&](const StTensor& x) { return x.name.starts_with(module); });
    for (const StTensor& x : tensors_for(Kind::kFloat, false)) {
        if (x.name == module + ".weight") {
            t.push_back(x);
        }
    }
    return t;
}

TEST(Int4Model, AProjectionMayStayFloat) {
    const TempDir dir;
    write_checkpoint(dir, config_for(Kind::kAwq), tensors_with_float("model.layers.1.mlp.up_proj"));
    const auto model = LlamaCpuModel::load(dir.path(), nullptr);
    EXPECT_TRUE(model.ok()) << model.status().to_string();
}

// What the memory plan has to know before the weights are read.
TEST(Int4Model, TheLayoutNamesTheProjectionsLeftAsFloats) {
    const TempDir dir;
    write_checkpoint(dir, config_for(Kind::kAwq), tensors_with_float("model.layers.1.mlp.up_proj"));
    const auto source = ulie::loader::WeightSource::open_safetensors(dir.path());
    ASSERT_TRUE(source.ok()) << source.status().to_string();
    auto c = ulie::models::load_checkpoint_config(dir.path());
    ASSERT_TRUE(c.ok()) << c.status().to_string();
    ASSERT_TRUE(c->int4.has_value());
    const auto layout = ulie::models::int4_layout(c->model, *c->int4, **source);
    EXPECT_EQ(layout.group_size, 8U);
    EXPECT_FALSE(layout.symmetric);
    EXPECT_EQ(layout.floats, std::vector<std::string>{"model.layers.1.mlp.up_proj.weight"});
    c->int4->group_size = 0;  // the whole row
    c->int4->symmetric = true;
    const auto rows = ulie::models::int4_layout(c->model, *c->int4, **source);
    EXPECT_EQ(rows.group_size, 0U);
    EXPECT_TRUE(rows.symmetric);
}

void expect_load_error(const json& config, const std::vector<StTensor>& t, ErrorCode code,
                       const std::vector<std::string>& needles) {
    const TempDir dir;
    write_checkpoint(dir, config, t);
    const auto model = LlamaCpuModel::load(dir.path(), nullptr);
    ASSERT_FALSE(model.ok()) << "accepted";
    EXPECT_EQ(model.status().code(), code) << model.status().to_string();
    for (const std::string& n : needles) {
        EXPECT_NE(model.status().message().find(n), std::string_view::npos)
            << "missing \"" << n << "\" in: " << model.status().to_string();
    }
}

TEST(Int4Model, ListsEveryTensorProblemAtOnce) {
    std::vector<StTensor> t = tensors_for(Kind::kGptq, false);
    std::erase_if(t, [](const StTensor& x) {
        return x.name == "model.layers.0.mlp.up_proj.scales" ||
               x.name.starts_with("model.layers.1.mlp.up_proj.");
    });
    for (StTensor& x : t) {
        if (x.name == "model.layers.0.self_attn.q_proj.qzeros") {
            x.shape = {4, 2};  // the file has [2, 4]
        }
    }
    // Both forms of one weight, and a tensor of a quantised head.
    t.push_back(f16("model.layers.0.mlp.down_proj.weight", {16, 24}, std::vector<float>(384)));
    t.push_back(i32("lm_head.qweight", {2, 48}, std::vector<uint32_t>(96)));
    expect_load_error(config_for(Kind::kGptq), t, ErrorCode::kInvalidArgument,
                      {"model.layers.0.mlp.up_proj.scales", "model.layers.1.mlp.up_proj.qweight",
                       "model.layers.0.self_attn.q_proj.qzeros: shape [4, 2], expected [2, 4]",
                       "model.layers.0.mlp.down_proj.qweight", "lm_head.qweight", "unexpected"});
}

TEST(Int4Model, RefusesConfigAndTensorsThatDisagree) {
    const auto gptq = tensors_for(Kind::kGptq, false);
    expect_load_error(config_for(Kind::kAwq), gptq, ErrorCode::kInvalidArgument, {"qweight"});
    expect_load_error(config_for(Kind::kFloat), gptq, ErrorCode::kInvalidArgument,
                      {"missing", "q_proj.weight"});
    json c = config_for(Kind::kGptq);
    c["quantization_config"]["group_size"] = 16;
    expect_load_error(c, gptq, ErrorCode::kInvalidArgument, {"qzeros"});
    c["quantization_config"]["bits"] = 8;
    expect_load_error(c, gptq, ErrorCode::kUnsupported, {"config.json", "bits", "8"});
}

TEST(Int4Model, OnlyTheInt4ReaderAcceptsAQuantizationConfig) {
    const std::string text = config_for(Kind::kGptq).dump();
    const auto plain = ulie::models::parse_model_config(text);
    ASSERT_FALSE(plain.ok());
    EXPECT_EQ(plain.status().code(), ErrorCode::kUnsupported);
    const auto c = ulie::models::parse_checkpoint_config(text);
    ASSERT_TRUE(c.ok()) << c.status().to_string();
    ASSERT_TRUE(c->int4.has_value());
    EXPECT_EQ(c->int4->group_size, 8);
    EXPECT_EQ(c->model.hidden_size, 16);
    const auto f = ulie::models::parse_checkpoint_config(base_config().dump());
    ASSERT_TRUE(f.ok()) << f.status().to_string();
    EXPECT_FALSE(f->int4.has_value());
}

}  // namespace
