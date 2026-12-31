// SPDX-License-Identifier: Apache-2.0
// int4_model_test.cpp: whole INT4 checkpoints on the CPU: a tiny model packed as GPTQ or AWQ gives
// the same logits and tokens as its FP32 twin, also with the zero biases that AutoGPTQ adds, and
// broken checkpoints are refused (T46).

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

#include <gtest/gtest.h>
#include <nlohmann/json.hpp>

#include "backends/cpu/cpu_features.h"
#include "backends/cpu/cpu_kernels.h"
#include "engine/generate/greedy_generate.h"
#include "int4_test_util.h"
#include "loader_test_util.h"
#include "models/cpu/llama_cpu_model.h"
#include "models/cpu/open_model.h"
#include "models/int4_checkpoint.h"
#include "models/model_files.h"
#include "tiny_model_util.h"
#include "ulie/dtype.h"
#include "ulie/loader.h"
#include "ulie/log.h"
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

// The same sizes as Qwen2, which has a bias on q, k and v, and heads of hidden / heads = 4.
json qwen2_config() {
    json c = base_config();
    c["architectures"] = {"Qwen2ForCausalLM"};
    c["model_type"] = "qwen2";
    c.erase("head_dim");
    return c;
}

enum class Kind : uint8_t { kFloat, kGptq, kGptqActOrder, kGptqV2, kAwq };

json config_for(Kind kind, json c = base_config()) {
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
std::vector<StTensor> tensors_for(Kind kind, bool act_order, const json& base = base_config()) {
    const auto config = ulie::models::parse_model_config(base.dump());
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
    std::size_t weight_bytes = 0;
};

Output run(const json& config, const std::vector<StTensor>& tensors,
           ulie::Logger* logger = nullptr) {
    const TempDir dir;
    write_checkpoint(dir, config, tensors);
    const auto model = LlamaCpuModel::load(dir.path(), logger);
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
    out.weight_bytes = model->weights().bytes();
    return out;
}

Output run(Kind kind, bool act_order) {
    return run(config_for(kind), tensors_for(kind, act_order));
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

// generate, serve, bench and selftest open every model this way (RFC-0009).
TEST(Int4Model, TheCommandsOpenAndLoadIt) {
    const TempDir dir;
    const ulie::cpu::CpuKernels kernels = ulie::cpu::select_cpu_kernels(
        ulie::cpu::detect_cpu_features(), ulie::cpu::CpuKernelOptions{.logger = nullptr});
    for (const Kind kind : {Kind::kGptq, Kind::kAwq}) {
        write_checkpoint(dir, config_for(kind), tensors_for(kind, false));
        const auto files = ulie::models::find_model_files(dir.path(), {});
        ASSERT_TRUE(files.ok()) << files.status().to_string();
        const auto open = ulie::models::cpu::open_model(*files);
        ASSERT_TRUE(open.ok()) << open.status().to_string();
        EXPECT_TRUE(open->int4);
        const auto model = ulie::models::cpu::load_model(*open, {}, kernels, nullptr);
        EXPECT_TRUE(model.ok()) << model.status().to_string();
    }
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

// AutoGPTQ up to 0.7.1 writes a bias for every packed projection, also where the model has none.
// These are the ones that `tensors` lacks: zeros of both signs, in all three float types.
std::vector<StTensor> missing_biases(const std::vector<StTensor>& tensors) {
    std::vector<StTensor> out;
    for (const StTensor& t : tensors) {
        if (!t.name.ends_with(".scales")) {  // [groups, outputs] in every format
            continue;
        }
        const std::string name = t.name.substr(0, t.name.size() - 6) + "bias";
        if (std::ranges::any_of(tensors, [&](const StTensor& x) { return x.name == name; })) {
            continue;
        }
        std::vector<float> zeros(static_cast<std::size_t>(t.shape[1]));
        zeros.at(0) = -0.0F;
        const std::size_t type = out.size() % 3;
        out.push_back(type == 0 ? f32(name, {t.shape[1]}, zeros) : f16(name, {t.shape[1]}, zeros));
        if (type == 1) {
            out.back().dtype = "BF16";  // 0 and -0 have the same bits in both
        }
    }
    return out;
}

std::vector<StTensor> joined(std::vector<StTensor> a, const std::vector<StTensor>& b) {
    a.insert(a.end(), b.begin(), b.end());
    return a;
}

// The number of biases in each log line that says some were ignored.
struct IgnoredBiases {
    std::vector<int64_t> lines;
    ulie::Logger logger{ulie::LogOptions{.level = ulie::LogLevel::kInfo,
                                         .format = ulie::LogFormat::kJson,
                                         .sink = [this](auto text) {
                                             const json line = json::parse(text);
                                             if (line.at("msg") == "zero bias tensors ignored") {
                                                 lines.push_back(line.at("tensors").get<int64_t>());
                                             }
                                         }}};
};

TEST(Int4Model, ZeroBiasesThatTheModelDoesNotHaveAreIgnored) {
    struct Case {
        json base;
        std::size_t ignored;
    };

    // Qwen3 has no bias on its 2 x 7 projections. Qwen2 keeps its own on q, k and v.
    for (const Case& c : {Case{base_config(), 14}, Case{qwen2_config(), 8}}) {
        for (const Kind kind : {Kind::kGptq, Kind::kGptqV2, Kind::kAwq}) {
            SCOPED_TRACE(c.base.at("model_type").get<std::string>() + " " +
                         std::to_string(static_cast<int>(kind)));
            const json config = config_for(kind, c.base);
            const std::vector<StTensor> tensors = tensors_for(kind, false, c.base);
            const std::vector<StTensor> zeros = missing_biases(tensors);
            ASSERT_EQ(zeros.size(), c.ignored);
            IgnoredBiases log;
            const Output want = run(config, tensors, &log.logger);
            ASSERT_EQ(want.tokens.size(), 12U);
            EXPECT_TRUE(log.lines.empty());
            const Output got = run(config, joined(tensors, zeros), &log.logger);
            EXPECT_EQ(log.lines, std::vector<int64_t>{static_cast<int64_t>(c.ignored)});
            EXPECT_EQ(got.tokens, want.tokens);
            EXPECT_EQ(got.logits, want.logits);
            EXPECT_EQ(got.weight_bytes, want.weight_bytes);
        }
    }
}

TEST(Int4Model, RefusesAnyOtherBiasThatTheModelDoesNotHave) {
    const json config = config_for(Kind::kGptq);
    const std::vector<StTensor> tensors = tensors_for(Kind::kGptq, false);
    const std::string name = "model.layers.1.mlp.up_proj.bias";  // 24 outputs
    std::vector<StTensor> others = missing_biases(tensors);
    ASSERT_EQ(std::erase_if(others, [&](const StTensor& t) { return t.name == name; }), 1U);
    const auto expect_refused = [&](const StTensor& bias, const std::string& why) {
        expect_load_error(config, joined(tensors, joined(others, {bias})),
                          ErrorCode::kInvalidArgument, {"1 problem\n", name + why});
    };
    const auto with = [](std::size_t at, float value) {
        std::vector<float> v(24);
        v[at] = value;
        return v;
    };
    // The smallest numbers of each type, a large one, and one that is not a number.
    expect_refused(f16(name, {24}, with(5, 0x1p-24F)), ": value 5 is not 0");
    expect_refused(f32(name, {24}, with(23, -0x1p-149F)), ": value 23 is not 0");
    expect_refused(f32(name, {24}, with(0, 2.0F)), ": value 0 is not 0");
    StTensor bias = f16(name, {24}, with(1, std::numeric_limits<float>::quiet_NaN()));
    expect_refused(bias, ": value 1 is not 0");
    bias.dtype = "BF16";
    expect_refused(bias, ": value 1 is not 0");
    // Zeros, but not a bias of this projection.
    expect_refused(f16(name, {16}, std::vector<float>(16)), ": shape [16], expected [24]");
    expect_refused(f16(name, {24, 1}, std::vector<float>(24)), ": shape [24, 1], expected [24]");
    expect_refused(i32(name, {24}, std::vector<uint32_t>(24)), ": i32, expected f32, f16 or bf16");
}

// The memory plan knows a checkpoint by its config and this layout, so it does not count them.
TEST(Int4Model, ZeroBiasesAreNotInTheLayout) {
    const TempDir dir;
    const std::vector<StTensor> tensors = tensors_for(Kind::kGptq, false);
    write_checkpoint(dir, config_for(Kind::kGptq), joined(tensors, missing_biases(tensors)));
    const auto source = ulie::loader::WeightSource::open_safetensors(dir.path());
    ASSERT_TRUE(source.ok()) << source.status().to_string();
    const auto c = ulie::models::load_checkpoint_config(dir.path());
    ASSERT_TRUE(c.ok()) << c.status().to_string();
    ASSERT_TRUE(c->int4.has_value());
    EXPECT_TRUE(ulie::models::int4_layout(c->model, *c->int4, **source).floats.empty());
}

// Only a packed projection may have one: nothing writes the others.
TEST(Int4Model, RefusesAZeroBiasOfAnythingElse) {
    for (const std::string name :
         {"model.layers.1.mlp.up_proj.bias", "lm_head.bias", "model.layers.0.mlp.bias"}) {
        expect_load_error(config_for(Kind::kAwq),
                          joined(tensors_with_float("model.layers.1.mlp.up_proj"),
                                 {f16(name, {24}, std::vector<float>(24))}),
                          ErrorCode::kInvalidArgument, {"1 problem\n", "unexpected", name});
    }
    expect_load_error(
        config_for(Kind::kFloat),
        joined(tensors_for(Kind::kFloat, false),
               {f16("model.layers.1.mlp.up_proj.bias", {24}, std::vector<float>(24))}),
        ErrorCode::kInvalidArgument, {"1 problem\n", "unexpected"});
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
