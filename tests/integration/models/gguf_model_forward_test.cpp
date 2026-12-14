// SPDX-License-Identifier: Apache-2.0
// gguf_model_forward_test.cpp: the real Qwen3-0.6B GGUF files (Q8_0 and Q4_K_M, pinned in
// src/models/manifests) run on the CPU (T44).
//
// Per file:
// - its config equals the config of the Hugging Face safetensors model in every field the forward
//   pass reads (rms_norm_eps compared as float32, which is how GGUF stores it);
// - its vocabulary (tokenizer.ggml.tokens) equals the Hugging Face tokenizer.json's, id for id,
//   so the tokenizer can come from tokenizer.json;
// - the 8 golden prompts (the qwen3-0.6b golden manifest's input ids) are prefilled and decoded
//   greedily for the golden's number of steps, EOS ignored. The ids must equal llama.cpp's on the
//   same file (tests/golden/<file manifest>/llama_cpp_greedy.json, locked by Santhosh, D27);
//   that check is skipped while the file is absent. Agreement with the BF16 Hugging Face ids is
//   printed, not checked: quantisation may change a near tie.
// Skipped when a GGUF file or the Hugging Face snapshot is not in the cache.

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <iostream>
#include <memory>
#include <string>
#include <utility>
#include <variant>
#include <vector>

#include <gtest/gtest.h>
#include <nlohmann/json.hpp>

#include "backends/cpu/cpu_kernels.h"
#include "engine/generate/greedy_generate.h"
#include "golden_files.h"
#include "models/cpu/llama_cpu_model.h"
#include "models/gguf_model.h"
#include "ulie/gguf.h"
#include "ulie/model_config.h"
#include "ulie/status.h"
#include "ulie/tokenizer.h"

namespace {

namespace fs = std::filesystem;
using nlohmann::json;
using ulie_golden::read_json;
using ulie_golden::snapshot_dir;

const fs::path kGoldenDir = ULIE_GOLDEN_DIR;  // NOLINT(cert-err58-cpp): test constant
const fs::path kSourceDir = ULIE_SOURCE_DIR;  // NOLINT(cert-err58-cpp): test constant

struct GgufCase {
    const char* name;      // test name
    const char* manifest;  // src/models/manifests/<manifest>.json; also the golden folder
};

class RealGguf : public ::testing::TestWithParam<GgufCase> {
protected:
    void SetUp() override {
        const json m = read_json(kSourceDir / "src/models/manifests" /
                                 (std::string(GetParam().manifest) + ".json"));
        gguf_path_ = snapshot_dir(m) / m.at("files").at(0).at("path").get<std::string>();
        hf_manifest_ = read_json(kGoldenDir / "qwen3-0.6b" / "manifest.json");
        hf_dir_ = snapshot_dir(hf_manifest_);
        if (!fs::exists(gguf_path_)) {
            GTEST_SKIP() << gguf_path_ << " is not here: huggingface-cli download "
                         << m.at("repo").get<std::string>() << " "
                         << m.at("files").at(0).at("path").get<std::string>() << " --revision "
                         << m.at("revision").get<std::string>();
        }
        if (!ulie_golden::has_weights(hf_dir_)) {
            GTEST_SKIP() << hf_dir_ << " is not here (the Qwen/Qwen3-0.6B golden model)";
        }
    }

    fs::path gguf_path_;
    json hf_manifest_;
    fs::path hf_dir_;
};

TEST_P(RealGguf, ConfigEqualsTheSafetensorsConfig) {
    auto file = ulie::loader::GgufFile::open(gguf_path_);
    ASSERT_TRUE(file.ok()) << file.status().to_string();
    auto g = ulie::models::gguf_model_config(**file);
    ASSERT_TRUE(g.ok()) << g.status().to_string();
    auto h = ulie::models::load_model_config(hf_dir_);
    ASSERT_TRUE(h.ok()) << h.status().to_string();
    EXPECT_EQ(g->architecture, h->architecture);
    EXPECT_EQ(g->model_type, h->model_type);
    EXPECT_EQ(g->vocab_size, h->vocab_size);
    EXPECT_EQ(g->hidden_size, h->hidden_size);
    EXPECT_EQ(g->intermediate_size, h->intermediate_size);
    EXPECT_EQ(g->num_hidden_layers, h->num_hidden_layers);
    EXPECT_EQ(g->num_attention_heads, h->num_attention_heads);
    EXPECT_EQ(g->num_key_value_heads, h->num_key_value_heads);
    EXPECT_EQ(g->head_dim, h->head_dim);
    EXPECT_EQ(g->max_position_embeddings, h->max_position_embeddings);
    EXPECT_EQ(static_cast<float>(g->rms_norm_eps), static_cast<float>(h->rms_norm_eps));
    EXPECT_EQ(g->rope_theta, h->rope_theta);
    EXPECT_EQ(g->rope_scaling.type, h->rope_scaling.type);
    EXPECT_EQ(g->tie_word_embeddings, h->tie_word_embeddings);
    EXPECT_EQ(g->attention_bias, h->attention_bias);
    EXPECT_EQ(g->o_proj_bias, h->o_proj_bias);
    EXPECT_EQ(g->qk_norm, h->qk_norm);
    EXPECT_EQ(g->eos_token_ids, h->eos_token_ids);
}

TEST_P(RealGguf, VocabularyEqualsTokenizerJson) {
    auto file = ulie::loader::GgufFile::open(gguf_path_);
    ASSERT_TRUE(file.ok()) << file.status().to_string();
    const ulie::loader::GgufValue* v = (*file)->find_value("tokenizer.ggml.tokens");
    ASSERT_NE(v, nullptr);
    const auto* tokens = std::get_if<std::vector<std::string>>(v);
    ASSERT_NE(tokens, nullptr);
    auto tok = ulie::tokenizer::Tokenizer::open(hf_dir_ / "tokenizer.json");
    ASSERT_TRUE(tok.ok()) << tok.status().to_string();
    ASSERT_LE(static_cast<std::size_t>(tok->vocab_size()), tokens->size());
    std::size_t differ = 0;
    for (int32_t id = 0; id < tok->vocab_size(); ++id) {
        const auto name = tok->id_to_token(id);
        if (!name || *name != (*tokens)[static_cast<std::size_t>(id)]) {
            if (++differ <= 5) {
                ADD_FAILURE() << "id " << id << ": tokenizer.json \"" << name.value_or("<none>")
                              << "\", GGUF \"" << (*tokens)[static_cast<std::size_t>(id)] << "\"";
            }
        }
    }
    EXPECT_EQ(differ, 0U) << "of " << tok->vocab_size() << " ids";
}

// Each dequantised GGUF tensor is closer (sum of squared differences) to the Hugging Face tensor
// it is mapped to than to any same-shaped neighbour: the other half of a swappable pair in the
// layer, or the same tensor of the next layer. A wrong name map or layout fails this without a
// tolerance.
TEST_P(RealGguf, EachTensorIsNearestToItsHuggingFaceTensor) {
    auto gguf =
        ulie::models::cpu::LlamaCpuModel::load_gguf(gguf_path_, nullptr, ulie::cpu::cpu_kernels());
    ASSERT_TRUE(gguf.ok()) << gguf.status().to_string();
    auto hf = ulie::models::cpu::LlamaCpuModel::load(hf_dir_, nullptr);
    ASSERT_TRUE(hf.ok()) << hf.status().to_string();
    const auto& c = gguf->config();
    const auto layer = [](int64_t i, const char* suffix) {
        return "model.layers." + std::to_string(i) + "." + suffix;
    };
    const auto numel = [&c](const std::string& name) -> std::size_t {
        const auto hidden = static_cast<std::size_t>(c.hidden_size);
        const auto kv = static_cast<std::size_t>(c.num_key_value_heads * c.head_dim);
        const auto mlp = static_cast<std::size_t>(c.intermediate_size);
        if (name.find("q_norm") != std::string::npos || name.find("k_norm") != std::string::npos) {
            return static_cast<std::size_t>(c.head_dim);
        }
        if (name.ends_with("layernorm.weight")) {
            return hidden;
        }
        if (name.find("k_proj") != std::string::npos || name.find("v_proj") != std::string::npos) {
            return kv * hidden;
        }
        return mlp * hidden;  // gate_proj, up_proj
    };
    const auto sse = [](const float* a, const float* b, std::size_t n) {
        double s = 0;
        for (std::size_t i = 0; i < n; ++i) {
            const double d = static_cast<double>(a[i]) - static_cast<double>(b[i]);
            s += d * d;
        }
        return s;
    };
    const std::vector<std::pair<const char*, const char*>> pairs = {
        {"mlp.gate_proj.weight", "mlp.up_proj.weight"},
        {"self_attn.k_proj.weight", "self_attn.v_proj.weight"},
        {"self_attn.q_norm.weight", "self_attn.k_norm.weight"},
        {"input_layernorm.weight", "post_attention_layernorm.weight"},
    };
    std::size_t checked = 0;
    for (int64_t i = 0; i + 1 < c.num_hidden_layers; ++i) {
        for (const auto& [a, b] : pairs) {
            for (const auto& [self, other] : {std::pair{a, b}, std::pair{b, a}}) {
                const std::string name = layer(i, self);
                const std::size_t n = numel(name);
                const float* g = gguf->weights().find(name);
                ASSERT_NE(g, nullptr) << name;
                const double own = sse(g, hf->weights().find(name), n);
                const double swapped = sse(g, hf->weights().find(layer(i, other)), n);
                const double next = sse(g, hf->weights().find(layer(i + 1, self)), n);
                EXPECT_LT(own, swapped) << name << " is nearer to " << layer(i, other);
                EXPECT_LT(own, next) << name << " is nearer to " << layer(i + 1, self);
                ++checked;
            }
        }
    }
    std::cout << "[gguf] " << GetParam().name << ": " << checked
              << " tensors nearest to their own Hugging Face tensor\n";
}

TEST_P(RealGguf, GreedyIdsEqualLlamaCpp) {
    auto model =
        ulie::models::cpu::LlamaCpuModel::load_gguf(gguf_path_, nullptr, ulie::cpu::cpu_kernels());
    ASSERT_TRUE(model.ok()) << model.status().to_string();
    const fs::path ref_path = kGoldenDir / GetParam().manifest / "llama_cpp_greedy.json";
    json ref;
    if (fs::exists(ref_path)) {
        ref = read_json(ref_path);
    }
    std::size_t same_as_hf = 0;
    std::size_t total = 0;
    for (const json& p : hf_manifest_.at("prompts")) {
        const std::string id = p.at("id").get<std::string>();
        SCOPED_TRACE("prompt " + id);
        const auto input = p.at("input_ids").get<std::vector<int32_t>>();
        const auto hf_ids = p.at("generated_ids").get<std::vector<int32_t>>();
        ulie::engine::GreedyOptions options;
        options.max_new_tokens = hf_ids.size();
        bool finite = true;
        auto result = ulie::engine::greedy_generate(*model, input, options,
                                                    [&](const ulie::engine::GreedyStep& s) {
                                                        for (const float x : s.logits) {
                                                            finite = finite && std::isfinite(x);
                                                        }
                                                        return ulie::Status{};
                                                    });
        ASSERT_TRUE(result.ok()) << result.status().to_string();
        EXPECT_TRUE(finite) << "a logit is not finite";
        std::size_t prefix = 0;
        while (prefix < hf_ids.size() && result->tokens[prefix] == hf_ids[prefix]) {
            ++prefix;
        }
        same_as_hf += prefix == hf_ids.size() ? 1U : 0U;
        ++total;
        std::cout << "[gguf] " << GetParam().name << " " << id << ": first " << prefix << " of "
                  << hf_ids.size() << " ids equal the BF16 Hugging Face ids\n";
        if (!ref.is_null()) {
            const json* want = nullptr;
            for (const json& r : ref.at("prompts")) {
                if (r.at("id") == id) {
                    want = &r;
                }
            }
            ASSERT_NE(want, nullptr) << "no llama.cpp ids for this prompt";
            EXPECT_EQ(result->tokens, want->at("generated_ids").get<std::vector<int32_t>>())
                << "greedy ids differ from llama.cpp";
        }
    }
    std::cout << "[gguf] " << GetParam().name << ": " << same_as_hf << " of " << total
              << " prompts give exactly the BF16 Hugging Face ids\n";
    if (ref.is_null()) {
        GTEST_SKIP() << ref_path << " is absent: the llama.cpp reference ids are not locked yet";
    }
}

INSTANTIATE_TEST_SUITE_P(Qwen3, RealGguf,
                         ::testing::Values(GgufCase{"Q8_0", "qwen3-0.6b-q8_0-gguf"},
                                           GgufCase{"Q4_K_M", "qwen3-0.6b-q4_k_m-gguf"}),
                         [](const ::testing::TestParamInfo<GgufCase>& p) {
                             return std::string(p.param.name);
                         });

}  // namespace
