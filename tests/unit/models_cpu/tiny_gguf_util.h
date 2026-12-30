// SPDX-License-Identifier: Apache-2.0
// tiny_gguf_util.h: writes a tiny random Qwen3 as a GGUF file and as its twin, a Hugging Face
// folder with the same values as FP32 safetensors (RFC-0009). Equal weights must give equal tokens,
// so the twin is the oracle of the GGUF tests.
//
// The GGUF names, the Q8_0 blocks and their values are written out here, not taken from src/, so a
// mistake there cannot hide. They follow llama.cpp's gguf-py/gguf/tensor_mapping.py and block_q8_0
// in ggml/src/ggml-common.h: a float16 scale d, then 32 int8 values q; the weight is q * d.
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <functional>
#include <optional>
#include <random>
#include <string>
#include <utility>
#include <vector>

#include <nlohmann/json.hpp>

#include "gguf_test_util.h"
#include "loader_test_util.h"
#include "tokenizer_test_util.h"
#include "ulie/dtype.h"

namespace ulie::models::cpu::testing {

// The text side of the tiny model: the byte-level tokenizer of the tokenizer tests (ids 0-257).
inline constexpr uint32_t kTinyVocab = 288;  // rows of the embedding table: 30 ids have no token
inline constexpr uint32_t kTinyEnd = 257;    // "<|end|>"
inline constexpr int32_t kTinyNormal = 1;    // tokenizer.ggml.token_type
inline constexpr int32_t kTinyControl = 3;
inline constexpr int32_t kTinyUnused = 5;

// The chat template of the folder, and another text for the file: the folder's is the one to use.
inline constexpr const char* kTinyTemplate =
    "{% for m in messages %}{{ m.role }}: {{ m.content }}<|end|>{% endfor %}"
    "{% if add_generation_prompt %}assistant: {% endif %}";
inline constexpr const char* kTinyFileTemplate =
    "{% for m in messages %}WRONG {{ m.content }}{% endfor %}";

// tokenizer.ggml.tokens of the tiny model: the text of every id, padded to the vocabulary size.
inline std::vector<std::string> tiny_tokens() {
    std::vector<std::string> out(kTinyVocab);
    const auto j = nlohmann::json::parse(tokenizer::testing::byte_level_tokenizer_json());
    for (const auto& [text, id] : j["model"]["vocab"].items()) {
        out.at(id.get<std::size_t>()) = text;
    }
    out.at(kTinyEnd) = "<|end|>";
    for (uint32_t i = kTinyEnd + 1; i < kTinyVocab; ++i) {
        out.at(i) = "[PAD" + std::to_string(i) + "]";
    }
    return out;
}

inline std::vector<int32_t> tiny_token_types() {
    std::vector<int32_t> out(kTinyVocab, kTinyUnused);
    for (uint32_t i = 0; i < kTinyEnd; ++i) {
        out[i] = kTinyNormal;
    }
    out[kTinyEnd] = kTinyControl;
    return out;
}

// A test changes one field and writes the files again.
struct TinyGguf {
    using Bytes = loader::testing::Bytes;
    using Builder = loader::testing::GgufBuilder;

    uint32_t layers = 2;
    uint32_t context = 2048;
    std::vector<std::string> tokens = tiny_tokens();
    std::vector<int32_t> token_types = tiny_token_types();
    std::optional<uint32_t> eos = kTinyEnd;
    std::string file_template = kTinyFileTemplate;
    std::vector<int64_t> stop_ids = {kTinyEnd};  // generation_config.json; empty: no such file
    bool changed_weight = false;                 // one weight of the file differs from the twin
    std::function<void(Builder&)> more;          // adds metadata or tensors to the file

    // The model as a GGUF v3 file: Q8_0 matrices, F32 norms.
    [[nodiscard]] Bytes gguf() const {
        Builder b;
        const std::string p = "qwen3.";
        b.kv_string("general.architecture", "qwen3");
        b.kv_u32(p + "block_count", layers);
        b.kv_u32(p + "context_length", context);
        b.kv_u32(p + "embedding_length", kHidden);
        b.kv_u32(p + "feed_forward_length", kFfn);
        b.kv_u32(p + "attention.head_count", kHeads);
        b.kv_u32(p + "attention.head_count_kv", kKvHeads);
        b.kv_f32(p + "rope.freq_base", 1000000.0F);
        b.kv_f32(p + "attention.layer_norm_rms_epsilon", 1e-6F);
        b.kv_u32(p + "attention.key_length", kHeadDim);
        b.kv_u32(p + "attention.value_length", kHeadDim);
        b.kv_string("tokenizer.ggml.model", "gpt2");
        b.kv_string("tokenizer.ggml.pre", "qwen2");
        b.kv_strings("tokenizer.ggml.tokens", tokens);
        b.kv_i32s("tokenizer.ggml.token_type", token_types);
        if (eos) {
            b.kv_u32("tokenizer.ggml.eos_token_id", *eos);
        }
        b.kv_string("tokenizer.chat_template", file_template);
        for (const Weight& w : weights()) {
            Bytes data = w.q8 ? q8_bytes(w) : f32_bytes(w);
            if (changed_weight && w.gguf == "output_norm.weight") {
                data[3] ^= std::byte{0x80};  // the sign of the first value
            }
            const uint64_t n = data.size();
            b.tensor({.name = w.gguf,
                      .ne = std::vector<uint64_t>(w.shape.rbegin(), w.shape.rend()),
                      .type = w.q8 ? 8U : 0U,
                      .nbytes = n,
                      .data = std::move(data)});
        }
        if (more) {
            more(b);
        }
        return b.build();
    }

    void write_gguf(const std::filesystem::path& file) const {
        loader::testing::write_file(file, gguf());
    }

    // The files a GGUF model takes its text from.
    void write_text_files(const std::filesystem::path& dir) const {
        std::filesystem::create_directories(dir);
        loader::testing::write_text(dir / "tokenizer.json",
                                    tokenizer::testing::byte_level_tokenizer_json());
        loader::testing::write_text(
            dir / "tokenizer_config.json",
            nlohmann::json{{"chat_template", kTinyTemplate}, {"eos_token", "<|end|>"}}.dump());
        if (!stop_ids.empty()) {
            loader::testing::write_text(dir / "generation_config.json",
                                        nlohmann::json{{"eos_token_id", stop_ids}}.dump());
        }
    }

    // The twin: config.json, model.safetensors and the text files.
    void write_twin(const std::filesystem::path& dir) const {
        write_text_files(dir);
        nlohmann::json config = {{"architectures", {"Qwen3ForCausalLM"}},
                                 {"model_type", "qwen3"},
                                 {"vocab_size", kTinyVocab},
                                 {"hidden_size", kHidden},
                                 {"intermediate_size", kFfn},
                                 {"num_hidden_layers", layers},
                                 {"num_attention_heads", kHeads},
                                 {"num_key_value_heads", kKvHeads},
                                 {"head_dim", kHeadDim},
                                 {"max_position_embeddings", context},
                                 {"rms_norm_eps", 1e-6},
                                 {"rope_theta", 1000000.0},
                                 {"attention_bias", false},
                                 {"tie_word_embeddings", true}};
        if (eos) {
            config["eos_token_id"] = *eos;
        }
        loader::testing::write_text(dir / "config.json", config.dump());
        nlohmann::json header = nlohmann::json::object();
        Bytes data;
        for (const Weight& w : weights()) {
            const std::size_t begin = data.size();
            const Bytes bytes = f32_bytes(w);
            data.insert(data.end(), bytes.begin(), bytes.end());
            header[w.hf] = {
                {"dtype", "F32"}, {"shape", w.shape}, {"data_offsets", {begin, data.size()}}};
        }
        std::string text = header.dump();
        text.resize((text.size() + 7) / 8 * 8, ' ');
        loader::testing::write_file(dir / "model.safetensors",
                                    loader::testing::st_file(text, data));
    }

private:
    static constexpr uint32_t kHidden = 64;
    static constexpr uint32_t kFfn = 128;
    static constexpr uint32_t kHeads = 4;
    static constexpr uint32_t kKvHeads = 2;
    static constexpr uint32_t kHeadDim = 32;
    static constexpr std::size_t kBlock = 32;  // values in a Q8_0 block

    // One tensor: its two names, row-major shape, and values as q * d (F32 tensors: d itself).
    struct Weight {
        std::string gguf;
        std::string hf;
        std::vector<uint64_t> shape;
        bool q8 = true;
        std::vector<uint16_t> d{};  // float16 bits: one per block, or one per value
        std::vector<int8_t> q{};
    };

    [[nodiscard]] static Weight weight(std::string gguf, std::string hf,
                                       std::vector<uint64_t> shape, uint32_t seed) {
        Weight w{.gguf = std::move(gguf), .hf = std::move(hf), .shape = std::move(shape)};
        std::size_t n = 1;
        for (const uint64_t dim : w.shape) {
            n *= static_cast<std::size_t>(dim);
        }
        w.q8 = w.shape.size() == 2;
        std::mt19937 rng(seed);
        std::uniform_int_distribution<int> value(-127, 127);
        std::uniform_int_distribution<int> scale(64, 128);
        w.d.resize(w.q8 ? n / kBlock : n);
        for (uint16_t& d : w.d) {  // matrices: about 0.002-0.004 a step; norms: 0.5-1
            d = f32_to_f16_bits(static_cast<float>(scale(rng)) / (w.q8 ? 32768.0F : 128.0F));
        }
        w.q.resize(w.q8 ? n : 0);
        for (int8_t& q : w.q) {
            q = static_cast<int8_t>(value(rng));
        }
        return w;
    }

    [[nodiscard]] std::vector<Weight> weights() const {
        std::vector<Weight> out;
        uint32_t seed = 1;
        const auto add = [&](std::string gguf, std::string hf, std::vector<uint64_t> shape) {
            out.push_back(weight(std::move(gguf), std::move(hf), std::move(shape), seed++));
        };
        constexpr uint64_t q_out = uint64_t{kHeads} * kHeadDim;
        constexpr uint64_t kv_out = uint64_t{kKvHeads} * kHeadDim;
        add("token_embd.weight", "model.embed_tokens.weight", {kTinyVocab, kHidden});
        // The rows of ids without a token are 0, so a greedy text never holds one, as in real
        // models.
        std::fill(out.back().q.begin() + std::ptrdiff_t{kTinyEnd + 1} * kHidden, out.back().q.end(),
                  int8_t{0});
        for (uint32_t i = 0; i < layers; ++i) {
            const std::string g = "blk." + std::to_string(i) + ".";
            const std::string h = "model.layers." + std::to_string(i) + ".";
            add(g + "attn_norm.weight", h + "input_layernorm.weight", {kHidden});
            add(g + "attn_q.weight", h + "self_attn.q_proj.weight", {q_out, kHidden});
            add(g + "attn_k.weight", h + "self_attn.k_proj.weight", {kv_out, kHidden});
            add(g + "attn_v.weight", h + "self_attn.v_proj.weight", {kv_out, kHidden});
            add(g + "attn_output.weight", h + "self_attn.o_proj.weight", {kHidden, q_out});
            add(g + "attn_q_norm.weight", h + "self_attn.q_norm.weight", {kHeadDim});
            add(g + "attn_k_norm.weight", h + "self_attn.k_norm.weight", {kHeadDim});
            add(g + "ffn_norm.weight", h + "post_attention_layernorm.weight", {kHidden});
            add(g + "ffn_gate.weight", h + "mlp.gate_proj.weight", {kFfn, kHidden});
            add(g + "ffn_up.weight", h + "mlp.up_proj.weight", {kFfn, kHidden});
            add(g + "ffn_down.weight", h + "mlp.down_proj.weight", {kHidden, kFfn});
        }
        add("output_norm.weight", "model.norm.weight", {kHidden});
        return out;
    }

    template <class T>
    static void put(Bytes& out, T v) {
        const Bytes b = Builder::enc(v);
        out.insert(out.end(), b.begin(), b.end());
    }

    [[nodiscard]] static Bytes q8_bytes(const Weight& w) {
        Bytes out;
        for (std::size_t i = 0; i < w.q.size(); ++i) {
            if (i % kBlock == 0) {
                put(out, w.d[i / kBlock]);
            }
            put(out, w.q[i]);
        }
        return out;
    }

    [[nodiscard]] static Bytes f32_bytes(const Weight& w) {
        Bytes out;
        if (!w.q8) {
            for (const uint16_t d : w.d) {
                put(out, f16_bits_to_f32(d));
            }
        }
        for (std::size_t i = 0; i < w.q.size(); ++i) {
            put(out, static_cast<float>(w.q[i]) * f16_bits_to_f32(w.d[i / kBlock]));
        }
        return out;
    }
};

}  // namespace ulie::models::cpu::testing
