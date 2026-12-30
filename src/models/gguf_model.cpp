// SPDX-License-Identifier: Apache-2.0
// gguf_model.cpp: GGUF metadata -> config.json -> parse_model_config, and the tensor-name map.

#include "gguf_model.h"

#include <algorithm>
#include <array>
#include <cstdint>
#include <map>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include <nlohmann/json.hpp>

#include "ulie/gguf.h"
#include "ulie/model_config.h"
#include "ulie/printable.h"
#include "ulie/status.h"

namespace ulie::models {

namespace {

// A GGUF architecture ULIE can run, and the Hugging Face names of the same model.
struct GgufArch {
    std::string_view gguf;          // general.architecture
    std::string_view architecture;  // config.json "architectures"[0]
    std::string_view model_type;    // config.json "model_type"
};

constexpr std::array<GgufArch, 1> kArchs{{
    {.gguf = "qwen3", .architecture = "Qwen3ForCausalLM", .model_type = "qwen3"},
}};

// Every key ULIE reads of an architecture, after "<arch>.".
constexpr std::array<std::string_view, 10> kArchKeys = {
    "block_count",          "context_length",         "embedding_length",
    "feed_forward_length",  "attention.head_count",   "attention.head_count_kv",
    "attention.key_length", "attention.value_length", "attention.layer_norm_rms_epsilon",
    "rope.freq_base",
};

// A missing key is kInvalidArgument (the file is not a usable model), not kNotFound.
Status key_error(const Status& s, std::string_view key) {
    return Status::invalid_argument("GGUF key " + std::string(key) + ": " +
                                    std::string(s.message()));
}

Result<uint64_t> need_uint(const loader::GgufFile& f, const std::string& key) {
    Result<uint64_t> v = f.get_uint(key);
    if (!v.ok()) {
        return key_error(v.status(), key);
    }
    return v;
}

Result<double> need_float(const loader::GgufFile& f, const std::string& key) {
    Result<double> v = f.get_float(key);
    if (!v.ok()) {
        return key_error(v.status(), key);
    }
    return v;
}

// The ids that end a text according to the file, each once, in the order eos, eot, eom.
Status copy_stop_ids(const loader::GgufFile& f, nlohmann::json& out) {
    std::vector<uint64_t> ids;
    for (const char* name : {"eos", "eot", "eom"}) {
        const std::string key = std::string("tokenizer.ggml.") + name + "_token_id";
        if (f.find_value(key) == nullptr) {
            continue;
        }
        ULIE_ASSIGN_OR_RETURN(const uint64_t id, need_uint(f, key));
        if (std::ranges::find(ids, id) == ids.end()) {
            ids.push_back(id);
        }
    }
    if (!ids.empty()) {
        out["eos_token_id"] = ids;
    }
    return {};
}

// Copies an optional unsigned key into the JSON; an absent key is fine, a mistyped one is not.
Status copy_optional_uint(const loader::GgufFile& f, std::string_view key, nlohmann::json& out,
                          const char* field) {
    if (f.find_value(key) == nullptr) {
        return {};
    }
    Result<uint64_t> v = f.get_uint(key);
    if (!v.ok()) {
        return key_error(v.status(), key);
    }
    out[field] = *v;
    return {};
}

// Another key of the architecture stops the load (FR-M22): it can change the maths, as a sliding
// window or RoPE scaling does, and the text would be wrong without an error.
Status check_arch_keys(const loader::GgufFile& f, std::string_view arch) {
    for (const loader::GgufMetadata& m : f.metadata()) {
        const std::string_view key = m.key;
        if (!key.starts_with(arch) || !key.substr(arch.size()).starts_with('.') ||
            std::ranges::find(kArchKeys, key.substr(arch.size() + 1)) != kArchKeys.end()) {
            continue;
        }
        std::string known;
        for (const std::string_view k : kArchKeys) {
            known += (known.empty() ? "" : ", ") + std::string(k);
        }
        return Status::unsupported("GGUF key " + printable(key) +
                                   " is not supported, and without it the output could be wrong; "
                                   "supported " +
                                   std::string(arch) + " keys: " + known);
    }
    return {};
}

// llama.cpp's llama-gguf-split writes split.count into every part; 0 and 1 mean a whole model.
Status check_not_split(const loader::GgufFile& f) {
    constexpr const char* kKey = "split.count";
    if (f.find_value(kKey) == nullptr) {
        return {};
    }
    ULIE_ASSIGN_OR_RETURN(const uint64_t parts, need_uint(f, kKey));
    if (parts > 1) {
        return Status::unsupported("GGUF key split.count is " + std::to_string(parts) +
                                   ": this file is one part of a model, which is not supported; "
                                   "join the parts with llama.cpp's llama-gguf-split --merge");
    }
    return {};
}

struct NamePair {
    std::string_view hf;
    std::string_view gguf;
};

// Per-layer names, after "model.layers.{i}." and "blk.{i}.".
constexpr std::array<NamePair, 15> kLayerNames{{
    {.hf = "input_layernorm.weight", .gguf = "attn_norm.weight"},
    {.hf = "self_attn.q_proj.weight", .gguf = "attn_q.weight"},
    {.hf = "self_attn.k_proj.weight", .gguf = "attn_k.weight"},
    {.hf = "self_attn.v_proj.weight", .gguf = "attn_v.weight"},
    {.hf = "self_attn.o_proj.weight", .gguf = "attn_output.weight"},
    {.hf = "self_attn.q_proj.bias", .gguf = "attn_q.bias"},
    {.hf = "self_attn.k_proj.bias", .gguf = "attn_k.bias"},
    {.hf = "self_attn.v_proj.bias", .gguf = "attn_v.bias"},
    {.hf = "self_attn.o_proj.bias", .gguf = "attn_output.bias"},
    {.hf = "self_attn.q_norm.weight", .gguf = "attn_q_norm.weight"},
    {.hf = "self_attn.k_norm.weight", .gguf = "attn_k_norm.weight"},
    {.hf = "post_attention_layernorm.weight", .gguf = "ffn_norm.weight"},
    {.hf = "mlp.gate_proj.weight", .gguf = "ffn_gate.weight"},
    {.hf = "mlp.up_proj.weight", .gguf = "ffn_up.weight"},
    {.hf = "mlp.down_proj.weight", .gguf = "ffn_down.weight"},
}};

constexpr std::array<NamePair, 3> kModelNames{{
    {.hf = "model.embed_tokens.weight", .gguf = "token_embd.weight"},
    {.hf = "model.norm.weight", .gguf = "output_norm.weight"},
    {.hf = "lm_head.weight", .gguf = "output.weight"},
}};

}  // namespace

std::vector<std::pair<std::string, int64_t>> count_tensor_types(const loader::GgufFile& file) {
    std::map<uint32_t, int64_t> counts;
    for (const loader::GgufTensorInfo& t : file.tensors()) {
        ++counts[static_cast<uint32_t>(t.type)];
    }
    std::vector<std::pair<std::string, int64_t>> out;
    for (const auto& [type, tensors] : counts) {
        out.emplace_back(loader::ggml_type_name(type), tensors);
    }
    return out;
}

Result<ModelConfig> gguf_model_config(const loader::GgufFile& file) {
    if (file.version() != 3) {
        return Status::unsupported("GGUF version " + std::to_string(file.version()) +
                                   " is not supported for a model, only version 3 is; convert the "
                                   "model again with a newer llama.cpp");
    }
    Result<std::string> arch_name = file.get_string("general.architecture");
    if (!arch_name.ok()) {
        return key_error(arch_name.status(), "general.architecture");
    }
    const GgufArch* arch = nullptr;
    for (const GgufArch& a : kArchs) {
        if (a.gguf == *arch_name) {
            arch = &a;
        }
    }
    if (arch == nullptr) {
        return Status::unsupported("GGUF architecture \"" + printable(*arch_name) +
                                   "\" is not supported; supported: qwen3");
    }
    ULIE_RETURN_IF_ERROR(check_not_split(file));
    ULIE_RETURN_IF_ERROR(check_arch_keys(file, arch->gguf));
    const std::string p = *arch_name + ".";

    const loader::GgufTensorInfo* embed = file.find("token_embd.weight");
    if (embed == nullptr || embed->shape.size() != 2) {
        return Status::invalid_argument("GGUF: token_embd.weight is missing or not 2-D");
    }

    nlohmann::json c = nlohmann::json::object();
    c["architectures"] = nlohmann::json::array({std::string(arch->architecture)});
    c["model_type"] = std::string(arch->model_type);
    c["vocab_size"] = embed->shape[0];
    ULIE_ASSIGN_OR_RETURN(c["hidden_size"], need_uint(file, p + "embedding_length"));
    ULIE_ASSIGN_OR_RETURN(c["intermediate_size"], need_uint(file, p + "feed_forward_length"));
    ULIE_ASSIGN_OR_RETURN(c["num_hidden_layers"], need_uint(file, p + "block_count"));
    ULIE_ASSIGN_OR_RETURN(c["num_attention_heads"], need_uint(file, p + "attention.head_count"));
    ULIE_ASSIGN_OR_RETURN(c["num_key_value_heads"], need_uint(file, p + "attention.head_count_kv"));
    ULIE_ASSIGN_OR_RETURN(c["max_position_embeddings"], need_uint(file, p + "context_length"));
    ULIE_ASSIGN_OR_RETURN(c["rms_norm_eps"],
                          need_float(file, p + "attention.layer_norm_rms_epsilon"));
    ULIE_ASSIGN_OR_RETURN(c["rope_theta"], need_float(file, p + "rope.freq_base"));

    // head_dim: key_length when present (Qwen3 sets it), else the parser's hidden/heads default.
    if (file.find_value(p + "attention.key_length") != nullptr) {
        ULIE_ASSIGN_OR_RETURN(const uint64_t key_len, need_uint(file, p + "attention.key_length"));
        ULIE_ASSIGN_OR_RETURN(const uint64_t value_len,
                              need_uint(file, p + "attention.value_length"));
        if (key_len != value_len) {
            return Status::unsupported("GGUF: attention.key_length " + std::to_string(key_len) +
                                       " != value_length " + std::to_string(value_len));
        }
        c["head_dim"] = key_len;
    }

    c["tie_word_embeddings"] = file.find("output.weight") == nullptr;
    c["attention_bias"] = file.find("blk.0.attn_q.bias") != nullptr;
    ULIE_RETURN_IF_ERROR(
        copy_optional_uint(file, "tokenizer.ggml.bos_token_id", c, "bos_token_id"));
    ULIE_RETURN_IF_ERROR(copy_stop_ids(file, c));
    ULIE_RETURN_IF_ERROR(
        copy_optional_uint(file, "tokenizer.ggml.padding_token_id", c, "pad_token_id"));

    Result<ModelConfig> config = parse_model_config(c.dump());
    if (!config.ok()) {
        return Status(config.status().code(), "GGUF " + file.path().string() + ": " +
                                                  std::string(config.status().message()));
    }
    return config;
}

std::string gguf_tensor_name(std::string_view hf_name) {
    for (const NamePair& n : kModelNames) {
        if (n.hf == hf_name) {
            return std::string(n.gguf);
        }
    }
    constexpr std::string_view kLayers = "model.layers.";
    if (!hf_name.starts_with(kLayers)) {
        return {};
    }
    std::string_view rest = hf_name.substr(kLayers.size());
    const size_t dot = rest.find('.');
    if (dot == 0 || dot == std::string_view::npos) {
        return {};
    }
    const std::string_view index = rest.substr(0, dot);
    for (const char ch : index) {
        if (ch < '0' || ch > '9') {
            return {};
        }
    }
    rest.remove_prefix(dot + 1);
    for (const NamePair& n : kLayerNames) {
        if (n.hf == rest) {
            return "blk." + std::string(index) + "." + std::string(n.gguf);
        }
    }
    return {};
}

}  // namespace ulie::models
