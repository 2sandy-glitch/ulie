// SPDX-License-Identifier: Apache-2.0
// llama_layout_normaliser.cpp: sizes, defaults, bias switches and refusals for the Llama layout.

#include "llama_layout_normaliser.h"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <utility>

#include <nlohmann/json.hpp>

#include "attention_window.h"
#include "config_fields.h"
#include "rope_config.h"
#include "ulie/dtype.h"
#include "ulie/model_config.h"
#include "ulie/model_registry.h"
#include "ulie/status.h"

namespace ulie::models::detail {

namespace {

// Upper bounds well above any real model; they keep every product of two sizes inside int64_t
// (heads * head_dim, vocab * hidden, intermediate * hidden) without further overflow checks.
constexpr int64_t kMaxVocab = int64_t{1} << 24;
constexpr int64_t kMaxWidth = int64_t{1} << 20;  // hidden, intermediate
constexpr int64_t kMaxLayers = 4096;
constexpr int64_t kMaxHeads = 4096;
constexpr int64_t kMaxHeadDim = 4096;
constexpr int64_t kMaxPositions = int64_t{1} << 31;

// transformers' Qwen2 / Qwen3 defaults when the keys are absent (Mistral shares the window size).
constexpr int64_t kDefaultSlidingWindow = 4096;
constexpr int64_t kDefaultMaxWindowLayers = 28;
// MistralConfig's num_key_value_heads when the key is absent; the others default to the heads.
constexpr int64_t kMistralDefaultKvHeads = 8;

bool is_mistral(const ArchEntry& entry) {
    return entry.architecture == "MistralForCausalLM";
}

Status check_size(const ConfigFields& f, std::string_view key, int64_t value, int64_t max) {
    if (value <= 0 || value > max) {
        return Status::out_of_range(f.field(key) + " is " + std::to_string(value) +
                                    "; it must be between 1 and " + std::to_string(max));
    }
    return {};
}

Result<int64_t> required_size(ConfigFields& f, std::string_view key, int64_t max) {
    ULIE_ASSIGN_OR_RETURN(const int64_t v, f.required_int(key));
    ULIE_RETURN_IF_ERROR(check_size(f, key, v, max));
    return v;
}

Status read_sizes(ConfigFields& f, const ArchEntry& entry, ModelConfig& c) {
    ULIE_ASSIGN_OR_RETURN(c.vocab_size, required_size(f, "vocab_size", kMaxVocab));
    ULIE_ASSIGN_OR_RETURN(c.hidden_size, required_size(f, "hidden_size", kMaxWidth));
    ULIE_ASSIGN_OR_RETURN(c.intermediate_size, required_size(f, "intermediate_size", kMaxWidth));
    ULIE_ASSIGN_OR_RETURN(c.num_hidden_layers, required_size(f, "num_hidden_layers", kMaxLayers));
    ULIE_ASSIGN_OR_RETURN(c.num_attention_heads,
                          required_size(f, "num_attention_heads", kMaxHeads));
    ULIE_ASSIGN_OR_RETURN(c.max_position_embeddings,
                          required_size(f, "max_position_embeddings", kMaxPositions));

    ULIE_ASSIGN_OR_RETURN(const std::optional<int64_t> kv, f.optional_int("num_key_value_heads"));
    const bool mistral_default = is_mistral(entry) && !f.present("num_key_value_heads");
    c.num_key_value_heads =
        kv.value_or(mistral_default ? kMistralDefaultKvHeads : c.num_attention_heads);
    ULIE_RETURN_IF_ERROR(check_size(f, "num_key_value_heads", c.num_key_value_heads, kMaxHeads));
    if (c.num_attention_heads % c.num_key_value_heads != 0) {
        return Status::out_of_range(
            f.field("num_key_value_heads") + " is " + std::to_string(c.num_key_value_heads) +
            "; it must divide num_attention_heads (" + std::to_string(c.num_attention_heads) + ")");
    }

    ULIE_ASSIGN_OR_RETURN(const std::optional<int64_t> head_dim, f.optional_int("head_dim"));
    if (head_dim) {
        c.head_dim = *head_dim;
    } else if (c.hidden_size % c.num_attention_heads == 0) {
        c.head_dim = c.hidden_size / c.num_attention_heads;
    } else {
        return Status::out_of_range(f.field("head_dim") + " is missing and hidden_size (" +
                                    std::to_string(c.hidden_size) +
                                    ") is not a multiple of num_attention_heads (" +
                                    std::to_string(c.num_attention_heads) + ")");
    }
    return check_size(f, "head_dim", c.head_dim, kMaxHeadDim);
}

Status read_dtype(ConfigFields& f, ModelConfig& c) {
    // transformers 4.56+ writes "dtype"; older files "torch_dtype". Both are read.
    std::string found_key;  // the key that set c.torch_dtype
    for (const char* key : {"dtype", "torch_dtype"}) {
        ULIE_ASSIGN_OR_RETURN(const std::optional<std::string> text, f.optional_string(key));
        if (!text) {
            continue;
        }
        const Result<DType> parsed = parse_dtype(*text);
        if (!parsed.ok() ||
            (*parsed != DType::kF32 && *parsed != DType::kF16 && *parsed != DType::kBF16)) {
            return Status::unsupported(f.field(key) + " \"" + *text +
                                       "\" is not supported; use float32, float16 or bfloat16");
        }
        if (c.torch_dtype && *c.torch_dtype != *parsed) {
            return Status::parse_error(f.field(key) + " differs from " + f.field(found_key));
        }
        c.torch_dtype = *parsed;
        found_key = key;
    }
    return {};
}

Status read_attention(ConfigFields& f, const ArchEntry& entry, ModelConfig& c) {
    ULIE_ASSIGN_OR_RETURN(const std::optional<bool> bias, f.optional_bool("attention_bias"));
    if (is_mistral(entry) && bias.value_or(false)) {
        // transformers' Mistral builds q/k/v/o without bias whatever the key says; refuse rather
        // than load bias weights it would not have.
        return Status::unsupported(f.field("attention_bias") +
                                   " is true; MistralForCausalLM has no attention bias");
    }
    if (entry.bias_rule == AttentionBiasRule::kAlwaysQkv) {
        // Hugging Face's Qwen2 attention builds q/k/v with bias and o without, whatever the key.
        c.attention_bias = true;
        c.o_proj_bias = false;
    } else {
        c.attention_bias = bias.value_or(false);
        c.o_proj_bias = c.attention_bias;
    }
    c.qk_norm = entry.qk_norm;

    ULIE_ASSIGN_OR_RETURN(const std::optional<bool> mlp_bias, f.optional_bool("mlp_bias"));
    if (mlp_bias.value_or(false)) {
        return Status::unsupported(f.field("mlp_bias") +
                                   " is true; MLP bias is not supported in this version");
    }
    ULIE_ASSIGN_OR_RETURN(const std::optional<std::string> act, f.optional_string("hidden_act"));
    if (act && *act != "silu") {
        return Status::unsupported(f.field("hidden_act") + " \"" + *act +
                                   R"(" is not supported; the Llama layout needs "silu")");
    }
    ULIE_ASSIGN_OR_RETURN(const std::optional<double> partial,
                          f.optional_number("partial_rotary_factor"));
    if (partial && *partial != 1.0) {
        return Status::unsupported(f.field("partial_rotary_factor") +
                                   " is not 1; partial RoPE is not supported in this version");
    }
    return {};
}

// layer_types, when present, must name exactly the layers attention_window gives a window
// (transformers would follow the list; ULIE derives layers from the rule, so they must agree).
Status read_layer_types(ConfigFields& f, const ModelConfig& c) {
    const nlohmann::json* types = f.raw("layer_types");
    if (types == nullptr) {
        return {};
    }
    if (!types->is_array()) {
        return f.type_error("layer_types", "a list of strings");
    }
    if (std::cmp_not_equal(types->size(), c.num_hidden_layers)) {
        return Status::out_of_range(f.field("layer_types") + " has " +
                                    std::to_string(types->size()) + " entries for " +
                                    std::to_string(c.num_hidden_layers) + " layers");
    }
    for (std::size_t i = 0; i < types->size(); ++i) {
        const nlohmann::json& t = (*types)[i];
        if (!t.is_string()) {
            return f.type_error("layer_types", "a list of strings");
        }
        const auto& name = t.get_ref<const std::string&>();
        if (name != "full_attention" && name != "sliding_attention") {
            return Status::unsupported(
                f.field("layer_types") + " has \"" + name +
                R"("; only "full_attention" and "sliding_attention" are supported)");
        }
        const bool sliding = attention_window(c, static_cast<int64_t>(i)) > 0;
        if ((name == "sliding_attention") != sliding) {
            return Status::unsupported(
                f.field("layer_types") + "[" + std::to_string(i) + "] is \"" + name +
                "\" but use_sliding_window, sliding_window and max_window_layers make it \"" +
                (sliding ? "sliding_attention" : "full_attention") +
                "\"; other layer patterns are not supported");
        }
    }
    return {};
}

// transformers' Mistral window (ST6): sliding_window alone sets it, on every layer; an absent key
// means 4096 (MistralConfig's default), null means no window. use_sliding_window,
// max_window_layers and layer_types are not Mistral keys and transformers ignores them, so they
// are accepted only when they say the same thing; anything else is refused, never run differently.
Status read_mistral_window(ConfigFields& f, ModelConfig& c, const ArchEntry& entry) {
    ULIE_ASSIGN_OR_RETURN(c.sliding_window, f.optional_int("sliding_window"));
    if (!f.present("sliding_window")) {
        c.sliding_window = kDefaultSlidingWindow;
    }
    if (c.sliding_window.has_value() && *c.sliding_window < 1) {
        return Status::invalid_argument(f.field("sliding_window") + " must be >= 1 or null, got " +
                                        std::to_string(*c.sliding_window));
    }
    c.use_sliding_window = c.sliding_window.has_value();
    const std::string arch(entry.architecture);
    ULIE_ASSIGN_OR_RETURN(const std::optional<bool> use, f.optional_bool("use_sliding_window"));
    if (use.has_value() && *use != c.use_sliding_window) {
        return Status::unsupported(
            f.field("use_sliding_window") + " is " + (*use ? "true" : "false") +
            " but sliding_window " + (c.use_sliding_window ? "sets" : "is null, so there is no") +
            " window; " + arch + " uses sliding_window alone (as transformers does)");
    }
    ULIE_ASSIGN_OR_RETURN(const std::optional<int64_t> layers, f.optional_int("max_window_layers"));
    if (c.use_sliding_window && layers.has_value() && *layers != 0) {
        return Status::unsupported(f.field("max_window_layers") + " is " + std::to_string(*layers) +
                                   "; " + arch +
                                   " applies sliding_window to every layer (as transformers does)");
    }
    return read_layer_types(f, c);
}

// transformers' Qwen2 and Qwen3 window keys: use_sliding_window switches the window on; then
// layers i >= max_window_layers use sliding_window. Absent keys take transformers' defaults; a
// null sliding_window means no window. Mistral has its own rule (read_mistral_window). Other
// architectures (Llama) have no window: a window there is refused rather than ignored.
Status read_sliding_window(ConfigFields& f, ModelConfig& c, const ArchEntry& entry) {
    if (is_mistral(entry)) {
        return read_mistral_window(f, c, entry);
    }
    const bool window_key = f.present("sliding_window");
    ULIE_ASSIGN_OR_RETURN(const std::optional<bool> use, f.optional_bool("use_sliding_window"));
    ULIE_ASSIGN_OR_RETURN(c.sliding_window, f.optional_int("sliding_window"));
    ULIE_ASSIGN_OR_RETURN(c.max_window_layers, f.optional_int("max_window_layers"));
    const bool qwen_rule =
        entry.architecture == "Qwen2ForCausalLM" || entry.architecture == "Qwen3ForCausalLM";
    if (!qwen_rule) {
        // Configs without use_sliding_window use the window whenever sliding_window is set.
        c.use_sliding_window = use.has_value() ? *use : c.sliding_window.has_value();
        if (c.use_sliding_window) {
            return Status::unsupported(f.field(use ? "use_sliding_window" : "sliding_window") +
                                       " enables sliding-window attention, which " +
                                       std::string(entry.architecture) + " does not have");
        }
        return read_layer_types(f, c);
    }
    c.use_sliding_window = use.value_or(false);
    if (c.use_sliding_window) {
        if (!window_key) {
            c.sliding_window = kDefaultSlidingWindow;
        }
        if (!c.max_window_layers.has_value()) {
            c.max_window_layers = kDefaultMaxWindowLayers;
        }
        if (c.sliding_window.has_value() && *c.sliding_window < 1) {
            return Status::invalid_argument(f.field("sliding_window") + " must be >= 1, got " +
                                            std::to_string(*c.sliding_window));
        }
        if (*c.max_window_layers < 0) {
            return Status::invalid_argument(f.field("max_window_layers") + " must be >= 0, got " +
                                            std::to_string(*c.max_window_layers));
        }
    }
    return read_layer_types(f, c);
}

Status read_tokens(ConfigFields& f, ModelConfig& c) {
    ULIE_ASSIGN_OR_RETURN(c.bos_token_id, f.optional_int("bos_token_id"));
    ULIE_ASSIGN_OR_RETURN(c.eos_token_ids, f.int_or_int_list("eos_token_id"));
    ULIE_ASSIGN_OR_RETURN(c.pad_token_id, f.optional_int("pad_token_id"));
    return {};
}

}  // namespace

Result<ModelConfig> normalise_llama_layout(ConfigFields& f, const ArchEntry& entry) {
    ModelConfig c;
    c.family = entry.family;
    c.architecture = std::string(entry.architecture);
    ULIE_ASSIGN_OR_RETURN(const std::optional<std::string> model_type,
                          f.optional_string("model_type"));
    c.model_type = model_type.value_or("");

    if (f.raw("quantization_config") != nullptr) {
        return Status::unsupported(f.field("quantization_config") +
                                   " is set; quantized checkpoints (GPTQ, AWQ) arrive in v0.3");
    }
    ULIE_RETURN_IF_ERROR(read_sizes(f, entry, c));

    ULIE_ASSIGN_OR_RETURN(const std::optional<double> eps, f.optional_number("rms_norm_eps"));
    c.rms_norm_eps = eps.value_or(1e-6);  // the Hugging Face default for all three
    if (!std::isfinite(c.rms_norm_eps) || c.rms_norm_eps <= 0.0 || c.rms_norm_eps >= 1.0) {
        return Status::out_of_range(f.field("rms_norm_eps") + " must be between 0 and 1");
    }
    ULIE_RETURN_IF_ERROR(read_rope(f, c));

    ULIE_ASSIGN_OR_RETURN(const std::optional<bool> tie, f.optional_bool("tie_word_embeddings"));
    c.tie_word_embeddings = tie.value_or(false);
    ULIE_RETURN_IF_ERROR(read_attention(f, entry, c));
    ULIE_RETURN_IF_ERROR(read_dtype(f, c));
    ULIE_RETURN_IF_ERROR(read_tokens(f, c));
    ULIE_RETURN_IF_ERROR(read_sliding_window(f, c, entry));
    return c;
}

}  // namespace ulie::models::detail
