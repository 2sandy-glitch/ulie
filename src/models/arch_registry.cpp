// SPDX-License-Identifier: Apache-2.0
// arch_registry.cpp: the table of known architectures and the lookup that refuses the rest.

#include <array>
#include <span>
#include <string>
#include <string_view>

#include "ulie/model_config.h"
#include "ulie/model_registry.h"
#include "ulie/status.h"

namespace ulie::models {

namespace {

// "Llama layout" in weight_names means the base map of expected_weights() (model_weights.h):
// embed_tokens, per layer q/k/v/o_proj, input_layernorm, post_attention_layernorm,
// gate/up/down_proj, then model.norm and lm_head (optional when tied).

// Supported entries first: supported_architectures() lists them in this order.
constexpr std::array kEntries = {
    ArchEntry{
        .architecture = "Qwen3ForCausalLM",
        .family = ArchFamily::kLlamaLayout,
        .status = ArchStatus::kSupported,
        .planned_version = "",
        .bias_rule = AttentionBiasRule::kFromConfig,
        .qk_norm = true,
        .weight_names = "Llama layout + model.layers.{i}.self_attn.{q,k}_norm.weight "
                        "(+ {q,k,v,o}_proj.bias when attention_bias)",
        .options = "head_dim, tie_word_embeddings, attention_bias, use_sliding_window + "
                   "sliding_window + max_window_layers (CPU), rope_scaling: default",
    },
    ArchEntry{
        .architecture = "Qwen2ForCausalLM",  // Qwen2 and Qwen2.5
        .family = ArchFamily::kLlamaLayout,
        .status = ArchStatus::kSupported,
        .planned_version = "",
        .bias_rule = AttentionBiasRule::kAlwaysQkv,
        .qk_norm = false,
        .weight_names = "Llama layout + model.layers.{i}.self_attn.{q,k,v}_proj.bias",
        .options = "tie_word_embeddings, use_sliding_window + sliding_window + max_window_layers "
                   "(CPU), rope_scaling: default",
    },
    ArchEntry{
        .architecture = "LlamaForCausalLM",  // Llama 3, 3.1, 3.2 (and same-layout checkpoints)
        .family = ArchFamily::kLlamaLayout,
        .status = ArchStatus::kSupported,
        .planned_version = "",
        .bias_rule = AttentionBiasRule::kFromConfig,
        .qk_norm = false,
        .weight_names = "Llama layout (+ {q,k,v,o}_proj.bias when attention_bias)",
        .options = "head_dim, tie_word_embeddings, attention_bias, rope_scaling: default, llama3",
    },
    ArchEntry{
        .architecture = "MistralForCausalLM",  // Mistral 7B v0.1, v0.2, v0.3 (ST6)
        .family = ArchFamily::kLlamaLayout,
        .status = ArchStatus::kSupported,
        .planned_version = "",
        .bias_rule = AttentionBiasRule::kFromConfig,  // attention_bias: true is refused
        .qk_norm = false,
        .weight_names = "Llama layout",
        .options = "head_dim, sliding_window on every layer (absent: 4096, null: none; CPU), "
                   "rope_scaling: default, llama3",
    },
};

}  // namespace

std::span<const ArchEntry> architecture_entries() noexcept {
    return kEntries;
}

std::string supported_architectures() {
    std::string out;
    for (const ArchEntry& e : kEntries) {
        if (e.status != ArchStatus::kSupported) {
            continue;
        }
        if (!out.empty()) {
            out += ", ";
        }
        out += e.architecture;
    }
    return out;
}

Result<const ArchEntry*> find_architecture(std::string_view architecture) {
    for (const ArchEntry& e : kEntries) {
        if (e.architecture != architecture) {
            continue;
        }
        if (e.status == ArchStatus::kPlanned) {
            return Status::unsupported(
                "architecture \"" + std::string(architecture) + "\" is planned for " +
                std::string(e.planned_version) +
                " and not supported in this version; supported: " + supported_architectures());
        }
        return &e;
    }
    return Status::unsupported("architecture \"" + std::string(architecture) +
                               "\" is not supported; supported: " + supported_architectures());
}

}  // namespace ulie::models
