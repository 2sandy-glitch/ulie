// SPDX-License-Identifier: Apache-2.0
// weight_map.cpp: expected_weights, the Hugging Face tensor names and shapes of the Llama layout.

#include <cstdint>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "ulie/model_config.h"
#include "ulie/model_weights.h"

namespace ulie::models {

namespace {

void add(std::vector<ExpectedTensor>& out, std::string name, std::vector<int64_t> shape,
         bool required = true) {
    out.push_back({.name = std::move(name), .shape = std::move(shape), .required = required});
}

}  // namespace

std::vector<ExpectedTensor> expected_weights(const ModelConfig& c) {
    // The normaliser caps every size, so these products cannot overflow.
    const int64_t hidden = c.hidden_size;
    const int64_t q_out = c.num_attention_heads * c.head_dim;
    const int64_t kv_out = c.num_key_value_heads * c.head_dim;
    const int64_t mlp = c.intermediate_size;

    std::vector<ExpectedTensor> out;
    add(out, "model.embed_tokens.weight", {c.vocab_size, hidden});
    for (int64_t i = 0; i < c.num_hidden_layers; ++i) {
        const std::string p = "model.layers." + std::to_string(i) + ".";
        add(out, p + "self_attn.q_proj.weight", {q_out, hidden});
        add(out, p + "self_attn.k_proj.weight", {kv_out, hidden});
        add(out, p + "self_attn.v_proj.weight", {kv_out, hidden});
        add(out, p + "self_attn.o_proj.weight", {hidden, q_out});
        if (c.attention_bias) {
            add(out, p + "self_attn.q_proj.bias", {q_out});
            add(out, p + "self_attn.k_proj.bias", {kv_out});
            add(out, p + "self_attn.v_proj.bias", {kv_out});
        }
        if (c.o_proj_bias) {
            add(out, p + "self_attn.o_proj.bias", {hidden});
        }
        if (c.qk_norm) {
            add(out, p + "self_attn.q_norm.weight", {c.head_dim});
            add(out, p + "self_attn.k_norm.weight", {c.head_dim});
        }
        add(out, p + "input_layernorm.weight", {hidden});
        add(out, p + "post_attention_layernorm.weight", {hidden});
        add(out, p + "mlp.gate_proj.weight", {mlp, hidden});
        add(out, p + "mlp.up_proj.weight", {mlp, hidden});
        add(out, p + "mlp.down_proj.weight", {hidden, mlp});
    }
    add(out, "model.norm.weight", {hidden});
    // Tied checkpoints sometimes still store lm_head (Qwen3-0.6B does); it must then match.
    add(out, "lm_head.weight", {c.vocab_size, hidden}, /*required=*/!c.tie_word_embeddings);
    return out;
}

bool is_ignorable_weight(std::string_view name) noexcept {
    // Older checkpoints saved the RoPE inverse-frequency buffer; ULIE computes it from the config.
    return name.ends_with(".rotary_emb.inv_freq");
}

}  // namespace ulie::models
