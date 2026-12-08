// SPDX-License-Identifier: Apache-2.0
// ulie/model_weights.h: the expected weight names and shapes of a model, and their validation.
#pragma once

#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

#include "ulie/loader.h"
#include "ulie/model_config.h"
#include "ulie/status.h"

namespace ulie::models {

// One tensor a checkpoint must (or may) hold, in Hugging Face naming.
struct ExpectedTensor {
    std::string name;            // e.g. "model.layers.3.self_attn.q_proj.weight"
    std::vector<int64_t> shape;  // [out, in] for projections, as stored by PyTorch
    bool required = true;        // false: allowed but optional (lm_head.weight when tied)
};

// The weight-name map of a Llama-layout model: embedding, per layer the attention projections
// (+ q/k/v bias, + o bias, + q_norm/k_norm as the config says), the two norms and the gated MLP,
// then the final norm and lm_head (optional when tie_word_embeddings). Order: as listed.
std::vector<ExpectedTensor> expected_weights(const ModelConfig& config);

// True for tensors a checkpoint may carry that ULIE recomputes and never reads: RoPE inverse
// frequency buffers ("...rotary_emb.inv_freq").
bool is_ignorable_weight(std::string_view name) noexcept;

// Every problem found, so one run lists all of them. Each entry names the tensor.
struct WeightReport {
    std::vector<std::string> missing;      // required, not in the checkpoint
    std::vector<std::string> wrong_shape;  // "name: shape [a, b], expected [c, d]"
    std::vector<std::string> wrong_dtype;  // "name: i32, expected f32, f16 or bf16"
    std::vector<std::string> unexpected;   // in the checkpoint, not in the map, not ignorable

    [[nodiscard]] bool ok() const noexcept {
        return missing.empty() && wrong_shape.empty() && wrong_dtype.empty() && unexpected.empty();
    }
};

// Checks names, shapes and dtypes (weights must be f32, f16 or bf16) of `weights` against
// expected_weights(config).
WeightReport check_weights(const ModelConfig& config, const loader::WeightSource& weights);

// OK, or kInvalidArgument whose message lists every problem of check_weights.
Status validate_weights(const ModelConfig& config, const loader::WeightSource& weights);

}  // namespace ulie::models
