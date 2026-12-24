// SPDX-License-Identifier: Apache-2.0
// attention_window.h: which layers use sliding-window attention (T37). Internal to the models
// modules; include as "models/attention_window.h".
#pragma once

#include <cstdint>

#include "ulie/model_config.h"

namespace ulie::models {

// The sliding window of decoder layer `layer` (0: full causal attention), by the transformers
// rule the normaliser checks: with use_sliding_window and a sliding_window, layer i uses the
// window when i >= max_window_layers (absent: every layer, the Mistral style).
[[nodiscard]] inline int64_t attention_window(const ModelConfig& c, int64_t layer) noexcept {
    if (!c.use_sliding_window || !c.sliding_window.has_value()) {
        return 0;
    }
    return layer >= c.max_window_layers.value_or(0) ? *c.sliding_window : 0;
}

}  // namespace ulie::models
