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

// The window after which KV blocks may be freed (KvManager::free_outside_window): the shared window
// when every layer uses the same one, else 0 (a full or wider layer still reads the old blocks).
[[nodiscard]] inline int64_t kv_free_window(const ModelConfig& c) noexcept {
    const int64_t first = c.num_hidden_layers > 0 ? attention_window(c, 0) : 0;
    for (int64_t layer = 1; layer < c.num_hidden_layers; ++layer) {
        if (attention_window(c, layer) != first) {
            return 0;
        }
    }
    return first;
}

}  // namespace ulie::models
