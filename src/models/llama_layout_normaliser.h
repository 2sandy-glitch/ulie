// SPDX-License-Identifier: Apache-2.0
// llama_layout_normaliser.h: config.json fields of a Llama-layout model into one ModelConfig.
#pragma once

#include "config_fields.h"
#include "ulie/model_config.h"
#include "ulie/model_registry.h"
#include "ulie/status.h"

namespace ulie::models::detail {

// The one normaliser of the Llama-layout family. Differences between Llama 3, Qwen2/2.5 and
// Qwen3 come from the registry entry (bias rule, QK norm), not from code per model.
Result<ModelConfig> normalise_llama_layout(ConfigFields& fields, const ArchEntry& entry);

}  // namespace ulie::models::detail
