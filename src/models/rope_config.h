// SPDX-License-Identifier: Apache-2.0
// rope_config.h: reads rope_theta and rope_scaling / rope_parameters into a ModelConfig.
#pragma once

#include "config_fields.h"
#include "ulie/model_config.h"
#include "ulie/status.h"

namespace ulie::models::detail {

// Fills config.rope_theta and config.rope_scaling. Accepts the key spellings in use:
// - "rope_scaling": {"rope_type" | "type": ..., ...} (transformers 4.x), or null;
// - "rope_parameters": {"rope_type", "rope_theta", ...} (transformers 5), which wins when set.
// Types built in v0.1: "default" (none) and "llama3". Others are kUnsupported naming the type.
Status read_rope(ConfigFields& fields, ModelConfig& config);

}  // namespace ulie::models::detail
