// SPDX-License-Identifier: Apache-2.0
// int4_checkpoint.h: opening a checkpoint whose projections are stored as INT4: its config, the
// check of its tensors and what the memory plan needs to know of them.
#pragma once

#include <filesystem>
#include <optional>
#include <string>
#include <string_view>

#include "int4_config.h"
#include "memory_plan_int4.h"
#include "ulie/loader.h"
#include "ulie/log.h"
#include "ulie/model_config.h"
#include "ulie/status.h"

namespace ulie::models {

// The model, and how its projections are packed when config.json has a quantization_config.
struct CheckpointConfig {
    ModelConfig model;
    std::optional<Int4Config> int4;
};

// parse_model_config and load_model_config for callers that can unpack INT4 weights. The public
// functions keep refusing quantization_config, so a caller that cannot never sees such a model.
Result<CheckpointConfig> parse_checkpoint_config(std::string_view config_json);
Result<CheckpointConfig> load_checkpoint_config(const std::filesystem::path& dir);

// The module whose packed INT4 tensors stand in for the expected tensor `name`, for example
// "model.layers.0.mlp.up_proj" for "model.layers.0.mlp.up_proj.weight"; empty when `source` holds
// the tensor itself or `name` is not a projection.
std::string int4_module(std::string_view name, const loader::WeightSource& source);

// validate_weights for an INT4 checkpoint. Each projection is either packed or a plain float
// weight, never both; every other tensor is a float. kInvalidArgument listing every problem.
//
// AutoGPTQ up to 0.7.1 writes a bias of zeros for every packed projection that has none in the
// model. Those are accepted, with one log line for all of them; the values are read to be sure.
// Everything else goes by the names of expected_weights, so nothing counts or loads them.
Status validate_int4_weights(const ModelConfig& model, const Int4Config& int4,
                             const loader::WeightSource& source, Logger* logger = nullptr);

// The layout of a checkpoint that passed validate_int4_weights, for MemorySettings::int4. Reads the
// names of the tensors, not the weights.
Int4Layout int4_layout(const ModelConfig& model, const Int4Config& int4,
                       const loader::WeightSource& source);

}  // namespace ulie::models
