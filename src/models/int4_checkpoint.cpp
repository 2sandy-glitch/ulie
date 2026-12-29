// SPDX-License-Identifier: Apache-2.0
// int4_checkpoint.cpp: the tensor check of INT4 checkpoints.

#include "int4_checkpoint.h"

#include <filesystem>
#include <string>
#include <string_view>

#include "ulie/status.h"

namespace ulie::models {

Result<CheckpointConfig> parse_checkpoint_config(std::string_view /*config_json*/) {
    return Status::internal("not built yet");
}

Result<CheckpointConfig> load_checkpoint_config(const std::filesystem::path& /*dir*/) {
    return Status::internal("not built yet");
}

std::string int4_module(std::string_view /*name*/, const loader::WeightSource& /*source*/) {
    return {};
}

Status validate_int4_weights(const ModelConfig& /*model*/, const Int4Config& /*int4*/,
                             const loader::WeightSource& /*source*/) {
    return Status::internal("not built yet");
}

}  // namespace ulie::models
