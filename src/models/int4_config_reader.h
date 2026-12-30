// SPDX-License-Identifier: Apache-2.0
// int4_config_reader.h: read_int4_config, from the JSON of config.json to Int4Config.
#pragma once

#include <nlohmann/json_fwd.hpp>

#include "int4_config.h"
#include "ulie/status.h"

namespace ulie::models {

// Reads the value of config.json "quantization_config". Every setting that changes how the weights
// are unpacked is either understood or refused (kUnsupported); a missing or badly typed one is
// kParseError, a group size out of range is kOutOfRange. Keys that only describe how the file was
// made are logged at debug level.
Result<Int4Config> read_int4_config(const nlohmann::json& quantization_config);

}  // namespace ulie::models
