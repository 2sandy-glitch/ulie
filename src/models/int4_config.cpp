// SPDX-License-Identifier: Apache-2.0
// int4_config.cpp: read_int4_config, a strict reader of GPTQ and AWQ quantization settings.

#include "int4_config.h"

#include <nlohmann/json.hpp>

#include "ulie/status.h"

namespace ulie::models {

std::string_view int4_format_name(Int4Format /*format*/) noexcept {
    return "";
}

Result<Int4Config> read_int4_config(const nlohmann::json& /*quantization_config*/) {
    return Status::internal("not built yet");
}

}  // namespace ulie::models
