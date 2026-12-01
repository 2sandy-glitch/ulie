// SPDX-License-Identifier: Apache-2.0
// rope_config.cpp: RoPE base and scaling, from either HF key spelling, with unbuilt types refused.

#include "rope_config.h"

#include <cmath>
#include <cstdint>
#include <optional>
#include <string>

#include <nlohmann/json.hpp>

#include "config_fields.h"
#include "ulie/model_config.h"
#include "ulie/status.h"

namespace ulie::models::detail {

namespace {

bool positive_finite(double v) {
    return std::isfinite(v) && v > 0.0;
}

Status read_llama3(ConfigFields& f, RopeScaling& out) {
    ULIE_ASSIGN_OR_RETURN(out.factor, f.required_number("factor"));
    ULIE_ASSIGN_OR_RETURN(out.low_freq_factor, f.required_number("low_freq_factor"));
    ULIE_ASSIGN_OR_RETURN(out.high_freq_factor, f.required_number("high_freq_factor"));
    ULIE_ASSIGN_OR_RETURN(out.original_max_position_embeddings,
                          f.required_int("original_max_position_embeddings"));
    for (const auto& [key, value] :
         {std::pair{"factor", out.factor}, std::pair{"low_freq_factor", out.low_freq_factor},
          std::pair{"high_freq_factor", out.high_freq_factor}}) {
        if (!positive_finite(value)) {
            return Status::out_of_range(f.field(key) + " must be a positive number");
        }
    }
    // The llama3 formula divides by (high_freq_factor - low_freq_factor).
    if (out.high_freq_factor <= out.low_freq_factor) {
        return Status::out_of_range(f.field("high_freq_factor") +
                                    " must be larger than low_freq_factor");
    }
    if (out.original_max_position_embeddings <= 0) {
        return Status::out_of_range(f.field("original_max_position_embeddings") +
                                    " must be positive");
    }
    out.type = RopeScalingType::kLlama3;
    return {};
}

}  // namespace

Status read_rope(ConfigFields& fields, ModelConfig& config) {
    ULIE_ASSIGN_OR_RETURN(const std::optional<double> top_theta,
                          fields.optional_number("rope_theta"));
    const nlohmann::json* scaling = fields.raw("rope_scaling");
    const nlohmann::json* params = fields.raw("rope_parameters");
    const char* key = params != nullptr ? "rope_parameters" : "rope_scaling";
    const nlohmann::json* block = params != nullptr ? params : scaling;

    std::optional<double> theta = top_theta;
    config.rope_scaling = RopeScaling{};
    if (block != nullptr) {
        if (!block->is_object()) {
            return fields.type_error(key, "an object or null");
        }
        ConfigFields f(*block, fields.field(key));
        ULIE_ASSIGN_OR_RETURN(std::optional<std::string> type, f.optional_string("rope_type"));
        if (!type) {
            ULIE_ASSIGN_OR_RETURN(type, f.optional_string("type"));
        }
        ULIE_ASSIGN_OR_RETURN(const std::optional<double> inner_theta,
                              f.optional_number("rope_theta"));
        if (inner_theta) {
            if (top_theta && *top_theta != *inner_theta) {
                return Status::parse_error(f.field("rope_theta") +
                                           " differs from the top-level rope_theta");
            }
            theta = inner_theta;
        }
        const std::string name = type.value_or("default");
        if (name == "llama3") {
            ULIE_RETURN_IF_ERROR(read_llama3(f, config.rope_scaling));
        } else if (name != "default") {
            return Status::unsupported(fields.field(key) + " type \"" + name +
                                       "\" is not supported in this version; supported: "
                                       "default, llama3");
        }
        f.log_unused();
    }
    config.rope_theta = theta.value_or(10000.0);  // the Hugging Face default for all three
    if (!positive_finite(config.rope_theta)) {
        return Status::out_of_range(fields.field("rope_theta") + " must be a positive number");
    }
    return {};
}

}  // namespace ulie::models::detail
