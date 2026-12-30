// SPDX-License-Identifier: Apache-2.0
// model_config.cpp: parse_model_config (strict JSON -> registry entry -> family normaliser).

#include "ulie/model_config.h"

#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <string>
#include <string_view>

#include <nlohmann/json.hpp>

#include "common/strict_json.h"
#include "config_fields.h"
#include "int4_checkpoint.h"
#include "int4_config_reader.h"
#include "llama_layout_normaliser.h"
#include "ulie/log.h"
#include "ulie/model_registry.h"
#include "ulie/status.h"

namespace ulie::models {

namespace {

constexpr size_t kMaxConfigBytes = size_t{1} << 20;
constexpr int kMaxConfigDepth = 16;

// config.json "architectures"[0]. Extra names are logged; transformers uses the first one too.
Result<std::string> read_architecture(detail::ConfigFields& f) {
    const nlohmann::json* archs = f.raw("architectures");
    if (archs == nullptr || !archs->is_array() || archs->empty() || !(*archs)[0].is_string()) {
        return f.type_error("architectures", "a non-empty list of architecture names");
    }
    for (size_t i = 1; i < archs->size(); ++i) {
        if (!(*archs)[i].is_string()) {
            return f.type_error("architectures", "a non-empty list of architecture names");
        }
        global_logger().debug("models",
                              "config.json lists more than one architecture; using the first",
                              {{"ignored", (*archs)[i].get<std::string>()}});
    }
    return (*archs)[0].get<std::string>();
}

}  // namespace

std::string_view arch_family_name(ArchFamily family) noexcept {
    switch (family) {
        case ArchFamily::kLlamaLayout:
            return "llama_layout";
    }
    return "unknown";
}

std::string_view rope_scaling_type_name(RopeScalingType type) noexcept {
    switch (type) {
        case RopeScalingType::kNone:
            return "none";
        case RopeScalingType::kLlama3:
            return "llama3";
    }
    return "unknown";
}

std::span<const int64_t> ModelConfig::stop_token_ids() const noexcept {
    if (!generation.eos_token_ids.empty()) {
        return generation.eos_token_ids;
    }
    return eos_token_ids;
}

namespace {

// With `int4`, a quantization_config is read into it and taken out of the JSON,
// and the rest is a normal config. Without it, the normaliser refuses the key.
Result<ModelConfig> parse_config(std::string_view config_json, std::optional<Int4Config>* int4) {
    auto parsed = loader::detail::parse_strict_json(config_json, kMaxConfigBytes, kMaxConfigDepth);
    if (!parsed.ok()) {
        return Status::parse_error("config.json: " + std::string(parsed.status().message()));
    }
    nlohmann::json& root = *parsed;
    if (!root.is_object()) {
        return Status::parse_error("config.json: the top level must be a JSON object");
    }
    if (const auto q = root.find("quantization_config");
        int4 != nullptr && q != root.end() && !q->is_null()) {
        ULIE_ASSIGN_OR_RETURN(*int4, read_int4_config(*q));
        root.erase(q);
    }
    detail::ConfigFields fields(root, "config.json");
    ULIE_ASSIGN_OR_RETURN(const std::string architecture, read_architecture(fields));
    ULIE_ASSIGN_OR_RETURN(const ArchEntry* entry, find_architecture(architecture));

    Result<ModelConfig> config = Status::internal("no normaliser for this family");
    switch (entry->family) {
        case ArchFamily::kLlamaLayout:
            config = detail::normalise_llama_layout(fields, *entry);
            break;
    }
    if (config.ok()) {
        fields.log_unused();
    }
    return config;
}

}  // namespace

Result<ModelConfig> parse_model_config(std::string_view config_json) {
    return parse_config(config_json, nullptr);
}

Result<CheckpointConfig> parse_checkpoint_config(std::string_view config_json) {
    CheckpointConfig c;
    ULIE_ASSIGN_OR_RETURN(c.model, parse_config(config_json, &c.int4));
    return c;
}

}  // namespace ulie::models
