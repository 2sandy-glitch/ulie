// SPDX-License-Identifier: Apache-2.0
// generation_config.cpp: parse_generation_config, which records generation_config.json as found.

#include <cstddef>
#include <string>
#include <string_view>

#include <nlohmann/json.hpp>

#include "common/strict_json.h"
#include "config_fields.h"
#include "ulie/model_config.h"
#include "ulie/status.h"

namespace ulie::models {

namespace {

constexpr size_t kMaxGenerationBytes = size_t{1} << 20;
constexpr int kMaxGenerationDepth = 16;

}  // namespace

Result<GenerationDefaults> parse_generation_config(std::string_view generation_json) {
    auto parsed = loader::detail::parse_strict_json(generation_json, kMaxGenerationBytes,
                                                    kMaxGenerationDepth);
    if (!parsed.ok()) {
        return Status::parse_error("generation_config.json: " +
                                   std::string(parsed.status().message()));
    }
    if (!parsed->is_object()) {
        return Status::parse_error("generation_config.json: the top level must be a JSON object");
    }
    detail::ConfigFields f(*parsed, "generation_config.json");
    GenerationDefaults g;
    g.present = true;
    ULIE_ASSIGN_OR_RETURN(g.bos_token_id, f.optional_int("bos_token_id"));
    ULIE_ASSIGN_OR_RETURN(g.eos_token_ids, f.int_or_int_list("eos_token_id"));
    ULIE_ASSIGN_OR_RETURN(g.pad_token_id, f.optional_int("pad_token_id"));
    ULIE_ASSIGN_OR_RETURN(g.do_sample, f.optional_bool("do_sample"));
    ULIE_ASSIGN_OR_RETURN(g.temperature, f.optional_number("temperature"));
    ULIE_ASSIGN_OR_RETURN(g.top_k, f.optional_int("top_k"));
    ULIE_ASSIGN_OR_RETURN(g.top_p, f.optional_number("top_p"));
    ULIE_ASSIGN_OR_RETURN(g.repetition_penalty, f.optional_number("repetition_penalty"));
    ULIE_ASSIGN_OR_RETURN(g.max_new_tokens, f.optional_int("max_new_tokens"));
    f.log_unused();
    return g;
}

}  // namespace ulie::models
