// SPDX-License-Identifier: Apache-2.0
// strict_json.h: parse_strict_json, a size-, depth- and duplicate-key-checked JSON parse.
#pragma once

#include <cstddef>
#include <string_view>

#include <nlohmann/json.hpp>

#include "ulie/status.h"

namespace ulie::loader::detail {

// Parses small JSON files the loader reads (the shard index, model manifests). Stricter than
// nlohmann::json::parse: input over `max_bytes`, nesting deeper than `max_depth`, or a duplicate
// key in any object is a kParseError (nlohmann would keep the last value silently). Never throws.
Result<nlohmann::json> parse_strict_json(std::string_view text, size_t max_bytes, int max_depth);

}  // namespace ulie::loader::detail
