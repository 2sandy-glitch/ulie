// SPDX-License-Identifier: Apache-2.0
// strict_json.cpp: JSON parse with caps and duplicate-key detection through the parser callback.

#include "common/strict_json.h"

#include <cstddef>
#include <exception>
#include <set>
#include <string>
#include <string_view>
#include <vector>

#include <nlohmann/json.hpp>

#include "ulie/status.h"

namespace ulie::loader::detail {

Result<nlohmann::json> parse_strict_json(std::string_view text, size_t max_bytes, int max_depth) {
    if (text.size() > max_bytes) {
        return Status::parse_error("file is " + std::to_string(text.size()) + " bytes, over the " +
                                   std::to_string(max_bytes) + "-byte limit");
    }
    std::vector<std::set<std::string>> keys;  // one set per open object
    std::string problem;
    // The callback sees every event; it records the first problem and keeps parsing (returning
    // false would only drop the value, not stop the parser), and the result is refused after.
    const nlohmann::json::parser_callback_t check =
        [&](int depth, nlohmann::json::parse_event_t event, nlohmann::json& parsed) {
            using Event = nlohmann::json::parse_event_t;
            if (depth > max_depth && problem.empty()) {
                problem = "nesting deeper than " + std::to_string(max_depth) + " levels";
            }
            if (event == Event::object_start) {
                keys.emplace_back();
            } else if (event == Event::object_end && !keys.empty()) {
                keys.pop_back();
            } else if (event == Event::key && !keys.empty() && parsed.is_string()) {
                const auto& key = parsed.get_ref<const std::string&>();
                if (!keys.back().insert(key).second && problem.empty()) {
                    problem = "duplicate key \"" + key.substr(0, 160) + "\"";
                }
            }
            return true;
        };
    nlohmann::json value;
    try {
        value = nlohmann::json::parse(text.begin(), text.end(), check, /*allow_exceptions=*/true,
                                      /*ignore_comments=*/false);
    } catch (const std::exception& e) {
        return Status::parse_error(std::string("invalid JSON: ") + e.what());
    }
    if (!problem.empty()) {
        return Status::parse_error(problem);
    }
    return value;
}

}  // namespace ulie::loader::detail
