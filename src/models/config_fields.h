// SPDX-License-Identifier: Apache-2.0
// config_fields.h: ConfigFields, typed reads of one JSON object that name the field on error.
#pragma once

#include <cstdint>
#include <optional>
#include <set>
#include <string>
#include <string_view>
#include <vector>

#include <nlohmann/json.hpp>

#include "ulie/status.h"

namespace ulie::models::detail {

// Reads fields of one JSON object (config.json, its rope_scaling, generation_config.json).
// - Absent and null mean "not set" (nullopt), as in Hugging Face configs.
// - A value of the wrong type is kParseError: `<where> field "<key>" must be <what>, got <value>`.
// - Integers must be JSON integers (no 28.0); numbers may be integers or floats.
// - Every key read is remembered, so log_unused() can report the ones nobody consumed.
class ConfigFields {
public:
    // `object` must outlive this reader. `where` prefixes messages, e.g. "config.json".
    ConfigFields(const nlohmann::json& object, std::string where);

    [[nodiscard]] Result<std::optional<int64_t>> optional_int(std::string_view key);
    [[nodiscard]] Result<std::optional<double>> optional_number(std::string_view key);
    [[nodiscard]] Result<std::optional<bool>> optional_bool(std::string_view key);
    [[nodiscard]] Result<std::optional<std::string>> optional_string(std::string_view key);

    // A required field: absent or null is kParseError "<where> field "<key>" is missing".
    [[nodiscard]] Result<int64_t> required_int(std::string_view key);
    [[nodiscard]] Result<double> required_number(std::string_view key);

    // An integer or a list of integers (token ids); absent or null gives an empty list.
    [[nodiscard]] Result<std::vector<int64_t>> int_or_int_list(std::string_view key);

    // True when the key is in the object, even with a null value. Does not mark it used.
    [[nodiscard]] bool present(std::string_view key) const;

    // The raw value, or nullptr when absent or null. Marks the key as used.
    [[nodiscard]] const nlohmann::json* raw(std::string_view key);

    // kParseError naming the field: "must be <what>, got <value>".
    [[nodiscard]] Status type_error(std::string_view key, std::string_view what) const;

    // "<where> field "<key>"", for messages built by callers.
    [[nodiscard]] std::string field(std::string_view key) const;

    // Logs every key that was never read, at debug level, under module "models".
    void log_unused() const;

private:
    const nlohmann::json* object_;  // not owned; outlives this reader
    std::string where_;
    std::set<std::string, std::less<>> used_;
};

}  // namespace ulie::models::detail
