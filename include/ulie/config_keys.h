// SPDX-License-Identifier: Apache-2.0
// ulie/config_keys.h: the one key table that drives flags, ULIE_* env vars and config file keys.
#pragma once

#include <cstdint>
#include <span>
#include <string>
#include <string_view>

#include "ulie/status.h"

namespace ulie {

struct Config;

enum class ConfigValueType : uint8_t {
    kString = 0,  // any text
    kPath = 1,    // a file or folder path (not checked here; the user of the key checks it)
    kInt = 2,     // decimal integer within [min_value, max_value]
    kEnum = 3,    // one of `choices`, exact lower case
};

// "string", "path", "int", "enum".
std::string_view config_value_type_name(ConfigValueType type) noexcept;

// One setting. Spellings: flag `--<name>`, env `<env>`, file key `<name>`.
// To add a key: add a field to Config, then one row to the table in src/core/config_keys.cpp.
// The {} on members without a default keep GCC's -Wmissing-field-initializers quiet for table rows
// that leave them out; clang-tidy calls them redundant.
// NOLINTBEGIN(readability-redundant-member-init)
struct ConfigKeySpec {
    std::string_view name{};  // "max-num-seqs": lower case words joined by '-'
    std::string_view env{};   // "ULIE_MAX_NUM_SEQS": "ULIE_" + name, upper case, '_'
    ConfigValueType type = ConfigValueType::kString;
    std::string_view default_value{};  // text, parsed like any other source
    std::string_view help{};
    std::span<const std::string_view> choices{};  // kEnum only
    int64_t min_value = 0;                        // kInt only
    int64_t max_value = 0;                        // kInt only
    bool secret = false;                          // value shown as "<redacted>" by --print-config
    // Settable only through its env var (secrets, D18): a flag or config file value is refused
    // with a message naming the env var and `env_only_hint` (for example the file flag).
    bool env_only = false;
    std::string_view env_only_hint{};
    // Stores an already validated text value into the typed Config field.
    Status (*apply)(Config& config, std::string_view text) = nullptr;
    // The final value as text, for --print-config.
    std::string (*render)(const Config& config) = nullptr;
};

// NOLINTEND(readability-redundant-member-init)

// The table, in display order.
std::span<const ConfigKeySpec> config_keys() noexcept;

// The key with this name or env name; nullptr if none.
const ConfigKeySpec* find_config_key(std::string_view name) noexcept;
const ConfigKeySpec* find_config_key_by_env(std::string_view env) noexcept;

// The closest key name by edit distance, or "" if none is close (for "did you mean" hints).
std::string_view nearest_config_key(std::string_view name) noexcept;

// Checks `text` against the key's type: integer in range, or one of the choices.
// The message names the problem only; the caller adds the key and the source.
Status validate_config_value(const ConfigKeySpec& spec, std::string_view text);

// The value as --print-config shows it: "<redacted>" for a non-empty secret, else `value`.
std::string_view displayed_config_value(const ConfigKeySpec& spec, std::string_view value) noexcept;

}  // namespace ulie
