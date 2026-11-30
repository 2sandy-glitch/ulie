// SPDX-License-Identifier: Apache-2.0
// config_file.h: reads the optional TOML config file into key/value pairs (private to src/core).
#pragma once

#include <string>
#include <string_view>
#include <vector>

#include "ulie/status.h"

namespace ulie::detail {

struct ConfigFileEntry {
    std::string key;
    std::string value;
};

// Reads `path` with CLI11's TOML reader. Only top-level `key = value` lines are allowed: no
// tables (sections), no arrays, no repeated keys. An optional `version = 1` is checked and
// removed. Keys are not checked against the key table here.
// Errors: kNotFound (no such file), kIoError (cannot read), kParseError (bad shape).
Result<std::vector<ConfigFileEntry>> read_config_file(std::string_view path);

}  // namespace ulie::detail
