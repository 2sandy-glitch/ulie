// SPDX-License-Identifier: Apache-2.0
// testkit/results.h: the results file of `ulie doctor`, `selftest` and `bench` (schema version 1,
// docs/developer-guide/test-kit.md section 4; src/testkit/results.schema.json). Each command adds
// its own section to the same file; the machine facts are refreshed on every write.
#pragma once

#include <filesystem>
#include <string_view>

#include <nlohmann/json.hpp>

#include "ulie/status.h"

namespace ulie::testkit {

inline constexpr int kSchemaVersion = 1;

// The file at `path` if it exists (kInvalidArgument when it is not a schema-1 results object),
// else a new one with a fresh run_id and created_at and null selftest and bench sections. Either
// way the machine sections (ulie, os, cpu, memory) are set from this machine and, when `label`
// is not empty, machine_label is set to it.
Result<nlohmann::json> open_results(const std::filesystem::path& path, std::string_view label,
                                    std::string_view simd_request);

// Writes `results` to `path` (pretty JSON) through a temporary file and a rename, so a reader
// never sees half a file. kIoError when the file cannot be written.
Status write_results(const std::filesystem::path& path, const nlohmann::json& results);

// A random version-4 UUID ("xxxxxxxx-xxxx-4xxx-yxxx-xxxxxxxxxxxx").
std::string new_run_id();

// The current UTC time as ISO 8601 ("2026-12-11T09:30:00Z").
std::string utc_now();

}  // namespace ulie::testkit
