// SPDX-License-Identifier: Apache-2.0
// server/http/auth.h: static bearer API keys (ADR-0020 point 5, NFR-S13). Keys come from the
// ULIE_API_KEY environment variable and/or a key file; they are compared in constant time and
// never logged.
#pragma once

#include <cstddef>
#include <filesystem>
#include <string>
#include <string_view>
#include <vector>

#include "ulie/status.h"

namespace ulie::server {

// True when a == b. The time depends only on the lengths, not on where the bytes differ.
[[nodiscard]] bool constant_time_equal(std::string_view a, std::string_view b) noexcept;

class ApiKeys {
public:
    ApiKeys() = default;

    // `env_key` is the ULIE_API_KEY value (may be empty). `key_file` (may be empty) holds one key
    // per line; blank lines and lines starting with '#' are skipped, spaces are trimmed.
    // kNotFound / kIoError when the file cannot be read, kInvalidArgument when it has no key.
    // Messages name the file, never a key.
    static Result<ApiKeys> load(std::string_view env_key, const std::filesystem::path& key_file);

    // For tests.
    explicit ApiKeys(std::vector<std::string> keys) : keys_(std::move(keys)) {}

    // No keys: every route is open.
    [[nodiscard]] bool enabled() const noexcept { return !keys_.empty(); }

    [[nodiscard]] std::size_t count() const noexcept { return keys_.size(); }

    // Checks an Authorization header value ("Bearer <key>", scheme case-insensitive). Compares
    // against every key without stopping early.
    [[nodiscard]] bool authorized(std::string_view authorization) const noexcept;

private:
    std::vector<std::string> keys_;
};

}  // namespace ulie::server
