// SPDX-License-Identifier: Apache-2.0
// auth.cpp: constant-time key compare and key loading.

#include "server/http/auth.h"

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <string>
#include <string_view>
#include <system_error>
#include <utility>
#include <vector>

#include "ulie/status.h"

namespace ulie::server {

namespace {

std::string_view trim(std::string_view s) noexcept {
    constexpr std::string_view kSpace = " \t\r\n";
    const std::size_t begin = s.find_first_not_of(kSpace);
    if (begin == std::string_view::npos) {
        return {};
    }
    const std::size_t end = s.find_last_not_of(kSpace);
    return s.substr(begin, end - begin + 1);
}

bool iequals_ascii(std::string_view a, std::string_view b) noexcept {
    if (a.size() != b.size()) {
        return false;
    }
    for (std::size_t i = 0; i < a.size(); ++i) {
        const auto lower = [](char c) {
            return c >= 'A' && c <= 'Z' ? static_cast<char>(c + 32) : c;
        };
        if (lower(a[i]) != lower(b[i])) {
            return false;
        }
    }
    return true;
}

}  // namespace

bool constant_time_equal(std::string_view a, std::string_view b) noexcept {
    // Walk the longer length so the time does not reveal the first difference; a length
    // mismatch is folded into the result.
    const std::size_t n = a.size() > b.size() ? a.size() : b.size();
    auto diff = static_cast<std::uint8_t>(a.size() == b.size() ? 0 : 1);
    for (std::size_t i = 0; i < n; ++i) {
        const auto x = static_cast<std::uint8_t>(i < a.size() ? a[i] : 0);
        const auto y = static_cast<std::uint8_t>(i < b.size() ? b[i] : 0);
        diff = static_cast<std::uint8_t>(diff | (x ^ y));
    }
    // A volatile read keeps the compiler from turning the loop into an early exit.
    const volatile std::uint8_t result = diff;
    return result == 0;
}

Result<ApiKeys> ApiKeys::load(std::string_view env_key, const std::filesystem::path& key_file) {
    std::vector<std::string> keys;
    if (const std::string_view k = trim(env_key); !k.empty()) {
        keys.emplace_back(k);
    }
    if (!key_file.empty()) {
        std::error_code ec;
        if (!std::filesystem::is_regular_file(key_file, ec)) {
            return Status::not_found("API key file \"" + key_file.string() +
                                     "\" does not exist or is not a file");
        }
        std::ifstream in(key_file, std::ios::binary);
        if (!in) {
            return Status::io_error("cannot read API key file \"" + key_file.string() + "\"");
        }
        std::string line;
        std::size_t found = 0;
        while (std::getline(in, line)) {
            const std::string_view k = trim(line);
            if (k.empty() || k.front() == '#') {
                continue;
            }
            keys.emplace_back(k);
            ++found;
        }
        if (found == 0) {
            return Status::invalid_argument("API key file \"" + key_file.string() +
                                            "\" holds no key");
        }
    }
    return ApiKeys(std::move(keys));
}

bool ApiKeys::authorized(std::string_view authorization) const noexcept {
    if (keys_.empty()) {
        return true;
    }
    const std::string_view value = trim(authorization);
    constexpr std::string_view kScheme = "bearer ";
    if (value.size() <= kScheme.size() ||
        !iequals_ascii(value.substr(0, kScheme.size()), kScheme)) {
        return false;
    }
    const std::string_view token = trim(value.substr(kScheme.size()));
    bool ok = false;
    for (const std::string& key : keys_) {
        ok = constant_time_equal(token, key) || ok;  // no short-circuit on a match
    }
    return ok;
}

}  // namespace ulie::server
