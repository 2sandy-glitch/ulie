// SPDX-License-Identifier: Apache-2.0
// log_line.h: formats one log record as a JSON or text line (private to src/core).
#pragma once

#include <chrono>
#include <initializer_list>
#include <string>
#include <string_view>
#include <vector>

#include "ulie/log.h"

namespace ulie::detail {

// "2026-12-01T09:30:15.042Z": RFC 3339, UTC, milliseconds.
std::string rfc3339_millis(std::chrono::system_clock::time_point time);

// True if `key` equals one of `secret_keys`, ignoring ASCII case.
bool is_secret_log_key(std::string_view key, const std::vector<std::string>& secret_keys) noexcept;

struct LogRecord {
    std::chrono::system_clock::time_point time;
    LogLevel level = LogLevel::kInfo;
    std::string_view module;
    std::string_view msg;
    std::initializer_list<LogField> fields;
};

// One whole line ending in '\n'. Invalid UTF-8 is replaced, never thrown on.
std::string format_log_line(LogFormat format, const LogRecord& record,
                            const std::vector<std::string>& secret_keys);

}  // namespace ulie::detail
