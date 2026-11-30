// SPDX-License-Identifier: Apache-2.0
// log_line.cpp: JSON Lines and text formatting of a log record.

#include "log_line.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <format>
#include <string>
#include <string_view>
#include <type_traits>
#include <variant>
#include <vector>

#include <nlohmann/json.hpp>

#include "ulie/log.h"

namespace ulie::detail {

namespace {

constexpr std::string_view kRedacted = "<redacted>";
constexpr std::array<std::string_view, 4> kFixedKeys = {"ts", "level", "module", "msg"};

constexpr char ascii_lower(char c) noexcept {
    return (c >= 'A' && c <= 'Z') ? static_cast<char>(c - 'A' + 'a') : c;
}

bool equals_ignore_case(std::string_view a, std::string_view b) noexcept {
    if (a.size() != b.size()) {
        return false;
    }
    for (size_t i = 0; i < a.size(); ++i) {
        if (ascii_lower(a[i]) != ascii_lower(b[i])) {
            return false;
        }
    }
    return true;
}

std::string field_key(std::string_view key) {
    for (const std::string_view fixed : kFixedKeys) {
        if (key == fixed) {
            return "field_" + std::string(key);
        }
    }
    return std::string(key);
}

nlohmann::ordered_json field_value(const LogField& field,
                                   const std::vector<std::string>& secret_keys) {
    if (is_secret_log_key(field.key, secret_keys)) {
        return kRedacted;
    }
    return std::visit([](const auto& v) { return nlohmann::ordered_json(v); }, field.value);
}

// JSON dump that replaces invalid UTF-8 instead of throwing.
std::string dump(const nlohmann::ordered_json& j) {
    return j.dump(-1, ' ', false, nlohmann::ordered_json::error_handler_t::replace);
}

std::string json_line(const LogRecord& record, const std::vector<std::string>& secret_keys) {
    nlohmann::ordered_json j;
    j["ts"] = rfc3339_millis(record.time);
    j["level"] = log_level_name(record.level);
    j["module"] = record.module;
    j["msg"] = record.msg;
    for (const LogField& field : record.fields) {
        j[field_key(field.key)] = field_value(field, secret_keys);
    }
    std::string line = dump(j);
    line += '\n';
    return line;
}

// The message escaped like a JSON string, without the quotes: one line, readable.
std::string escaped(std::string_view text) {
    const std::string quoted = dump(nlohmann::ordered_json(text));
    return quoted.substr(1, quoted.size() - 2);
}

std::string text_line(const LogRecord& record, const std::vector<std::string>& secret_keys) {
    std::string line =
        std::format("{} {:<5} {}: {}", rfc3339_millis(record.time), log_level_name(record.level),
                    record.module, escaped(record.msg));
    for (const LogField& field : record.fields) {
        line += ' ';
        line += field.key;
        line += '=';
        line += dump(field_value(field, secret_keys));  // strings keep their quotes
    }
    line += '\n';
    return line;
}

}  // namespace

std::string rfc3339_millis(std::chrono::system_clock::time_point time) {
    return std::format("{:%FT%T}Z", std::chrono::floor<std::chrono::milliseconds>(time));
}

bool is_secret_log_key(std::string_view key, const std::vector<std::string>& secret_keys) noexcept {
    return std::ranges::any_of(
        secret_keys, [key](const std::string& secret) { return equals_ignore_case(key, secret); });
}

std::string format_log_line(LogFormat format, const LogRecord& record,
                            const std::vector<std::string>& secret_keys) {
    return format == LogFormat::kText ? text_line(record, secret_keys)
                                      : json_line(record, secret_keys);
}

}  // namespace ulie::detail
