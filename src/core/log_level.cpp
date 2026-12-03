// SPDX-License-Identifier: Apache-2.0
// log_level.cpp: names and parsers for LogLevel and LogFormat, and the default secret keys.

#include <string>
#include <string_view>
#include <vector>

#include "ulie/log.h"
#include "ulie/status.h"

namespace ulie {

std::string_view log_level_name(LogLevel level) noexcept {
    switch (level) {
        case LogLevel::kTrace:
            return "trace";
        case LogLevel::kDebug:
            return "debug";
        case LogLevel::kInfo:
            return "info";
        case LogLevel::kWarn:
            return "warn";
        case LogLevel::kError:
            return "error";
    }
    return "unknown";
}

Result<LogLevel> parse_log_level(std::string_view text) {
    for (const LogLevel level :
         {LogLevel::kTrace, LogLevel::kDebug, LogLevel::kInfo, LogLevel::kWarn, LogLevel::kError}) {
        if (text == log_level_name(level)) {
            return level;
        }
    }
    return Status::parse_error("unknown log level \"" + std::string(text) +
                               "\"; expected one of trace, debug, info, warn, error");
}

std::string_view log_format_name(LogFormat format) noexcept {
    switch (format) {
        case LogFormat::kJson:
            return "json";
        case LogFormat::kText:
            return "text";
    }
    return "unknown";
}

Result<LogFormat> parse_log_format(std::string_view text) {
    if (text == "json") {
        return LogFormat::kJson;
    }
    if (text == "text") {
        return LogFormat::kText;
    }
    return Status::parse_error("unknown log format \"" + std::string(text) +
                               "\"; expected json or text");
}

std::vector<std::string> default_secret_log_keys() {
    return {"api_key", "api-key", "apikey", "authorization", "password", "secret", "token"};
}

}  // namespace ulie
