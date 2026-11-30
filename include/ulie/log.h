// SPDX-License-Identifier: Apache-2.0
// ulie/log.h: levels, formats and the thread-safe JSON Lines Logger.
#pragma once

#include <atomic>
#include <cstdint>
#include <functional>
#include <initializer_list>
#include <mutex>
#include <string>
#include <string_view>
#include <utility>
#include <variant>
#include <vector>

#include "ulie/status.h"

// How ULIE logs (docs/design/modules/core.md, ADR-0019):
// - One JSON object per line ("JSON Lines") on stderr by default. Fields: ts (RFC 3339 UTC with
//   milliseconds), level, module, msg, then the extra fields in call order (for example
//   request_id). A text format exists for people reading a terminal.
// - Never log secrets: a field whose key is in LogOptions::secret_keys is written as
//   "<redacted>". Prompt text is not logged by default (callers simply do not pass it).
// - Logging never throws and never stops the program; a failed write is dropped.

namespace ulie {

enum class LogLevel : uint8_t {
    kTrace = 0,
    kDebug = 1,
    kInfo = 2,
    kWarn = 3,
    kError = 4,
};

// "trace", "debug", "info", "warn", "error"; "unknown" for other values.
std::string_view log_level_name(LogLevel level) noexcept;

// Exact lower-case names above; anything else is a kParseError.
Result<LogLevel> parse_log_level(std::string_view text);

enum class LogFormat : uint8_t {
    kJson = 0,  // one JSON object per line (default; for machines)
    kText = 1,  // "<ts> <level> <module>: <msg> key=value ..." (for people)
};

// "json", "text"; "unknown" for other values.
std::string_view log_format_name(LogFormat format) noexcept;

Result<LogFormat> parse_log_format(std::string_view text);

// One extra key/value on a log line. Integers, floats and booleans stay typed in JSON.
using LogValue = std::variant<std::string, int64_t, double, bool>;

// Written as {"key", value} at call sites: logger.info("loader", "loaded", {{"tensors", n}}).
struct LogField {
    LogField(std::string field_key, LogValue field_value)
        : key(std::move(field_key)), value(std::move(field_value)) {}

    std::string key;
    LogValue value;
};

// Receives one finished line, including the trailing '\n'. Called with the logger's lock held,
// so lines from different threads never interleave.
using LogSink = std::function<void(std::string_view line)>;

// Keys whose values are always redacted, compared ignoring ASCII case.
std::vector<std::string> default_secret_log_keys();

struct LogOptions {
    LogLevel level = LogLevel::kInfo;
    LogFormat format = LogFormat::kJson;
    LogSink sink;  // empty: write to stderr
    std::vector<std::string> secret_keys = default_secret_log_keys();
};

// Thread-safe logger. The level check is a lock-free atomic load, so disabled levels cost almost
// nothing; an enabled line is formatted and written under one mutex, so lines never interleave.
class Logger {
public:
    explicit Logger(LogOptions options = {});

    // Replaces level, format, sink and secret keys. Safe while other threads log.
    void configure(LogOptions options);

    [[nodiscard]] bool enabled(LogLevel level) const noexcept {
        return level >= level_.load(std::memory_order_relaxed);
    }

    // Writes one line if `level` is enabled. Field keys that clash with the fixed fields (ts,
    // level, module, msg) are written with a "field_" prefix.
    void log(LogLevel level, std::string_view module, std::string_view msg,
             std::initializer_list<LogField> fields = {}) noexcept;

    void trace(std::string_view module, std::string_view msg,
               std::initializer_list<LogField> fields = {}) noexcept {
        log(LogLevel::kTrace, module, msg, fields);
    }

    void debug(std::string_view module, std::string_view msg,
               std::initializer_list<LogField> fields = {}) noexcept {
        log(LogLevel::kDebug, module, msg, fields);
    }

    void info(std::string_view module, std::string_view msg,
              std::initializer_list<LogField> fields = {}) noexcept {
        log(LogLevel::kInfo, module, msg, fields);
    }

    void warn(std::string_view module, std::string_view msg,
              std::initializer_list<LogField> fields = {}) noexcept {
        log(LogLevel::kWarn, module, msg, fields);
    }

    void error(std::string_view module, std::string_view msg,
               std::initializer_list<LogField> fields = {}) noexcept {
        log(LogLevel::kError, module, msg, fields);
    }

private:
    std::atomic<LogLevel> level_{LogLevel::kInfo};
    mutable std::mutex mutex_;  // guards everything below
    LogFormat format_ = LogFormat::kJson;
    LogSink sink_;
    std::vector<std::string> secret_keys_;
};

// The process-wide logger used by ULIE_CHECK and the ulie program. Starts at info, JSON, stderr.
Logger& global_logger() noexcept;

}  // namespace ulie
