// SPDX-License-Identifier: Apache-2.0
// logger.cpp: the thread-safe Logger, its default stderr sink and the global logger.

#include <chrono>
#include <cstdio>
#include <exception>
#include <initializer_list>
#include <mutex>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "log_line.h"
#include "ulie/log.h"

namespace ulie {

namespace {

void write_stderr(std::string_view line) noexcept {
    // Write errors are ignored: there is nowhere left to report them.
    static_cast<void>(std::fwrite(line.data(), 1, line.size(), stderr));
    static_cast<void>(std::fflush(stderr));
}

}  // namespace

Logger::Logger(LogOptions options) {
    configure(std::move(options));
}

void Logger::configure(LogOptions options) {
    const std::scoped_lock lock(mutex_);
    level_.store(options.level, std::memory_order_relaxed);
    format_ = options.format;
    sink_ = std::move(options.sink);
    secret_keys_ = std::move(options.secret_keys);
}

void Logger::log(LogLevel level, std::string_view module, std::string_view msg,
                 std::initializer_list<LogField> fields) noexcept {
    if (!enabled(level)) {
        return;
    }
    try {
        const detail::LogRecord record{.time = std::chrono::system_clock::now(),
                                       .level = level,
                                       .module = module,
                                       .msg = msg,
                                       .fields = fields};
        // Format under the lock too: format and secret keys may change in configure(), and a
        // log line is short. The engine thread logs rarely (once per request finish, ADR-0019).
        const std::scoped_lock lock(mutex_);
        const std::string line = detail::format_log_line(format_, record, secret_keys_);
        if (sink_) {
            sink_(line);
        } else {
            write_stderr(line);
        }
    } catch (const std::exception&) {
        write_stderr("ulie: a log line could not be written\n");
    } catch (...) {
        write_stderr("ulie: a log line could not be written\n");
    }
}

Logger& global_logger() noexcept {
    static Logger logger;
    return logger;
}

}  // namespace ulie
