// SPDX-License-Identifier: Apache-2.0
// log_test.cpp: JSON Lines output, levels, request_id, redaction, text format, threads, ULIE_CHECK.

#include "ulie/log.h"

#include <cstddef>
#include <mutex>
#include <regex>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

#include <gtest/gtest.h>
#include <nlohmann/json.hpp>

#include "ulie/check.h"

namespace {

using ulie::LogFormat;
using ulie::Logger;
using ulie::LogLevel;
using ulie::LogOptions;

// Collects every line the logger writes.
class CapturedLines {
public:
    ulie::LogSink sink() {
        return [this](std::string_view line) {
            const std::scoped_lock lock(mutex_);
            lines_.emplace_back(line);
        };
    }

    std::vector<std::string> lines() const {
        const std::scoped_lock lock(mutex_);
        return lines_;
    }

private:
    mutable std::mutex mutex_;
    std::vector<std::string> lines_;
};

LogOptions options_for(CapturedLines& capture, LogLevel level = LogLevel::kTrace,
                       LogFormat format = LogFormat::kJson) {
    LogOptions options;
    options.level = level;
    options.format = format;
    options.sink = capture.sink();
    return options;
}

// Parses one line: it must end in exactly one '\n' and be one JSON object with the fixed fields.
nlohmann::json parse_line(const std::string& line) {
    EXPECT_FALSE(line.empty());
    EXPECT_EQ(line.back(), '\n');
    EXPECT_EQ(line.find('\n'), line.size() - 1) << line;
    nlohmann::json j = nlohmann::json::parse(line);  // throws (fails the test) if not JSON
    EXPECT_TRUE(j.is_object());
    static const std::regex rfc3339_millis(R"(^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}\.\d{3}Z$)");
    EXPECT_TRUE(std::regex_match(j.at("ts").get<std::string>(), rfc3339_millis)) << j.at("ts");
    EXPECT_TRUE(j.at("level").is_string());
    EXPECT_TRUE(j.at("module").is_string());
    EXPECT_TRUE(j.at("msg").is_string());
    return j;
}

TEST(LogLevelNames, RoundTrip) {
    for (const LogLevel level :
         {LogLevel::kTrace, LogLevel::kDebug, LogLevel::kInfo, LogLevel::kWarn, LogLevel::kError}) {
        const auto parsed = ulie::parse_log_level(ulie::log_level_name(level));
        ASSERT_TRUE(parsed.ok());
        EXPECT_EQ(*parsed, level);
    }
    EXPECT_FALSE(ulie::parse_log_level("INFO").ok());
    EXPECT_FALSE(ulie::parse_log_level("warning").ok());
    EXPECT_EQ(*ulie::parse_log_format("json"), LogFormat::kJson);
    EXPECT_EQ(*ulie::parse_log_format("text"), LogFormat::kText);
    EXPECT_FALSE(ulie::parse_log_format("xml").ok());
}

TEST(Logger, EveryLineIsJsonWithRequiredFields) {
    CapturedLines capture;
    Logger logger(options_for(capture));
    logger.trace("core", "t");
    logger.debug("core", "d");
    logger.info("loader", "loaded", {{"tensors", int64_t{311}}, {"mmap", true}, {"gb", 1.5}});
    logger.warn("core", "w", {{"note", "x"}});
    logger.error("core", "e");
    const auto lines = capture.lines();
    ASSERT_EQ(lines.size(), 5U);
    const char* const levels[] = {"trace", "debug", "info", "warn", "error"};
    for (size_t i = 0; i < lines.size(); ++i) {
        const nlohmann::json j = parse_line(lines[i]);
        EXPECT_EQ(j.at("level"), levels[i]);
    }
    const nlohmann::json info = parse_line(lines[2]);
    EXPECT_EQ(info.at("module"), "loader");
    EXPECT_EQ(info.at("msg"), "loaded");
    EXPECT_EQ(info.at("tensors"), 311);
    EXPECT_EQ(info.at("mmap"), true);
    EXPECT_DOUBLE_EQ(info.at("gb").get<double>(), 1.5);
}

TEST(Logger, FixedFieldsComeFirstInOrder) {
    CapturedLines capture;
    Logger logger(options_for(capture));
    logger.info("core", "hello", {{"a", int64_t{1}}});
    const std::string line = capture.lines().at(0);
    EXPECT_EQ(line.rfind(R"({"ts":")", 0), 0U) << line;
    EXPECT_NE(line.find(R"("level":"info","module":"core","msg":"hello","a":1})"),
              std::string::npos)
        << line;
}

TEST(Logger, LevelFilterDropsLowerLevels) {
    CapturedLines capture;
    Logger logger(options_for(capture, LogLevel::kWarn));
    EXPECT_FALSE(logger.enabled(LogLevel::kInfo));
    EXPECT_TRUE(logger.enabled(LogLevel::kWarn));
    logger.debug("core", "no");
    logger.info("core", "no");
    logger.warn("core", "yes");
    logger.error("core", "yes");
    const auto lines = capture.lines();
    ASSERT_EQ(lines.size(), 2U);
    EXPECT_EQ(parse_line(lines[0]).at("level"), "warn");
    EXPECT_EQ(parse_line(lines[1]).at("level"), "error");
}

TEST(Logger, ConfigureChangesLevelAndFormat) {
    CapturedLines capture;
    Logger logger(options_for(capture, LogLevel::kError));
    logger.info("core", "dropped");
    logger.configure(options_for(capture, LogLevel::kInfo, LogFormat::kText));
    logger.info("core", "kept");
    const auto lines = capture.lines();
    ASSERT_EQ(lines.size(), 1U);
    EXPECT_NE(lines[0].find("kept"), std::string::npos);
}

TEST(Logger, RequestIdIsAField) {
    CapturedLines capture;
    Logger logger(options_for(capture));
    logger.info("server", "request finished", {{"request_id", "req-42"}, {"tokens", int64_t{7}}});
    const nlohmann::json j = parse_line(capture.lines().at(0));
    EXPECT_EQ(j.at("request_id"), "req-42");
}

TEST(Logger, SecretFieldsAreRedacted) {
    CapturedLines capture;
    Logger logger(options_for(capture));
    logger.info("server", "auth",
                {{"api_key", "sk-123"}, {"Authorization", "Bearer sk-123"}, {"user", "bob"}});
    const std::string line = capture.lines().at(0);
    EXPECT_EQ(line.find("sk-123"), std::string::npos) << line;
    const nlohmann::json j = parse_line(line);
    EXPECT_EQ(j.at("api_key"), "<redacted>");
    EXPECT_EQ(j.at("Authorization"), "<redacted>");
    EXPECT_EQ(j.at("user"), "bob");
}

TEST(Logger, CustomSecretKeys) {
    CapturedLines capture;
    LogOptions options = options_for(capture);
    options.secret_keys = {"session"};
    Logger logger(options);
    logger.info("core", "m", {{"SESSION", "abc"}});
    EXPECT_EQ(parse_line(capture.lines().at(0)).at("SESSION"), "<redacted>");
}

TEST(Logger, ReservedFieldNamesArePrefixed) {
    CapturedLines capture;
    Logger logger(options_for(capture));
    logger.info("core", "real", {{"msg", "fake"}, {"level", "fake"}});
    const nlohmann::json j = parse_line(capture.lines().at(0));
    EXPECT_EQ(j.at("msg"), "real");
    EXPECT_EQ(j.at("level"), "info");
    EXPECT_EQ(j.at("field_msg"), "fake");
    EXPECT_EQ(j.at("field_level"), "fake");
}

TEST(Logger, NewlinesAndBadUtf8StayOneValidLine) {
    CapturedLines capture;
    Logger logger(options_for(capture));
    logger.info("core", "two\nlines\r\tand \"quotes\"");
    logger.info("core", std::string("bad \xff\xfe utf8"));
    const auto lines = capture.lines();
    ASSERT_EQ(lines.size(), 2U);
    EXPECT_EQ(parse_line(lines[0]).at("msg"), "two\nlines\r\tand \"quotes\"");
    parse_line(lines[1]);
}

TEST(Logger, TextFormatIsOneReadableLine) {
    CapturedLines capture;
    Logger logger(options_for(capture, LogLevel::kInfo, LogFormat::kText));
    logger.warn("loader", "slow\ndisk", {{"path", "/a b"}, {"n", int64_t{3}}, {"token", "x"}});
    const std::string line = capture.lines().at(0);
    static const std::regex text_pattern(
        R"(^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}\.\d{3}Z warn  loader: slow\\ndisk path="/a b" n=3 token="<redacted>"\n$)");
    EXPECT_TRUE(std::regex_match(line, text_pattern)) << line;
}

TEST(Logger, ConcurrentLoggingWritesWholeLines) {
    constexpr int kThreads = 8;
    constexpr int kLinesPerThread = 500;
    CapturedLines capture;
    Logger logger(options_for(capture));
    std::vector<std::thread> threads;
    threads.reserve(kThreads);
    for (int t = 0; t < kThreads; ++t) {
        threads.emplace_back([&logger, t] {
            for (int i = 0; i < kLinesPerThread; ++i) {
                logger.info("worker", "tick", {{"thread", int64_t{t}}, {"i", int64_t{i}}});
            }
        });
    }
    for (std::thread& th : threads) {
        th.join();
    }
    const auto lines = capture.lines();
    ASSERT_EQ(lines.size(), static_cast<size_t>(kThreads * kLinesPerThread));
    std::vector<int> per_thread(kThreads, 0);
    for (const std::string& line : lines) {
        const nlohmann::json j = parse_line(line);
        ++per_thread.at(j.at("thread").get<size_t>());
    }
    for (const int count : per_thread) {
        EXPECT_EQ(count, kLinesPerThread);
    }
}

TEST(Logger, ConfigureWhileLoggingIsSafe) {
    CapturedLines capture;
    Logger logger(options_for(capture));
    std::thread writer([&logger] {
        for (int i = 0; i < 1000; ++i) {
            logger.error("core", "x");
        }
    });
    for (int i = 0; i < 100; ++i) {
        logger.configure(options_for(capture, i % 2 == 0 ? LogLevel::kInfo : LogLevel::kError,
                                     i % 3 == 0 ? LogFormat::kText : LogFormat::kJson));
    }
    writer.join();
    EXPECT_EQ(capture.lines().size(), 1000U);
}

TEST(GlobalLogger, IsASingleInstance) {
    EXPECT_EQ(&ulie::global_logger(), &ulie::global_logger());
}

TEST(UlieCheckDeathTest, FailingCheckLogsAndAborts) {
    GTEST_FLAG_SET(death_test_style, "threadsafe");
    // volatile keeps the condition a run-time value (MSVC C4127 rejects a constant one).
    volatile int one = 1;
    EXPECT_DEATH(
        { ULIE_CHECK(one + one == 3, "maths is broken"); },
        R"("level":"error".*"msg":"check failed: maths is broken".*"cond":"one \+ one == 3")");
}

TEST(UlieCheck, PassingCheckDoesNothing) {
    int evaluated = 0;
    ULIE_CHECK(++evaluated == 1, "evaluated once");
    EXPECT_EQ(evaluated, 1);
}

}  // namespace
