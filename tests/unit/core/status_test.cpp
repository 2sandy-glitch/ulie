// SPDX-License-Identifier: Apache-2.0
// status_test.cpp: ulie::Status, ulie::Result<T>, error code names and the early-return macros.

#include "ulie/status.h"

#include <memory>
#include <string>
#include <string_view>
#include <utility>

#include <gtest/gtest.h>

namespace {

using ulie::ErrorCode;
using ulie::Result;
using ulie::Status;

TEST(Status, DefaultIsOk) {
    const Status s;
    EXPECT_TRUE(s.ok());
    EXPECT_EQ(s.code(), ErrorCode::kOk);
    EXPECT_TRUE(s.message().empty());
    EXPECT_EQ(s.to_string(), "Ok");
}

TEST(Status, NamedConstructorsSetCodeAndMessage) {
    const std::pair<Status, ErrorCode> cases[] = {
        {Status::invalid_argument("a"), ErrorCode::kInvalidArgument},
        {Status::out_of_range("a"), ErrorCode::kOutOfRange},
        {Status::not_found("a"), ErrorCode::kNotFound},
        {Status::already_exists("a"), ErrorCode::kAlreadyExists},
        {Status::unsupported("a"), ErrorCode::kUnsupported},
        {Status::resource_exhausted("a"), ErrorCode::kResourceExhausted},
        {Status::internal("a"), ErrorCode::kInternal},
        {Status::io_error("a"), ErrorCode::kIoError},
        {Status::parse_error("a"), ErrorCode::kParseError},
        {Status::cancelled("a"), ErrorCode::kCancelled},
        {Status::device_error("a"), ErrorCode::kDeviceError},
    };
    for (const auto& [status, code] : cases) {
        EXPECT_FALSE(status.ok());
        EXPECT_EQ(status.code(), code);
        EXPECT_EQ(status.message(), "a");
    }
}

TEST(Status, ToStringHasCodeNameAndMessage) {
    EXPECT_EQ(Status::not_found("no file x.bin").to_string(), "NotFound: no file x.bin");
    EXPECT_EQ(Status::internal("").to_string(), "Internal");
}

TEST(Status, OkCodeDropsMessage) {
    const Status s(ErrorCode::kOk, "ignored");
    EXPECT_TRUE(s.ok());
    EXPECT_TRUE(s.message().empty());
}

TEST(Status, Equality) {
    EXPECT_EQ(Status(), Status());
    EXPECT_EQ(Status::io_error("x"), Status::io_error("x"));
    EXPECT_NE(Status::io_error("x"), Status::io_error("y"));
    EXPECT_NE(Status::io_error("x"), Status::parse_error("x"));
}

TEST(ErrorCodeName, EveryCodeHasAUniqueName) {
    EXPECT_EQ(ulie::error_code_name(ErrorCode::kOk), "Ok");
    EXPECT_EQ(ulie::error_code_name(ErrorCode::kInvalidArgument), "InvalidArgument");
    EXPECT_EQ(ulie::error_code_name(ErrorCode::kOutOfRange), "OutOfRange");
    EXPECT_EQ(ulie::error_code_name(ErrorCode::kNotFound), "NotFound");
    EXPECT_EQ(ulie::error_code_name(ErrorCode::kAlreadyExists), "AlreadyExists");
    EXPECT_EQ(ulie::error_code_name(ErrorCode::kUnsupported), "Unsupported");
    EXPECT_EQ(ulie::error_code_name(ErrorCode::kResourceExhausted), "ResourceExhausted");
    EXPECT_EQ(ulie::error_code_name(ErrorCode::kInternal), "Internal");
    EXPECT_EQ(ulie::error_code_name(ErrorCode::kIoError), "IoError");
    EXPECT_EQ(ulie::error_code_name(ErrorCode::kParseError), "ParseError");
    EXPECT_EQ(ulie::error_code_name(ErrorCode::kCancelled), "Cancelled");
    EXPECT_EQ(ulie::error_code_name(ErrorCode::kDeviceError), "DeviceError");
}

TEST(ErrorCodeName, UnknownValueIsNamedUnknown) {
    // A value outside the enum on purpose.
    // NOLINTNEXTLINE(clang-analyzer-optin.core.EnumCastOutOfRange)
    const auto bad = static_cast<ErrorCode>(200);
    EXPECT_EQ(ulie::error_code_name(bad), "Unknown");
}

TEST(Result, HoldsValue) {
    const Result<int> r = 42;
    ASSERT_TRUE(r.ok());
    EXPECT_EQ(r.value(), 42);
    EXPECT_EQ(*r, 42);
    EXPECT_TRUE(r.status().ok());
    EXPECT_EQ(r.value_or(7), 42);
}

TEST(Result, HoldsError) {
    const Result<int> r = Status::out_of_range("index 9 >= 4");
    ASSERT_FALSE(r.ok());
    EXPECT_EQ(r.status().code(), ErrorCode::kOutOfRange);
    EXPECT_EQ(r.status().message(), "index 9 >= 4");
    EXPECT_EQ(r.value_or(7), 7);
}

TEST(Result, OkStatusBecomesInternalError) {
    // A Result must hold a value or a real error; an OK status with no value is a bug.
    const Result<int> r = Status();
    ASSERT_FALSE(r.ok());
    EXPECT_EQ(r.status().code(), ErrorCode::kInternal);
}

TEST(Result, ArrowReachesMembers) {
    Result<std::string> r = std::string("abc");
    ASSERT_TRUE(r.ok());
    EXPECT_EQ(r->size(), 3U);
}

TEST(Result, MoveOnlyValue) {
    Result<std::unique_ptr<int>> r = std::make_unique<int>(5);
    ASSERT_TRUE(r.ok());
    const std::unique_ptr<int> p = std::move(r).value();
    ASSERT_NE(p, nullptr);
    EXPECT_EQ(*p, 5);

    Result<std::unique_ptr<int>> e = Status::not_found("none");
    EXPECT_FALSE(e.ok());
    const std::unique_ptr<int> fallback = std::move(e).value_or(std::make_unique<int>(9));
    EXPECT_EQ(*fallback, 9);
}

TEST(Result, MovedErrorStatusKeepsMessage) {
    Result<std::unique_ptr<int>> e = Status::io_error("disk");
    const Status s = std::move(e).status();
    EXPECT_EQ(s, Status::io_error("disk"));
}

using ResultDeathTest = ::testing::Test;

TEST_F(ResultDeathTest, ValueOnErrorAborts) {
    GTEST_FLAG_SET(death_test_style, "threadsafe");
    const Result<int> r = Status::internal("boom");
    EXPECT_DEATH(static_cast<void>(r.value()), "value\\(\\) called on an error Result");
}

// Helpers for the macros: one step that may fail, and callers that use the macros.
Status check_positive(int x) {
    if (x <= 0) {
        return Status::invalid_argument("not positive");
    }
    return {};
}

Result<int> half_of_even(int x) {
    if (x % 2 != 0) {
        return Status::invalid_argument("odd");
    }
    return x / 2;
}

Status uses_return_if_error(int x, int* calls_after) {
    ULIE_RETURN_IF_ERROR(check_positive(x));
    ++*calls_after;
    return {};
}

Result<int> uses_assign_or_return(int x) {
    ULIE_ASSIGN_OR_RETURN(const int h, half_of_even(x));
    ULIE_ASSIGN_OR_RETURN(const int q, half_of_even(h));  // two uses in one scope
    return q + 1;
}

TEST(Macros, ReturnIfErrorStopsOnError) {
    int calls = 0;
    EXPECT_TRUE(uses_return_if_error(3, &calls).ok());
    EXPECT_EQ(calls, 1);
    const Status s = uses_return_if_error(-1, &calls);
    EXPECT_EQ(s.code(), ErrorCode::kInvalidArgument);
    EXPECT_EQ(calls, 1);
}

TEST(Macros, AssignOrReturnPassesValueOrError) {
    const Result<int> good = uses_assign_or_return(8);
    ASSERT_TRUE(good.ok());
    EXPECT_EQ(good.value(), 3);
    const Result<int> bad = uses_assign_or_return(6);  // 6 -> 3 -> odd
    ASSERT_FALSE(bad.ok());
    EXPECT_EQ(bad.status().message(), "odd");
}

}  // namespace
