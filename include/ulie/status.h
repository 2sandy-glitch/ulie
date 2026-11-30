// SPDX-License-Identifier: Apache-2.0
// ulie/status.h: ErrorCode, Status and Result<T>, the exception-free error types of ULIE.
#pragma once

#include <cstdint>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>
#include <variant>

// How ULIE reports errors (docs/developer-guide/coding-standards.md section 3):
// - A function that can fail returns Status, or Result<T> when it also returns a value.
// - These types never throw. The only exception that can leave them is std::bad_alloc from the
//   message string, as with any std::string.
// - The future C ABI (include/ulie/ulie.h, after v0.1.0) maps a Status to an integer error code
//   plus a message buffer and catches everything at its border, so no C++ exception reaches C.

namespace ulie {

// Error categories. Keep the list short: the code says what kind of failure it is, the message
// says what exactly went wrong and how to fix it. Values are stable (the C ABI will reuse them).
enum class ErrorCode : uint8_t {
    kOk = 0,                 // not an error
    kInvalidArgument = 1,    // caller passed a bad value (bad shape, unknown name, null pointer)
    kOutOfRange = 2,         // index or size outside the valid range, or arithmetic overflow
    kNotFound = 3,           // a file, tensor, key or model that does not exist
    kAlreadyExists = 4,      // creating something that is already there
    kUnsupported = 5,        // valid request this build, device or view cannot serve
    kResourceExhausted = 6,  // out of memory, KV blocks, queue slots or a configured limit
    kInternal = 7,           // a ULIE bug: a broken invariant that could be reported, not aborted
    kIoError = 8,            // reading, writing or mapping a file or socket failed
    kParseError = 9,         // malformed input text or file format
    kCancelled = 10,         // the request was cancelled by the caller or by shutdown
    kDeviceError = 11,       // a GPU or other device call failed
};

// "InvalidArgument" for kInvalidArgument and so on; "Unknown" for a value outside the enum.
std::string_view error_code_name(ErrorCode code) noexcept;

// The result of an operation: OK, or an error code with a message. [[nodiscard]] on the class
// makes every function that returns a Status warn when the caller ignores it.
class [[nodiscard]] Status {
public:
    // OK.
    Status() noexcept = default;

    // An error. A kOk code makes an OK status and drops the message.
    Status(ErrorCode code, std::string message);

    static Status invalid_argument(std::string message);
    static Status out_of_range(std::string message);
    static Status not_found(std::string message);
    static Status already_exists(std::string message);
    static Status unsupported(std::string message);
    static Status resource_exhausted(std::string message);
    static Status internal(std::string message);
    static Status io_error(std::string message);
    static Status parse_error(std::string message);
    static Status cancelled(std::string message);
    static Status device_error(std::string message);

    [[nodiscard]] bool ok() const noexcept { return code_ == ErrorCode::kOk; }

    [[nodiscard]] ErrorCode code() const noexcept { return code_; }

    [[nodiscard]] std::string_view message() const noexcept { return message_; }

    // "Ok", "NotFound", or "NotFound: <message>".
    [[nodiscard]] std::string to_string() const;

    friend bool operator==(const Status& a, const Status& b) noexcept {
        return a.code_ == b.code_ && a.message_ == b.message_;
    }

private:
    ErrorCode code_ = ErrorCode::kOk;
    std::string message_;
};

namespace detail {
// Prints the error and aborts. Calling value() on an error Result is a programmer error, so it
// stops in every build type rather than returning garbage (coding standards: ULIE_CHECK rule).
[[noreturn]] void result_value_on_error(const Status& status) noexcept;
}  // namespace detail

// Holds a T or a non-OK Status. Use ok() before value(); value_or() needs no check.
template <class T>
class [[nodiscard]] Result {
    static_assert(!std::is_same_v<std::remove_cv_t<T>, Status>, "use Status, not Result<Status>");
    static_assert(!std::is_reference_v<T>, "Result<T&> is not supported; use a pointer");

public:
    // Implicit on purpose, so `return value;` and `return Status::...;` both work.
    // NOLINTNEXTLINE(google-explicit-constructor,hicpp-explicit-conversions)
    Result(T value) : storage_(std::in_place_index<0>, std::move(value)) {}

    // An OK status carries no value, so it is turned into an kInternal error.
    // NOLINTNEXTLINE(google-explicit-constructor,hicpp-explicit-conversions)
    Result(Status status) : storage_(std::in_place_index<1>, std::move(status)) {
        if (std::get_if<1>(&storage_)->ok()) {
            storage_.template emplace<1>(ErrorCode::kInternal,
                                         "Result was built from an OK Status without a value");
        }
    }

    [[nodiscard]] bool ok() const noexcept { return storage_.index() == 0; }

    // OK when a value is held, else the error.
    [[nodiscard]] Status status() const& {
        const Status* s = std::get_if<1>(&storage_);
        return s != nullptr ? *s : Status{};
    }

    [[nodiscard]] Status status() && {
        Status* s = std::get_if<1>(&storage_);
        return s != nullptr ? std::move(*s) : Status{};
    }

    // The value. Aborts with the error message if !ok().
    [[nodiscard]] T& value() & { return *checked_value(); }

    [[nodiscard]] const T& value() const& { return *checked_value(); }

    [[nodiscard]] T&& value() && { return std::move(*checked_value()); }

    [[nodiscard]] T& operator*() & { return value(); }

    [[nodiscard]] const T& operator*() const& { return value(); }

    [[nodiscard]] T&& operator*() && { return std::move(*this).value(); }

    [[nodiscard]] T* operator->() { return checked_value(); }

    [[nodiscard]] const T* operator->() const { return checked_value(); }

    // The value, or `fallback` when this holds an error.
    template <class U>
    [[nodiscard]] T value_or(U&& fallback) const& {
        return ok() ? *std::get_if<0>(&storage_) : static_cast<T>(std::forward<U>(fallback));
    }

    template <class U>
    [[nodiscard]] T value_or(U&& fallback) && {
        return ok() ? std::move(*std::get_if<0>(&storage_))
                    : static_cast<T>(std::forward<U>(fallback));
    }

private:
    [[nodiscard]] T* checked_value() {
        if (!ok()) {
            detail::result_value_on_error(*std::get_if<1>(&storage_));
        }
        return std::get_if<0>(&storage_);
    }

    [[nodiscard]] const T* checked_value() const {
        if (!ok()) {
            detail::result_value_on_error(*std::get_if<1>(&storage_));
        }
        return std::get_if<0>(&storage_);
    }

    std::variant<T, Status> storage_;
};

}  // namespace ulie

// Early-return helpers. Macros are the only way to return from the calling function, so the
// macro-usage lint is silenced for these two (and their name-pasting helpers) on purpose.
//
//   ULIE_RETURN_IF_ERROR(expr);          expr is a Status; returns it from the caller if not OK.
//   ULIE_ASSIGN_OR_RETURN(lhs, expr);    expr is a Result<T>; on error returns its Status, else
//                                        `lhs = value`. lhs may declare a variable:
//                                        ULIE_ASSIGN_OR_RETURN(const auto v, parse(x));
// The caller must return Status or a Result<U>. Each macro expands to an unbraced `if`, so never
// use one as the body of an if/else without braces (clang-format's InsertBraces adds them).
// bugprone-macro-parentheses is silenced because `lhs` may be a declaration and `tmp` a name,
// neither of which can be put in parentheses.

// NOLINTBEGIN(cppcoreguidelines-macro-usage,bugprone-macro-parentheses)
// An if with an initializer, not do { } while (false), so use sites pass the do-while lint.
#define ULIE_RETURN_IF_ERROR(expr)                                                    \
    if (::ulie::Status ulie_status_internal_ = (expr); !ulie_status_internal_.ok()) { \
        return ulie_status_internal_;                                                 \
    }

#define ULIE_STATUS_CONCAT_INNER(a, b) a##b
#define ULIE_STATUS_CONCAT(a, b) ULIE_STATUS_CONCAT_INNER(a, b)

#define ULIE_ASSIGN_OR_RETURN_IMPL(tmp, lhs, expr) \
    auto tmp = (expr);                             \
    if (!tmp.ok()) {                               \
        return std::move(tmp).status();            \
    }                                              \
    lhs = std::move(tmp).value()

#define ULIE_ASSIGN_OR_RETURN(lhs, expr) \
    ULIE_ASSIGN_OR_RETURN_IMPL(ULIE_STATUS_CONCAT(ulie_result_internal_, __LINE__), lhs, expr)
// NOLINTEND(cppcoreguidelines-macro-usage,bugprone-macro-parentheses)
