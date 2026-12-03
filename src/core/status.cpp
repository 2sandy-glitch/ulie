// SPDX-License-Identifier: Apache-2.0
// status.cpp: error code names, Status constructors and the Result misuse abort.

#include "ulie/status.h"

#include <cstdio>
#include <cstdlib>
#include <string>
#include <string_view>
#include <utility>

namespace ulie {

std::string_view error_code_name(ErrorCode code) noexcept {
    switch (code) {
        case ErrorCode::kOk:
            return "Ok";
        case ErrorCode::kInvalidArgument:
            return "InvalidArgument";
        case ErrorCode::kOutOfRange:
            return "OutOfRange";
        case ErrorCode::kNotFound:
            return "NotFound";
        case ErrorCode::kAlreadyExists:
            return "AlreadyExists";
        case ErrorCode::kUnsupported:
            return "Unsupported";
        case ErrorCode::kResourceExhausted:
            return "ResourceExhausted";
        case ErrorCode::kInternal:
            return "Internal";
        case ErrorCode::kIoError:
            return "IoError";
        case ErrorCode::kParseError:
            return "ParseError";
        case ErrorCode::kCancelled:
            return "Cancelled";
        case ErrorCode::kDeviceError:
            return "DeviceError";
    }
    return "Unknown";
}

Status::Status(ErrorCode code, std::string message) : code_(code) {
    if (code != ErrorCode::kOk) {
        message_ = std::move(message);
    }
}

Status Status::invalid_argument(std::string message) {
    return {ErrorCode::kInvalidArgument, std::move(message)};
}

Status Status::out_of_range(std::string message) {
    return {ErrorCode::kOutOfRange, std::move(message)};
}

Status Status::not_found(std::string message) {
    return {ErrorCode::kNotFound, std::move(message)};
}

Status Status::already_exists(std::string message) {
    return {ErrorCode::kAlreadyExists, std::move(message)};
}

Status Status::unsupported(std::string message) {
    return {ErrorCode::kUnsupported, std::move(message)};
}

Status Status::resource_exhausted(std::string message) {
    return {ErrorCode::kResourceExhausted, std::move(message)};
}

Status Status::internal(std::string message) {
    return {ErrorCode::kInternal, std::move(message)};
}

Status Status::io_error(std::string message) {
    return {ErrorCode::kIoError, std::move(message)};
}

Status Status::parse_error(std::string message) {
    return {ErrorCode::kParseError, std::move(message)};
}

Status Status::cancelled(std::string message) {
    return {ErrorCode::kCancelled, std::move(message)};
}

Status Status::device_error(std::string message) {
    return {ErrorCode::kDeviceError, std::move(message)};
}

std::string Status::to_string() const {
    std::string out(error_code_name(code_));
    if (!message_.empty()) {
        out += ": ";
        out += message_;
    }
    return out;
}

namespace detail {

void result_value_on_error(const Status& status) noexcept {
    // Raw stdio writes, not iostream, printf or the logger: this runs on a broken invariant, so it
    // must not depend on other modules. Write errors are ignored: the process aborts next anyway.
    const auto put = [](std::string_view text) noexcept {
        static_cast<void>(std::fwrite(text.data(), 1, text.size(), stderr));
    };
    put("ulie: value() called on an error Result (");
    put(error_code_name(status.code()));
    put(": ");
    put(status.message());
    put(")\n");
    std::abort();
}

}  // namespace detail

}  // namespace ulie
