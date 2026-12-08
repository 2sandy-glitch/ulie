// SPDX-License-Identifier: Apache-2.0
// shim_bridge.cpp: maps shim status codes to ULIE error codes.

#include "shim_bridge.h"

#include <string>

namespace ulie::tokenizer::detail {

namespace {

ErrorCode map_code(ulie_tok_status code) noexcept {
    switch (code) {
        case ULIE_TOK_OK:
            return ErrorCode::kOk;
        case ULIE_TOK_ERR_INVALID_ARGUMENT:
            return ErrorCode::kInvalidArgument;
        case ULIE_TOK_ERR_NOT_FOUND:
            return ErrorCode::kNotFound;
        case ULIE_TOK_ERR_IO:
            return ErrorCode::kIoError;
        case ULIE_TOK_ERR_PARSE:
            return ErrorCode::kParseError;
        // The template raised, or met a value it cannot use: the messages are at fault.
        case ULIE_TOK_ERR_TEMPLATE:
            return ErrorCode::kInvalidArgument;
        case ULIE_TOK_ERR_LIMIT_STEPS:
        case ULIE_TOK_ERR_LIMIT_OUTPUT:
        case ULIE_TOK_ERR_LIMIT_TIME:
            return ErrorCode::kResourceExhausted;
        case ULIE_TOK_ERR_ENCODE:
        case ULIE_TOK_ERR_PANIC:
        default:
            return ErrorCode::kInternal;
    }
}

}  // namespace

Status shim_status(ulie_tok_status code, std::string_view context) {
    if (code == ULIE_TOK_OK) {
        return {};
    }
    std::string message(context);
    const std::string detail = ulie_tok_last_error();
    if (!detail.empty()) {
        message += ": ";
        message += detail;
    }
    return {map_code(code), std::move(message)};
}

}  // namespace ulie::tokenizer::detail
