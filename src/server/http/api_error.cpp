// SPDX-License-Identifier: Apache-2.0
// api_error.cpp: the OpenAI error envelope and the status-code table.

#include "server/http/api_error.h"

#include <string>
#include <string_view>
#include <utility>

#include <nlohmann/json.hpp>

#include "ulie/status.h"

namespace ulie::server {

ApiError ApiError::bad_request(std::string param, std::string message, std::string code) {
    return {.status = 400,
            .type = "invalid_request_error",
            .code = std::move(code),
            .param = std::move(param),
            .message = std::move(message)};
}

ApiError ApiError::unsupported(std::string param, std::string message) {
    return bad_request(std::move(param), std::move(message), "unsupported_parameter");
}

ApiError ApiError::unauthorized() {
    return {.status = 401,
            .type = "authentication_error",
            .code = "invalid_api_key",
            .param = "",
            .message = "missing or invalid API key; send 'Authorization: Bearer <key>'"};
}

ApiError ApiError::model_not_found(std::string_view model) {
    // The model name comes from the request; cap it so the body stays small.
    constexpr std::size_t kMaxEcho = 128;
    const std::string shown(model.substr(0, kMaxEcho));
    return {.status = 404,
            .type = "not_found_error",
            .code = "model_not_found",
            .param = "model",
            .message = "the model '" + shown + "' does not exist; see GET /v1/models"};
}

ApiError ApiError::not_found(std::string message) {
    return {.status = 404,
            .type = "not_found_error",
            .code = "not_found",
            .param = "",
            .message = std::move(message)};
}

ApiError ApiError::method_not_allowed(std::string message) {
    return {.status = 405,
            .type = "invalid_request_error",
            .code = "method_not_allowed",
            .param = "",
            .message = std::move(message)};
}

ApiError ApiError::unsupported_media_type() {
    return {.status = 415,
            .type = "invalid_request_error",
            .code = "unsupported_content_type",
            .param = "",
            .message = "unsupported media type; send the header 'Content-Type: application/json'"};
}

ApiError ApiError::too_large(std::string message) {
    return {.status = 413,
            .type = "invalid_request_error",
            .code = "request_too_large",
            .param = "",
            .message = std::move(message)};
}

ApiError ApiError::unavailable(std::string code, std::string message) {
    return {.status = 503,
            .type = "server_error",
            .code = std::move(code),
            .param = "",
            .message = std::move(message)};
}

ApiError ApiError::internal(std::string message) {
    return {.status = 500,
            .type = "server_error",
            .code = "internal_error",
            .param = "",
            .message = std::move(message)};
}

nlohmann::json error_envelope(const ApiError& error) {
    nlohmann::json body = {
        {"message", error.message}, {"type", error.type}, {"param", nullptr}, {"code", error.code}};
    if (!error.param.empty()) {
        body["param"] = error.param;
    }
    return {{"error", body}};
}

ApiError error_from_status(const Status& status, std::string_view param) {
    switch (status.code()) {
        case ErrorCode::kInvalidArgument:
        case ErrorCode::kOutOfRange:
        case ErrorCode::kParseError:
        case ErrorCode::kResourceExhausted:
        case ErrorCode::kNotFound:
        case ErrorCode::kUnsupported:
            return ApiError::bad_request(std::string(param), std::string(status.message()));
        default:
            return ApiError::internal("internal error while preparing the request");
    }
}

ApiError error_for_http_status(int status) {
    switch (status) {
        case 404:
            return ApiError::not_found("unknown path");
        case 405:
            return ApiError::method_not_allowed("method not allowed for this path");
        case 413:
            return ApiError::too_large("request body is over the max-body-bytes limit");
        case 414:
            return ApiError{.status = 414,
                            .type = "invalid_request_error",
                            .code = "uri_too_long",
                            .param = "",
                            .message = "request URI too long"};
        case 431:
            return ApiError{.status = 431,
                            .type = "invalid_request_error",
                            .code = "headers_too_large",
                            .param = "",
                            .message = "request headers too large"};
        default:
            break;
    }
    if (status >= 400 && status < 500) {
        ApiError e = ApiError::bad_request("", "malformed HTTP request", "bad_request");
        e.status = status;
        return e;
    }
    ApiError e = ApiError::internal("internal server error");
    e.status = status;
    return e;
}

}  // namespace ulie::server
