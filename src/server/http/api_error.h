// SPDX-License-Identifier: Apache-2.0
// server/http/api_error.h: OpenAI-style API errors: HTTP status plus the envelope
// {"error": {"message", "type", "param", "code"}} (NFR-R18, docs/nfr.md "Error schema").
#pragma once

#include <string>
#include <string_view>

#include <nlohmann/json.hpp>

#include "ulie/status.h"

namespace ulie::server {

struct ApiError {
    int status = 500;
    std::string type;     // invalid_request_error, authentication_error, not_found_error, ...
    std::string code;     // invalid_parameter, invalid_api_key, model_not_found, ...
    std::string param;    // the request field, or empty (written as null)
    std::string message;  // short; names the field and the limit; never echoes prompt or keys

    // 400 invalid_request_error. `code` defaults to invalid_parameter.
    static ApiError bad_request(std::string param, std::string message,
                                std::string code = "invalid_parameter");
    // 400 for a field ULIE accepts but cannot serve yet ("arrives in v0.2").
    static ApiError unsupported(std::string param, std::string message);
    static ApiError unauthorized();
    static ApiError model_not_found(std::string_view model);
    static ApiError not_found(std::string message);
    static ApiError method_not_allowed(std::string message);
    static ApiError too_large(std::string message);
    // 415: the body is not declared as application/json.
    static ApiError unsupported_media_type();
    // 503 server_error with code server_is_overloaded, draining or not_ready.
    static ApiError unavailable(std::string code, std::string message);
    static ApiError internal(std::string message);
};

// {"error": {...}}; param is null when empty.
nlohmann::json error_envelope(const ApiError& error);

// The error for a failed Status from the tokenizer or chat template (400 or 500).
ApiError error_from_status(const Status& status, std::string_view param);

// The error a plain status code of the HTTP library maps to (unknown paths, bad framing, 413).
ApiError error_for_http_status(int status);

}  // namespace ulie::server
