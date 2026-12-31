// SPDX-License-Identifier: Apache-2.0
// api_server.cpp: the route table, auth, the small endpoints (/health, /ready, /v1/models,
// /metrics), error responses and request ids. Generation endpoints: generation.cpp.

#include "api_server.h"

#include <algorithm>
#include <array>
#include <cstdint>
#include <exception>
#include <mutex>
#include <optional>
#include <random>
#include <span>
#include <string>
#include <string_view>
#include <utility>

#include <nlohmann/json.hpp>

#include "server/http/api_error.h"
#include "server/http/http_server.h"
#include "server/openai/openai_json.h"
#include "server/runners/engine_channel.h"
#include "server/text/text_codec.h"
#include "ulie/log.h"

namespace ulie::server {

namespace {

using nlohmann::json;

constexpr std::string_view kModelsPrefix = "/v1/models/";

constexpr std::array<RouteInfo, 7> kRoutes{{
    {.method = "GET", .path = "/health", .auth = AuthClass::kPublic},
    {.method = "GET", .path = "/ready", .auth = AuthClass::kPublic},
    {.method = "GET", .path = "/metrics", .auth = AuthClass::kApiKey},
    {.method = "GET", .path = "/v1/models", .auth = AuthClass::kApiKey},
    {.method = "GET", .path = kModelsPrefix, .auth = AuthClass::kApiKey},
    {.method = "POST", .path = "/v1/chat/completions", .auth = AuthClass::kApiKey},
    {.method = "POST", .path = "/v1/completions", .auth = AuthClass::kApiKey},
}};

bool path_matches(const RouteInfo& route, std::string_view path) {
    if (route.path == kModelsPrefix) {
        return path.size() > kModelsPrefix.size() && path.starts_with(kModelsPrefix);
    }
    return route.path == path;
}

HttpResponse json_response(int status, const json& body) {
    HttpResponse res;
    res.status = status;
    res.body = dump_json(body);
    return res;
}

// The media type without its parameters and in any case: "Application/JSON; charset=utf-8" is JSON.
bool is_json(std::string_view content_type) {
    constexpr std::string_view kJson = "application/json";
    constexpr std::string_view kSpace = " \t";
    std::string_view type = content_type.substr(0, content_type.find(';'));
    type.remove_prefix(std::min(type.find_first_not_of(kSpace), type.size()));
    type = type.substr(0, type.find_last_not_of(kSpace) + 1);
    return std::ranges::equal(type, kJson, [](char a, char b) {
        return (a >= 'A' && a <= 'Z' ? static_cast<char>(a - 'A' + 'a') : a) == b;
    });
}

}  // namespace

ApiServer::ApiServer(ApiServerOptions options, EngineChannel& engine, const TextCodec& codec,
                     Logger* log)
    : options_(std::move(options)),
      engine_(engine),
      codec_(codec),
      log_(log),
      metrics_(options_.model.id, options_.model.backend, options_.model.device) {
}

std::span<const RouteInfo> ApiServer::routes() noexcept {
    return kRoutes;
}

void ApiServer::set_draining() noexcept {
    draining_.store(true);
    engine_.begin_drain();
}

std::string ApiServer::error_body(int status) {
    return dump_json(error_envelope(error_for_http_status(status)));
}

HttpResponse ApiServer::error_response(const ApiError& error) const {
    HttpResponse res = json_response(error.status, error_envelope(error));
    if (error.status == 503) {
        // Grows with the queue (NFR-R21), at least 1 s.
        const EngineStats stats = engine_.stats();
        const std::size_t seconds = std::max<std::size_t>(1, stats.waiting);
        res.headers.emplace_back("Retry-After", std::to_string(seconds));
    }
    return res;
}

HttpResponse ApiServer::handle(const HttpRequest& request) noexcept {
    std::string request_id;
    try {
        const std::string_view client_id = request.header("X-Request-Id");
        request_id = valid_client_request_id(client_id) ? std::string(client_id) : new_request_id();
        HttpResponse res = dispatch(request, request_id);
        res.headers.emplace_back("X-Request-Id", request_id);
        return res;
    } catch (const std::exception& e) {
        if (log_ != nullptr) {
            log_->error("server", "request failed",
                        {{"request_id", request_id}, {"what", std::string(e.what())}});
        }
    } catch (...) {
        if (log_ != nullptr) {
            log_->error("server", "request failed", {{"request_id", request_id}});
        }
    }
    try {
        HttpResponse res = json_response(
            500, error_envelope(ApiError::internal("internal error; request id " + request_id)));
        res.headers.emplace_back("X-Request-Id", request_id);
        return res;
    } catch (...) {
        HttpResponse res;
        res.status = 500;
        return res;
    }
}

HttpResponse ApiServer::dispatch(const HttpRequest& request, const std::string& request_id) {
    const RouteInfo* route = nullptr;
    bool path_known = false;
    bool path_public = false;
    for (const RouteInfo& r : kRoutes) {
        if (path_matches(r, request.path)) {
            path_known = true;
            path_public = r.auth == AuthClass::kPublic;
            if (r.method == request.method || (r.method == "GET" && request.method == "HEAD")) {
                route = &r;
                break;
            }
        }
    }
    // Every route except the public ones needs a key, unknown paths included (NFR-S13).
    // A public path stays public for every method, so a wrong method there gets 405, not 401.
    if (!path_public && !options_.keys.authorized(request.header("Authorization"))) {
        return error_response(ApiError::unauthorized());
    }
    if (route == nullptr) {
        return error_response(
            path_known ? ApiError::method_not_allowed(request.method + " is not allowed here")
                       : ApiError::not_found("unknown path"));
    }
    const std::string_view path = route->path;
    if (path == "/health") {
        return handle_health();
    }
    if (path == "/ready") {
        return handle_ready();
    }
    if (path == "/metrics") {
        return handle_metrics();
    }
    if (path == "/v1/models") {
        return handle_models();
    }
    if (path == kModelsPrefix) {
        return handle_model(std::string_view(request.path).substr(kModelsPrefix.size()));
    }
    // The rest is POST with a JSON body. A web page may send a body of another type, or without
    // one, to a server on the user's machine without a CORS preflight, so only declared JSON is
    // read.
    if (!is_json(request.header("Content-Type"))) {
        return error_response(ApiError::unsupported_media_type());
    }
    if (path == "/v1/chat/completions") {
        return handle_chat(request, request_id);
    }
    return handle_completion(request, request_id);
}

HttpResponse ApiServer::handle_health() {
    return json_response(200, {{"status", "ok"}});
}

HttpResponse ApiServer::handle_ready() const {
    const EngineState state = engine_.state();
    if (state == EngineState::kReady && !draining_.load()) {
        return json_response(200, {{"status", "ready"}});
    }
    const std::string_view name =
        draining_.load() ? std::string_view("draining") : engine_state_name(state);
    return json_response(503, {{"status", name}});
}

HttpResponse ApiServer::handle_models() const {
    const ModelCard& m = options_.model;
    const json card = {{"id", m.id},
                       {"object", "model"},
                       {"created", m.created},
                       {"owned_by", "ulie"},
                       {"ulie",
                        {{"source", m.source},
                         {"architecture", m.architecture},
                         {"backend", m.backend},
                         {"dtype", m.dtype},
                         {"engine", m.engine},
                         {"max_model_len", options_.limits.max_model_len}}}};
    return json_response(200, {{"object", "list"}, {"data", json::array({card})}});
}

HttpResponse ApiServer::handle_model(std::string_view id) const {
    if (id != options_.model.id) {
        return error_response(ApiError::model_not_found(id));
    }
    const ModelCard& m = options_.model;
    return json_response(
        200, {{"id", m.id}, {"object", "model"}, {"created", m.created}, {"owned_by", "ulie"}});
}

// Prometheus text (T18): engine gauges read now, request metrics as recorded at each finish.
HttpResponse ApiServer::handle_metrics() {
    HttpResponse res;
    res.content_type = "text/plain; version=0.0.4";
    res.body = metrics_.render(engine_.stats());
    return res;
}

std::optional<ApiError> ApiServer::check_model(const std::optional<std::string>& model) const {
    if (model.has_value() && *model != options_.model.id) {
        return ApiError::model_not_found(*model);
    }
    return std::nullopt;
}

bool valid_client_request_id(std::string_view id) noexcept {
    if (id.empty() || id.size() > 64) {
        return false;
    }
    return std::ranges::all_of(id, [](char c) {
        return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') ||
               c == '.' || c == '_' || c == '-';
    });
}

std::string new_request_id() {
    static std::mutex mutex;
    static std::mt19937_64 rng{std::random_device{}()};
    std::uint64_t a = 0;
    std::uint64_t b = 0;
    {
        const std::scoped_lock lock(mutex);
        a = rng();
        b = rng();
    }
    constexpr std::string_view kHex = "0123456789abcdef";
    std::string out(24, '0');
    for (std::size_t i = 0; i < 16; ++i) {
        out[i] = kHex[(a >> (4 * i)) & 0xFU];
    }
    for (std::size_t i = 16; i < 24; ++i) {
        out[i] = kHex[(b >> (4 * (i - 16))) & 0xFU];
    }
    return out;
}

}  // namespace ulie::server
