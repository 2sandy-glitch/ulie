// SPDX-License-Identifier: Apache-2.0
// server/api_server.h: the OpenAI-compatible API (ADR-0011): routing with an auth class per
// route, request parsing and limits, generation through an EngineChannel, plain JSON and SSE
// responses, OpenAI-style errors. Independent of the HTTP library (it sees HttpRequest only).
#pragma once

#include <atomic>
#include <chrono>
#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include <nlohmann/json.hpp>

#include "sampler/token_logprobs.h"
#include "server/http/api_error.h"
#include "server/http/auth.h"
#include "server/http/http_server.h"
#include "server/openai/openai_json.h"
#include "server/openai/request_types.h"
#include "server/runners/engine_channel.h"
#include "server/text/logprob_track.h"
#include "server/text/stop_matcher.h"
#include "server/text/text_codec.h"
#include "server_metrics.h"
#include "ulie/log.h"

namespace ulie::server {

// What GET /v1/models reports (FR-A08).
struct ModelCard {
    std::string id;            // the served name; requests must use it
    std::int64_t created = 0;  // Unix seconds (server start)
    std::string source;        // model folder
    std::string architecture;
    std::string backend = "cpu";
    std::string device = "cpu";  // the --device spelling: "cpu", "cuda:0", "hip:1"
    std::string dtype = "f32";
    std::string engine = "serial";  // "batch" (T15 engine loop), "serial" or "fake"
};

struct ApiServerOptions {
    ModelCard model;
    RequestLimits limits;
    ApiKeys keys;
    std::string system_fingerprint = "ulie";
    // SSE comment interval while no token arrives, and how often a waiting request checks that
    // its client is still connected.
    std::chrono::milliseconds keep_alive_interval{15000};
    std::chrono::milliseconds poll_interval{250};
};

enum class AuthClass : std::uint8_t {
    kPublic = 0,  // /health and /ready only
    kApiKey = 1,  // everything else, including unknown paths
};

struct RouteInfo {
    std::string_view method;
    std::string_view path;  // exact match; "/v1/models/" also matches by prefix
    AuthClass auth;
};

class ApiServer {
public:
    // `engine`, `codec` and `log` must outlive the server; `log` may be null.
    ApiServer(ApiServerOptions options, EngineChannel& engine, const TextCodec& codec, Logger* log);

    // The one HTTP handler: auth, routing, the endpoint. Never throws. A streamed response uses the
    // server until it is destroyed, so it must not outlive it: destroy the HttpServer first.
    [[nodiscard]] HttpResponse handle(const HttpRequest& request) noexcept;

    // The JSON body for a status the HTTP library produced by itself (413, 400 framing, ...).
    [[nodiscard]] static std::string error_body(int status);

    // /ready turns false and new generation requests get 503 draining.
    void set_draining() noexcept;

    // The route table (FR-A12): every route with its auth class.
    [[nodiscard]] static std::span<const RouteInfo> routes() noexcept;

private:
    // One answer of a generation (n > 1: several, ST3).
    struct Choice {
        std::unique_ptr<TokenDecoder> decoder;
        StopMatcher stops{{}};
        std::optional<LogprobTrack> logprobs;  // set when the request asked for them
        std::string finish_reason;             // "stop" or "length" once ended
        std::int64_t completion_tokens = 0;
        // T18 timings: server clock points and the engine's times from the latest event.
        Clock::time_point first_token_seen{};
        Clock::time_point last_token_seen{};
        EngineTimes engine_times;
    };

    // One running generation, owned by the response that delivers it. A response may be dropped
    // before its body ran (the client left before the headers, or the server stops); the
    // destructor then cancels the request and records its end.
    struct Generation {
        explicit Generation(ApiServer& api) : server(api) {}

        Generation(const Generation&) = delete;
        Generation& operator=(const Generation&) = delete;
        Generation(Generation&&) = delete;
        Generation& operator=(Generation&&) = delete;
        ~Generation();

        ApiServer& server;
        RequestId id = 0;
        std::shared_ptr<RequestStream> events;  // null until the engine has taken the request
        bool ended = false;                     // log_finish() ran
        std::vector<Choice> choices;
        std::int64_t prompt_tokens = 0;
        std::int64_t cached_tokens = 0;
        ResponseMeta meta;
        bool include_usage = false;
        Clock::time_point received{};

        // Prompt tokens once, the output tokens of every choice.
        [[nodiscard]] Usage usage() const;
        // For the metrics: "stop" when every choice stopped, else "length".
        [[nodiscard]] std::string_view finish_reason() const;
    };

    struct Outcome {
        std::optional<ApiError> error;  // the engine failed or the server is shutting down
        bool client_gone = false;
    };

    HttpResponse dispatch(const HttpRequest& request, const std::string& request_id);
    [[nodiscard]] static HttpResponse handle_health();
    [[nodiscard]] HttpResponse handle_ready() const;
    [[nodiscard]] HttpResponse handle_models() const;
    [[nodiscard]] HttpResponse handle_model(std::string_view id) const;
    [[nodiscard]] HttpResponse handle_metrics();
    HttpResponse handle_chat(const HttpRequest& request, const std::string& request_id);
    HttpResponse handle_completion(const HttpRequest& request, const std::string& request_id);

    // Tokenizes `text`, unless it is sure to be over the prompt limit. `param` names its field.
    [[nodiscard]] std::optional<ApiError> encode_within_limit(std::string_view text,
                                                              bool add_special,
                                                              const std::string& param,
                                                              std::vector<TokenId>& ids) const;
    // Limits, admission and the response for both generation endpoints.
    HttpResponse generate(Endpoint endpoint, GenerationParams& params, std::vector<TokenId> prompt,
                          std::optional<std::int64_t> default_max, const HttpRequest& request,
                          const std::string& request_id);
    HttpResponse respond_plain(const std::shared_ptr<Generation>& gen, const HttpRequest& request);
    void stream_body(Generation& gen, StreamSink& sink);

    // What a response does with the events of a generation; false from any: the client is gone.
    struct Handlers {
        // Sendable text of a choice and the log-probabilities of its tokens (empty when not asked
        // for).
        std::function<bool(std::size_t, std::string_view, std::vector<LogprobEntry>)> on_text;
        std::function<bool(std::size_t)> on_finish;  // the choice's finish_reason is set
        std::function<bool()> on_idle;               // at least once per poll interval
    };

    // Reads events until every choice has ended, or an error or a lost client ends the request.
    Outcome drive(Generation& gen, const Handlers& handlers);
    // Decodes one event of a choice; an outcome when it ends the whole request.
    std::optional<Outcome> handle_event(Generation& gen, const EngineEvent& event,
                                        const Handlers& handlers);

    // The engine's log-probabilities of one token with the token texts filled in.
    [[nodiscard]] LogprobEntry logprob_entry(TokenId token,
                                             const sampler::TokenLogprobs& values) const;

    [[nodiscard]] std::optional<ApiError> check_model(
        const std::optional<std::string>& model) const;
    [[nodiscard]] HttpResponse error_response(const ApiError& error) const;
    // Records the request's metrics and writes its one finish line (T18). Call it once.
    void log_finish(Generation& gen, std::string_view finish);
    // Ends a request whose response is dropped before log_finish() ran.
    void abandon(Generation& gen) noexcept;

    ApiServerOptions options_;
    EngineChannel& engine_;
    const TextCodec& codec_;
    Logger* log_;
    std::atomic<bool> draining_{false};
    std::atomic<RequestId> next_id_{1};
    ServerMetrics metrics_;
};

// Request ids (NFR-LG08): a client X-Request-Id of 1-64 characters from [A-Za-z0-9._-] is
// reused; otherwise a new random id is made.
[[nodiscard]] bool valid_client_request_id(std::string_view id) noexcept;
[[nodiscard]] std::string new_request_id();

}  // namespace ulie::server
