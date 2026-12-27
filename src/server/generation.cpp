// SPDX-License-Identifier: Apache-2.0
// generation.cpp: /v1/chat/completions and /v1/completions: parse, render and tokenize, check
// limits, submit to the engine, then answer as one JSON object or as an SSE stream.

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <ctime>
#include <functional>
#include <iterator>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include <nlohmann/json.hpp>

#include "api_server.h"
#include "sampler/token_logprobs.h"
#include "server/http/api_error.h"
#include "server/http/http_server.h"
#include "server/openai/openai_json.h"
#include "server/openai/request_types.h"
#include "server/runners/engine_channel.h"
#include "server/text/logprob_track.h"
#include "server/text/stop_matcher.h"
#include "server/text/text_codec.h"
#include "ulie/log.h"
#include "ulie/status.h"

namespace ulie::server {

namespace {

using nlohmann::json;
using Clock = std::chrono::steady_clock;

// Deeper bodies are refused before parsing (ADR-0020: hostile input).
constexpr int kMaxJsonDepth = 64;

std::optional<ApiError> parse_body(const HttpRequest& request, json& out) {
    if (request.body.empty()) {
        return ApiError::bad_request("", "the request body is empty; send a JSON object");
    }
    if (!json_depth_within(request.body, kMaxJsonDepth)) {
        return ApiError::bad_request("", "the JSON body is nested too deeply");
    }
    out = json::parse(request.body, nullptr, /*allow_exceptions=*/false);
    if (out.is_discarded()) {
        return ApiError::bad_request("", "the request body is not valid JSON", "invalid_json");
    }
    return std::nullopt;
}

}  // namespace

HttpResponse ApiServer::handle_chat(const HttpRequest& request, const std::string& request_id) {
    json body;
    if (auto e = parse_body(request, body)) {
        return error_response(*e);
    }
    ChatRequest chat;
    if (auto e = parse_chat_request(body, options_.limits, chat)) {
        return error_response(*e);
    }
    if (auto e = check_model(chat.params.model)) {
        return error_response(*e);
    }
    Result<std::vector<TokenId>> ids = codec_.encode_chat(chat.messages, chat.template_options);
    if (!ids.ok()) {
        return error_response(error_from_status(ids.status(), "messages"));
    }
    return generate(Endpoint::kChat, chat.params, std::move(ids).value(), std::nullopt, request,
                    request_id);
}

HttpResponse ApiServer::handle_completion(const HttpRequest& request,
                                          const std::string& request_id) {
    json body;
    if (auto e = parse_body(request, body)) {
        return error_response(*e);
    }
    CompletionRequest completion;
    if (auto e = parse_completion_request(body, options_.limits, completion)) {
        return error_response(*e);
    }
    if (auto e = check_model(completion.params.model)) {
        return error_response(*e);
    }
    std::vector<TokenId> prompt = std::move(completion.prompt_ids);
    if (completion.prompt_text.has_value()) {
        Result<std::vector<TokenId>> ids = codec_.encode_prompt(*completion.prompt_text);
        if (!ids.ok()) {
            return error_response(error_from_status(ids.status(), "prompt"));
        }
        prompt = std::move(ids).value();
    }
    constexpr std::int64_t kLegacyDefaultMaxTokens = 16;  // OpenAI's default for completions
    return generate(Endpoint::kCompletion, completion.params, std::move(prompt),
                    kLegacyDefaultMaxTokens, request, request_id);
}

HttpResponse ApiServer::generate(Endpoint endpoint, GenerationParams& params,
                                 std::vector<TokenId> prompt,
                                 std::optional<std::int64_t> default_max,
                                 const HttpRequest& request, const std::string& request_id) {
    if (log_ != nullptr && !params.ignored_fields.empty()) {
        std::string names;
        for (const std::string& name : params.ignored_fields) {
            names += names.empty() ? "" : ",";
            names += name;
        }
        log_->debug("server", "ignored request fields",
                    {{"request_id", request_id}, {"fields", names}});
    }
    std::int64_t max_tokens = 0;
    if (auto e = check_token_limits(static_cast<std::int64_t>(prompt.size()), params.max_tokens,
                                    default_max, options_.limits, max_tokens)) {
        return error_response(*e);
    }
    if (draining_.load()) {
        return error_response(ApiError::unavailable("draining", "the server is shutting down"));
    }

    auto gen = std::make_shared<Generation>();
    gen->id = next_id_.fetch_add(1);
    gen->prompt_tokens = static_cast<std::int64_t>(prompt.size());
    gen->decoder = codec_.make_decoder();
    gen->stops = StopMatcher(params.stop);
    if (params.sampling.logprobs.has_value()) {
        gen->logprobs.emplace();
    }
    gen->include_usage = params.include_usage;
    gen->received = request.received;
    gen->meta = {.endpoint = endpoint,
                 .id = request_id,
                 .created = static_cast<std::int64_t>(std::time(nullptr)),
                 .model = options_.model.id,
                 .system_fingerprint = options_.system_fingerprint};

    EngineRequest engine_request{.id = gen->id,
                                 .public_id = request_id,
                                 .prompt = std::move(prompt),
                                 .max_tokens = max_tokens,
                                 .sampling = params.sampling};
    Result<std::shared_ptr<RequestStream>> events = engine_.submit(std::move(engine_request));
    if (!events.ok()) {
        switch (events.status().code()) {
            case ErrorCode::kResourceExhausted:
                return error_response(
                    ApiError::unavailable("server_is_overloaded",
                                          "the server is busy; retry after the Retry-After time"));
            case ErrorCode::kCancelled:
                return error_response(
                    ApiError::unavailable("draining", "the server is shutting down"));
            case ErrorCode::kInvalidArgument:
                return error_response(
                    ApiError::bad_request("", std::string(events.status().message())));
            default:
                return error_response(
                    ApiError::internal("internal error; request id " + request_id));
        }
    }
    gen->events = std::move(events).value();
    if (log_ != nullptr) {
        log_->debug("server", "request admitted",
                    {{"request_id", request_id},
                     {"prompt_tokens", gen->prompt_tokens},
                     {"max_tokens", max_tokens},
                     {"stream", params.stream}});
    }

    if (!params.stream) {
        return respond_plain(gen, request);
    }
    HttpResponse res;
    res.content_type = "text/event-stream";
    res.headers = {{"Cache-Control", "no-cache"}, {"X-Accel-Buffering", "no"}};
    res.stream = [this, gen](StreamSink& sink) {
        stream_body(*gen, sink);
    };
    return res;
}

HttpResponse ApiServer::respond_plain(const std::shared_ptr<Generation>& gen,
                                      const HttpRequest& request) {
    std::string text;
    std::vector<LogprobEntry> logprobs;
    const Outcome outcome = drive(
        *gen,
        [&](std::string_view piece, std::vector<LogprobEntry> entries) {
            text += piece;
            std::ranges::move(entries, std::back_inserter(logprobs));
            return true;
        },
        [&request] { return !request.is_connection_closed(); });
    if (outcome.client_gone) {
        log_finish(*gen, "abort");
        return error_response(ApiError::internal("client disconnected"));
    }
    if (outcome.error.has_value()) {
        log_finish(*gen, "error");
        return error_response(*outcome.error);
    }
    log_finish(*gen, outcome.finish_reason);
    HttpResponse res;
    res.body = dump_json(completion_response(
        gen->meta, text, outcome.finish_reason,
        {.prompt_tokens = gen->prompt_tokens,
         .completion_tokens = gen->completion_tokens,
         .cached_tokens = gen->cached_tokens},
        gen->logprobs.has_value() ? logprobs_json(gen->meta.endpoint, logprobs) : json(nullptr)));
    return res;
}

void ApiServer::stream_body(Generation& gen, StreamSink& sink) {
    const bool chat = gen.meta.endpoint == Endpoint::kChat;
    auto last_write = Clock::now();
    const auto send = [&](const std::string& data) {
        last_write = Clock::now();
        return sink.write(data);
    };
    if (chat &&
        !send(sse_data(stream_chunk(gen.meta, "", "", /*role_chunk=*/true, gen.include_usage)))) {
        engine_.cancel(gen.id);
        log_finish(gen, "abort");
        return;
    }
    const Outcome outcome = drive(
        gen,
        [&](std::string_view piece, const std::vector<LogprobEntry>& entries) {
            const json logprobs = gen.logprobs.has_value()
                                      ? logprobs_json(gen.meta.endpoint, entries)
                                      : json(nullptr);
            return send(
                sse_data(stream_chunk(gen.meta, piece, "", false, gen.include_usage, logprobs)));
        },
        [&] {
            if (!sink.is_writable()) {
                return false;
            }
            if (Clock::now() - last_write >= options_.keep_alive_interval) {
                return send(sse_comment("keep-alive"));
            }
            return true;
        });
    if (outcome.client_gone) {
        log_finish(gen, "abort");
        return;
    }
    if (outcome.error.has_value()) {
        // The status is already 200: the failure is a final error event, then the stream ends.
        log_finish(gen, "error");
        static_cast<void>(send(sse_data(error_envelope(*outcome.error))));
        return;
    }
    log_finish(gen, outcome.finish_reason);
    if (!send(sse_data(
            stream_chunk(gen.meta, "", outcome.finish_reason, false, gen.include_usage)))) {
        return;
    }
    if (gen.include_usage &&
        !send(sse_data(usage_chunk(gen.meta, {.prompt_tokens = gen.prompt_tokens,
                                              .completion_tokens = gen.completion_tokens,
                                              .cached_tokens = gen.cached_tokens})))) {
        return;
    }
    static_cast<void>(send(sse_done()));
}

LogprobEntry ApiServer::logprob_entry(TokenId token, const sampler::TokenLogprobs& values) const {
    const auto named = [this](TokenId id, double logprob) {
        LogprobToken t{.id = id, .bytes = std::nullopt, .logprob = logprob};
        if (Result<std::string> bytes = codec_.token_bytes(id); bytes.ok()) {
            t.bytes = std::move(bytes).value();
        }
        return t;
    };
    LogprobEntry entry;
    entry.token = named(token, values.logprob);
    entry.top.reserve(values.top.size());
    for (const sampler::TokenLogprob& t : values.top) {
        entry.top.push_back(named(t.id, t.logprob));
    }
    return entry;
}

ApiServer::Outcome ApiServer::drive(Generation& gen, const TextFn& on_text,
                                    const std::function<bool()>& on_idle) {
    const auto gone = [&] {
        engine_.cancel(gen.id);
        return Outcome{.finish_reason = {}, .error = std::nullopt, .client_gone = true};
    };
    const auto failed = [&](ApiError error) {
        engine_.cancel(gen.id);
        return Outcome{.finish_reason = {}, .error = std::move(error), .client_gone = false};
    };
    const auto decode_error = [&] {
        return failed(ApiError::internal("detokenization failed; request id " + gen.meta.id));
    };
    const auto entries_for = [&gen](std::string_view text) {
        return gen.logprobs.has_value() ? gen.logprobs->release(text) : std::vector<LogprobEntry>{};
    };
    // The liveness check runs at least once per poll interval, also while tokens keep coming,
    // so a client that left is noticed even when no write would fail (plain requests).
    auto last_check = Clock::now();
    for (;;) {
        std::optional<EngineEvent> event = gen.events->next(options_.poll_interval);
        if (!event.has_value() || Clock::now() - last_check >= options_.poll_interval) {
            last_check = Clock::now();
            if (!on_idle()) {
                return gone();
            }
            if (!event.has_value()) {
                continue;
            }
        }
        gen.engine_times = event->times;
        gen.cached_tokens = event->cached_tokens;
        if (!event->tokens.empty()) {
            const Clock::time_point now = Clock::now();
            if (gen.first_token_seen == Clock::time_point{}) {
                gen.first_token_seen = now;
            } else {
                metrics_.observe_token_gap(
                    std::chrono::duration<double>(now - gen.last_token_seen).count(),
                    static_cast<std::int64_t>(event->tokens.size()));
            }
            gen.last_token_seen = now;
        }
        for (std::size_t i = 0; i < event->tokens.size(); ++i) {
            const TokenId token = event->tokens[i];
            ++gen.completion_tokens;
            Result<std::string> piece = gen.decoder->push(token);
            if (!piece.ok()) {
                return decode_error();
            }
            if (gen.logprobs.has_value() && i < event->logprobs.size()) {
                gen.logprobs->add(logprob_entry(token, event->logprobs[i]), *piece);
            }
            const StopMatcher::Output out = gen.stops.push(*piece);
            if (!out.text.empty() && !on_text(out.text, entries_for(out.text))) {
                return gone();
            }
            if (out.stopped) {
                engine_.cancel(gen.id);  // a stop string ended it; the engine may still run
                return Outcome{
                    .finish_reason = "stop", .error = std::nullopt, .client_gone = false};
            }
        }
        switch (event->finish) {
            case FinishReason::kNone:
                continue;
            case FinishReason::kStop:
            case FinishReason::kLength: {
                Result<std::string> tail = gen.decoder->finish();
                if (!tail.ok()) {
                    return decode_error();
                }
                if (gen.logprobs.has_value()) {
                    gen.logprobs->add_text(*tail);
                }
                const StopMatcher::Output out = gen.stops.push(*tail);
                std::string text = out.text;
                if (!out.stopped) {
                    text += gen.stops.flush();
                }
                std::vector<LogprobEntry> entries = entries_for(text);
                // Cut by max_tokens: every token is part of the answer, also one without text.
                // Ended by a stop: what is left is the end-of-sequence id or the stop string.
                if (gen.logprobs.has_value() && !out.stopped &&
                    event->finish == FinishReason::kLength) {
                    std::ranges::move(gen.logprobs->release_all(), std::back_inserter(entries));
                }
                if ((!text.empty() || !entries.empty()) && !on_text(text, std::move(entries))) {
                    return gone();
                }
                const std::string_view reason =
                    out.stopped ? std::string_view("stop") : finish_reason_name(event->finish);
                return Outcome{.finish_reason = std::string(reason),
                               .error = std::nullopt,
                               .client_gone = false};
            }
            case FinishReason::kAbort:
                return failed(ApiError::unavailable(
                    "draining", "the request was cancelled because the server is shutting down"));
            case FinishReason::kError:
                return failed(ApiError::internal("generation failed; request id " + gen.meta.id));
        }
    }
}

void ApiServer::log_finish(const Generation& gen, std::string_view finish) {
    const RequestTiming t = request_timing(gen.received, gen.first_token_seen, gen.last_token_seen,
                                           Clock::now(), gen.completion_tokens, gen.engine_times);
    metrics_.record_finish(t, finish, gen.prompt_tokens, gen.completion_tokens);
    if (log_ == nullptr) {
        return;
    }
    // Milliseconds; -1 where the request never got that far (no token yet, never scheduled).
    const auto ms = [](std::optional<double> s) {
        return s.has_value() ? *s * 1000.0 : -1.0;
    };
    log_->info(
        "server", "request finished",
        {{"request_id", gen.meta.id},
         {"endpoint", std::string(gen.meta.endpoint == Endpoint::kChat ? "chat" : "completions")},
         {"prompt_tokens", gen.prompt_tokens},
         {"completion_tokens", gen.completion_tokens},
         {"finish_reason", std::string(finish)},
         {"queue_ms", ms(t.queue_s)},
         {"prefill_ms", ms(t.prefill_s)},
         {"ttft_ms", ms(t.ttft_s)},
         {"decode_ms", ms(t.decode_s)},
         {"itl_ms", t.itl_mean_s * 1000.0},
         {"e2e_ms", t.e2e_s * 1000.0}});
}

}  // namespace ulie::server
