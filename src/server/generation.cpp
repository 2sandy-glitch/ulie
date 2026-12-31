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
    const Result<std::string> text = codec_.render_chat(chat.messages, chat.template_options);
    if (!text.ok()) {
        return error_response(error_from_status(text.status(), "messages"));
    }
    std::vector<TokenId> prompt;
    if (auto e = encode_within_limit(*text, /*add_special=*/false, "messages", prompt)) {
        return error_response(*e);
    }
    return generate(Endpoint::kChat, chat.params, std::move(prompt), std::nullopt, request,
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
        if (auto e = encode_within_limit(*completion.prompt_text, /*add_special=*/true, "prompt",
                                         prompt)) {
            return error_response(*e);
        }
    }
    constexpr std::int64_t kLegacyDefaultMaxTokens = 16;  // OpenAI's default for completions
    return generate(Endpoint::kCompletion, completion.params, std::move(prompt),
                    kLegacyDefaultMaxTokens, request, request_id);
}

std::optional<ApiError> ApiServer::encode_within_limit(std::string_view text, bool add_special,
                                                       const std::string& param,
                                                       std::vector<TokenId>& ids) const {
    // Tokenizing a long text costs seconds and hundreds of MiB, so one that cannot fit is refused
    // first. A token spells at least one byte: a text of few bytes needs no check.
    if (std::cmp_greater(text.size(), options_.limits.max_prompt_tokens)) {
        if (auto e = check_min_tokens(codec_.min_tokens(text), options_.limits)) {
            return e;
        }
    }
    Result<std::vector<TokenId>> encoded = codec_.encode(text, add_special);
    if (!encoded.ok()) {
        return error_from_status(encoded.status(), param);
    }
    ids = std::move(encoded).value();
    return std::nullopt;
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

    auto gen = std::make_shared<Generation>(*this);
    gen->id = next_id_.fetch_add(1);
    gen->prompt_tokens = static_cast<std::int64_t>(prompt.size());
    for (std::int64_t c = 0; c < params.n; ++c) {
        Choice& choice = gen->choices.emplace_back();
        choice.decoder = codec_.make_decoder();
        choice.stops = StopMatcher(params.stop);
        if (params.sampling.logprobs.has_value()) {
            choice.logprobs.emplace();
        }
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
                                 .n = static_cast<std::int32_t>(params.n),
                                 .sampling = params.sampling};
    Result<std::shared_ptr<RequestStream>> events = engine_.submit(std::move(engine_request));
    if (!events.ok()) {
        switch (events.status().code()) {
            case ErrorCode::kResourceExhausted:
                return error_response(ApiError::unavailable(
                    "server_is_overloaded",
                    "the server is busy: " + std::string(events.status().message()) +
                        "; retry after the Retry-After time"));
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
                     {"n", params.n},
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

ApiServer::Generation::~Generation() {
    if (events != nullptr && !ended) {
        server.abandon(*this);
    }
}

void ApiServer::abandon(Generation& gen) noexcept {
    try {
        engine_.cancel(gen.id);
        log_finish(gen, "abort");
    } catch (...) {
        // Out of memory. A destructor must not throw, and nobody waits for this answer.
        if (log_ != nullptr) {
            log_->error("server", "a dropped request could not be recorded");
        }
    }
}

Usage ApiServer::Generation::usage() const {
    Usage u{.prompt_tokens = prompt_tokens, .completion_tokens = 0, .cached_tokens = cached_tokens};
    for (const Choice& c : choices) {
        u.completion_tokens += c.completion_tokens;
    }
    return u;
}

std::string_view ApiServer::Generation::finish_reason() const {
    const bool stopped =
        std::ranges::all_of(choices, [](const Choice& c) { return c.finish_reason == "stop"; });
    return stopped ? "stop" : "length";
}

HttpResponse ApiServer::respond_plain(const std::shared_ptr<Generation>& gen,
                                      const HttpRequest& request) {
    std::vector<ChoiceResult> results(gen->choices.size());
    std::vector<std::vector<LogprobEntry>> logprobs(gen->choices.size());
    const Outcome outcome = drive(
        *gen, {.on_text =
                   [&](std::size_t c, std::string_view piece, std::vector<LogprobEntry> entries) {
                       results[c].text += piece;
                       std::ranges::move(entries, std::back_inserter(logprobs[c]));
                       return true;
                   },
               .on_finish = [](std::size_t /*choice*/) { return true; },
               .on_idle = [&request] { return !request.is_connection_closed(); }});
    if (outcome.client_gone) {
        log_finish(*gen, "abort");
        return error_response(ApiError::internal("client disconnected"));
    }
    if (outcome.error.has_value()) {
        log_finish(*gen, "error");
        return error_response(*outcome.error);
    }
    log_finish(*gen, gen->finish_reason());
    for (std::size_t c = 0; c < results.size(); ++c) {
        results[c].finish_reason = gen->choices[c].finish_reason;
        if (gen->choices[c].logprobs.has_value()) {
            results[c].logprobs = logprobs_json(gen->meta.endpoint, logprobs[c]);
        }
    }
    HttpResponse res;
    res.body = dump_json(completion_response(gen->meta, results, gen->usage()));
    return res;
}

void ApiServer::stream_body(Generation& gen, StreamSink& sink) {
    auto last_write = Clock::now();
    const auto send = [&](const json& chunk) {
        last_write = Clock::now();
        return sink.write(sse_data(chunk));
    };
    if (gen.meta.endpoint == Endpoint::kChat) {
        for (std::size_t c = 0; c < gen.choices.size(); ++c) {
            if (!send(stream_chunk(gen.meta, "", "", /*role_chunk=*/true, gen.include_usage,
                                   nullptr, static_cast<std::int32_t>(c)))) {
                engine_.cancel(gen.id);
                log_finish(gen, "abort");
                return;
            }
        }
    }
    const Outcome outcome = drive(
        gen,
        {.on_text =
             [&](std::size_t c, std::string_view piece, const std::vector<LogprobEntry>& entries) {
                 const json logprobs = gen.choices[c].logprobs.has_value()
                                           ? logprobs_json(gen.meta.endpoint, entries)
                                           : json(nullptr);
                 return send(stream_chunk(gen.meta, piece, "", false, gen.include_usage, logprobs,
                                          static_cast<std::int32_t>(c)));
             },
         .on_finish =
             [&](std::size_t c) {
                 return send(stream_chunk(gen.meta, "", gen.choices[c].finish_reason, false,
                                          gen.include_usage, nullptr,
                                          static_cast<std::int32_t>(c)));
             },
         .on_idle =
             [&] {
                 if (!sink.is_writable()) {
                     return false;
                 }
                 if (Clock::now() - last_write >= options_.keep_alive_interval) {
                     last_write = Clock::now();
                     return sink.write(sse_comment("keep-alive"));
                 }
                 return true;
             }});
    if (outcome.client_gone) {
        log_finish(gen, "abort");
        return;
    }
    if (outcome.error.has_value()) {
        // The status is already 200: the failure is a final error event, then the stream ends.
        log_finish(gen, "error");
        static_cast<void>(send(error_envelope(*outcome.error)));
        return;
    }
    log_finish(gen, gen.finish_reason());
    if (gen.include_usage && !send(usage_chunk(gen.meta, gen.usage()))) {
        return;
    }
    static_cast<void>(sink.write(sse_done()));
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

ApiServer::Outcome ApiServer::drive(Generation& gen, const Handlers& handlers) {
    // The liveness check runs at least once per poll interval, also while tokens keep coming,
    // so a client that left is noticed even when no write would fail (plain requests).
    auto last_check = Clock::now();
    while (
        std::ranges::any_of(gen.choices, [](const Choice& c) { return c.finish_reason.empty(); })) {
        const std::optional<EngineEvent> event = gen.events->next(options_.poll_interval);
        if (!event.has_value() || Clock::now() - last_check >= options_.poll_interval) {
            last_check = Clock::now();
            if (!handlers.on_idle()) {
                engine_.cancel(gen.id);
                return {.error = std::nullopt, .client_gone = true};
            }
        }
        if (event.has_value()) {
            if (std::optional<Outcome> ended = handle_event(gen, *event, handlers)) {
                engine_.cancel(gen.id);  // the other choices may still run
                return *std::move(ended);
            }
        }
    }
    return {};
}

std::optional<ApiServer::Outcome> ApiServer::handle_event(Generation& gen, const EngineEvent& event,
                                                          const Handlers& handlers) {
    const auto index = static_cast<std::size_t>(event.choice);
    if (index >= gen.choices.size() || !gen.choices[index].finish_reason.empty()) {
        return std::nullopt;  // late events of a choice that a stop string ended
    }
    Choice& choice = gen.choices[index];
    const Outcome gone{.error = std::nullopt, .client_gone = true};
    const auto failed = [](ApiError error) {
        return Outcome{.error = std::move(error), .client_gone = false};
    };
    const auto decode_error = [&] {
        return failed(ApiError::internal("detokenization failed; request id " + gen.meta.id));
    };
    const auto entries_for = [&choice](std::string_view text) {
        return choice.logprobs.has_value() ? choice.logprobs->release(text)
                                           : std::vector<LogprobEntry>{};
    };
    const auto finished = [&](std::string_view reason) -> std::optional<Outcome> {
        choice.finish_reason = reason;
        return handlers.on_finish(index) ? std::nullopt : std::optional<Outcome>(gone);
    };

    choice.engine_times = event.times;
    gen.cached_tokens = event.cached_tokens;  // the same for every choice
    if (!event.tokens.empty()) {
        const Clock::time_point now = Clock::now();
        if (choice.first_token_seen == Clock::time_point{}) {
            choice.first_token_seen = now;
        } else {
            metrics_.observe_token_gap(
                std::chrono::duration<double>(now - choice.last_token_seen).count(),
                static_cast<std::int64_t>(event.tokens.size()));
        }
        choice.last_token_seen = now;
    }
    for (std::size_t i = 0; i < event.tokens.size(); ++i) {
        const TokenId token = event.tokens[i];
        ++choice.completion_tokens;
        Result<std::string> piece = choice.decoder->push(token);
        if (!piece.ok()) {
            return decode_error();
        }
        if (choice.logprobs.has_value() && i < event.logprobs.size()) {
            choice.logprobs->add(logprob_entry(token, event.logprobs[i]), *piece);
        }
        const StopMatcher::Output out = choice.stops.push(*piece);
        if (!out.text.empty() && !handlers.on_text(index, out.text, entries_for(out.text))) {
            return gone;
        }
        if (out.stopped) {
            engine_.cancel_choice(gen.id, event.choice);  // the engine may still run it
            return finished("stop");
        }
    }
    switch (event.finish) {
        case FinishReason::kNone:
            return std::nullopt;
        case FinishReason::kStop:
        case FinishReason::kLength: {
            Result<std::string> tail = choice.decoder->finish();
            if (!tail.ok()) {
                return decode_error();
            }
            if (choice.logprobs.has_value()) {
                choice.logprobs->add_text(*tail);
            }
            const StopMatcher::Output out = choice.stops.push(*tail);
            std::string text = out.text;
            if (!out.stopped) {
                text += choice.stops.flush();
            }
            std::vector<LogprobEntry> entries = entries_for(text);
            // Cut by max_tokens: every token is part of the answer, also one without text.
            // Ended by a stop: what is left is the end-of-sequence id or the stop string.
            if (choice.logprobs.has_value() && !out.stopped &&
                event.finish == FinishReason::kLength) {
                std::ranges::move(choice.logprobs->release_all(), std::back_inserter(entries));
            }
            if ((!text.empty() || !entries.empty()) &&
                !handlers.on_text(index, text, std::move(entries))) {
                return gone;
            }
            return finished(out.stopped ? std::string_view("stop")
                                        : finish_reason_name(event.finish));
        }
        case FinishReason::kAbort:
            return failed(ApiError::unavailable(
                "draining", "the request was cancelled because the server is shutting down"));
        case FinishReason::kError:
            return failed(ApiError::internal("generation failed; request id " + gen.meta.id));
    }
    return std::nullopt;
}

void ApiServer::log_finish(Generation& gen, std::string_view finish) {
    gen.ended = true;
    // One request, whatever n is: first token of any choice, last token of all, and the tokens of
    // the longest choice for the mean gap between tokens.
    Clock::time_point first{};
    Clock::time_point last{};
    std::int64_t longest = 0;
    for (const Choice& c : gen.choices) {
        if (c.first_token_seen != Clock::time_point{}) {
            first = first == Clock::time_point{} ? c.first_token_seen
                                                 : std::min(first, c.first_token_seen);
            last = std::max(last, c.last_token_seen);
        }
        longest = std::max(longest, c.completion_tokens);
    }
    const Usage usage = gen.usage();
    const RequestTiming t = request_timing(gen.received, first, last, Clock::now(), longest,
                                           gen.choices.front().engine_times);
    metrics_.record_finish(t, finish, usage.prompt_tokens, usage.completion_tokens);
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
         {"n", static_cast<std::int64_t>(gen.choices.size())},
         {"prompt_tokens", usage.prompt_tokens},
         {"completion_tokens", usage.completion_tokens},
         {"finish_reason", std::string(finish)},
         {"queue_ms", ms(t.queue_s)},
         {"prefill_ms", ms(t.prefill_s)},
         {"ttft_ms", ms(t.ttft_s)},
         {"decode_ms", ms(t.decode_s)},
         {"itl_ms", t.itl_mean_s * 1000.0},
         {"e2e_ms", t.e2e_s * 1000.0}});
}

}  // namespace ulie::server
