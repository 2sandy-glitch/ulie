// SPDX-License-Identifier: Apache-2.0
// request_parser.cpp: strict parsing and validation of chat and completion request JSON.

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include <nlohmann/json.hpp>

#include "sampler/sampling_params.h"
#include "server/http/api_error.h"
#include "server/openai/request_types.h"
#include "server/runners/engine_channel.h"
#include "server/text/text_codec.h"

namespace ulie::server {

namespace {

using nlohmann::json;
using MaybeError = std::optional<ApiError>;

// Fields that could select code, a revision or a template: always 400 (FR-A18, NFR-S02).
constexpr std::array<std::string_view, 4> kDenied = {"chat_template", "code_revision", "revision",
                                                     "trust_remote_code"};

// Accepted and not used (FR-A19 / PRD 9.3 "Accepted, not used"); logged by name only.
constexpr std::array<std::string_view, 7> kAcceptedUnused = {
    "user",  "safety_identifier", "metadata",        "reasoning_effort",
    "store", "service_tier",      "prompt_cache_key"};

bool is_absent(const json& body, const char* key) {
    const auto it = body.find(key);
    return it == body.end() || it->is_null();
}

std::string type_message(std::string_view field, std::string_view expected) {
    return std::string(field) + " must be " + std::string(expected);
}

MaybeError read_int(const json& body, const char* key, std::int64_t lo, std::int64_t hi,
                    std::optional<std::int64_t>& out) {
    if (is_absent(body, key)) {
        return std::nullopt;
    }
    const json& v = body.at(key);
    if (v.is_number_unsigned()) {
        const auto u = v.get<std::uint64_t>();
        if (std::cmp_greater(u, hi)) {
            return ApiError::bad_request(
                key, std::string(key) + " must be at most " + std::to_string(hi));
        }
        out = static_cast<std::int64_t>(u);
    } else if (v.is_number_integer()) {
        out = v.get<std::int64_t>();
    } else {
        return ApiError::bad_request(key, type_message(key, "an integer"));
    }
    if (*out < lo || *out > hi) {
        return ApiError::bad_request(key, std::string(key) + " must be between " +
                                              std::to_string(lo) + " and " + std::to_string(hi) +
                                              ", got " + std::to_string(*out));
    }
    return std::nullopt;
}

MaybeError read_number(const json& body, const char* key, double lo, double hi,
                       std::optional<double>& out) {
    if (is_absent(body, key)) {
        return std::nullopt;
    }
    const json& v = body.at(key);
    if (!v.is_number()) {
        return ApiError::bad_request(key, type_message(key, "a number"));
    }
    out = v.get<double>();
    // Written as !(in range) on purpose: NaN fails both comparisons and is rejected.
    if (!(*out >= lo && *out <= hi)) {  // NOLINT(readability-simplify-boolean-expr)
        return ApiError::bad_request(key, std::string(key) + " must be between " + json(lo).dump() +
                                              " and " + json(hi).dump());
    }
    return std::nullopt;
}

MaybeError read_bool(const json& body, const char* key, std::optional<bool>& out) {
    if (is_absent(body, key)) {
        return std::nullopt;
    }
    if (!body.at(key).is_boolean()) {
        return ApiError::bad_request(key, type_message(key, "true or false"));
    }
    out = body.at(key).get<bool>();
    return std::nullopt;
}

MaybeError parse_stop(const json& body, const RequestLimits& limits,
                      std::vector<std::string>& out) {
    if (is_absent(body, "stop")) {
        return std::nullopt;
    }
    const json& v = body.at("stop");
    std::vector<const json*> items;
    if (v.is_string()) {
        items.push_back(&v);
    } else if (v.is_array()) {
        for (const json& item : v) {
            items.push_back(&item);
        }
    } else {
        return ApiError::bad_request("stop", "stop must be a string or an array of strings");
    }
    if (std::cmp_greater(items.size(), limits.max_stop_strings)) {
        return ApiError::bad_request(
            "stop", "stop has " + std::to_string(items.size()) + " strings; the limit is " +
                        std::to_string(limits.max_stop_strings) + " (max-stop-strings)");
    }
    for (const json* item : items) {
        if (!item->is_string()) {
            return ApiError::bad_request("stop", "stop must be a string or an array of strings");
        }
        const auto& s = item->get_ref<const std::string&>();
        if (s.empty()) {
            return ApiError::bad_request("stop", "stop strings must not be empty");
        }
        if (std::cmp_greater(s.size(), limits.max_stop_len)) {
            return ApiError::bad_request(
                "stop", "a stop string is " + std::to_string(s.size()) + " bytes; the limit is " +
                            std::to_string(limits.max_stop_len) + " (max-stop-len)");
        }
        out.push_back(s);
    }
    return std::nullopt;
}

MaybeError parse_stream(const json& body, GenerationParams& p) {
    std::optional<bool> stream;
    if (auto e = read_bool(body, "stream", stream)) {
        return e;
    }
    p.stream = stream.value_or(false);
    if (is_absent(body, "stream_options")) {
        return std::nullopt;
    }
    const json& so = body.at("stream_options");
    if (!so.is_object()) {
        return ApiError::bad_request("stream_options", "stream_options must be an object");
    }
    if (!p.stream) {
        return ApiError::bad_request("stream_options",
                                     "stream_options is only allowed when stream is true");
    }
    std::optional<bool> usage;
    if (auto e = read_bool(so, "include_usage", usage)) {
        e->param = "stream_options.include_usage";
        return e;
    }
    p.include_usage = usage.value_or(false);
    return std::nullopt;  // include_obfuscation: accepted, no effect
}

// Fields both endpoints share. `max_tokens_key` holds the value for max_tokens.
MaybeError parse_common(const json& body, const RequestLimits& limits, GenerationParams& p) {
    if (!is_absent(body, "model")) {
        if (!body.at("model").is_string()) {
            return ApiError::bad_request("model", "model must be a string");
        }
        p.model = body.at("model").get<std::string>();
    }
    std::optional<std::int64_t> max_tokens;
    if (auto e = read_int(body, "max_tokens", 1, limits.max_output_tokens, max_tokens)) {
        return e;
    }
    p.max_tokens = max_tokens;

    std::optional<double> temperature;
    std::optional<double> top_p;
    std::optional<std::int64_t> top_k;
    std::optional<std::int64_t> seed;
    if (auto e = read_number(body, "temperature", 0.0, 2.0, temperature)) {
        return e;
    }
    if (auto e = read_number(body, "top_p", 0.0, 1.0, top_p)) {
        return e;
    }
    if (top_p.has_value() && *top_p <= 0.0) {
        return ApiError::bad_request("top_p", "top_p must be greater than 0 and at most 1");
    }
    if (auto e = read_int(body, "top_k", -1, std::max<std::int64_t>(limits.vocab_size, 1), top_k)) {
        return e;
    }
    if (auto e = read_int(body, "seed", std::numeric_limits<std::int64_t>::min(),
                          std::numeric_limits<std::int64_t>::max(), seed)) {
        return e;
    }
    p.sampling.temperature = temperature.value_or(1.0);
    p.sampling.top_p = top_p.value_or(1.0);
    p.sampling.top_k = std::max<std::int64_t>(top_k.value_or(0), 0);  // -1 (vLLM) and 0: off
    if (seed.has_value()) {
        p.sampling.seed = static_cast<std::uint64_t>(*seed);
    }

    if (auto e = parse_stop(body, limits, p.stop)) {
        return e;
    }
    if (auto e = parse_stream(body, p)) {
        return e;
    }

    std::optional<std::int64_t> n;
    if (auto e = read_int(body, "n", 1, limits.max_n, n)) {
        return e;
    }
    p.n = n.value_or(1);

    // Penalties and the other sampling extensions: range-checked, only defaults until T16.
    std::optional<double> value;
    for (const char* key : {"presence_penalty", "frequency_penalty"}) {
        if (auto e = read_number(body, key, -2.0, 2.0, value)) {
            return e;
        }
        if (value.value_or(0.0) != 0.0) {
            return ApiError::unsupported(key, std::string(key) + " is not supported yet");
        }
        value.reset();
    }
    if (auto e = read_number(body, "min_p", 0.0, 1.0, value)) {
        return e;
    }
    if (value.value_or(0.0) != 0.0) {
        return ApiError::unsupported("min_p", "min_p is not supported yet");
    }
    value.reset();
    if (auto e = read_number(body, "repetition_penalty", 0.0, 2.0, value)) {
        return e;
    }
    if (value.value_or(1.0) != 1.0) {
        return ApiError::unsupported("repetition_penalty",
                                     "repetition_penalty is not supported yet");
    }
    if (!is_absent(body, "logit_bias") &&
        !(body.at("logit_bias").is_object() && body.at("logit_bias").empty())) {
        return ApiError::unsupported("logit_bias", "logit_bias is not supported yet");
    }
    std::optional<bool> beam;
    if (auto e = read_bool(body, "use_beam_search", beam)) {
        return e;
    }
    if (beam.value_or(false)) {
        return ApiError::unsupported("use_beam_search", "beam search is not supported yet");
    }
    return std::nullopt;
}

// Sets p.sampling.logprobs to `count`, unless the server has log-probabilities turned off.
MaybeError set_logprobs(std::int64_t count, const RequestLimits& limits, GenerationParams& p) {
    if (!limits.logprobs) {
        return ApiError::unsupported("logprobs", "logprobs are turned off on this server");
    }
    p.sampling.logprobs = static_cast<std::int32_t>(count);
    return std::nullopt;
}

// Chat: "logprobs" is a switch and "top_logprobs" (0 to 20) needs it on, as OpenAI documents.
MaybeError parse_chat_logprobs(const json& body, const RequestLimits& limits, GenerationParams& p) {
    std::optional<bool> on;
    if (auto e = read_bool(body, "logprobs", on)) {
        return e;
    }
    std::optional<std::int64_t> top;
    if (auto e = read_int(body, "top_logprobs", 0, sampler::kMaxLogprobs, top)) {
        return e;
    }
    if (on.value_or(false)) {
        return set_logprobs(top.value_or(0), limits, p);
    }
    if (top.value_or(0) > 0) {
        return ApiError::bad_request("top_logprobs", "top_logprobs needs logprobs to be true");
    }
    return std::nullopt;
}

// Completions: "logprobs" is the count itself (0: only the sampled token's).
MaybeError parse_completion_logprobs(const json& body, const RequestLimits& limits,
                                     GenerationParams& p) {
    std::optional<std::int64_t> count;
    if (auto e = read_int(body, "logprobs", 0, sampler::kMaxLogprobs, count)) {
        return e;
    }
    std::optional<std::int64_t> top;
    if (auto e = read_int(body, "top_logprobs", 0, sampler::kMaxLogprobs, top)) {
        return e;
    }
    if (top.value_or(0) > 0) {
        return ApiError::bad_request("top_logprobs",
                                     "top_logprobs is a chat field; use logprobs: N here");
    }
    return count.has_value() ? set_logprobs(*count, limits, p) : std::nullopt;
}

// Fields not handled by either parser: the deny-list gets 400, the rest is ignored by name.
MaybeError sort_unknown(const json& body, std::initializer_list<std::string_view> known,
                        GenerationParams& p) {
    static constexpr std::array<std::string_view, 26> kCommon = {"model",
                                                                 "max_tokens",
                                                                 "temperature",
                                                                 "top_p",
                                                                 "top_k",
                                                                 "seed",
                                                                 "stop",
                                                                 "stream",
                                                                 "stream_options",
                                                                 "n",
                                                                 "presence_penalty",
                                                                 "frequency_penalty",
                                                                 "min_p",
                                                                 "repetition_penalty",
                                                                 "logit_bias",
                                                                 "use_beam_search",
                                                                 "length_penalty",
                                                                 "top_logprobs",
                                                                 "logprobs",
                                                                 "user",
                                                                 "safety_identifier",
                                                                 "metadata",
                                                                 "reasoning_effort",
                                                                 "store",
                                                                 "service_tier",
                                                                 "prompt_cache_key"};
    for (const auto& [key, value] : body.items()) {
        if (std::ranges::find(kDenied, key) != kDenied.end()) {
            return ApiError::bad_request(key, key +
                                                  " is not allowed: templates, code and "
                                                  "revisions come only from the server's model");
        }
        const bool handled = std::ranges::find(kCommon, key) != kCommon.end() ||
                             std::ranges::find(known, key) != known.end();
        const bool unused = std::ranges::find(kAcceptedUnused, key) != kAcceptedUnused.end();
        if ((!handled || unused) && p.ignored_fields.size() < 32) {
            p.ignored_fields.push_back(key.substr(0, 64));
        }
    }
    return std::nullopt;
}

// Message content: a string, or an array of text parts joined in order (FR-A15).
MaybeError parse_content(const json& content, std::string_view role, std::size_t index,
                         std::string& out) {
    const std::string param = "messages[" + std::to_string(index) + "].content";
    if (content.is_null()) {
        if (role == "assistant") {
            return std::nullopt;
        }
        return ApiError::bad_request(param, param + " must not be null");
    }
    if (content.is_string()) {
        out = content.get<std::string>();
        return std::nullopt;
    }
    if (!content.is_array()) {
        return ApiError::bad_request(param, param + " must be a string or an array of parts");
    }
    for (const json& part : content) {
        if (!part.is_object() || !part.contains("type") || !part.at("type").is_string()) {
            return ApiError::bad_request(param, "each content part needs a string type");
        }
        const auto& type = part.at("type").get_ref<const std::string&>();
        if (type != "text") {
            return ApiError::bad_request(param,
                                         "content parts of type '" + type.substr(0, 32) +
                                             "' are not supported; only text parts are",
                                         "unsupported_content");
        }
        if (!part.contains("text") || !part.at("text").is_string()) {
            return ApiError::bad_request(param, "a text part needs a string text field");
        }
        out += part.at("text").get_ref<const std::string&>();
    }
    return std::nullopt;
}

MaybeError parse_messages(const json& body, const RequestLimits& limits,
                          std::vector<ChatTurn>& out) {
    if (is_absent(body, "messages")) {
        return ApiError::bad_request("messages", "messages is required");
    }
    const json& messages = body.at("messages");
    if (!messages.is_array() || messages.empty()) {
        return ApiError::bad_request("messages", "messages must be a non-empty array");
    }
    if (std::cmp_greater(messages.size(), limits.max_messages)) {
        return ApiError::bad_request("messages", "messages has " + std::to_string(messages.size()) +
                                                     " entries; the limit is " +
                                                     std::to_string(limits.max_messages) +
                                                     " (max-messages)");
    }
    out.reserve(messages.size());
    for (std::size_t i = 0; i < messages.size(); ++i) {
        const json& m = messages[i];
        const std::string param = "messages[" + std::to_string(i) + "]";
        if (!m.is_object()) {
            return ApiError::bad_request(param, param + " must be an object");
        }
        if (!m.contains("role") || !m.at("role").is_string()) {
            return ApiError::bad_request(param + ".role", param + ".role must be a string");
        }
        std::string role = m.at("role").get<std::string>();
        if (role == "developer") {
            role = "system";
        }
        if (role == "tool" || role == "function") {
            return ApiError::unsupported(param + ".role", "tool messages are not supported yet");
        }
        if (role != "system" && role != "user" && role != "assistant") {
            return ApiError::bad_request(param + ".role",
                                         "role must be system, developer, user or assistant");
        }
        if ((m.contains("tool_calls") && !m.at("tool_calls").is_null()) ||
            (m.contains("function_call") && !m.at("function_call").is_null())) {
            return ApiError::unsupported(param + ".tool_calls", "tool calls are not supported yet");
        }
        ChatTurn turn{.role = std::move(role), .content = {}};
        if (auto e = parse_content(m.contains("content") ? m.at("content") : json(nullptr),
                                   turn.role, i, turn.content)) {
            return e;
        }
        out.push_back(std::move(turn));
    }
    return std::nullopt;
}

MaybeError parse_chat_only(const json& body, const RequestLimits& limits, ChatRequest& out) {
    std::optional<std::int64_t> mct;
    if (auto e = read_int(body, "max_completion_tokens", 1, limits.max_output_tokens, mct)) {
        return e;
    }
    if (mct.has_value()) {
        out.params.max_tokens = mct;  // wins over max_tokens
    }
    if (auto e = parse_chat_logprobs(body, limits, out.params)) {
        return e;
    }
    if (!is_absent(body, "response_format")) {
        const json& rf = body.at("response_format");
        if (!(rf.is_object() && rf.contains("type") && rf.at("type") == "text")) {
            return ApiError::unsupported("response_format",
                                         "response_format other than text is not supported yet");
        }
    }
    if (!is_absent(body, "tools") && !(body.at("tools").is_array() && body.at("tools").empty())) {
        return ApiError::unsupported("tools", "tools are not supported yet");
    }
    if (!is_absent(body, "tool_choice") && body.at("tool_choice") != "none") {
        return ApiError::unsupported("tool_choice", "tool_choice is not supported yet");
    }
    for (const char* key : {"functions", "function_call"}) {
        if (!is_absent(body, key)) {
            return ApiError::unsupported(key, std::string(key) + " is not supported");
        }
    }
    if (!is_absent(body, "chat_template_kwargs")) {
        const json& kw = body.at("chat_template_kwargs");
        if (!kw.is_object()) {
            return ApiError::bad_request("chat_template_kwargs",
                                         "chat_template_kwargs must be an object");
        }
        for (const auto& [key, value] : kw.items()) {
            if (key != "enable_thinking") {
                return ApiError::bad_request("chat_template_kwargs",
                                             "chat_template_kwargs allows only enable_thinking");
            }
            if (!value.is_boolean()) {
                return ApiError::bad_request("chat_template_kwargs.enable_thinking",
                                             "enable_thinking must be true or false");
            }
            out.template_options.enable_thinking = value.get<bool>();
        }
    }
    return parse_messages(body, limits, out.messages);
}

MaybeError parse_prompt(const json& body, const RequestLimits& limits, CompletionRequest& out) {
    if (is_absent(body, "prompt")) {
        return ApiError::bad_request("prompt", "prompt is required");
    }
    const json* prompt = &body.at("prompt");
    // A batch of one prompt is that prompt; several get 400 until v0.2 (FR-A07).
    if (prompt->is_array() && !prompt->empty() &&
        ((*prompt)[0].is_string() || (*prompt)[0].is_array())) {
        if (prompt->size() > 1) {
            return ApiError::unsupported("prompt", "several prompts in one request arrive in v0.2");
        }
        prompt = &(*prompt)[0];
    }
    if (prompt->is_string()) {
        out.prompt_text = prompt->get<std::string>();
        return std::nullopt;
    }
    if (!prompt->is_array()) {
        return ApiError::bad_request("prompt", "prompt must be a string or an array of token ids");
    }
    if (std::cmp_greater(prompt->size(), limits.max_prompt_tokens)) {
        return ApiError::bad_request(
            "prompt", "prompt has " + std::to_string(prompt->size()) + " tokens; the limit is " +
                          std::to_string(limits.max_prompt_tokens) + " (max-prompt-tokens)");
    }
    out.prompt_ids.reserve(prompt->size());
    for (const json& id : *prompt) {
        if (!id.is_number_integer()) {
            return ApiError::bad_request("prompt", "token ids must be integers");
        }
        // Unsigned values over int64 read as negative here, so the range check catches them.
        const auto value =
            id.is_number_unsigned()
                ? static_cast<std::int64_t>(std::min<std::uint64_t>(
                      id.get<std::uint64_t>(),
                      static_cast<std::uint64_t>(std::numeric_limits<std::int64_t>::max())))
                : id.get<std::int64_t>();
        if (value < 0 || value >= limits.vocab_size) {
            return ApiError::bad_request("prompt", "token id " + std::to_string(value) +
                                                       " is outside the vocabulary (0 to " +
                                                       std::to_string(limits.vocab_size - 1) + ")");
        }
        out.prompt_ids.push_back(static_cast<TokenId>(value));
    }
    return std::nullopt;
}

MaybeError parse_completion_only(const json& body, const RequestLimits& limits,
                                 CompletionRequest& out) {
    if (auto e = parse_completion_logprobs(body, limits, out.params)) {
        return e;
    }
    std::optional<bool> echo;
    if (auto e = read_bool(body, "echo", echo)) {
        return e;
    }
    if (echo.value_or(false)) {
        return ApiError::unsupported("echo", "echo is not supported yet");
    }
    std::optional<std::int64_t> best_of;
    if (auto e = read_int(body, "best_of", 1, std::numeric_limits<std::int64_t>::max(), best_of)) {
        return e;
    }
    if (best_of.has_value() && *best_of < out.params.n) {
        return ApiError::bad_request("best_of", "best_of must be at least n");
    }
    if (best_of.value_or(out.params.n) > out.params.n) {
        return ApiError::unsupported("best_of", "best_of greater than n is not supported");
    }
    if (!is_absent(body, "suffix")) {
        return ApiError::unsupported("suffix", "suffix is not supported");
    }
    return parse_prompt(body, limits, out);
}

}  // namespace

std::optional<ApiError> parse_chat_request(const json& body, const RequestLimits& limits,
                                           ChatRequest& out) {
    if (!body.is_object()) {
        return ApiError::bad_request("", "the request body must be a JSON object");
    }
    if (auto e = sort_unknown(
            body,
            {"messages", "max_completion_tokens", "response_format", "tools", "tool_choice",
             "parallel_tool_calls", "functions", "function_call", "chat_template_kwargs"},
            out.params)) {
        return e;
    }
    if (auto e = parse_common(body, limits, out.params)) {
        return e;
    }
    return parse_chat_only(body, limits, out);
}

std::optional<ApiError> parse_completion_request(const json& body, const RequestLimits& limits,
                                                 CompletionRequest& out) {
    if (!body.is_object()) {
        return ApiError::bad_request("", "the request body must be a JSON object");
    }
    if (auto e = sort_unknown(body, {"prompt", "echo", "best_of", "suffix"}, out.params)) {
        return e;
    }
    if (auto e = parse_common(body, limits, out.params)) {
        return e;
    }
    return parse_completion_only(body, limits, out);
}

namespace {

ApiError prompt_too_long(const std::string& tokens, const RequestLimits& limits) {
    return ApiError::bad_request("prompt",
                                 "prompt has " + tokens + " tokens; the limit is " +
                                     std::to_string(limits.max_prompt_tokens) +
                                     " (max-prompt-tokens)",
                                 "context_length_exceeded");
}

}  // namespace

std::optional<ApiError> check_min_tokens(std::size_t min_tokens, const RequestLimits& limits) {
    if (std::cmp_greater(min_tokens, limits.max_prompt_tokens)) {
        return prompt_too_long("at least " + std::to_string(min_tokens), limits);
    }
    return std::nullopt;
}

std::optional<ApiError> check_token_limits(std::int64_t prompt_tokens,
                                           std::optional<std::int64_t> requested,
                                           std::optional<std::int64_t> default_max_tokens,
                                           const RequestLimits& limits, std::int64_t& max_tokens) {
    if (prompt_tokens < 1) {
        return ApiError::bad_request("prompt", "the prompt is empty after tokenization");
    }
    if (prompt_tokens > limits.max_prompt_tokens) {
        return prompt_too_long(std::to_string(prompt_tokens), limits);
    }
    const std::int64_t room = limits.max_model_len - prompt_tokens;
    if (room < 1) {
        return ApiError::bad_request("prompt",
                                     "prompt " + std::to_string(prompt_tokens) +
                                         " tokens leaves no room in max context " +
                                         std::to_string(limits.max_model_len),
                                     "context_length_exceeded");
    }
    if (requested.has_value()) {
        if (*requested > room) {
            return ApiError::bad_request("max_tokens",
                                         "max_tokens " + std::to_string(*requested) + " + prompt " +
                                             std::to_string(prompt_tokens) +
                                             " exceeds max context " +
                                             std::to_string(limits.max_model_len),
                                         "context_length_exceeded");
        }
        max_tokens = *requested;
        return std::nullopt;
    }
    max_tokens = std::min({default_max_tokens.value_or(room), room, limits.max_output_tokens});
    return std::nullopt;
}

bool json_depth_within(std::string_view body, int max_depth) noexcept {
    int depth = 0;
    bool in_string = false;
    bool escaped = false;
    for (const char c : body) {
        if (in_string) {
            if (escaped) {
                escaped = false;
            } else if (c == '\\') {
                escaped = true;
            } else if (c == '"') {
                in_string = false;
            }
            continue;
        }
        if (c == '"') {
            in_string = true;
        } else if (c == '[' || c == '{') {
            if (++depth > max_depth) {
                return false;
            }
        } else if (c == ']' || c == '}') {
            --depth;
        }
    }
    return true;
}

}  // namespace ulie::server
