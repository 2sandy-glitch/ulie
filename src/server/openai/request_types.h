// SPDX-License-Identifier: Apache-2.0
// server/openai/request_types.h: parsed chat and completion requests, the input limits, and the
// strict parsers that turn request JSON into them (FR-A15 to FR-A19, NFR-S19). The parsers never
// throw and never assert on input: every problem is an ApiError naming the field.
#pragma once

#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <vector>

#include <nlohmann/json.hpp>

#include "server/http/api_error.h"
#include "server/runners/engine_channel.h"
#include "server/text/text_codec.h"

namespace ulie::server {

// Input limits (config keys, docs/user-guide/api.md "Limits"). All > 0 when used.
struct RequestLimits {
    std::int64_t max_model_len = 4096;  // prompt + output tokens
    std::int64_t max_prompt_tokens = 4096;
    std::int64_t max_output_tokens = 4096;  // largest max_tokens
    std::int64_t max_stop_strings = 8;
    std::int64_t max_stop_len = 256;  // bytes
    std::int64_t max_messages = 1024;
    std::int32_t vocab_size = 0;  // prompt token ids must be below this
    std::int64_t max_n = 8;       // most choices per request
    bool logprobs = true;         // false: requests for log-probabilities get 400
};

// Fields shared by chat and completions.
struct GenerationParams {
    std::optional<std::string> model;        // omitted: the served model
    std::optional<std::int64_t> max_tokens;  // omitted: endpoint default
    std::int64_t n = 1;                      // choices
    SamplingParams sampling;
    std::vector<std::string> stop;
    bool stream = false;
    bool include_usage = false;               // stream_options.include_usage
    std::vector<std::string> ignored_fields;  // unknown fields, for the debug log (names only)
};

struct ChatRequest {
    GenerationParams params;
    std::vector<ChatTurn> messages;
    ChatEncodeOptions template_options;
};

struct CompletionRequest {
    GenerationParams params;
    std::optional<std::string> prompt_text;  // set, or prompt_ids is used
    std::vector<TokenId> prompt_ids;
};

// Parses a /v1/chat/completions body. Token limits that need the prompt length are checked
// later by check_token_limits().
[[nodiscard]] std::optional<ApiError> parse_chat_request(const nlohmann::json& body,
                                                         const RequestLimits& limits,
                                                         ChatRequest& out);

// Parses a /v1/completions body. Token id prompts are checked against limits.vocab_size here.
[[nodiscard]] std::optional<ApiError> parse_completion_request(const nlohmann::json& body,
                                                               const RequestLimits& limits,
                                                               CompletionRequest& out);

// Refuses a prompt known to have at least `min_tokens` tokens when that is over max-prompt-tokens:
// the same error as check_token_limits(), before the text is tokenized.
[[nodiscard]] std::optional<ApiError> check_min_tokens(std::size_t min_tokens,
                                                       const RequestLimits& limits);

// Checks the prompt length against max-prompt-tokens and the context, and picks max_tokens:
// the request's value, else `default_max_tokens`, else what is left of the context (capped by
// max-output-tokens). Returns the max_tokens to use.
[[nodiscard]] std::optional<ApiError> check_token_limits(
    std::int64_t prompt_tokens, std::optional<std::int64_t> requested,
    std::optional<std::int64_t> default_max_tokens, const RequestLimits& limits,
    std::int64_t& max_tokens);

// Rejects bodies nested deeper than `max_depth` arrays or objects before they are parsed, so a
// hostile body cannot exhaust the stack or memory in the JSON library.
[[nodiscard]] bool json_depth_within(std::string_view body, int max_depth) noexcept;

}  // namespace ulie::server
