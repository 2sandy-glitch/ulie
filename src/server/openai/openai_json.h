// SPDX-License-Identifier: Apache-2.0
// server/openai/openai_json.h: the OpenAI response objects (chat.completion, text_completion, their
// stream chunks, the model list) and the SSE framing (FR-A20).
#pragma once

#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

#include <nlohmann/json.hpp>

#include "server/text/logprob_track.h"

namespace ulie::server {

enum class Endpoint : std::uint8_t { kChat = 0, kCompletion = 1 };

// What every object of one response shares.
struct ResponseMeta {
    Endpoint endpoint = Endpoint::kChat;
    std::string id;            // "chatcmpl-..." or "cmpl-..."
    std::int64_t created = 0;  // Unix seconds
    std::string model;
    std::string system_fingerprint;
};

struct Usage {
    std::int64_t prompt_tokens = 0;
    std::int64_t completion_tokens = 0;
    std::int64_t cached_tokens = 0;  // of the prompt tokens, served from the prefix cache
};

nlohmann::json usage_json(const Usage& usage);

// One finished choice of a non-streamed response; its index is its place in the list.
struct ChoiceResult {
    std::string text;
    std::string finish_reason;
    nlohmann::json logprobs = nullptr;
};

// The whole non-streamed response.
nlohmann::json completion_response(const ResponseMeta& meta,
                                   const std::vector<ChoiceResult>& choices, const Usage& usage);
// The same with one choice.
nlohmann::json completion_response(const ResponseMeta& meta, std::string_view text,
                                   std::string_view finish_reason, const Usage& usage);

// A stream chunk. Chat: `role_chunk` sends {"role":"assistant","content":""}; otherwise the delta
// holds `text` (or is {} when text is empty and finish_reason is set). Completions: "text".
// `with_usage_null` adds "usage": null, as OpenAI does when include_usage is on. `index` is the
// choice the chunk belongs to (n > 1).
nlohmann::json stream_chunk(const ResponseMeta& meta, std::string_view text,
                            std::string_view finish_reason, bool role_chunk, bool with_usage_null,
                            const nlohmann::json& logprobs = nullptr, std::int32_t index = 0);

// The "logprobs" object of a choice or a chunk (ST4).
// Chat: {"content": [{"token", "logprob", "bytes", "top_logprobs": [...]}], "refusal": null}.
// Completions: {"tokens", "token_logprobs", "top_logprobs", "text_offset"}, one item per token;
// a top_logprobs item maps token text to its value and always holds the sampled token too, so it
// can have one entry more than was asked for (as OpenAI documents).
// A token that is not whole UTF-8 on its own shows U+FFFD in chat, where "bytes" is exact, and
// "bytes:\xNN..." in completions. An id the tokenizer does not know is "token_id:N".
nlohmann::json logprobs_json(Endpoint endpoint, const std::vector<LogprobEntry>& entries);

// The final usage chunk: empty choices and the usage object.
nlohmann::json usage_chunk(const ResponseMeta& meta, const Usage& usage);

// SSE framing. Every event ends with a blank line.
std::string sse_data(const nlohmann::json& value);  // "data: {...}\n\n"
std::string sse_done();                             // "data: [DONE]\n\n"
std::string sse_comment(std::string_view text);     // ": text\n\n"

// JSON text with invalid UTF-8 replaced by U+FFFD (never throws on model output).
std::string dump_json(const nlohmann::json& value);

}  // namespace ulie::server
