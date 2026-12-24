// SPDX-License-Identifier: Apache-2.0
// openai_json.cpp: response objects and SSE framing.

#include "server/openai/openai_json.h"

#include <string>
#include <string_view>

#include <nlohmann/json.hpp>

namespace ulie::server {

namespace {

using nlohmann::json;

json finish_json(std::string_view finish_reason) {
    return finish_reason.empty() ? json(nullptr) : json(finish_reason);
}

json base(const ResponseMeta& meta, std::string_view object) {
    return {{"id", meta.id},
            {"object", object},
            {"created", meta.created},
            {"model", meta.model},
            {"system_fingerprint", meta.system_fingerprint}};
}

}  // namespace

json usage_json(const Usage& usage) {
    return {{"prompt_tokens", usage.prompt_tokens},
            {"completion_tokens", usage.completion_tokens},
            {"total_tokens", usage.prompt_tokens + usage.completion_tokens},
            {"prompt_tokens_details", {{"cached_tokens", usage.cached_tokens}}}};
}

json completion_response(const ResponseMeta& meta, std::string_view text,
                         std::string_view finish_reason, const Usage& usage) {
    const bool chat = meta.endpoint == Endpoint::kChat;
    json choice = {
        {"index", 0}, {"logprobs", nullptr}, {"finish_reason", finish_json(finish_reason)}};
    if (chat) {
        choice["message"] = {{"role", "assistant"}, {"content", text}};
    } else {
        choice["text"] = text;
    }
    json out = base(meta, chat ? "chat.completion" : "text_completion");
    out["choices"] = json::array({choice});
    out["usage"] = usage_json(usage);
    return out;
}

json stream_chunk(const ResponseMeta& meta, std::string_view text, std::string_view finish_reason,
                  bool role_chunk, bool with_usage_null) {
    const bool chat = meta.endpoint == Endpoint::kChat;
    json choice = {
        {"index", 0}, {"logprobs", nullptr}, {"finish_reason", finish_json(finish_reason)}};
    if (chat) {
        json delta = json::object();
        if (role_chunk) {
            delta = {{"role", "assistant"}, {"content", ""}};
        } else if (!text.empty() || finish_reason.empty()) {
            delta["content"] = text;
        }
        choice["delta"] = delta;
    } else {
        choice["text"] = text;
    }
    json out = base(meta, chat ? "chat.completion.chunk" : "text_completion");
    out["choices"] = json::array({choice});
    if (with_usage_null) {
        out["usage"] = nullptr;
    }
    return out;
}

json usage_chunk(const ResponseMeta& meta, const Usage& usage) {
    json out =
        base(meta, meta.endpoint == Endpoint::kChat ? "chat.completion.chunk" : "text_completion");
    out["choices"] = json::array();
    out["usage"] = usage_json(usage);
    return out;
}

std::string dump_json(const json& value) {
    return value.dump(-1, ' ', false, json::error_handler_t::replace);
}

std::string sse_data(const json& value) {
    return "data: " + dump_json(value) + "\n\n";
}

std::string sse_done() {
    return "data: [DONE]\n\n";
}

std::string sse_comment(std::string_view text) {
    return ": " + std::string(text) + "\n\n";
}

}  // namespace ulie::server
