// SPDX-License-Identifier: Apache-2.0
// openai_json.cpp: response objects and SSE framing.

#include "server/openai/openai_json.h"

#include <string>
#include <string_view>
#include <utility>
#include <vector>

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

// The token text of a completions object: its bytes, spelled out when they are not whole UTF-8.
std::string completion_token(const LogprobToken& t) {
    if (!t.bytes.has_value()) {
        return "token_id:" + std::to_string(t.id);
    }
    // dump() with the strict handler is the JSON library's own UTF-8 check.
    try {
        static_cast<void>(json(*t.bytes).dump());
        return *t.bytes;
    } catch (const json::type_error&) {
        constexpr std::string_view kHex = "0123456789abcdef";
        std::string out = "bytes:";
        for (const char c : *t.bytes) {
            const auto b = static_cast<unsigned char>(c);
            out += "\\x";
            out += kHex[b >> 4U];
            out += kHex[b & 0xFU];
        }
        return out;
    }
}

json chat_token(const LogprobToken& t) {
    json out = {{"token", t.bytes.value_or("token_id:" + std::to_string(t.id))},
                {"logprob", t.logprob},
                {"bytes", nullptr}};
    if (t.bytes.has_value()) {
        json bytes = json::array();
        for (const char c : *t.bytes) {
            bytes.push_back(static_cast<unsigned>(static_cast<unsigned char>(c)));
        }
        out["bytes"] = std::move(bytes);
    }
    return out;
}

}  // namespace

json logprobs_json(Endpoint endpoint, const std::vector<LogprobEntry>& entries) {
    if (endpoint == Endpoint::kChat) {
        json content = json::array();
        for (const LogprobEntry& e : entries) {
            json item = chat_token(e.token);
            item["top_logprobs"] = json::array();
            for (const LogprobToken& t : e.top) {
                item["top_logprobs"].push_back(chat_token(t));
            }
            content.push_back(std::move(item));
        }
        return {{"content", std::move(content)}, {"refusal", nullptr}};
    }
    json out = {{"tokens", json::array()},
                {"token_logprobs", json::array()},
                {"top_logprobs", json::array()},
                {"text_offset", json::array()}};
    for (const LogprobEntry& e : entries) {
        const std::string token = completion_token(e.token);
        json top = json::object();
        for (const LogprobToken& t : e.top) {
            top.emplace(completion_token(t), t.logprob);  // the best one keeps a shared text
        }
        top.emplace(token, e.token.logprob);
        out["tokens"].push_back(token);
        out["token_logprobs"].push_back(e.token.logprob);
        out["top_logprobs"].push_back(std::move(top));
        out["text_offset"].push_back(e.text_offset);
    }
    return out;
}

json usage_json(const Usage& usage) {
    return {{"prompt_tokens", usage.prompt_tokens},
            {"completion_tokens", usage.completion_tokens},
            {"total_tokens", usage.prompt_tokens + usage.completion_tokens},
            {"prompt_tokens_details", {{"cached_tokens", usage.cached_tokens}}}};
}

json completion_response(const ResponseMeta& meta, const std::vector<ChoiceResult>& choices,
                         const Usage& usage) {
    const bool chat = meta.endpoint == Endpoint::kChat;
    json list = json::array();
    for (const ChoiceResult& c : choices) {
        json choice = {{"index", list.size()},
                       {"logprobs", c.logprobs},
                       {"finish_reason", finish_json(c.finish_reason)}};
        if (chat) {
            choice["message"] = {{"role", "assistant"}, {"content", c.text}};
        } else {
            choice["text"] = c.text;
        }
        list.push_back(std::move(choice));
    }
    json out = base(meta, chat ? "chat.completion" : "text_completion");
    out["choices"] = std::move(list);
    out["usage"] = usage_json(usage);
    return out;
}

json completion_response(const ResponseMeta& meta, std::string_view text,
                         std::string_view finish_reason, const Usage& usage) {
    return completion_response(meta,
                               {{.text = std::string(text),
                                 .finish_reason = std::string(finish_reason),
                                 .logprobs = nullptr}},
                               usage);
}

json stream_chunk(const ResponseMeta& meta, std::string_view text, std::string_view finish_reason,
                  bool role_chunk, bool with_usage_null, const json& logprobs, std::int32_t index) {
    const bool chat = meta.endpoint == Endpoint::kChat;
    json choice = {
        {"index", index}, {"logprobs", logprobs}, {"finish_reason", finish_json(finish_reason)}};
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
