// SPDX-License-Identifier: Apache-2.0
// request_parser_test.cpp: every request field, its type and range checks, and each limit
// (FR-A15 to FR-A19, NFR-S19). Each bad case must give 400 with param naming the field.

#include <algorithm>
#include <cstdint>
#include <optional>
#include <string>
#include <vector>

#include <gtest/gtest.h>
#include <nlohmann/json.hpp>

#include "server/http/api_error.h"
#include "server/openai/request_types.h"

namespace {

using nlohmann::json;
using ulie::server::ApiError;
using ulie::server::ChatRequest;
using ulie::server::CompletionRequest;
using ulie::server::RequestLimits;

RequestLimits limits() {
    RequestLimits l;
    l.max_model_len = 100;
    l.max_prompt_tokens = 80;
    l.max_output_tokens = 50;
    l.max_stop_strings = 2;
    l.max_stop_len = 8;
    l.max_messages = 3;
    l.vocab_size = 256;
    l.max_n = 4;
    return l;
}

json chat(json extra = json::object()) {
    json body = {{"model", "m"}, {"messages", {{{"role", "user"}, {"content", "hi"}}}}};
    for (const auto& [k, v] : extra.items()) {
        body[k] = v;
    }
    return body;
}

json completion(json extra = json::object()) {
    json body = {{"model", "m"}, {"prompt", "hi"}};
    for (const auto& [k, v] : extra.items()) {
        body[k] = v;
    }
    return body;
}

std::optional<ApiError> parse_chat(const json& body, ChatRequest* out = nullptr) {
    ChatRequest local;
    return ulie::server::parse_chat_request(body, limits(), out != nullptr ? *out : local);
}

std::optional<ApiError> parse_completion(const json& body, CompletionRequest* out = nullptr) {
    CompletionRequest local;
    return ulie::server::parse_completion_request(body, limits(), out != nullptr ? *out : local);
}

void expect_400(const std::optional<ApiError>& e, const std::string& param,
                const std::string& code = "invalid_parameter") {
    ASSERT_TRUE(e.has_value());
    EXPECT_EQ(e->status, 400);
    EXPECT_EQ(e->type, "invalid_request_error");
    EXPECT_EQ(e->param, param);
    EXPECT_EQ(e->code, code);
    EXPECT_FALSE(e->message.empty());
}

TEST(ParseChat, MinimalRequestUsesDefaults) {
    ChatRequest req;
    ASSERT_FALSE(parse_chat(chat(), &req).has_value());
    ASSERT_EQ(req.messages.size(), 1U);
    EXPECT_EQ(req.messages[0].role, "user");
    EXPECT_EQ(req.messages[0].content, "hi");
    EXPECT_EQ(req.params.model, "m");
    EXPECT_FALSE(req.params.max_tokens.has_value());
    EXPECT_DOUBLE_EQ(req.params.sampling.temperature, 1.0);
    EXPECT_DOUBLE_EQ(req.params.sampling.top_p, 1.0);
    EXPECT_EQ(req.params.sampling.top_k, 0);
    EXPECT_FALSE(req.params.sampling.seed.has_value());
    EXPECT_FALSE(req.params.stream);
    EXPECT_TRUE(req.params.stop.empty());
}

TEST(ParseChat, AllSupportedFields) {
    ChatRequest req;
    const json body = chat({{"max_tokens", 7},
                            {"temperature", 0},
                            {"top_p", 0.5},
                            {"top_k", 20},
                            {"seed", -3},
                            {"stop", {"a", "bb"}},
                            {"stream", true},
                            {"stream_options", {{"include_usage", true}}},
                            {"n", 1},
                            {"logprobs", false},
                            {"user", "u1"},
                            {"response_format", {{"type", "text"}}},
                            {"tool_choice", "none"},
                            {"chat_template_kwargs", {{"enable_thinking", false}}}});
    ASSERT_FALSE(parse_chat(body, &req).has_value());
    EXPECT_EQ(req.params.max_tokens, 7);
    EXPECT_DOUBLE_EQ(req.params.sampling.temperature, 0.0);
    EXPECT_DOUBLE_EQ(req.params.sampling.top_p, 0.5);
    EXPECT_EQ(req.params.sampling.top_k, 20);
    EXPECT_EQ(req.params.sampling.seed, static_cast<std::uint64_t>(-3));
    EXPECT_EQ(req.params.stop, (std::vector<std::string>{"a", "bb"}));
    EXPECT_TRUE(req.params.stream);
    EXPECT_TRUE(req.params.include_usage);
    EXPECT_EQ(req.template_options.enable_thinking, false);
    // user is accepted and not used: logged by name only.
    EXPECT_NE(std::find(req.params.ignored_fields.begin(), req.params.ignored_fields.end(), "user"),
              req.params.ignored_fields.end());
}

TEST(ParseChat, MaxCompletionTokensWinsOverMaxTokens) {
    ChatRequest req;
    ASSERT_FALSE(parse_chat(chat({{"max_tokens", 5}, {"max_completion_tokens", 9}}), &req));
    EXPECT_EQ(req.params.max_tokens, 9);
}

TEST(ParseChat, NullMeansAbsent) {
    ChatRequest req;
    ASSERT_FALSE(parse_chat(chat({{"max_tokens", nullptr},
                                  {"temperature", nullptr},
                                  {"stop", nullptr},
                                  {"stream", nullptr},
                                  {"model", nullptr}}),
                            &req));
    EXPECT_FALSE(req.params.model.has_value());
    EXPECT_FALSE(req.params.max_tokens.has_value());
}

TEST(ParseChat, UnknownFieldsAreIgnoredByName) {
    ChatRequest req;
    ASSERT_FALSE(parse_chat(chat({{"some_new_field", {1, 2}}, {"metadata", {{"a", "b"}}}}), &req));
    EXPECT_EQ(req.params.ignored_fields.size(), 2U);
}

TEST(ParseChat, DenyListedFieldsAlwaysFail) {
    for (const char* key : {"chat_template", "code_revision", "revision", "trust_remote_code"}) {
        SCOPED_TRACE(key);
        expect_400(parse_chat(chat({{key, "x"}})), key);
        expect_400(parse_completion(completion({{key, true}})), key);
    }
}

TEST(ParseChat, TypeAndRangeErrorsNameTheField) {
    expect_400(parse_chat(chat({{"model", 3}})), "model");
    expect_400(parse_chat(chat({{"max_tokens", 0}})), "max_tokens");
    expect_400(parse_chat(chat({{"max_tokens", 51}})), "max_tokens");  // over max-output-tokens
    expect_400(parse_chat(chat({{"max_tokens", 1.5}})), "max_tokens");
    expect_400(parse_chat(chat({{"max_tokens", "5"}})), "max_tokens");
    expect_400(parse_chat(chat({{"max_completion_tokens", -1}})), "max_completion_tokens");
    expect_400(parse_chat(chat({{"temperature", 2.5}})), "temperature");
    expect_400(parse_chat(chat({{"temperature", -0.1}})), "temperature");
    expect_400(parse_chat(chat({{"temperature", "hot"}})), "temperature");
    expect_400(parse_chat(chat({{"top_p", 0}})), "top_p");
    expect_400(parse_chat(chat({{"top_p", 1.1}})), "top_p");
    expect_400(parse_chat(chat({{"top_k", -2}})), "top_k");
    expect_400(parse_chat(chat({{"top_k", 1000}})), "top_k");  // over the vocabulary
    expect_400(parse_chat(chat({{"seed", 1.5}})), "seed");
    expect_400(parse_chat(chat({{"stream", "yes"}})), "stream");
    expect_400(parse_chat(chat({{"n", 0}})), "n");
    expect_400(parse_chat(chat({{"presence_penalty", 3}})), "presence_penalty");
}

TEST(ParseChat, FeaturesNotBuiltYetGet400WithTheReason) {
    const auto expect_unsupported = [](const std::optional<ApiError>& e, const std::string& param) {
        expect_400(e, param, "unsupported_parameter");
    };
    expect_unsupported(parse_chat(chat({{"tools", json::array({{{"type", "function"}}})}})),
                       "tools");
    expect_unsupported(parse_chat(chat({{"tool_choice", "auto"}})), "tool_choice");
    expect_unsupported(parse_chat(chat({{"functions", json::array()}})), "functions");
    expect_unsupported(parse_chat(chat({{"response_format", {{"type", "json_object"}}}})),
                       "response_format");
    expect_unsupported(parse_chat(chat({{"presence_penalty", 0.5}})), "presence_penalty");
    expect_unsupported(parse_chat(chat({{"frequency_penalty", -1}})), "frequency_penalty");
    expect_unsupported(parse_chat(chat({{"logit_bias", {{"5", 1}}}})), "logit_bias");
    expect_unsupported(parse_chat(chat({{"use_beam_search", true}})), "use_beam_search");
}

TEST(ParseChat, StopStringLimits) {
    expect_400(parse_chat(chat({{"stop", {"a", "b", "c"}}})), "stop");  // over max-stop-strings
    expect_400(parse_chat(chat({{"stop", "123456789"}})), "stop");      // over max-stop-len
    expect_400(parse_chat(chat({{"stop", ""}})), "stop");
    expect_400(parse_chat(chat({{"stop", json::array({1})}})), "stop");
    expect_400(parse_chat(chat({{"stop", 5}})), "stop");
    ChatRequest req;
    ASSERT_FALSE(parse_chat(chat({{"stop", "end"}}), &req));
    EXPECT_EQ(req.params.stop, (std::vector<std::string>{"end"}));
}

TEST(ParseChat, StreamOptionsNeedStream) {
    expect_400(parse_chat(chat({{"stream_options", {{"include_usage", true}}}})), "stream_options");
    expect_400(parse_chat(chat({{"stream", true}, {"stream_options", 1}})), "stream_options");
    expect_400(parse_chat(chat({{"stream", true}, {"stream_options", {{"include_usage", 1}}}})),
               "stream_options.include_usage");
}

TEST(ParseChat, Messages) {
    expect_400(parse_chat(json{{"model", "m"}}), "messages");
    expect_400(parse_chat(chat({{"messages", json::array()}})), "messages");
    expect_400(parse_chat(chat({{"messages", "hi"}})), "messages");
    json four = json::array();
    for (int i = 0; i < 4; ++i) {
        four.push_back({{"role", "user"}, {"content", "x"}});
    }
    expect_400(parse_chat(chat({{"messages", four}})), "messages");  // over max-messages
    expect_400(parse_chat(chat({{"messages", json::array({1})}})), "messages[0]");
    expect_400(parse_chat(chat({{"messages", json::array({{{"content", "x"}}})}})),
               "messages[0].role");
    expect_400(
        parse_chat(chat({{"messages", json::array({{{"role", "robot"}, {"content", "x"}}})}})),
        "messages[0].role");
    expect_400(
        parse_chat(chat({{"messages", json::array({{{"role", "tool"}, {"content", "x"}}})}})),
        "messages[0].role", "unsupported_parameter");
    expect_400(parse_chat(chat({{"messages", json::array({{{"role", "user"}, {"content", 5}}})}})),
               "messages[0].content");
    expect_400(parse_chat(chat({{"messages", json::array({{{"role", "user"}}})}})),
               "messages[0].content");
}

TEST(ParseChat, ContentPartsAreJoinedAndImagesRejected) {
    ChatRequest req;
    const json parts = {{{"type", "text"}, {"text", "a"}}, {{"type", "text"}, {"text", "b"}}};
    ASSERT_FALSE(parse_chat(chat({{"messages",
                                   {{{"role", "developer"}, {"content", "sys"}},
                                    {{"role", "user"}, {"content", parts}},
                                    {{"role", "assistant"}, {"content", nullptr}}}}}),
                            &req));
    ASSERT_EQ(req.messages.size(), 3U);
    EXPECT_EQ(req.messages[0].role, "system");  // developer is treated as system
    EXPECT_EQ(req.messages[1].content, "ab");
    EXPECT_EQ(req.messages[2].content, "");
    const json image = json::array({{{"type", "image_url"}, {"image_url", {{"url", "http://x"}}}}});
    expect_400(
        parse_chat(chat({{"messages", json::array({{{"role", "user"}, {"content", image}}})}})),
        "messages[0].content", "unsupported_content");
}

TEST(ParseChat, ChatTemplateKwargsAllowList) {
    expect_400(parse_chat(chat({{"chat_template_kwargs", {{"tools_json", "x"}}}})),
               "chat_template_kwargs");
    expect_400(parse_chat(chat({{"chat_template_kwargs", {{"enable_thinking", "no"}}}})),
               "chat_template_kwargs.enable_thinking");
    expect_400(parse_chat(chat({{"chat_template_kwargs", 1}})), "chat_template_kwargs");
}

TEST(ParseChat, BodyMustBeAnObject) {
    expect_400(parse_chat(json::array()), "");
    expect_400(parse_completion(json("text")), "");
}

TEST(ParseCompletion, PromptForms) {
    CompletionRequest req;
    ASSERT_FALSE(parse_completion(completion(), &req));
    EXPECT_EQ(req.prompt_text, "hi");

    req = {};
    ASSERT_FALSE(parse_completion(completion({{"prompt", json::array({"one"})}}), &req));
    EXPECT_EQ(req.prompt_text, "one");

    req = {};
    ASSERT_FALSE(parse_completion(completion({{"prompt", {1, 2, 255}}}), &req));
    EXPECT_FALSE(req.prompt_text.has_value());
    EXPECT_EQ(req.prompt_ids, (std::vector<ulie::server::TokenId>{1, 2, 255}));

    req = {};
    ASSERT_FALSE(
        parse_completion(completion({{"prompt", json::array({json::array({7, 8})})}}), &req));
    EXPECT_EQ(req.prompt_ids, (std::vector<ulie::server::TokenId>{7, 8}));
}

TEST(ParseCompletion, PromptErrors) {
    expect_400(parse_completion(json{{"model", "m"}}), "prompt");
    expect_400(parse_completion(completion({{"prompt", 5}})), "prompt");
    expect_400(parse_completion(completion({{"prompt", {"a", "b"}}})), "prompt",
               "unsupported_parameter");
    expect_400(parse_completion(completion({{"prompt", {1, 256}}})), "prompt");  // id >= vocab
    expect_400(parse_completion(completion({{"prompt", json::array({-1})}})), "prompt");
    expect_400(parse_completion(completion({{"prompt", json::array({std::uint64_t{1} << 63U})}})),
               "prompt");
    expect_400(parse_completion(completion({{"prompt", json::array({1.5})}})), "prompt");
    json long_ids = json::array();
    for (int i = 0; i < 81; ++i) {
        long_ids.push_back(1);
    }
    expect_400(parse_completion(completion({{"prompt", long_ids}})), "prompt");  // over 80
}

TEST(ParseCompletion, UnsupportedFields) {
    expect_400(parse_completion(completion({{"echo", true}})), "echo", "unsupported_parameter");
    expect_400(parse_completion(completion({{"best_of", 2}})), "best_of", "unsupported_parameter");
    expect_400(parse_completion(completion({{"suffix", "x"}})), "suffix", "unsupported_parameter");
    EXPECT_FALSE(parse_completion(completion({{"echo", false}, {"best_of", 1}})).has_value());
}

TEST(ParseN, OneToTheServersLimit) {
    ChatRequest c;
    ASSERT_FALSE(parse_chat(chat({}), &c));
    EXPECT_EQ(c.params.n, 1);
    CompletionRequest t;
    ASSERT_FALSE(parse_completion(completion({{"n", 4}}), &t));  // the limit here
    EXPECT_EQ(t.params.n, 4);
    expect_400(parse_completion(completion({{"n", 5}})), "n");
    expect_400(parse_chat(chat({{"n", 0}})), "n");
    // best_of: only "return all of them" is supported.
    EXPECT_FALSE(parse_completion(completion({{"n", 3}, {"best_of", 3}})).has_value());
    expect_400(parse_completion(completion({{"n", 2}, {"best_of", 3}})), "best_of",
               "unsupported_parameter");
    expect_400(parse_completion(completion({{"n", 3}, {"best_of", 2}})), "best_of");
}

TEST(ParseLogprobs, ChatUsesABoolAndACount) {
    ChatRequest req;
    ASSERT_FALSE(parse_chat(chat({}), &req));
    EXPECT_FALSE(req.params.sampling.logprobs.has_value());
    req = {};
    ASSERT_FALSE(parse_chat(chat({{"logprobs", true}}), &req));
    EXPECT_EQ(req.params.sampling.logprobs, 0);
    req = {};
    ASSERT_FALSE(parse_chat(chat({{"logprobs", true}, {"top_logprobs", 20}}), &req));
    EXPECT_EQ(req.params.sampling.logprobs, 20);
    req = {};
    ASSERT_FALSE(parse_chat(chat({{"logprobs", false}, {"top_logprobs", 0}}), &req));
    EXPECT_FALSE(req.params.sampling.logprobs.has_value());

    expect_400(parse_chat(chat({{"logprobs", 3}})), "logprobs");
    expect_400(parse_chat(chat({{"logprobs", true}, {"top_logprobs", 21}})), "top_logprobs");
    expect_400(parse_chat(chat({{"logprobs", true}, {"top_logprobs", -1}})), "top_logprobs");
    expect_400(parse_chat(chat({{"top_logprobs", 3}})), "top_logprobs");  // needs logprobs: true
}

TEST(ParseLogprobs, CompletionsUseACount) {
    CompletionRequest req;
    ASSERT_FALSE(parse_completion(completion({{"logprobs", nullptr}}), &req));
    EXPECT_FALSE(req.params.sampling.logprobs.has_value());
    for (const int n : {0, 5, 20}) {
        req = {};
        ASSERT_FALSE(parse_completion(completion({{"logprobs", n}}), &req)) << n;
        EXPECT_EQ(req.params.sampling.logprobs, n);
    }
    expect_400(parse_completion(completion({{"logprobs", 21}})), "logprobs");
    expect_400(parse_completion(completion({{"logprobs", -1}})), "logprobs");
    expect_400(parse_completion(completion({{"logprobs", true}})), "logprobs");
    expect_400(parse_completion(completion({{"top_logprobs", 2}})), "top_logprobs");
}

TEST(ParseLogprobs, TheServerCanTurnThemOff) {
    RequestLimits off = limits();
    off.logprobs = false;
    ChatRequest c;
    CompletionRequest t;
    expect_400(ulie::server::parse_chat_request(chat({{"logprobs", true}}), off, c), "logprobs",
               "unsupported_parameter");
    expect_400(ulie::server::parse_completion_request(completion({{"logprobs", 0}}), off, t),
               "logprobs", "unsupported_parameter");
    EXPECT_FALSE(ulie::server::parse_chat_request(chat({{"logprobs", false}}), off, c));
}

TEST(TokenLimits, DefaultsAndContext) {
    const RequestLimits l = limits();  // context 100, prompt 80, output 50
    std::int64_t max_tokens = 0;
    ASSERT_FALSE(ulie::server::check_token_limits(10, std::nullopt, std::nullopt, l, max_tokens));
    EXPECT_EQ(max_tokens, 50);  // the rest of the context, capped by max-output-tokens
    ASSERT_FALSE(ulie::server::check_token_limits(70, std::nullopt, std::nullopt, l, max_tokens));
    EXPECT_EQ(max_tokens, 30);
    ASSERT_FALSE(ulie::server::check_token_limits(10, std::nullopt, 16, l, max_tokens));
    EXPECT_EQ(max_tokens, 16);
    ASSERT_FALSE(ulie::server::check_token_limits(10, 40, 16, l, max_tokens));
    EXPECT_EQ(max_tokens, 40);

    expect_400(ulie::server::check_token_limits(0, std::nullopt, std::nullopt, l, max_tokens),
               "prompt");
    expect_400(ulie::server::check_token_limits(81, std::nullopt, std::nullopt, l, max_tokens),
               "prompt", "context_length_exceeded");
    const auto e = ulie::server::check_token_limits(60, 41, std::nullopt, l, max_tokens);
    expect_400(e, "max_tokens", "context_length_exceeded");
    EXPECT_NE(e->message.find("max_tokens 41 + prompt 60 exceeds max context 100"),
              std::string::npos);
}

TEST(JsonDepth, DeepNestingIsRefusedBeforeParsing) {
    EXPECT_TRUE(ulie::server::json_depth_within(R"({"a":[1,{"b":2}]})", 3));
    EXPECT_FALSE(ulie::server::json_depth_within(R"({"a":[1,{"b":2}]})", 2));
    // Raw strings outside the macros: MSVC's preprocessor mis-reads them inside macro arguments.
    const std::string in_string = R"({"a":"[[[[[[["})";
    const std::string escaped_quote = R"({"a":"\"[[[["})";
    EXPECT_TRUE(ulie::server::json_depth_within(in_string, 1));
    EXPECT_TRUE(ulie::server::json_depth_within(escaped_quote, 1));
    EXPECT_FALSE(ulie::server::json_depth_within(std::string(10000, '['), 64));
}

}  // namespace
