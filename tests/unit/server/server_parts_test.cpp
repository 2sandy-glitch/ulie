// SPDX-License-Identifier: Apache-2.0
// server_parts_test.cpp: the pieces under the HTTP layer: error envelope, response objects and
// SSE framing, stop strings, UTF-8 hold-back, constant-time compare and API key loading.

#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

#include <gtest/gtest.h>
#include <nlohmann/json.hpp>

#include "loader_test_util.h"
#include "server/http/api_error.h"
#include "server/http/auth.h"
#include "server/openai/openai_json.h"
#include "server/text/byte_codec.h"
#include "server/text/logprob_track.h"
#include "server/text/stop_matcher.h"

namespace {

using nlohmann::json;
using namespace ulie::server;

TEST(ErrorEnvelope, OpenAiShapeWithNullParam) {
    const json e = error_envelope(ApiError::unauthorized());
    ASSERT_TRUE(e.contains("error"));
    EXPECT_EQ(e["error"]["type"], "authentication_error");
    EXPECT_EQ(e["error"]["code"], "invalid_api_key");
    EXPECT_TRUE(e["error"]["param"].is_null());
    EXPECT_TRUE(e["error"]["message"].is_string());
    EXPECT_EQ(e["error"].size(), 4U);

    const json p = error_envelope(ApiError::bad_request("max_tokens", "too big"));
    EXPECT_EQ(p["error"]["param"], "max_tokens");
    EXPECT_EQ(p["error"]["code"], "invalid_parameter");
}

TEST(ErrorEnvelope, StatusTable) {
    EXPECT_EQ(ApiError::unauthorized().status, 401);
    EXPECT_EQ(ApiError::model_not_found("x").status, 404);
    EXPECT_EQ(ApiError::model_not_found("x").code, "model_not_found");
    EXPECT_EQ(ApiError::too_large("x").status, 413);
    EXPECT_EQ(ApiError::too_large("x").code, "request_too_large");
    EXPECT_EQ(ApiError::unavailable("server_is_overloaded", "x").status, 503);
    EXPECT_EQ(ApiError::unavailable("server_is_overloaded", "x").type, "server_error");
    EXPECT_EQ(ApiError::internal("x").status, 500);
    EXPECT_EQ(error_for_http_status(413).code, "request_too_large");
    EXPECT_EQ(error_for_http_status(400).status, 400);
    EXPECT_EQ(error_for_http_status(404).status, 404);
}

TEST(ErrorEnvelope, ModelNameEchoIsCapped) {
    const ApiError e = ApiError::model_not_found(std::string(10000, 'x'));
    EXPECT_LT(e.message.size(), 300U);
}

ResponseMeta meta(Endpoint endpoint) {
    return {.endpoint = endpoint,
            .id = "req-1",
            .created = 1795000000,
            .model = "m",
            .system_fingerprint = "fp"};
}

TEST(OpenAiJson, ChatCompletionObject) {
    const json r = completion_response(meta(Endpoint::kChat), "Hello", "stop",
                                       {.prompt_tokens = 12, .completion_tokens = 1});
    EXPECT_EQ(r["object"], "chat.completion");
    EXPECT_EQ(r["id"], "req-1");
    EXPECT_EQ(r["created"], 1795000000);
    EXPECT_EQ(r["model"], "m");
    EXPECT_EQ(r["system_fingerprint"], "fp");
    ASSERT_EQ(r["choices"].size(), 1U);
    EXPECT_EQ(r["choices"][0]["index"], 0);
    EXPECT_EQ(r["choices"][0]["message"]["role"], "assistant");
    EXPECT_EQ(r["choices"][0]["message"]["content"], "Hello");
    EXPECT_EQ(r["choices"][0]["finish_reason"], "stop");
    EXPECT_EQ(r["usage"]["prompt_tokens"], 12);
    EXPECT_EQ(r["usage"]["completion_tokens"], 1);
    EXPECT_EQ(r["usage"]["total_tokens"], 13);
}

TEST(OpenAiJson, TextCompletionObject) {
    const json r = completion_response(meta(Endpoint::kCompletion), "Paris", "length",
                                       {.prompt_tokens = 5, .completion_tokens = 2});
    EXPECT_EQ(r["object"], "text_completion");
    EXPECT_EQ(r["choices"][0]["text"], "Paris");
    EXPECT_FALSE(r["choices"][0].contains("message"));
}

TEST(OpenAiJson, ChatChunks) {
    const json role = stream_chunk(meta(Endpoint::kChat), "", "", true, false);
    EXPECT_EQ(role["object"], "chat.completion.chunk");
    EXPECT_EQ(role["choices"][0]["delta"], (json{{"role", "assistant"}, {"content", ""}}));
    EXPECT_TRUE(role["choices"][0]["finish_reason"].is_null());
    EXPECT_FALSE(role.contains("usage"));

    const json piece = stream_chunk(meta(Endpoint::kChat), "Hel", "", false, true);
    EXPECT_EQ(piece["choices"][0]["delta"], (json{{"content", "Hel"}}));
    EXPECT_TRUE(piece["usage"].is_null());

    const json last = stream_chunk(meta(Endpoint::kChat), "", "stop", false, false);
    EXPECT_EQ(last["choices"][0]["delta"], json::object());
    EXPECT_EQ(last["choices"][0]["finish_reason"], "stop");

    const json usage =
        usage_chunk(meta(Endpoint::kChat), {.prompt_tokens = 2, .completion_tokens = 3});
    EXPECT_TRUE(usage["choices"].empty());
    EXPECT_EQ(usage["usage"]["total_tokens"], 5);
}

TEST(OpenAiJson, CompletionChunk) {
    const json piece = stream_chunk(meta(Endpoint::kCompletion), "x", "", false, false);
    EXPECT_EQ(piece["object"], "text_completion");
    EXPECT_EQ(piece["choices"][0]["text"], "x");
}

TEST(Sse, Framing) {
    EXPECT_EQ(sse_data(json{{"a", 1}}), "data: {\"a\":1}\n\n");
    EXPECT_EQ(sse_done(), "data: [DONE]\n\n");
    EXPECT_EQ(sse_comment("keep-alive"), ": keep-alive\n\n");
}

TEST(Sse, InvalidUtf8IsReplacedNotThrown) {
    const std::string bad =
        "a\xFF"
        "b";
    std::string out;
    EXPECT_NO_THROW(out = sse_data(json{{"t", bad}}));
    EXPECT_NE(out.find("\xEF\xBF\xBD"), std::string::npos);
}

TEST(StopMatcher, NoStopsPassesThrough) {
    StopMatcher m({});
    EXPECT_EQ(m.push("abc").text, "abc");
    EXPECT_EQ(m.flush(), "");
}

TEST(StopMatcher, MatchAcrossPiecesWithHoldBack) {
    StopMatcher m({"END"});
    auto o = m.push("helloE");
    EXPECT_EQ(o.text, "hello");  // "E" could start END
    EXPECT_FALSE(o.stopped);
    o = m.push("N");
    EXPECT_EQ(o.text, "");
    o = m.push("Dmore");
    EXPECT_TRUE(o.stopped);
    EXPECT_EQ(o.text, "");
    EXPECT_TRUE(m.push("x").stopped);
    EXPECT_EQ(m.flush(), "");
}

TEST(StopMatcher, FalseStartIsReleased) {
    StopMatcher m({"END"});
    EXPECT_EQ(m.push("aEN").text, "a");
    EXPECT_EQ(m.push("x").text, "ENx");
    EXPECT_EQ(m.push("E").text, "");
    EXPECT_EQ(m.flush(), "E");
}

TEST(StopMatcher, EarliestOfSeveral) {
    StopMatcher m({"cd", "b"});
    const auto o = m.push("abcd");
    EXPECT_TRUE(o.stopped);
    EXPECT_EQ(o.text, "a");
}

TEST(Utf8, CompletePrefix) {
    EXPECT_EQ(complete_utf8_prefix("abc"), 3U);
    EXPECT_EQ(complete_utf8_prefix("a\xC3"), 1U);  // é cut after its lead byte
    EXPECT_EQ(complete_utf8_prefix("a\xC3\xA9"), 3U);
    EXPECT_EQ(complete_utf8_prefix("\xE0\xAE"), 0U);      // Tamil letter, 2 of 3 bytes
    EXPECT_EQ(complete_utf8_prefix("\xF0\x9F\x98"), 0U);  // emoji, 3 of 4 bytes
    EXPECT_EQ(complete_utf8_prefix("\xC3"
                                   "a"),
              2U);  // broken: released
    EXPECT_EQ(complete_utf8_prefix("\xFF"), 1U);
}

TEST(ByteCodec, DecoderHoldsBackSplitCharacters) {
    const ByteCodec codec;
    auto dec = codec.make_decoder();
    const std::string tamil = "\xE0\xAE\xA4";  // one Tamil letter, three byte tokens
    EXPECT_EQ(dec->push(0xE0).value(), "");
    EXPECT_EQ(dec->push(0xAE).value(), "");
    EXPECT_EQ(dec->push(0xA4).value(), tamil);
    EXPECT_EQ(dec->push(0xE0).value(), "");
    EXPECT_EQ(dec->finish().value(), "\xEF\xBF\xBD");
    EXPECT_FALSE(dec->push(300).ok());
}

TEST(ConstantTimeEqual, Basics) {
    EXPECT_TRUE(constant_time_equal("", ""));
    EXPECT_TRUE(constant_time_equal("secret-key", "secret-key"));
    EXPECT_FALSE(constant_time_equal("secret-key", "secret-kez"));
    EXPECT_FALSE(constant_time_equal("secret-key", "secret-ke"));
    EXPECT_FALSE(constant_time_equal("secret-ke", "secret-key"));
    EXPECT_FALSE(constant_time_equal("", "x"));
    EXPECT_FALSE(constant_time_equal(std::string("a\0b", 3), std::string("a\0c", 3)));
    // A prefix padded with NUL bytes must not match (the length is part of the compare).
    EXPECT_FALSE(constant_time_equal(std::string("ab\0", 3), "ab"));
}

TEST(ApiKeys, NoKeysMeansOpen) {
    const ApiKeys keys;
    EXPECT_FALSE(keys.enabled());
    EXPECT_TRUE(keys.authorized(""));
}

TEST(ApiKeys, BearerHeader) {
    const ApiKeys keys({"k1", "k2"});
    EXPECT_TRUE(keys.authorized("Bearer k1"));
    EXPECT_TRUE(keys.authorized("bearer k2"));
    EXPECT_TRUE(keys.authorized("  Bearer   k2  "));
    EXPECT_FALSE(keys.authorized("Bearer k3"));
    EXPECT_FALSE(keys.authorized("k1"));
    EXPECT_FALSE(keys.authorized("Basic k1"));
    EXPECT_FALSE(keys.authorized("Bearer "));
    EXPECT_FALSE(keys.authorized(""));
}

class KeyFile {
public:
    // A per-test, per-process folder (TempDir), so two ctest runs on one machine do not share it.
    explicit KeyFile(const std::string& content) : path_(dir_ / "keys") {
        std::ofstream(path_) << content;
    }

    [[nodiscard]] const std::filesystem::path& path() const { return path_; }

private:
    ulie::loader::testing::TempDir dir_;
    std::filesystem::path path_;
};

TEST(ApiKeys, LoadFromEnvAndFile) {
    const KeyFile file("# comment\n\n  file-key-1  \r\nfile-key-2\n");
    auto keys = ApiKeys::load("env-key", file.path());
    ASSERT_TRUE(keys.ok()) << keys.status().to_string();
    EXPECT_EQ(keys->count(), 3U);
    EXPECT_TRUE(keys->authorized("Bearer env-key"));
    EXPECT_TRUE(keys->authorized("Bearer file-key-1"));
    EXPECT_TRUE(keys->authorized("Bearer file-key-2"));
    EXPECT_FALSE(keys->authorized("Bearer # comment"));
}

TEST(ApiKeys, FileErrorsNameTheFileNotTheKey) {
    const auto missing = ApiKeys::load("", "/no/such/ulie.key");
    EXPECT_EQ(missing.status().code(), ulie::ErrorCode::kNotFound);
    const KeyFile empty("# only a comment\n");
    const auto none = ApiKeys::load("", empty.path());
    EXPECT_EQ(none.status().code(), ulie::ErrorCode::kInvalidArgument);
    const auto env_only = ApiKeys::load("  ", "");
    ASSERT_TRUE(env_only.ok());
    EXPECT_FALSE(env_only->enabled());
}

// ---- Log-probability entries in step with the text (ST4) ---------------------------------------

std::vector<std::int32_t> ids_of(const std::vector<LogprobEntry>& entries) {
    std::vector<std::int32_t> ids;
    for (const LogprobEntry& e : entries) {
        ids.push_back(e.token.id);
    }
    return ids;
}

LogprobEntry entry_of(std::int32_t id) {
    LogprobEntry e;
    e.token.id = id;
    return e;
}

TEST(LogprobTrack, EntriesWaitForTheirTextAndTheEndTokenIsNeverReleased) {
    LogprobTrack track;
    track.add(entry_of(1), "one");
    track.add(entry_of(2), "");  // the first bytes of a character
    track.add(entry_of(3), "\xE0\xAE\xA4");
    EXPECT_TRUE(track.release("").empty());
    EXPECT_EQ(ids_of(track.release("on")), (std::vector<std::int32_t>{1}));  // "e" is held back
    EXPECT_TRUE(track.release("e").empty());
    const auto rest = track.release("\xE0\xAE\xA4");
    EXPECT_EQ(ids_of(rest), (std::vector<std::int32_t>{2, 3}));
    EXPECT_EQ(rest[1].text_offset, 3);
    track.add(entry_of(4), "");  // an end-of-sequence id: no text, so no text releases it
    EXPECT_TRUE(track.release("").empty());
    EXPECT_EQ(ids_of(track.release_all()), (std::vector<std::int32_t>{4}));  // max_tokens keeps it
}

TEST(LogprobsJson, IdsUnknownToTheTokenizerAreNamed) {
    LogprobEntry e = entry_of(7);
    e.token.bytes = "a";
    e.top = {{.id = 900, .bytes = std::nullopt, .logprob = -1.0}};
    const json chat = logprobs_json(Endpoint::kChat, {e});
    EXPECT_EQ(chat["content"][0]["top_logprobs"][0]["token"], "token_id:900");
    EXPECT_TRUE(chat["content"][0]["top_logprobs"][0]["bytes"].is_null());
    const json text = logprobs_json(Endpoint::kCompletion, {e});
    EXPECT_EQ(text["top_logprobs"][0], json::parse(R"({"token_id:900": -1.0, "a": 0.0})"));
}

}  // namespace
