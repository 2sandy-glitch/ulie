// SPDX-License-Identifier: Apache-2.0
// long_text_test.cpp: text that cannot fit the prompt limit is refused before it is tokenized.
// Tokenizing 1 MiB of digits takes seconds and hundreds of MiB. "at least" in the message is the
// proof: a request that was tokenized gets the exact number. A text that may fit is never refused.

#include <cstddef>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <utility>

#include <gtest/gtest.h>
#include <nlohmann/json.hpp>

#include "server/api_server.h"
#include "server/http/http_server.h"
#include "server/runners/fake_runner.h"
#include "server/runners/serial_engine.h"
#include "server/text/hf_text_codec.h"
#include "tokenizer_test_util.h"
#include "ulie/chat_template.h"
#include "ulie/tokenizer.h"

namespace {

using nlohmann::json;
using namespace ulie::server;

constexpr std::size_t kLimit = 100;  // max-prompt-tokens

// Writes the user messages only: a system message leaves no trace in the prompt.
constexpr std::string_view kDropsSystem =
    "{% for m in messages %}{% if m.role == 'user' %}{{ m.content }}{% endif %}{% endfor %}";

std::string repeat(std::string_view piece, std::size_t times) {
    std::string out;
    for (std::size_t i = 0; i < times; ++i) {
        out += piece;
    }
    return out;
}

class LongText : public ::testing::Test {
protected:
    // One id per byte, but "he" is one id, so "hehe..." has twice as many bytes as tokens.
    void start(json tokenizer = json::parse(ulie::tokenizer::testing::byte_level_tokenizer_json()),
               std::string_view chat_template = kDropsSystem) {
        auto tok = ulie::tokenizer::Tokenizer::from_json(tokenizer.dump());
        ASSERT_TRUE(tok.ok()) << tok.status().to_string();
        auto tmpl = ulie::tokenizer::ChatTemplate::from_source(chat_template);
        ASSERT_TRUE(tmpl.ok()) << tmpl.status().to_string();
        codec_ = std::make_unique<HfTextCodec>(std::move(tok).value(), std::move(tmpl).value());
        engine_ = std::make_unique<SerialEngine>(std::make_unique<FakeRunner>(FakeRunnerOptions{}),
                                                 /*max_waiting=*/1, /*log=*/nullptr);
        engine_->start();
        ApiServerOptions api;
        api.model.id = "tiny";
        api.limits.max_model_len = 200;
        api.limits.max_prompt_tokens = kLimit;
        api.limits.max_output_tokens = 10;
        api.limits.vocab_size = codec_->vocab_size();
        api_ = std::make_unique<ApiServer>(std::move(api), *engine_, *codec_, nullptr);
    }

    [[nodiscard]] HttpResponse post(const std::string& path, json body) {
        body["max_tokens"] = 1;
        HttpRequest request;
        request.method = "POST";
        request.path = path;
        request.headers = {{"Content-Type", "application/json"}};
        request.body = body.dump();
        return api_->handle(request);
    }

    [[nodiscard]] HttpResponse complete(const std::string& prompt) {
        return post("/v1/completions", {{"prompt", prompt}});
    }

    [[nodiscard]] HttpResponse chat(const std::string& system, const std::string& user) {
        return post(
            "/v1/chat/completions",
            {{"messages",
              {{{"role", "system"}, {"content", system}}, {{"role", "user"}, {"content", user}}}}});
    }

    static void expect_refused(const HttpResponse& res, const std::string& count) {
        EXPECT_EQ(res.status, 400);
        const json error = json::parse(res.body)["error"];
        EXPECT_EQ(error["message"], "prompt has " + count + " tokens; the limit is " +
                                        std::to_string(kLimit) + " (max-prompt-tokens)");
        EXPECT_EQ(error["code"], "context_length_exceeded");
        EXPECT_EQ(error["param"], "prompt");
        EXPECT_EQ(error["type"], "invalid_request_error");
    }

private:
    std::unique_ptr<HfTextCodec> codec_;
    std::unique_ptr<SerialEngine> engine_;
    std::unique_ptr<ApiServer> api_;
};

TEST_F(LongText, CompletionIsRefusedBeforeTokenizing) {
    start();
    expect_refused(complete(std::string(kLimit + 1, '7')), "at least 101");
    expect_refused(complete(std::string(50000, '7')), "at least 50000");
}

TEST_F(LongText, ChatIsRefusedBeforeTokenizing) {
    start();
    expect_refused(chat("", std::string(kLimit + 1, '7')), "at least 101");
}

TEST_F(LongText, TextThatTheTemplateAddsCounts) {
    start(json::parse(ulie::tokenizer::testing::byte_level_tokenizer_json()),
          "{% for i in range(101) %}7{% endfor %}");
    expect_refused(chat("", "hi"), "at least 101");
}

TEST_F(LongText, TextThatTheTemplateDropsDoesNotCount) {
    start();
    EXPECT_EQ(chat(std::string(50000, '7'), "hi").status, 200);
}

TEST_F(LongText, TextThatFitsIsAccepted) {
    start();
    EXPECT_EQ(complete(std::string(kLimit, '7')).status, 200);
    EXPECT_EQ(complete(repeat("he", kLimit)).status, 200);  // 200 bytes, 100 tokens
    EXPECT_EQ(complete(repeat("<|end|>", kLimit)).status, 200);
    EXPECT_EQ(chat("", repeat("he", kLimit)).status, 200);
}

// An 'h' might be half of "he", so only tokenizing shows that these are not.
TEST_F(LongText, TextThatMightFitIsTokenized) {
    start();
    expect_refused(complete(std::string(kLimit + 1, 'h')), "101");
}

// A tokenizer that cuts long text off gives a prompt that fits, whatever the length.
TEST_F(LongText, NoBoundForATokenizerThatTruncates) {
    json tokenizer = json::parse(ulie::tokenizer::testing::byte_level_tokenizer_json());
    tokenizer["truncation"] = {
        {"direction", "Right"}, {"max_length", 5}, {"strategy", "LongestFirst"}, {"stride", 0}};
    start(std::move(tokenizer));
    EXPECT_EQ(complete(std::string(50000, '7')).status, 200);
}

}  // namespace
