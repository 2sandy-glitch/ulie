// SPDX-License-Identifier: Apache-2.0
// unknown_token_test.cpp: a sampled id that the tokenizer does not have (#178). Models pad their
// output layer (Qwen3: 151,936 rows, 151,669 tokenizer ids), so the sampler may pick such an id.
// It must add no text and must not fail the request: plain and streamed, with and without
// log-probabilities, through real HTTP with the Hugging Face codec that `ulie serve` uses.

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <thread>
#include <tuple>
#include <utility>
#include <vector>

#include <gtest/gtest.h>
#include <httplib.h>
#include <nlohmann/json.hpp>

#include "sampler/token_logprobs.h"
#include "server/api_server.h"
#include "server/http/http_server.h"
#include "server/runners/serial_engine.h"
#include "server/text/hf_text_codec.h"
#include "tokenizer_test_util.h"
#include "ulie/status.h"
#include "ulie/tokenizer.h"

namespace {

using nlohmann::json;
using namespace ulie::server;
using namespace std::chrono_literals;

constexpr TokenId kUnknown = 300;  // the test tokenizer has the ids 0 to 257

// Replays fixed ids, each with log-probability -0.5 and kUnknown as the only alternative.
class ScriptedRunner final : public SequenceRunner {
public:
    explicit ScriptedRunner(std::vector<TokenId> ids) : ids_(std::move(ids)) {}

    ulie::Result<FinishReason> run(const EngineRequest& request, const EmitFn& emit) override {
        ulie::sampler::TokenLogprobs logprobs;
        logprobs.logprob = -0.5;
        logprobs.top.push_back({.id = kUnknown, .logprob = -0.5});
        for (const TokenId id : ids_) {
            if (!emit(id, request.sampling.logprobs.has_value() ? &logprobs : nullptr)) {
                return FinishReason::kAbort;
            }
        }
        return FinishReason::kLength;
    }

private:
    std::vector<TokenId> ids_;
};

class UnknownToken : public ::testing::TestWithParam<std::tuple<bool, bool>> {  // stream, logprobs
protected:
    // "hi", then U+0BA4 (E0 AE A4) with an unknown id between its bytes, and one at each end.
    const std::vector<TokenId> ids_ = {kUnknown, 'h', 'i', 0xE0, kUnknown, 0xAE, 0xA4, kUnknown};

    void SetUp() override {
        auto tok = ulie::tokenizer::Tokenizer::from_json(
            ulie::tokenizer::testing::byte_level_tokenizer_json());
        ASSERT_TRUE(tok.ok()) << tok.status().to_string();
        codec_ = std::make_unique<HfTextCodec>(std::move(tok).value(), std::nullopt);
        ASSERT_LT(codec_->vocab_size(), kUnknown);
        engine_ = std::make_unique<SerialEngine>(std::make_unique<ScriptedRunner>(ids_), 4,
                                                 /*log=*/nullptr);
        engine_->start();

        ApiServerOptions api;
        api.model.id = "tiny";
        api.limits.max_model_len = 64;
        api.limits.max_prompt_tokens = 32;
        api.limits.max_output_tokens = 16;
        api.limits.vocab_size = codec_->vocab_size();
        api.poll_interval = 10ms;
        api_ = std::make_unique<ApiServer>(std::move(api), *engine_, *codec_, nullptr);
        http_ = HttpServer::create({});
        http_->set_handler([this](const HttpRequest& r) { return api_->handle(r); });
        auto port = http_->bind("127.0.0.1", 0);
        ASSERT_TRUE(port.ok()) << port.status().to_string();
        port_ = *port;
        thread_ = std::thread([this] { static_cast<void>(http_->serve()); });
    }

    void TearDown() override {
        if (http_ != nullptr) {
            http_->stop();
        }
        if (thread_.joinable()) {
            thread_.join();
        }
        if (engine_ != nullptr) {
            engine_->shutdown(0ms);
        }
    }

    // The response's JSON objects: one, or every chunk of the stream before [DONE].
    [[nodiscard]] std::vector<json> complete(bool stream, bool logprobs) const {
        json body{{"model", "tiny"}, {"prompt", "x"}, {"max_tokens", 8}, {"stream", stream}};
        if (stream) {
            body["stream_options"] = {{"include_usage", true}};
        }
        if (logprobs) {
            body["logprobs"] = 1;
        }
        httplib::Client client("127.0.0.1", port_);
        client.set_read_timeout(10, 0);
        const auto res = client.Post("/v1/completions", body.dump(), "application/json");
        EXPECT_TRUE(res);
        if (!res) {
            return {};
        }
        EXPECT_EQ(res->status, 200) << res->body;
        if (!stream) {
            return {json::parse(res->body)};
        }
        std::vector<json> chunks;
        constexpr std::string_view kData = "data: ";
        for (std::size_t at = res->body.find(kData); at != std::string::npos;
             at = res->body.find(kData, at)) {
            at += kData.size();
            const std::string line = res->body.substr(at, res->body.find('\n', at) - at);
            if (line != "[DONE]") {
                chunks.push_back(json::parse(line));
            }
        }
        return chunks;
    }

private:
    std::unique_ptr<HfTextCodec> codec_;
    std::unique_ptr<SerialEngine> engine_;
    std::unique_ptr<ApiServer> api_;
    std::unique_ptr<HttpServer> http_;
    std::thread thread_;
    int port_ = 0;
};

TEST_P(UnknownToken, AddsNoTextAndDoesNotFailTheRequest) {
    const auto [stream, logprobs] = GetParam();
    std::string text;
    std::string finish;
    std::vector<std::string> tokens;
    json usage;
    for (const json& part : complete(stream, logprobs)) {
        ASSERT_FALSE(part.contains("error")) << part.dump();
        if (part.contains("usage") && !part["usage"].is_null()) {
            usage = part["usage"];
        }
        for (const json& choice : part["choices"]) {
            text += choice["text"].get<std::string>();
            if (!choice["finish_reason"].is_null()) {
                finish = choice["finish_reason"];
            }
            if (choice.contains("logprobs") && !choice["logprobs"].is_null()) {
                for (const json& token : choice["logprobs"]["tokens"]) {
                    tokens.push_back(token);
                }
            }
        }
    }
    EXPECT_EQ(text, "hiத");
    EXPECT_EQ(finish, "length");
    ASSERT_TRUE(usage.is_object());
    EXPECT_EQ(usage["completion_tokens"], ids_.size());  // it was generated, so it counts
    if (logprobs) {
        ASSERT_EQ(tokens.size(), ids_.size());  // one entry per token, the unknown ones included
        EXPECT_EQ(tokens[0], "token_id:300");
        EXPECT_EQ(tokens[1], "h");
    } else {
        EXPECT_TRUE(tokens.empty());
    }
}

INSTANTIATE_TEST_SUITE_P(Modes, UnknownToken,
                         ::testing::Combine(::testing::Bool(), ::testing::Bool()),
                         [](const auto& mode) {
                             return std::string(std::get<0>(mode.param) ? "stream" : "plain") +
                                    (std::get<1>(mode.param) ? "_logprobs" : "");
                         });

}  // namespace
