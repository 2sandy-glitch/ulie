// SPDX-License-Identifier: Apache-2.0
// cached_tokens_usage_test.cpp: usage.prompt_tokens_details.cached_tokens (#157) through real HTTP
// on an ephemeral 127.0.0.1 port, with the engine `ulie serve` runs (BatchEngine) and a tiny random
// Qwen3 on the CPU. A repeated prompt must report the whole blocks the prefix cache served, for
// chat and completions, plain and streamed; with the cache off every response reports 0.

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <thread>
#include <utility>

#include <gtest/gtest.h>
#include <httplib.h>
#include <nlohmann/json.hpp>

#include "engine/engine.h"
#include "engine/model_runner.h"
#include "loader_test_util.h"
#include "models/cpu/llama_cpu_model.h"
#include "server/api_server.h"
#include "server/http/http_server.h"
#include "server/runners/batch_engine.h"
#include "server/text/byte_codec.h"
#include "tiny_model_util.h"
#include "ulie/model_config.h"
#include "ulie/status.h"

namespace {

using nlohmann::json;
using namespace ulie::server;
using namespace std::chrono_literals;

// vocab 256 (the byte codec's: one token per byte), hidden 32, 2 layers, 4 heads over 2 KV heads.
constexpr const char* kConfig = R"({
  "architectures": ["Qwen3ForCausalLM"], "model_type": "qwen3",
  "vocab_size": 256, "hidden_size": 32, "intermediate_size": 48, "num_hidden_layers": 2,
  "num_attention_heads": 4, "num_key_value_heads": 2, "head_dim": 8,
  "max_position_embeddings": 1024, "rms_norm_eps": 1e-6, "rope_theta": 10000.0,
  "tie_word_embeddings": false, "torch_dtype": "float32", "eos_token_id": 2
})";

constexpr int32_t kNumBlocks = 64;
constexpr int32_t kBlockSize = 16;

class CachedTokensUsage : public ::testing::TestWithParam<bool> {  // param: prefix cache on
protected:
    void SetUp() override {
        ulie::loader::testing::write_text(dir_ / "config.json", kConfig);
        auto config = ulie::models::parse_model_config(kConfig);
        ASSERT_TRUE(config.ok()) << config.status().to_string();
        ulie::models::cpu::testing::write_model(*config, dir_ / "model.safetensors", true);
        auto model = ulie::models::cpu::LlamaCpuModel::load(dir_.path(), nullptr);
        ASSERT_TRUE(model.ok()) << model.status().to_string();
        model_ = std::make_unique<ulie::models::cpu::LlamaCpuModel>(std::move(model).value());

        ulie::engine::EngineConfig engine;
        engine.scheduler.max_num_seqs = 1;
        engine.scheduler.max_num_batched_tokens = 256;
        engine.scheduler.enable_prefix_caching = GetParam();
        engine.num_blocks = kNumBlocks;
        engine.block_size = kBlockSize;
        engine.max_waiting = 4;
        auto batch = BatchEngine::create(
            engine, model_->config(),
            [this](const ulie::engine::RowTable& rows)
                -> ulie::Result<std::unique_ptr<ulie::engine::ModelRunner>> {
                ULIE_ASSIGN_OR_RETURN(
                    std::unique_ptr<ulie::engine::CpuModelRunner> r,
                    ulie::engine::CpuModelRunner::create(*model_, rows, kNumBlocks, kBlockSize));
                return std::unique_ptr<ulie::engine::ModelRunner>(std::move(r));
            },
            /*log=*/nullptr);
        ASSERT_TRUE(batch.ok()) << batch.status().to_string();
        engine_ = std::move(batch).value();
        engine_->start();

        ApiServerOptions api;
        api.model.id = "tiny";
        api.limits.max_model_len = static_cast<std::int64_t>(kNumBlocks) * kBlockSize;
        api.limits.max_prompt_tokens = 256;
        api.limits.max_output_tokens = 16;
        api.limits.max_messages = 4;
        api.limits.vocab_size = codec_.vocab_size();
        api.poll_interval = 10ms;
        api_ = std::make_unique<ApiServer>(std::move(api), *engine_, codec_, nullptr);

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
            static_cast<void>(engine_->shutdown(0ms));
        }
    }

    // The usage object of one response; for a stream, of the last chunk before [DONE].
    [[nodiscard]] json usage(bool chat, bool stream, const std::string& prompt) const {
        json body{{"model", "tiny"}, {"max_tokens", 2}, {"temperature", 0}, {"stream", stream}};
        if (chat) {
            body["messages"] = json::array({{{"role", "user"}, {"content", prompt}}});
        } else {
            body["prompt"] = prompt;
        }
        if (stream) {
            body["stream_options"] = {{"include_usage", true}};
        }
        httplib::Client client("127.0.0.1", port_);
        client.set_read_timeout(10, 0);
        std::optional<httplib::Result> res;
        for (int i = 0; i < 200 && (!res.has_value() || !*res); ++i) {  // until serve() accepts
            if (i > 0) {
                std::this_thread::sleep_for(5ms);
            }
            res.emplace(client.Post(chat ? "/v1/chat/completions" : "/v1/completions", body.dump(),
                                    "application/json"));
        }
        if (!*res || (*res)->status != 200) {
            ADD_FAILURE() << "request failed: " << (*res ? (*res)->body : "no response");
            return json::object();
        }
        std::string text = (*res)->body;
        if (stream) {
            constexpr std::string_view kData = "data: ";
            const std::size_t done = text.rfind("data: [DONE]");
            const std::size_t last =
                done == 0 || done == std::string::npos ? done : text.rfind(kData, done - 1);
            if (last == std::string::npos) {
                ADD_FAILURE() << "no usage chunk: " << text;
                return json::object();
            }
            text = text.substr(last + kData.size(), done - last - kData.size());
        }
        return json::parse(text, nullptr, false).value("usage", json::object());
    }

    static std::int64_t cached(const json& usage) {
        return usage.at("prompt_tokens_details").at("cached_tokens").get<std::int64_t>();
    }

    ulie::loader::testing::TempDir dir_;
    std::unique_ptr<ulie::models::cpu::LlamaCpuModel> model_;
    std::unique_ptr<BatchEngine> engine_;
    ByteCodec codec_;
    std::unique_ptr<ApiServer> api_;
    std::unique_ptr<HttpServer> http_;
    int port_ = 0;
    std::thread thread_;
};

TEST_P(CachedTokensUsage, RepeatedPromptReportsItsCachedBlocksPlainAndStreamed) {
    for (const bool chat : {true, false}) {
        SCOPED_TRACE(chat ? "chat" : "completions");
        // Different first bytes, so neither endpoint finds the other's blocks.
        const std::string prompt = std::string(chat ? "A" : "B") + std::string(55, 'x');
        const json first = usage(chat, false, prompt);
        ASSERT_TRUE(first.contains("prompt_tokens")) << first;
        const auto tokens = first["prompt_tokens"].get<std::int64_t>();
        ASSERT_GT(tokens, 2 * kBlockSize);
        if (!chat) {  // a chat template may put the same text before both prompts
            EXPECT_EQ(cached(first), 0);
        }
        // Whole blocks, and at least the last prompt token is always computed.
        const std::int64_t want = GetParam() ? (tokens - 1) / kBlockSize * kBlockSize : 0;
        for (const bool stream : {false, true}) {
            SCOPED_TRACE(stream ? "stream" : "plain");
            const json again = usage(chat, stream, prompt);
            ASSERT_TRUE(again.contains("prompt_tokens")) << again;
            EXPECT_EQ(again["prompt_tokens"], tokens);
            EXPECT_EQ(cached(again), want) << again;
        }
    }
}

TEST_P(CachedTokensUsage, OnlyTheSharedPrefixCounts) {
    const std::string shared(2 * kBlockSize, 's');
    static_cast<void>(usage(false, false, shared + std::string(20, 'a')));
    const json other = usage(false, false, shared + std::string(20, 'b'));
    ASSERT_TRUE(other.contains("prompt_tokens")) << other;
    EXPECT_EQ(cached(other), GetParam() ? 2 * kBlockSize : 0) << other;
}

INSTANTIATE_TEST_SUITE_P(PrefixCache, CachedTokensUsage, ::testing::Bool(),
                         [](const auto& param) { return param.param ? "On" : "Off"; });

}  // namespace
