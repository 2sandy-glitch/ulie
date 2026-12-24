// SPDX-License-Identifier: Apache-2.0
// http_load_test.cpp: the T40 done-check through real HTTP. Many more clients than the engine can
// hold ask at once, in several rounds, with the KV budget or the queue as the tighter limit. Every
// answer must be a full 200 or an immediate 503 with Retry-After; both must happen; the rejections
// in /metrics, by reason, must equal the 503s the clients saw; and no KV block may stay in use. A
// request over the whole pool gets 400.

#include <atomic>
#include <chrono>
#include <cstdint>
#include <memory>
#include <span>
#include <string>
#include <thread>
#include <utility>
#include <vector>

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

namespace {

using nlohmann::json;
using namespace ulie::server;
using namespace std::chrono_literals;

constexpr const char* kConfig = R"({
  "architectures": ["Qwen3ForCausalLM"], "model_type": "qwen3",
  "vocab_size": 256, "hidden_size": 16, "intermediate_size": 24, "num_hidden_layers": 1,
  "num_attention_heads": 2, "num_key_value_heads": 1, "head_dim": 8,
  "max_position_embeddings": 512, "rms_norm_eps": 1e-6, "rope_theta": 10000.0,
  "tie_word_embeddings": false, "torch_dtype": "float32", "eos_token_id": 2
})";
constexpr int kClients = 32;
constexpr int kRounds = 3;
constexpr int kTokens = 24;

// Slows the steps down so a round of clients really overlaps.
class PacedRunner final : public ulie::engine::ModelRunner {
public:
    explicit PacedRunner(std::unique_ptr<ulie::engine::ModelRunner> inner)
        : inner_(std::move(inner)) {}

    ulie::Status apply_diffs(std::span<const ulie::kv::BlockTableDiff> diffs) override {
        return inner_->apply_diffs(diffs);
    }

    [[nodiscard]] const ulie::kv::PageTableMirror& mirror() const noexcept override {
        return inner_->mirror();
    }

    ulie::Result<ulie::scheduler::StepResult> execute(const ulie::scheduler::StepPlan& plan,
                                                      const ulie::scheduler::Scheduler& scheduler,
                                                      const ulie::kv::KvManager& kv) override {
        std::this_thread::sleep_for(5ms);
        return inner_->execute(plan, scheduler, kv);
    }

private:
    std::unique_ptr<ulie::engine::ModelRunner> inner_;
};

struct Budget {
    const char* reason;  // the limit that is hit first
    std::size_t max_waiting;
    std::int64_t kv_percent;
};

class HttpLoad : public ::testing::TestWithParam<Budget> {
protected:
    void SetUp() override {
        ulie::loader::testing::write_text(dir_ / "config.json", kConfig);
        auto config = ulie::models::parse_model_config(kConfig);
        ASSERT_TRUE(config.ok());
        ulie::models::cpu::testing::write_model(*config, dir_ / "model.safetensors", true);
        auto model = ulie::models::cpu::LlamaCpuModel::load(dir_.path(), nullptr);
        ASSERT_TRUE(model.ok()) << model.status().to_string();
        model_ = std::make_unique<ulie::models::cpu::LlamaCpuModel>(std::move(model).value());
        model_config_ = model_->config();
        model_config_.eos_token_ids.clear();  // every answer has kTokens tokens
        model_config_.generation.eos_token_ids.clear();

        ulie::engine::EngineConfig ec;
        ec.scheduler.max_num_seqs = 4;
        ec.num_blocks = 32;  // 512 tokens; one request takes 2 blocks
        ec.max_waiting = GetParam().max_waiting;
        ec.admission_kv_percent = GetParam().kv_percent;
        const ulie::engine::Engine::RunnerFactory runner = [&](const ulie::engine::RowTable& rows)
            -> ulie::Result<std::unique_ptr<ulie::engine::ModelRunner>> {
            ULIE_ASSIGN_OR_RETURN(
                std::unique_ptr<ulie::engine::CpuModelRunner> r,
                ulie::engine::CpuModelRunner::create(*model_, rows, ec.num_blocks, ec.block_size));
            return std::unique_ptr<ulie::engine::ModelRunner>(
                std::make_unique<PacedRunner>(std::move(r)));
        };
        auto engine = BatchEngine::create(ec, model_config_, runner, nullptr);
        ASSERT_TRUE(engine.ok()) << engine.status().to_string();
        engine_ = std::move(engine).value();
        engine_->start();

        ApiServerOptions api;
        api.model = {.id = "tiny", .created = 1, .source = "", .architecture = ""};
        api.limits.max_model_len = 4096;
        api.limits.max_prompt_tokens = 4096;
        api.limits.vocab_size = codec_.vocab_size();
        api.poll_interval = 10ms;
        api_ = std::make_unique<ApiServer>(std::move(api), *engine_, codec_, nullptr);
        http_ = HttpServer::create({.threads = http_threads(4, GetParam().max_waiting)});
        http_->set_handler([this](const HttpRequest& r) { return api_->handle(r); });
        auto port = http_->bind("127.0.0.1", 0);
        ASSERT_TRUE(port.ok());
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

    [[nodiscard]] httplib::Result ask(const json& body) const {
        httplib::Client c("127.0.0.1", port_);
        c.set_connection_timeout(10, 0);
        c.set_read_timeout(60, 0);
        return c.Post("/v1/completions", body.dump(), "application/json");
    }

    // The value of a counter with this reason label in /metrics.
    [[nodiscard]] std::int64_t rejected(const std::string& reason) const {
        httplib::Client c("127.0.0.1", port_);
        const auto res = c.Get("/metrics");
        const std::string text = res ? res->body : std::string();
        const auto line = text.find("ulie_request_rejected_total{");
        const auto at = text.find("reason=\"" + reason + "\"} ", line);
        return at == std::string::npos ? -1 : std::stoll(text.substr(text.find("} ", at) + 2));
    }

    ulie::loader::testing::TempDir dir_;
    std::unique_ptr<ulie::models::cpu::LlamaCpuModel> model_;
    ulie::models::ModelConfig model_config_;
    ByteCodec codec_;
    std::unique_ptr<BatchEngine> engine_;
    std::unique_ptr<ApiServer> api_;
    std::unique_ptr<HttpServer> http_;
    int port_ = 0;
    std::thread thread_;
};

TEST_P(HttpLoad, OverCapacityGives503sAndEveryAdmittedRequestFinishes) {
    std::atomic<int> ok{0};
    std::atomic<int> busy{0};
    for (int round = 0; round < kRounds; ++round) {
        std::vector<std::thread> clients;
        for (int i = 0; i < kClients; ++i) {
            clients.emplace_back([&, i] {
                const auto res = ask({{"prompt", "hello"}, {"max_tokens", kTokens}, {"seed", i}});
                ASSERT_TRUE(res) << "no answer: " << to_string(res.error());
                if (res->status == 200) {
                    EXPECT_EQ(json::parse(res->body)["usage"]["completion_tokens"], kTokens);
                    ok.fetch_add(1);
                    return;
                }
                EXPECT_EQ(res->status, 503) << res->body;
                EXPECT_EQ(json::parse(res->body)["error"]["code"], "server_is_overloaded");
                EXPECT_GE(std::stoi(res->get_header_value("Retry-After")), 1);
                busy.fetch_add(1);
            });
        }
        for (std::thread& t : clients) {
            t.join();
        }
    }
    EXPECT_EQ(ok.load() + busy.load(), kClients * kRounds);
    EXPECT_GE(ok.load(), 4 * kRounds);  // the running slots are always used
    EXPECT_GT(busy.load(), 0);
    const std::string reason = GetParam().reason;
    EXPECT_EQ(rejected(reason), busy.load());
    EXPECT_EQ(rejected(reason == "kv" ? "queue" : "kv"), 0);
    // The engine publishes its last step after the last answer is out.
    for (int i = 0; i < 500 && engine_->stats().kv_blocks_used != 0; ++i) {
        std::this_thread::sleep_for(10ms);
    }
    EXPECT_EQ(engine_->stats().kv_blocks_used, 0);
    EXPECT_EQ(engine_->engine_stats().kv_blocks_reserved, 0);
}

TEST_P(HttpLoad, ARequestOverTheWholePoolIsABadRequest) {
    const auto res = ask({{"prompt", std::string(100, 'x')}, {"max_tokens", 100}, {"n", 4}});
    ASSERT_TRUE(res);
    EXPECT_EQ(res->status, 400) << res->body;  // 6 shared + 4 * 7 = 34 of 32 blocks
}

INSTANTIATE_TEST_SUITE_P(
    Limits, HttpLoad,
    ::testing::Values(Budget{.reason = "queue", .max_waiting = 4, .kv_percent = 1000},
                      Budget{.reason = "kv", .max_waiting = 64, .kv_percent = 50}),
    [](const ::testing::TestParamInfo<Budget>& param) { return std::string(param.param.reason); });

TEST(HttpThreads, EveryAcceptedRequestHasAThreadAndRefusalsStillGetOne) {
    EXPECT_EQ(http_threads(64, 64), 144U);
    EXPECT_EQ(http_threads(1U << 20U, 1U << 20U), 1024U);  // capped
}

}  // namespace
