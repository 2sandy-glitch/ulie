// SPDX-License-Identifier: Apache-2.0
// http_disconnect_test.cpp: the T33 done-check "client disconnect cancels the request" through
// real HTTP on an ephemeral 127.0.0.1 port with the engine `ulie serve` runs (BatchEngine over the
// T15 engine loop) and a tiny random Qwen3, on the CPU runner and, in GPU builds with a GPU, on
// the GPU runner. A client that closes its socket mid-stream (SSE) or gives up waiting (plain)
// must end the request in the engine with kAbort, give back its KV blocks and its state row (the
// engine runs one sequence at a time, so a leaked row would starve the next request), and the
// next request must be served. A paced runner (a short sleep per step) keeps the request running
// long enough for the disconnect to land mid-generation; EOS is cleared so it cannot end early.
// The same holds for a client that is gone before the response headers, when the HTTP library
// never runs the body: there the test holds the API's answer back until the client has left.

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <optional>
#include <ostream>
#include <span>
#include <string>
#include <string_view>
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
#include "server/runners/engine_channel.h"
#include "server/text/byte_codec.h"
#include "tiny_model_util.h"
#include "ulie/log.h"
#include "ulie/model_config.h"
#include "ulie/status.h"

#ifdef ULIE_DISCONNECT_TEST_GPU
#include "engine/gpu/gpu_model_runner.h"
#include "gpu_device.h"
#include "models/gpu/gpu_llama_model.h"
#include "ops/device.h"
#endif

namespace {

using nlohmann::json;
using namespace ulie::server;
using namespace std::chrono_literals;
using ulie::loader::testing::TempDir;
using ulie::loader::testing::write_text;

// vocab 256 (the byte codec's), hidden 32, 2 layers, 4 heads of 8 over 2 KV heads, MLP 48.
constexpr const char* kConfig = R"({
  "architectures": ["Qwen3ForCausalLM"], "model_type": "qwen3",
  "vocab_size": 256, "hidden_size": 32, "intermediate_size": 48, "num_hidden_layers": 2,
  "num_attention_heads": 4, "num_key_value_heads": 2, "head_dim": 8,
  "max_position_embeddings": 1024, "rms_norm_eps": 1e-6, "rope_theta": 10000.0,
  "tie_word_embeddings": false, "torch_dtype": "float32", "eos_token_id": 2
})";

constexpr int32_t kChoices = 3;
constexpr int32_t kNumBlocks = 128;  // kChoices long requests at once
constexpr int32_t kBlockSize = 16;
constexpr int64_t kMaxModelLen = 1024;
constexpr int64_t kStepTokens = 256;
constexpr auto kStepDelay = 3ms;  // 600 tokens take about 1.8 s
constexpr int kLongRequest = 600;

template <class Pred>
bool wait_until(Pred pred, std::chrono::milliseconds limit = 10000ms) {
    const auto end = std::chrono::steady_clock::now() + limit;
    while (std::chrono::steady_clock::now() < end) {
        if (pred()) {
            return true;
        }
        std::this_thread::sleep_for(5ms);
    }
    return pred();
}

// Sleeps before every step so a long request is still running when its client leaves.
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
        std::this_thread::sleep_for(kStepDelay);
        return inner_->execute(plan, scheduler, kv);
    }

private:
    std::unique_ptr<ulie::engine::ModelRunner> inner_;
};

// An EngineChannel in front of the real one that records how each request ended in the engine:
// a pump thread per request copies the engine's events to the stream the API server reads and
// keeps reading after the server stopped (a cancelled request's final event comes later).
class RecordingChannel final : public EngineChannel {
public:
    explicit RecordingChannel(EngineChannel& inner) : inner_(inner) {}

    RecordingChannel(const RecordingChannel&) = delete;
    RecordingChannel& operator=(const RecordingChannel&) = delete;
    RecordingChannel(RecordingChannel&&) = delete;
    RecordingChannel& operator=(RecordingChannel&&) = delete;

    ~RecordingChannel() override { join(); }

    ulie::Result<std::shared_ptr<RequestStream>> submit(EngineRequest request) override {
        const RequestId id = request.id;
        const std::int32_t n = request.n;
        ulie::Result<std::shared_ptr<RequestStream>> in = inner_.submit(std::move(request));
        if (!in.ok()) {
            return in.status();
        }
        auto out = std::make_shared<RequestStream>();
        const std::scoped_lock lock(mutex_);
        ids_.push_back(id);
        pumps_.emplace_back([this, id, n, src = *in, out] {
            std::int32_t open = n;  // choices that have not ended (ST3)
            while (!stopping_.load()) {
                std::optional<EngineEvent> event = src->next(20ms);
                if (!event.has_value()) {
                    continue;
                }
                const FinishReason finish = event->finish;
                out->push(std::move(*event));
                if (finish != FinishReason::kNone && --open == 0) {
                    const std::scoped_lock done(mutex_);
                    finished_.emplace_back(id, finish);
                    return;
                }
            }
        });
        return out;
    }

    void cancel(RequestId id) override { inner_.cancel(id); }

    void cancel_choice(RequestId id, std::int32_t choice) override {
        inner_.cancel_choice(id, choice);
    }

    [[nodiscard]] EngineState state() const override { return inner_.state(); }

    [[nodiscard]] EngineStats stats() const override { return inner_.stats(); }

    void begin_drain() override { inner_.begin_drain(); }

    bool shutdown(std::chrono::milliseconds timeout) override { return inner_.shutdown(timeout); }

    // Ids in the order they were submitted.
    [[nodiscard]] std::vector<RequestId> ids() const {
        const std::scoped_lock lock(mutex_);
        return ids_;
    }

    // How the request's last choice ended in the engine ("abort", "length", ...); "" while it runs.
    [[nodiscard]] std::string finish(RequestId id) const {
        const std::scoped_lock lock(mutex_);
        for (const auto& [done, reason] : finished_) {
            if (done == id) {
                return std::string(finish_reason_name(reason));
            }
        }
        return {};
    }

    void join() {
        stopping_.store(true);
        std::vector<std::thread> pumps;
        {
            const std::scoped_lock lock(mutex_);
            pumps.swap(pumps_);
        }
        for (std::thread& t : pumps) {
            t.join();
        }
    }

private:
    EngineChannel& inner_;
    mutable std::mutex mutex_;
    std::vector<RequestId> ids_;
    std::vector<std::pair<RequestId, FinishReason>> finished_;
    std::vector<std::thread> pumps_;
    std::atomic<bool> stopping_{false};
};

enum class Runner : std::uint8_t { kCpu, kGpu };

// What happens between the API's answer and the first byte of the response.
enum class BeforeHeaders : std::uint8_t { kNothing, kClientLeaves, kServerStops };

void PrintTo(Runner runner, std::ostream* os) {
    *os << (runner == Runner::kCpu ? "cpu" : "gpu");
}

class HttpDisconnect : public ::testing::TestWithParam<Runner> {
protected:
    void SetUp() override {
#ifndef ULIE_DISCONNECT_TEST_GPU
        if (GetParam() == Runner::kGpu) {
            GTEST_SKIP() << "built without a GPU backend";
        }
#endif
        write_text(dir_ / "config.json", kConfig);
        auto config = ulie::models::parse_model_config(kConfig);
        ASSERT_TRUE(config.ok()) << config.status().to_string();
        ulie::models::cpu::testing::write_model(*config, dir_ / "model.safetensors", true);
        auto model = ulie::models::cpu::LlamaCpuModel::load(dir_.path(), nullptr);
        ASSERT_TRUE(model.ok()) << model.status().to_string();
        model_ = std::make_unique<ulie::models::cpu::LlamaCpuModel>(std::move(model).value());
        // No stop ids: the random weights could otherwise end a request before the disconnect.
        model_config_ = model_->config();
        model_config_.eos_token_ids.clear();
        model_config_.generation.eos_token_ids.clear();

        ulie::engine::EngineConfig engine_config;
        // The follow-up request asks for all of them, so a leaked slot or row would starve it.
        engine_config.scheduler.max_num_seqs = kChoices;
        engine_config.scheduler.max_num_batched_tokens = kStepTokens;
        engine_config.scheduler.enable_prefix_caching = false;  // every used block is live
        engine_config.num_blocks = kNumBlocks;
        engine_config.block_size = kBlockSize;
        engine_config.max_waiting = 4;

        ulie::engine::Engine::RunnerFactory make_runner;
        if (GetParam() == Runner::kCpu) {
            make_runner = [this](const ulie::engine::RowTable& rows)
                -> ulie::Result<std::unique_ptr<ulie::engine::ModelRunner>> {
                ULIE_ASSIGN_OR_RETURN(
                    std::unique_ptr<ulie::engine::CpuModelRunner> r,
                    ulie::engine::CpuModelRunner::create(*model_, rows, kNumBlocks, kBlockSize));
                return std::unique_ptr<ulie::engine::ModelRunner>(
                    std::make_unique<PacedRunner>(std::move(r)));
            };
        } else {
#ifdef ULIE_DISCONNECT_TEST_GPU
            auto probe = ulie::gpu::device_probe().probe();
            if (!probe.ok() || probe->devices.empty()) {
                GTEST_SKIP() << "no GPU";
            }
            device_ = std::move(probe->devices.front());
            const ulie::models::gpu::GpuModelLimits limits{
                .max_tokens = static_cast<std::size_t>(kStepTokens),
                .max_seqs = static_cast<std::size_t>(kChoices),
                .max_blocks_per_seq = static_cast<std::size_t>(kNumBlocks) + 1,
                .num_blocks = static_cast<std::size_t>(kNumBlocks),
                .block_size = static_cast<std::size_t>(kBlockSize)};
            auto gpu = ulie::models::gpu::GpuLlamaModel::create(*model_, *device_, limits, nullptr);
            ASSERT_TRUE(gpu.ok()) << gpu.status().to_string();
            gpu_model_ = std::move(gpu).value();
            make_runner = [this](const ulie::engine::RowTable& rows)
                -> ulie::Result<std::unique_ptr<ulie::engine::ModelRunner>> {
                ULIE_ASSIGN_OR_RETURN(std::unique_ptr<ulie::engine::GpuModelRunner> r,
                                      ulie::engine::GpuModelRunner::create(*gpu_model_, rows,
                                                                           kNumBlocks, kBlockSize));
                return std::unique_ptr<ulie::engine::ModelRunner>(
                    std::make_unique<PacedRunner>(std::move(r)));
            };
#endif
        }
        auto batch =
            BatchEngine::create(engine_config, model_config_, make_runner, /*log=*/nullptr);
        ASSERT_TRUE(batch.ok()) << batch.status().to_string();
        engine_ = std::move(batch).value();
        engine_->start();
        channel_ = std::make_unique<RecordingChannel>(*engine_);

        log_lines_ = std::make_shared<std::vector<std::string>>();
        log_mutex_ = std::make_shared<std::mutex>();
        logger_.configure({.level = ulie::LogLevel::kInfo,
                           .format = ulie::LogFormat::kJson,
                           .sink =
                               [lines = log_lines_, mutex = log_mutex_](std::string_view line) {
                                   const std::scoped_lock lock(*mutex);
                                   lines->emplace_back(line);
                               },
                           .secret_keys = ulie::default_secret_log_keys()});
        ApiServerOptions api;
        api.model = {.id = "tiny",
                     .created = 1,
                     .source = "tiny-random",
                     .architecture = "Qwen3ForCausalLM",
                     .backend = GetParam() == Runner::kCpu ? "cpu" : "gpu",
                     .device = GetParam() == Runner::kCpu ? "cpu" : "gpu:0",
                     .dtype = "f32",
                     .engine = "batch"};
        api.limits.max_model_len = kMaxModelLen;
        api.limits.max_prompt_tokens = 128;
        api.limits.max_output_tokens = kLongRequest;
        api.limits.max_stop_strings = 4;
        api.limits.max_stop_len = 32;
        api.limits.max_messages = 16;
        api.limits.vocab_size = codec_.vocab_size();
        api.poll_interval = 10ms;
        api_ = std::make_unique<ApiServer>(std::move(api), *channel_, codec_, &logger_);

        http_ = HttpServer::create({});
        http_->set_handler([this](const HttpRequest& r) {
            HttpResponse res = api_->handle(r);
            if (before_headers_.load() == BeforeHeaders::kClientLeaves) {
                EXPECT_TRUE(wait_until([&r] { return r.is_connection_closed(); }));
            } else if (before_headers_.load() == BeforeHeaders::kServerStops) {
                http_->stop();
            }
            return res;
        });
        http_->set_error_body([](int status) { return ApiServer::error_body(status); });
        auto port = http_->bind("127.0.0.1", 0);
        ASSERT_TRUE(port.ok()) << port.status().to_string();
        port_ = *port;
        thread_ = std::thread([this] { static_cast<void>(http_->serve()); });
        ASSERT_TRUE(wait_until([this] {
            const auto res = client()->Get("/health");
            return res && res->status == 200;
        }));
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
        if (channel_ != nullptr) {
            channel_->join();
        }
    }

    [[nodiscard]] std::unique_ptr<httplib::Client> client() const {
        auto c = std::make_unique<httplib::Client>("127.0.0.1", port_);
        c->set_read_timeout(10, 0);
        return c;
    }

    [[nodiscard]] std::string logs() const {
        const std::scoped_lock lock(*log_mutex_);
        std::string all;
        for (const std::string& line : *log_lines_) {
            all += line;
        }
        return all;
    }

    // Sends a long streamed request whose client is gone before the response headers: it closes
    // its socket, or resets the connection.
    void leave_before_the_headers(bool reset) {
        before_headers_.store(BeforeHeaders::kClientLeaves);
        auto c = client();
        c->set_read_timeout(0, 200000);
        if (reset) {
            c->set_socket_options([](socket_t sock) {
                const linger now{.l_onoff = 1, .l_linger = 0};
                // Windows takes a char pointer, POSIX any.
                setsockopt(sock, SOL_SOCKET, SO_LINGER, reinterpret_cast<const char*>(&now),
                           sizeof(now));
            });
        }
        EXPECT_FALSE(c->Post("/v1/completions", long_stream(), "application/json"));
        c.reset();
        EXPECT_TRUE(wait_until([this] { return end_lines() == 1; }));
        before_headers_.store(BeforeHeaders::kNothing);
    }

    // Every choice runs, so one that is not cancelled would starve the next request.
    [[nodiscard]] static std::string long_stream() {
        return json{{"model", "tiny"},
                    {"prompt", "hello"},
                    {"max_tokens", kLongRequest},
                    {"n", kChoices},
                    {"stream", true}}
            .dump();
    }

    [[nodiscard]] std::size_t end_lines() const {
        const std::scoped_lock lock(*log_mutex_);
        return static_cast<std::size_t>(std::ranges::count_if(*log_lines_, [](const auto& line) {
            return line.find("\"request finished\"") != std::string::npos;
        }));
    }

    // The engine ended `id` with kAbort and holds nothing for it any more.
    void expect_cancelled(RequestId id) {
        EXPECT_TRUE(wait_until([&] { return !channel_->finish(id).empty(); }))
            << "the engine never finished the request";
        EXPECT_EQ(channel_->finish(id), "abort");
        EXPECT_TRUE(wait_until([&] {
            const EngineStats s = engine_->stats();
            return s.running == 0 && s.waiting == 0 && s.kv_blocks_used == 0;
        })) << "running "
            << engine_->stats().running << ", waiting " << engine_->stats().waiting
            << ", KV blocks used " << engine_->stats().kv_blocks_used;
        EXPECT_GT(engine_->stats().kv_blocks_total, 0);
        EXPECT_TRUE(wait_until(
            [&] { return logs().find("\"finish_reason\":\"abort\"") != std::string::npos; }));
    }

    // A short request after the cancelled one runs to its length limit.
    void expect_next_request_served() {
        const auto res = client()->Post(
            "/v1/completions",
            json{{"model", "tiny"}, {"prompt", "hello"}, {"max_tokens", 4}, {"n", kChoices}}.dump(),
            "application/json");
        ASSERT_TRUE(res) << "no response";
        ASSERT_EQ(res->status, 200) << res->body;
        const json body = json::parse(res->body);
        EXPECT_EQ(body["choices"][0]["finish_reason"], "length");
        EXPECT_EQ(body["choices"].size(), static_cast<std::size_t>(kChoices));
        EXPECT_EQ(body["usage"]["completion_tokens"], 4 * kChoices);
        const std::vector<RequestId> ids = channel_->ids();
        ASSERT_EQ(ids.size(), 2U);
        // The engine thread records its final event after the HTTP response is written, so wait
        // for it (as expect_cancelled does) instead of reading it at once.
        EXPECT_TRUE(wait_until([&] { return !channel_->finish(ids[1]).empty(); }))
            << "the engine never finished the follow-up request";
        EXPECT_EQ(channel_->finish(ids[1]), "length");
        EXPECT_TRUE(wait_until([&] { return engine_->stats().kv_blocks_used == 0; }))
            << "KV blocks used " << engine_->stats().kv_blocks_used;
    }

    TempDir dir_;
    std::unique_ptr<ulie::models::cpu::LlamaCpuModel> model_;
    ulie::models::ModelConfig model_config_;
#ifdef ULIE_DISCONNECT_TEST_GPU
    std::unique_ptr<ulie::ops::Device> device_;
    std::unique_ptr<ulie::models::gpu::GpuLlamaModel> gpu_model_;
#endif
    std::unique_ptr<BatchEngine> engine_;
    std::unique_ptr<RecordingChannel> channel_;
    ulie::Logger logger_;
    std::shared_ptr<std::vector<std::string>> log_lines_;
    std::shared_ptr<std::mutex> log_mutex_;
    ByteCodec codec_;
    std::unique_ptr<ApiServer> api_;
    std::unique_ptr<HttpServer> http_;
    std::atomic<BeforeHeaders> before_headers_{BeforeHeaders::kNothing};
    int port_ = 0;
    std::thread thread_;
};

TEST_P(HttpDisconnect, StreamClosedMidStreamAbortsTheRequestAndFreesItsKv) {
    const std::string body = json{
        {"model", "tiny"},
        {"messages", json::array({{{"role", "user"}, {"content", "hi"}}})},
        {"max_tokens", kLongRequest},
        {"stream", true}}.dump();
    int chunks = 0;
    auto c = client();
    const auto res = c->Post(
        "/v1/chat/completions", {}, body.size(),
        [&body](std::size_t offset, std::size_t length, httplib::DataSink& sink) {
            sink.write(body.data() + offset, length);
            return true;
        },
        "application/json",
        [&chunks](const char* /*data*/, std::size_t /*len*/) { return ++chunks < 4; });
    EXPECT_FALSE(res);  // the client closed the connection after a few chunks
    c.reset();
    const std::vector<RequestId> ids = channel_->ids();
    ASSERT_EQ(ids.size(), 1U);
    expect_cancelled(ids[0]);
    expect_next_request_served();
}

TEST_P(HttpDisconnect, PlainClientGivingUpAbortsTheRequestAndFreesItsKv) {
    auto c = client();
    c->set_read_timeout(0, 300000);  // give up after 0.3 s, long before the reply is done
    const auto res =
        c->Post("/v1/completions",
                json{{"model", "tiny"}, {"prompt", "hello"}, {"max_tokens", kLongRequest}}.dump(),
                "application/json");
    EXPECT_FALSE(res);
    c.reset();
    const std::vector<RequestId> ids = channel_->ids();
    ASSERT_EQ(ids.size(), 1U);
    expect_cancelled(ids[0]);
    expect_next_request_served();
}

TEST_P(HttpDisconnect, AStreamWithChoicesClosedMidStreamAbortsEveryChoice) {
    // ST3: the choices share the prompt's KV blocks; all of them must come back.
    const std::string body = json{
        {"model", "tiny"},
        {"prompt", "hello"},
        {"max_tokens", kLongRequest},
        {"n", kChoices},
        {"stream", true}}.dump();
    int chunks = 0;
    auto c = client();
    const auto res = c->Post(
        "/v1/completions", {}, body.size(),
        [&body](std::size_t offset, std::size_t length, httplib::DataSink& sink) {
            sink.write(body.data() + offset, length);
            return true;
        },
        "application/json",
        [&chunks](const char* /*data*/, std::size_t /*len*/) { return ++chunks < 9; });
    EXPECT_FALSE(res);
    c.reset();
    const std::vector<RequestId> ids = channel_->ids();
    ASSERT_EQ(ids.size(), 1U);
    expect_cancelled(ids[0]);
    expect_next_request_served();
}

TEST_P(HttpDisconnect, AStreamClosedBeforeTheHeadersIsCancelled) {
    leave_before_the_headers(/*reset=*/false);
    const std::vector<RequestId> ids = channel_->ids();
    ASSERT_EQ(ids.size(), 1U);
    expect_cancelled(ids[0]);
    EXPECT_EQ(end_lines(), 1U);
    expect_next_request_served();
}

TEST_P(HttpDisconnect, AStreamResetBeforeTheHeadersIsCancelled) {
    leave_before_the_headers(/*reset=*/true);
    const std::vector<RequestId> ids = channel_->ids();
    ASSERT_EQ(ids.size(), 1U);
    expect_cancelled(ids[0]);
    EXPECT_EQ(end_lines(), 1U);
    expect_next_request_served();
}

TEST_P(HttpDisconnect, AStreamIsCancelledWhenTheServerStopsBeforeItsBody) {
    before_headers_.store(BeforeHeaders::kServerStops);
    static_cast<void>(client()->Post("/v1/completions", long_stream(), "application/json"));
    thread_.join();  // serve() returned: every response is gone, the API and the engine are not
    const std::vector<RequestId> ids = channel_->ids();
    ASSERT_EQ(ids.size(), 1U);
    EXPECT_EQ(end_lines(), 1U);
    expect_cancelled(ids[0]);
}

std::string runner_name(const ::testing::TestParamInfo<Runner>& param) {
    return param.param == Runner::kCpu ? "cpu" : "gpu";
}

INSTANTIATE_TEST_SUITE_P(Runners, HttpDisconnect, ::testing::Values(Runner::kCpu, Runner::kGpu),
                         runner_name);

}  // namespace
