// SPDX-License-Identifier: Apache-2.0
// dropped_response_test.cpp: a streamed answer whose body never runs. The HTTP library calls the
// body only after the status and headers went out, so a client that is gone by then leaves a
// response that is dropped. The request must end at once, with one end line in the log and one
// entry in the metrics, like every other cancelled request. No sockets and no timing here: the
// test drops the HttpResponse itself while the fake engine is paused.

#include <chrono>
#include <cstddef>
#include <limits>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

#include <gtest/gtest.h>
#include <nlohmann/json.hpp>

#include "server/api_server.h"
#include "server/http/http_server.h"
#include "server/runners/engine_channel.h"
#include "server/runners/fake_runner.h"
#include "server/runners/serial_engine.h"
#include "server/text/byte_codec.h"
#include "ulie/log.h"

namespace {

using nlohmann::json;
using namespace ulie::server;
using namespace std::chrono_literals;

constexpr int kMaxTokens = 5;
constexpr int kPromptTokens = 26;  // "hi" with the byte codec's chat template

template <class Pred>
bool wait_until(Pred pred, std::chrono::milliseconds limit = 10000ms) {
    const auto end = std::chrono::steady_clock::now() + limit;
    while (!pred() && std::chrono::steady_clock::now() < end) {
        std::this_thread::sleep_for(1ms);
    }
    return pred();
}

// A client that reads `chunks` chunks and is then gone.
class Client final : public StreamSink {
public:
    explicit Client(std::size_t chunks = std::numeric_limits<std::size_t>::max())
        : chunks_(chunks) {}

    bool write(std::string_view /*data*/) override {
        if (chunks_ == 0) {
            return false;
        }
        --chunks_;
        return true;
    }

    bool is_writable() override { return chunks_ > 0; }

private:
    std::size_t chunks_;
};

class ThrowingClient final : public StreamSink {
public:
    bool write(std::string_view /*data*/) override { throw std::runtime_error("write"); }

    bool is_writable() override { return true; }
};

class DroppedResponse : public ::testing::Test {
protected:
    void SetUp() override {
        logger_.configure({.level = ulie::LogLevel::kInfo,
                           .format = ulie::LogFormat::kJson,
                           .sink =
                               [this](std::string_view line) {
                                   const std::scoped_lock lock(log_mutex_);
                                   log_lines_.push_back(json::parse(line));
                               },
                           .secret_keys = ulie::default_secret_log_keys()});
        auto runner = std::make_unique<FakeRunner>(FakeRunnerOptions{});
        fake_ = runner.get();
        engine_ = std::make_unique<SerialEngine>(std::move(runner), /*max_waiting=*/1, &logger_);
        engine_->start();

        ApiServerOptions api;
        api.model.id = "tiny";
        api.limits.max_model_len = 200;
        api.limits.max_prompt_tokens = 150;
        api.limits.max_output_tokens = 100;
        api.limits.max_messages = 4;
        api.limits.vocab_size = codec_.vocab_size();
        api.poll_interval = 1ms;
        api_ = std::make_unique<ApiServer>(std::move(api), *engine_, codec_, &logger_);
    }

    void TearDown() override { fake_->resume(); }

    // Submits a streamed chat; the caller runs the body, or drops it.
    [[nodiscard]] HttpResponse submit_stream(const std::string& id) {
        HttpRequest request;
        request.method = "POST";
        request.path = "/v1/chat/completions";
        request.headers = {{"Content-Type", "application/json"}, {"X-Request-Id", id}};
        request.body = json{
            {"messages", json::array({{{"role", "user"}, {"content", "hi"}}})},
            {"max_tokens", kMaxTokens},
            {"stream",
             true}}.dump();
        return api_->handle(request);
    }

    // The finish reasons on the end lines of a request; one line per request is right.
    [[nodiscard]] std::vector<std::string> ends(std::string_view id) {
        const std::scoped_lock lock(log_mutex_);
        std::vector<std::string> out;
        for (const json& line : log_lines_) {
            if (line["msg"] == "request finished" && line["request_id"] == id) {
                out.push_back(line["finish_reason"].get<std::string>());
            }
        }
        return out;
    }

    // The value of a series of /metrics; `label` is its last label, if it has one of its own.
    [[nodiscard]] double metric(const std::string& name, const std::string& label = "") {
        HttpRequest request;
        request.method = "GET";
        request.path = "/metrics";
        const std::string text = api_->handle(request).body;
        const std::string series = "\n" + name +
                                   R"({model_name="tiny",backend="cpu",device="cpu",worker="0")" +
                                   label + "} ";
        const std::size_t at = text.find(series);
        EXPECT_NE(at, std::string::npos) << "no series" << series << "in\n" << text;
        return at == std::string::npos ? -1.0 : std::stod(text.substr(at + series.size()));
    }

    [[nodiscard]] double finished(const std::string& reason) {
        return metric("ulie_request_success_total", R"(,finished_reason=")" + reason + '"');
    }

    [[nodiscard]] bool engine_idle() const {
        const EngineStats s = engine_->stats();
        return s.running == 0 && s.waiting == 0;
    }

    ulie::Logger logger_;
    std::mutex log_mutex_;
    std::vector<json> log_lines_;
    ByteCodec codec_;
    FakeRunner* fake_ = nullptr;
    std::unique_ptr<SerialEngine> engine_;
    std::unique_ptr<ApiServer> api_;
};

TEST_F(DroppedResponse, ABodyThatNeverRanCancelsTheRequest) {
    fake_->pause();
    HttpResponse res = submit_stream("dropped");
    ASSERT_TRUE(res.stream) << res.body;
    ASSERT_TRUE(wait_until([this] { return fake_->started() == 1; }));

    res = {};
    fake_->resume();
    EXPECT_TRUE(wait_until([this] { return engine_idle(); }));
    EXPECT_EQ(fake_->aborted(), 1) << "the engine ran the request to its end";
    EXPECT_EQ(ends("dropped"), std::vector<std::string>{"abort"});
    EXPECT_EQ(finished("abort"), 1);
    EXPECT_EQ(finished("length"), 0);
    EXPECT_EQ(metric("ulie_e2e_request_latency_seconds_count"), 1);
    EXPECT_EQ(metric("ulie_prompt_tokens_total"), kPromptTokens);
    EXPECT_EQ(metric("ulie_generation_tokens_total"), 0);
}

TEST_F(DroppedResponse, AWaitingRequestLeavesTheQueueAndTheOthersGoOn) {
    fake_->pause();
    HttpResponse running = submit_stream("running");
    ASSERT_TRUE(wait_until([this] { return fake_->started() == 1; }));
    HttpResponse waiting = submit_stream("waiting");
    ASSERT_EQ(engine_->stats().waiting, 1U);

    waiting = {};
    EXPECT_EQ(engine_->stats().waiting, 0U);
    EXPECT_EQ(ends("waiting"), std::vector<std::string>{"abort"});
    EXPECT_TRUE(ends("running").empty());

    fake_->resume();
    Client client;
    running.stream(client);
    running = {};
    EXPECT_EQ(ends("running"), std::vector<std::string>{"length"});
}

TEST_F(DroppedResponse, ABodyThatRanIsCountedOnce) {
    HttpResponse res = submit_stream("whole");
    ASSERT_TRUE(res.stream) << res.body;
    Client client;
    res.stream(client);
    res = {};
    EXPECT_EQ(ends("whole"), std::vector<std::string>{"length"});
    EXPECT_EQ(finished("length"), 1);
    EXPECT_EQ(finished("abort"), 0);
    EXPECT_EQ(metric("ulie_e2e_request_latency_seconds_count"), 1);
    EXPECT_EQ(metric("ulie_generation_tokens_total"), kMaxTokens);
}

TEST_F(DroppedResponse, AClientLostDuringTheBodyIsCountedOnce) {
    int lost = 0;
    for (const std::size_t chunks : {0U, 1U, 3U}) {
        const std::string id = "lost-after-" + std::to_string(chunks);
        HttpResponse res = submit_stream(id);
        ASSERT_TRUE(res.stream) << res.body;
        Client client(chunks);
        res.stream(client);
        res = {};
        ++lost;
        EXPECT_EQ(ends(id), std::vector<std::string>{"abort"}) << id;
        EXPECT_EQ(finished("abort"), lost) << id;
        EXPECT_EQ(metric("ulie_e2e_request_latency_seconds_count"), lost) << id;
        EXPECT_TRUE(wait_until([this] { return engine_idle(); })) << id;
    }
}

TEST_F(DroppedResponse, ABodyThatThrowsCancelsTheRequest) {
    fake_->pause();
    HttpResponse res = submit_stream("throws");
    ASSERT_TRUE(wait_until([this] { return fake_->started() == 1; }));
    ThrowingClient client;
    EXPECT_THROW(res.stream(client), std::runtime_error);
    res = {};
    fake_->resume();
    EXPECT_TRUE(wait_until([this] { return engine_idle(); }));
    EXPECT_EQ(fake_->aborted(), 1) << "the engine ran the request to its end";
    EXPECT_EQ(ends("throws"), std::vector<std::string>{"abort"});
}

TEST_F(DroppedResponse, ARefusedRequestHasNoEndLine) {
    fake_->pause();
    const HttpResponse running = submit_stream("running");
    ASSERT_TRUE(wait_until([this] { return fake_->started() == 1; }));
    const HttpResponse waiting = submit_stream("waiting");
    EXPECT_EQ(submit_stream("refused").status, 503);
    EXPECT_TRUE(ends("refused").empty());
    EXPECT_EQ(metric("ulie_e2e_request_latency_seconds_count"), 0);
}

TEST_F(DroppedResponse, AResponseDroppedAfterTheEngineStoppedIsCounted) {
    HttpResponse res = submit_stream("late");
    ASSERT_TRUE(res.stream) << res.body;
    engine_->shutdown(0ms);
    res = {};
    EXPECT_EQ(ends("late"), std::vector<std::string>{"abort"});
    EXPECT_EQ(finished("abort"), 1);
}

}  // namespace
