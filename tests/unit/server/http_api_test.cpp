// SPDX-License-Identifier: Apache-2.0
// http_api_test.cpp: the API through real HTTP on an ephemeral 127.0.0.1 port, with the fake
// engine and the byte codec: routes and auth, JSON and SSE shapes, errors, limits, backpressure
// (503 + Retry-After), keep-alive comments, mid-stream errors, disconnect cancels, drain.

#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <string>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

#include <gtest/gtest.h>
#include <httplib.h>
#include <nlohmann/json.hpp>

#include "prometheus_text_check.h"
#include "server/api_server.h"
#include "server/http/http_server.h"
#include "server/runners/fake_runner.h"
#include "server/runners/serial_engine.h"
#include "server/text/byte_codec.h"
#include "ulie/log.h"

namespace {

using nlohmann::json;
using namespace ulie::server;
using namespace std::chrono_literals;

constexpr std::string_view kKey = "test-key-0123456789";

struct TestOptions {
    FakeRunnerOptions fake;
    std::size_t max_waiting = 8;
    bool with_key = true;
    std::size_t max_body_bytes = std::size_t{1} << 20U;
    std::chrono::milliseconds keep_alive{15000};
};

template <class Pred>
bool wait_until(Pred pred, std::chrono::milliseconds limit = 5000ms) {
    const auto end = std::chrono::steady_clock::now() + limit;
    while (std::chrono::steady_clock::now() < end) {
        if (pred()) {
            return true;
        }
        std::this_thread::sleep_for(5ms);
    }
    return pred();
}

class TestServer {
public:
    explicit TestServer(TestOptions options = {}) {
        log_lines_ = std::make_shared<std::vector<std::string>>();
        log_mutex_ = std::make_shared<std::mutex>();
        logger_.configure({.level = ulie::LogLevel::kDebug,
                           .format = ulie::LogFormat::kJson,
                           .sink =
                               [lines = log_lines_, mutex = log_mutex_](std::string_view line) {
                                   const std::scoped_lock lock(*mutex);
                                   lines->emplace_back(line);
                               },
                           .secret_keys = ulie::default_secret_log_keys()});
        auto runner = std::make_unique<FakeRunner>(options.fake);
        fake_ = runner.get();
        engine_ = std::make_unique<SerialEngine>(std::move(runner), options.max_waiting, &logger_);
        engine_->start();

        ApiServerOptions api;
        api.model = {.id = "test-model",
                     .created = 1,
                     .source = "fake",
                     .architecture = "fake",
                     .backend = "cpu",
                     .dtype = "f32",
                     .engine = "fake"};
        api.limits.max_model_len = 200;
        api.limits.max_prompt_tokens = 150;
        api.limits.max_output_tokens = 100;
        api.limits.max_stop_strings = 4;
        api.limits.max_stop_len = 32;
        api.limits.max_messages = 16;
        api.limits.vocab_size = codec_.vocab_size();
        api.limits.max_n = 4;
        if (options.with_key) {
            api.keys = ApiKeys({std::string(kKey)});
        }
        api.keep_alive_interval = options.keep_alive;
        api.poll_interval = 10ms;
        api_ = std::make_unique<ApiServer>(std::move(api), *engine_, codec_, &logger_);

        HttpServerOptions http;
        http.max_body_bytes = options.max_body_bytes;
        http_ = HttpServer::create(http);
        http_->set_handler([this](const HttpRequest& r) { return api_->handle(r); });
        http_->set_error_body([](int status) { return ApiServer::error_body(status); });
        auto port = http_->bind("127.0.0.1", 0);
        EXPECT_TRUE(port.ok());
        port_ = port.value_or(0);
        thread_ = std::thread([this] { static_cast<void>(http_->serve()); });
        EXPECT_TRUE(wait_until([this] {
            auto c = client();
            const auto res = c->Get("/health");
            return res && res->status == 200;
        }));
    }

    TestServer(const TestServer&) = delete;
    TestServer& operator=(const TestServer&) = delete;
    TestServer(TestServer&&) = delete;
    TestServer& operator=(TestServer&&) = delete;

    ~TestServer() {
        fake_->resume();
        engine_->shutdown(0ms);
        http_->stop();
        thread_.join();
    }

    [[nodiscard]] std::unique_ptr<httplib::Client> client() const {
        auto c = std::make_unique<httplib::Client>("127.0.0.1", port_);
        c->set_read_timeout(10, 0);
        return c;
    }

    [[nodiscard]] static httplib::Headers auth(std::string_view key = kKey) {
        return {{"Authorization", "Bearer " + std::string(key)}};
    }

    httplib::Result post(const std::string& path, const std::string& body,
                         const httplib::Headers& headers = auth()) const {
        return client()->Post(path, headers, body, "application/json");
    }

    httplib::Result post(const std::string& path, const json& body) const {
        return post(path, body.dump());
    }

    httplib::Result get(const std::string& path, const httplib::Headers& headers = auth()) const {
        return client()->Get(path, headers);
    }

    [[nodiscard]] std::string logs() const {
        const std::scoped_lock lock(*log_mutex_);
        std::string all;
        for (const std::string& line : *log_lines_) {
            all += line;
        }
        return all;
    }

    FakeRunner& fake() { return *fake_; }

    SerialEngine& engine() { return *engine_; }

    ApiServer& api() { return *api_; }

private:
    ulie::Logger logger_;
    std::shared_ptr<std::vector<std::string>> log_lines_;
    std::shared_ptr<std::mutex> log_mutex_;
    ByteCodec codec_;
    FakeRunner* fake_ = nullptr;
    std::unique_ptr<SerialEngine> engine_;
    std::unique_ptr<ApiServer> api_;
    std::unique_ptr<HttpServer> http_;
    int port_ = 0;
    std::thread thread_;
};

json body_json(const httplib::Result& res) {
    return json::parse(res->body, nullptr, false);
}

void expect_error(const httplib::Result& res, int status, const std::string& type,
                  const std::string& code) {
    ASSERT_TRUE(res) << "no response";
    EXPECT_EQ(res->status, status) << res->body;
    EXPECT_EQ(res->get_header_value("Content-Type"), "application/json");
    const json body = body_json(res);
    ASSERT_TRUE(body.contains("error")) << res->body;
    EXPECT_EQ(body["error"]["type"], type) << res->body;
    EXPECT_EQ(body["error"]["code"], code) << res->body;
    EXPECT_TRUE(body["error"].contains("param"));
    EXPECT_TRUE(body["error"]["message"].is_string());
}

json chat_body(int max_tokens = 5) {
    return {{"model", "test-model"},
            {"messages", json::array({{{"role", "user"}, {"content", "hi"}}})},
            {"max_tokens", max_tokens}};
}

// "data: ..." payloads of an SSE body, in order; comments are counted separately.
struct SseBody {
    std::vector<std::string> data;
    int comments = 0;
};

SseBody parse_sse(const std::string& body) {
    SseBody out;
    std::size_t pos = 0;
    while (pos < body.size()) {
        const std::size_t end = body.find("\n\n", pos);
        EXPECT_NE(end, std::string::npos) << "event without a blank line: " << body.substr(pos);
        if (end == std::string::npos) {
            break;
        }
        const std::string event = body.substr(pos, end - pos);
        if (event.starts_with("data: ")) {
            out.data.push_back(event.substr(6));
        } else if (event.starts_with(":")) {
            ++out.comments;
        } else {
            ADD_FAILURE() << "unexpected SSE line: " << event;
        }
        pos = end + 2;
    }
    return out;
}

// ---- Health, readiness, routes and auth --------------------------------------------------------

TEST(HttpApi, HealthAndReadyAreOpenWithKeysSet) {
    TestServer s;
    const auto health = s.get("/health", {});
    ASSERT_TRUE(health);
    EXPECT_EQ(health->status, 200);
    EXPECT_EQ(body_json(health)["status"], "ok");
    const auto ready = s.get("/ready", {});
    ASSERT_TRUE(ready);
    EXPECT_EQ(ready->status, 200);
}

TEST(HttpApi, EveryRouteExceptHealthAndReadyNeedsTheKey) {
    TestServer s;
    for (const RouteInfo& route : ApiServer::routes()) {
        SCOPED_TRACE(std::string(route.method) + " " + std::string(route.path));
        std::string path(route.path);
        if (path.ends_with('/')) {
            path += "test-model";
        }
        const auto send = [&](const httplib::Headers& headers) {
            return route.method == "GET" ? s.get(path, headers)
                                         : s.post(path, chat_body().dump(), headers);
        };
        if (route.auth == AuthClass::kPublic) {
            EXPECT_TRUE(route.path == "/health" || route.path == "/ready");
            EXPECT_EQ(send({})->status, 200);
            continue;
        }
        expect_error(send({}), 401, "authentication_error", "invalid_api_key");
        expect_error(send(TestServer::auth("wrong")), 401, "authentication_error",
                     "invalid_api_key");
        expect_error(send({{"Authorization", std::string(kKey)}}), 401, "authentication_error",
                     "invalid_api_key");  // no "Bearer"
        EXPECT_NE(send(TestServer::auth())->status, 401);
    }
    // Unknown paths are protected too, then 404 with the key.
    expect_error(s.get("/admin", {}), 401, "authentication_error", "invalid_api_key");
    expect_error(s.get("/v1/embeddings"), 404, "not_found_error", "not_found");
}

TEST(HttpApi, AuthFailureNeverEchoesOrLogsTheKey) {
    TestServer s;
    const auto res = s.get("/v1/models", TestServer::auth("wrong-secret-abc"));
    ASSERT_TRUE(res);
    EXPECT_EQ(res->body.find("wrong-secret-abc"), std::string::npos);
    ASSERT_EQ(s.post("/v1/chat/completions", chat_body())->status, 200);
    EXPECT_EQ(s.logs().find(std::string(kKey)), std::string::npos);
    EXPECT_EQ(s.logs().find("wrong-secret-abc"), std::string::npos);
    EXPECT_NE(s.logs().find("request finished"), std::string::npos);
}

TEST(HttpApi, NoKeysMeansOpen) {
    TestServer s({.fake = {}, .max_waiting = 8, .with_key = false});
    EXPECT_EQ(s.get("/v1/models", {})->status, 200);
}

TEST(HttpApi, WrongMethodAndUnknownPathUseTheEnvelope) {
    TestServer s;
    expect_error(s.get("/v1/chat/completions"), 405, "invalid_request_error", "method_not_allowed");
    expect_error(s.post("/health", std::string("{}"), {}), 405, "invalid_request_error",
                 "method_not_allowed");
    expect_error(s.get("/nope"), 404, "not_found_error", "not_found");
}

TEST(HttpApi, Models) {
    TestServer s;
    const auto list = s.get("/v1/models");
    ASSERT_TRUE(list);
    const json body = body_json(list);
    EXPECT_EQ(body["object"], "list");
    ASSERT_EQ(body["data"].size(), 1U);
    EXPECT_EQ(body["data"][0]["id"], "test-model");
    EXPECT_EQ(body["data"][0]["object"], "model");
    EXPECT_EQ(body["data"][0]["owned_by"], "ulie");
    EXPECT_EQ(body["data"][0]["ulie"]["max_model_len"], 200);
    const auto one = s.get("/v1/models/test-model");
    ASSERT_TRUE(one);
    EXPECT_EQ(body_json(one)["id"], "test-model");
    expect_error(s.get("/v1/models/other"), 404, "not_found_error", "model_not_found");
}

TEST(HttpApi, MetricsAreValidPrometheusTextAndMoveWithRequests) {
    TestServer s(
        {.fake = {.reply = "Hello!", .token_delay = 2ms, .eos_after = -1, .fail_after = -1}});
    const auto before = s.get("/metrics");
    ASSERT_TRUE(before);
    EXPECT_EQ(before->status, 200);
    EXPECT_EQ(ulie_test::check_prometheus_text(before->body), "") << before->body;
    const std::string labels = R"(model_name="test-model",backend="cpu",device="cpu",worker="0")";
    EXPECT_NE(before->body.find("ulie_num_requests_waiting{" + labels + "} 0\n"), std::string::npos)
        << before->body;
    EXPECT_NE(before->body.find("ulie_e2e_request_latency_seconds_count{" + labels + "} 0\n"),
              std::string::npos);

    for (int i = 0; i < 2; ++i) {
        ASSERT_EQ(s.post("/v1/chat/completions", chat_body(5))->status, 200);
    }
    const auto after = s.get("/metrics");
    ASSERT_TRUE(after);
    const std::string& m = after->body;
    EXPECT_EQ(ulie_test::check_prometheus_text(m), "") << m;
    for (const std::string name :
         {"ulie_request_queue_time_seconds", "ulie_request_prefill_time_seconds",
          "ulie_time_to_first_token_seconds", "ulie_request_decode_time_seconds",
          "ulie_e2e_request_latency_seconds"}) {
        EXPECT_NE(m.find(name + "_count{" + labels + "} 2\n"), std::string::npos) << name;
    }
    // Two requests of 5 tokens: 4 gaps each.
    EXPECT_NE(m.find("ulie_inter_token_latency_seconds_count{" + labels + "} 8\n"),
              std::string::npos)
        << m;
    EXPECT_NE(m.find("ulie_generation_tokens_total{" + labels + "} 10\n"), std::string::npos);
    EXPECT_NE(m.find("ulie_request_success_total{" + labels + R"(,finished_reason="length"} 2)"),
              std::string::npos);
    EXPECT_NE(m.find("ulie_prompt_tokens_total{" + labels + "} "), std::string::npos);
    EXPECT_EQ(m.find("ulie_prompt_tokens_total{" + labels + "} 0\n"), std::string::npos);

    // One finish line per request, with the timings.
    const std::string logs = s.logs();
    std::size_t lines = 0;
    for (std::size_t at = logs.find("request finished"); at != std::string::npos;
         at = logs.find("request finished", at + 1)) {
        ++lines;
    }
    EXPECT_EQ(lines, 2U);
    for (const char* key : {"\"queue_ms\":", "\"prefill_ms\":", "\"ttft_ms\":", "\"itl_ms\":",
                            "\"decode_ms\":", "\"e2e_ms\":"}) {
        EXPECT_NE(logs.find(key), std::string::npos) << key;
    }
}

TEST(HttpApi, MetricsNeedTheKey) {
    TestServer s;
    const auto res = s.get("/metrics", {});
    ASSERT_TRUE(res);
    EXPECT_EQ(res->status, 401);
}

// ---- Plain responses ---------------------------------------------------------------------------

TEST(HttpApi, ChatCompletionPlain) {
    TestServer s(
        {.fake = {.reply = "Hello!", .token_delay = 0ms, .eos_after = -1, .fail_after = -1}});
    const auto res = s.post("/v1/chat/completions", chat_body(5));
    ASSERT_TRUE(res);
    ASSERT_EQ(res->status, 200) << res->body;
    const json body = body_json(res);
    EXPECT_EQ(body["object"], "chat.completion");
    EXPECT_EQ(body["model"], "test-model");
    EXPECT_EQ(body["id"], res->get_header_value("X-Request-Id"));
    EXPECT_TRUE(body["created"].is_number_integer());
    EXPECT_TRUE(body["system_fingerprint"].is_string());
    EXPECT_EQ(body["choices"][0]["message"]["role"], "assistant");
    EXPECT_EQ(body["choices"][0]["message"]["content"], "Hello");
    EXPECT_EQ(body["choices"][0]["finish_reason"], "length");
    // The byte codec renders "<|user|>\nhi\n<|assistant|>\n": 26 bytes, one id each.
    EXPECT_EQ(body["usage"]["prompt_tokens"], 26);
    EXPECT_EQ(body["usage"]["completion_tokens"], 5);
    EXPECT_EQ(body["usage"]["total_tokens"], 31);
}

TEST(HttpApi, CompletionPlainWithTokenIdsAndStopString) {
    TestServer s(
        {.fake = {
             .reply = "Paris is big.", .token_delay = 0ms, .eos_after = -1, .fail_after = -1}});
    const json req = {{"prompt", {80, 97}}, {"max_tokens", 12}, {"stop", " is"}};
    const auto res = s.post("/v1/completions", req);
    ASSERT_TRUE(res);
    ASSERT_EQ(res->status, 200) << res->body;
    const json body = body_json(res);
    EXPECT_EQ(body["object"], "text_completion");
    EXPECT_EQ(body["choices"][0]["text"], "Paris");
    EXPECT_EQ(body["choices"][0]["finish_reason"], "stop");
    EXPECT_EQ(body["usage"]["prompt_tokens"], 2);
    EXPECT_EQ(body["usage"]["completion_tokens"], 8);  // up to and including the 's' of " is"
}

TEST(HttpApi, CompletionDefaultMaxTokensIs16AndEosIsStop) {
    TestServer s;
    auto res = s.post("/v1/completions", json{{"prompt", "x"}});
    ASSERT_EQ(res->status, 200);
    EXPECT_EQ(body_json(res)["usage"]["completion_tokens"], 16);
}

TEST(HttpApi, EosFinishReasonIsStop) {
    TestServer s({.fake = {.reply = "ab", .token_delay = 0ms, .eos_after = 3, .fail_after = -1}});
    const auto res = s.post("/v1/completions", json{{"prompt", "x"}, {"max_tokens", 10}});
    ASSERT_EQ(res->status, 200);
    EXPECT_EQ(body_json(res)["choices"][0]["finish_reason"], "stop");
    EXPECT_EQ(body_json(res)["choices"][0]["text"], "aba");
}

TEST(HttpApi, ModelNameMustMatchOrBeOmitted) {
    TestServer s;
    json req = chat_body();
    req["model"] = "gpt-4o";
    expect_error(s.post("/v1/chat/completions", req), 404, "not_found_error", "model_not_found");
    req.erase("model");
    EXPECT_EQ(s.post("/v1/chat/completions", req)->status, 200);
}

TEST(HttpApi, RequestIdHeader) {
    TestServer s;
    httplib::Headers h = TestServer::auth();
    h.emplace("X-Request-Id", "client-id_1.2");
    auto res = s.post("/v1/chat/completions", chat_body().dump(), h);
    EXPECT_EQ(res->get_header_value("X-Request-Id"), "client-id_1.2");
    EXPECT_EQ(body_json(res)["id"], "client-id_1.2");
    h = TestServer::auth();
    h.emplace("X-Request-Id", "bad id with spaces");
    res = s.post("/v1/chat/completions", chat_body().dump(), h);
    EXPECT_NE(res->get_header_value("X-Request-Id"), "bad id with spaces");
    EXPECT_FALSE(res->get_header_value("X-Request-Id").empty());
}

// ---- Bad requests and limits -------------------------------------------------------------------

TEST(HttpApi, BadJsonAndBodies) {
    TestServer s;
    expect_error(s.post("/v1/chat/completions", std::string("{not json")), 400,
                 "invalid_request_error", "invalid_json");
    expect_error(s.post("/v1/chat/completions", std::string("")), 400, "invalid_request_error",
                 "invalid_parameter");
    expect_error(s.post("/v1/chat/completions", std::string(1000, '[')), 400,
                 "invalid_request_error", "invalid_parameter");
    expect_error(s.post("/v1/chat/completions", std::string("[1,2]")), 400, "invalid_request_error",
                 "invalid_parameter");
}

TEST(HttpApi, BodyOverTheLimitIs413) {
    TestServer s({.fake = {}, .max_waiting = 8, .with_key = true, .max_body_bytes = 1024});
    json req = chat_body();
    req["messages"][0]["content"] = std::string(4000, 'x');
    expect_error(s.post("/v1/chat/completions", req), 413, "invalid_request_error",
                 "request_too_large");
}

TEST(HttpApi, InputLimitsReturn400) {
    TestServer s;  // context 200, prompt 150, output 100, 4 stop strings of 32 bytes
    expect_error(s.post("/v1/completions", json{{"prompt", "x"}, {"max_tokens", 101}}), 400,
                 "invalid_request_error", "invalid_parameter");
    expect_error(s.post("/v1/completions", json{{"prompt", std::string(151, 'x')}}), 400,
                 "invalid_request_error", "context_length_exceeded");
    expect_error(
        s.post("/v1/completions", json{{"prompt", std::string(120, 'x')}, {"max_tokens", 90}}), 400,
        "invalid_request_error", "context_length_exceeded");
    expect_error(s.post("/v1/completions", json{{"prompt", {1, 256}}}), 400,
                 "invalid_request_error", "invalid_parameter");
    expect_error(s.post("/v1/completions", json{{"prompt", "x"}, {"n", 5}}), 400,
                 "invalid_request_error", "invalid_parameter");
    expect_error(
        s.post("/v1/completions", json{{"prompt", "x"}, {"stop", {"a", "b", "c", "d", "e"}}}), 400,
        "invalid_request_error", "invalid_parameter");
    expect_error(s.post("/v1/completions", json{{"prompt", "x"}, {"stop", std::string(33, 's')}}),
                 400, "invalid_request_error", "invalid_parameter");
    expect_error(s.post("/v1/completions", json{{"prompt", ""}}), 400, "invalid_request_error",
                 "invalid_parameter");
    const auto res = s.post("/v1/completions", json{{"prompt", "x"}, {"max_tokens", 101}});
    EXPECT_EQ(body_json(res)["error"]["param"], "max_tokens");
}

// ---- Streaming ---------------------------------------------------------------------------------

TEST(HttpApi, ChatStreamFraming) {
    TestServer s(
        {.fake = {.reply = "Hi there", .token_delay = 0ms, .eos_after = -1, .fail_after = -1}});
    json req = chat_body(4);
    req["stream"] = true;
    req["stream_options"] = {{"include_usage", true}};
    const auto res = s.post("/v1/chat/completions", req);
    ASSERT_TRUE(res);
    ASSERT_EQ(res->status, 200);
    EXPECT_EQ(res->get_header_value("Content-Type"), "text/event-stream");
    EXPECT_EQ(res->get_header_value("Cache-Control"), "no-cache");
    EXPECT_EQ(res->get_header_value("X-Accel-Buffering"), "no");
    const std::string id = res->get_header_value("X-Request-Id");
    const SseBody sse = parse_sse(res->body);
    ASSERT_GE(sse.data.size(), 4U);
    EXPECT_EQ(sse.data.back(), "[DONE]");
    const json first = json::parse(sse.data.front());
    EXPECT_EQ(first["choices"][0]["delta"]["role"], "assistant");
    std::string text;
    // [0] role, [1 .. n-4] content, [n-3] finish, [n-2] usage, [n-1] [DONE].
    for (std::size_t i = 1; i + 3 < sse.data.size(); ++i) {
        const json chunk = json::parse(sse.data[i]);
        EXPECT_EQ(chunk["object"], "chat.completion.chunk");
        EXPECT_EQ(chunk["id"], id);
        EXPECT_TRUE(chunk["choices"][0]["finish_reason"].is_null());
        text += chunk["choices"][0]["delta"]["content"].get<std::string>();
    }
    EXPECT_EQ(text, "Hi t");
    const json last = json::parse(sse.data[sse.data.size() - 3]);
    EXPECT_EQ(last["choices"][0]["finish_reason"], "length");
    EXPECT_EQ(last["choices"][0]["delta"], json::object());
    const json usage = json::parse(sse.data[sse.data.size() - 2]);
    EXPECT_TRUE(usage["choices"].empty());
    EXPECT_EQ(usage["usage"]["completion_tokens"], 4);
    EXPECT_EQ(usage["usage"]["prompt_tokens"], 26);
}

TEST(HttpApi, CompletionStreamWithoutUsage) {
    TestServer s({.fake = {.reply = "abc", .token_delay = 0ms, .eos_after = -1, .fail_after = -1}});
    const auto res =
        s.post("/v1/completions", json{{"prompt", "x"}, {"max_tokens", 3}, {"stream", true}});
    ASSERT_EQ(res->status, 200);
    const SseBody sse = parse_sse(res->body);
    ASSERT_EQ(sse.data.size(), 5U);  // a, b, c, final, [DONE]
    std::string text;
    for (std::size_t i = 0; i < 3; ++i) {
        const json chunk = json::parse(sse.data[i]);
        EXPECT_EQ(chunk["object"], "text_completion");
        EXPECT_FALSE(chunk.contains("usage"));
        text += chunk["choices"][0]["text"].get<std::string>();
    }
    EXPECT_EQ(text, "abc");
    EXPECT_EQ(json::parse(sse.data[3])["choices"][0]["finish_reason"], "length");
    EXPECT_EQ(sse.data[4], "[DONE]");
}

TEST(HttpApi, StreamStopStringIsHeldBackAndNotSent) {
    TestServer s(
        {.fake = {
             .reply = "one two three", .token_delay = 0ms, .eos_after = -1, .fail_after = -1}});
    const auto res =
        s.post("/v1/completions",
               json{{"prompt", "x"}, {"max_tokens", 13}, {"stream", true}, {"stop", {"two"}}});
    const SseBody sse = parse_sse(res->body);
    std::string text;
    for (std::size_t i = 0; i + 2 < sse.data.size(); ++i) {
        text += json::parse(sse.data[i])["choices"][0]["text"].get<std::string>();
    }
    EXPECT_EQ(text, "one ");
    EXPECT_EQ(json::parse(sse.data[sse.data.size() - 2])["choices"][0]["finish_reason"], "stop");
}

// ---- Log-probabilities (ST4) -------------------------------------------------------------------
// The fake engine gives token b the value -0.25 and its top list b, b + 1, ... at -0.25, -1.25, ...

TEST(HttpApi, ChatLogprobsPlain) {
    TestServer s({.fake = {.reply = "Hi", .token_delay = 0ms, .eos_after = -1, .fail_after = -1}});
    json req = chat_body(2);
    EXPECT_TRUE(body_json(s.post("/v1/chat/completions", req))["choices"][0]["logprobs"].is_null());
    req["logprobs"] = true;
    req["top_logprobs"] = 2;
    const auto res = s.post("/v1/chat/completions", req);
    ASSERT_EQ(res->status, 200) << res->body;
    const json body = body_json(res);
    EXPECT_EQ(body["choices"][0]["message"]["content"], "Hi");
    const json& content = body["choices"][0]["logprobs"]["content"];
    ASSERT_EQ(content.size(), 2U);
    EXPECT_EQ(content[0], json::parse(R"({"token": "H", "logprob": -0.25, "bytes": [72],
        "top_logprobs": [{"token": "H", "logprob": -0.25, "bytes": [72]},
                         {"token": "I", "logprob": -1.25, "bytes": [73]}]})"));
    EXPECT_EQ(content[1]["token"], "i");
    req.erase("top_logprobs");
    const json none = body_json(s.post("/v1/chat/completions", req));
    EXPECT_EQ(none["choices"][0]["logprobs"]["content"][0]["top_logprobs"], json::array());
}

TEST(HttpApi, CompletionLogprobsPlain) {
    TestServer s({.fake = {.reply = "Hi", .token_delay = 0ms, .eos_after = -1, .fail_after = -1}});
    const auto res =
        s.post("/v1/completions", json{{"prompt", "x"}, {"max_tokens", 2}, {"logprobs", 2}});
    ASSERT_EQ(res->status, 200) << res->body;
    EXPECT_EQ(body_json(res)["choices"][0]["logprobs"],
              json::parse(R"({"tokens": ["H", "i"], "token_logprobs": [-0.25, -0.25],
        "top_logprobs": [{"H": -0.25, "I": -1.25}, {"i": -0.25, "j": -1.25}],
        "text_offset": [0, 1]})"));
    // 0: the chosen token only.
    const auto zero =
        s.post("/v1/completions", json{{"prompt", "x"}, {"max_tokens", 1}, {"logprobs", 0}});
    EXPECT_EQ(body_json(zero)["choices"][0]["logprobs"]["top_logprobs"],
              json::parse(R"([{"H": -0.25}])"));
}

// The logprobs of every chunk of a stream, joined; each chunk's entries belong to its text.
json joined_content(const SseBody& sse, std::string& text) {
    json all = json::array();
    for (const std::string& data : sse.data) {
        if (data == "[DONE]") {
            continue;
        }
        const json choice = json::parse(data)["choices"][0];
        const std::string piece = choice["delta"].value("content", "");
        text += piece;
        if (choice["logprobs"].is_null()) {
            EXPECT_EQ(piece, "");  // role and finish chunks only
            continue;
        }
        for (const json& entry : choice["logprobs"]["content"]) {
            all.push_back(entry);
        }
    }
    return all;
}

TEST(HttpApi, ChatLogprobsStreamEqualsPlain) {
    // Tamil "ta" (3 bytes, 3 tokens) between ASCII letters: characters built from several tokens.
    TestServer s(
        {.fake = {
             .reply = "a\xE0\xAE\xA4z", .token_delay = 0ms, .eos_after = -1, .fail_after = -1}});
    json req = chat_body(5);
    req["logprobs"] = true;
    req["top_logprobs"] = 3;
    const json plain = body_json(s.post("/v1/chat/completions", req));
    const json& want = plain["choices"][0]["logprobs"]["content"];
    ASSERT_EQ(want.size(), 5U);
    EXPECT_EQ(want[1]["bytes"], json::array({0xE0}));  // the real byte, not U+FFFD's three
    req["stream"] = true;
    std::string text;
    const json got = joined_content(parse_sse(s.post("/v1/chat/completions", req)->body), text);
    EXPECT_EQ(text, "a\xE0\xAE\xA4z");
    EXPECT_EQ(got, want);
}

TEST(HttpApi, CompletionLogprobsOfSplitCharacters) {
    TestServer s(
        {.fake = {
             .reply = "a\xE0\xAE\xA4z", .token_delay = 0ms, .eos_after = -1, .fail_after = -1}});
    json req = {{"prompt", "x"}, {"max_tokens", 5}, {"logprobs", 0}};
    const json lp = body_json(s.post("/v1/completions", req))["choices"][0]["logprobs"];
    // Offsets count characters; bytes that are not a character on their own are spelled out.
    EXPECT_EQ(lp["text_offset"], json::parse("[0, 1, 1, 1, 2]"));
    EXPECT_EQ(lp["tokens"][0], "a");
    EXPECT_EQ(lp["tokens"][1], "bytes:\\xe0");
    EXPECT_EQ(lp["tokens"][4], "z");
}

TEST(HttpApi, LogprobsStopAtTheStopString) {
    // Entries cover exactly the returned text: nothing for the stop string, plain and streamed.
    TestServer s(
        {.fake = {
             .reply = "one two three", .token_delay = 0ms, .eos_after = -1, .fail_after = -1}});
    json req = {{"prompt", "x"}, {"max_tokens", 13}, {"logprobs", 1}, {"stop", {"two"}}};
    const json plain = body_json(s.post("/v1/completions", req))["choices"][0];
    EXPECT_EQ(plain["text"], "one ");
    EXPECT_EQ(plain["logprobs"]["tokens"], json::parse(R"(["o", "n", "e", " "])"));
    req["stream"] = true;
    json tokens = json::array();
    json offsets = json::array();
    for (const std::string& data : parse_sse(s.post("/v1/completions", req)->body).data) {
        if (data == "[DONE]") {
            continue;
        }
        const json lp = json::parse(data)["choices"][0]["logprobs"];
        if (!lp.is_null()) {
            tokens.insert(tokens.end(), lp["tokens"].begin(), lp["tokens"].end());
            offsets.insert(offsets.end(), lp["text_offset"].begin(), lp["text_offset"].end());
        }
    }
    EXPECT_EQ(tokens, plain["logprobs"]["tokens"]);
    EXPECT_EQ(offsets, plain["logprobs"]["text_offset"]);
}

// ---- Several choices (ST3) ---------------------------------------------------------------------

TEST(HttpApi, ChoicesPlain) {
    TestServer s({.fake = {.reply = "abc", .token_delay = 0ms, .eos_after = -1, .fail_after = -1}});
    json req = chat_body(3);
    req["n"] = 3;
    req["logprobs"] = true;
    const auto res = s.post("/v1/chat/completions", req);
    ASSERT_EQ(res->status, 200) << res->body;
    const json body = body_json(res);
    ASSERT_EQ(body["choices"].size(), 3U);
    for (int i = 0; i < 3; ++i) {
        const json& c = body["choices"][static_cast<std::size_t>(i)];
        EXPECT_EQ(c["index"], i);
        EXPECT_EQ(c["message"]["content"], "abc");
        EXPECT_EQ(c["finish_reason"], "length");
        EXPECT_EQ(c["logprobs"]["content"].size(), 3U);
    }
    EXPECT_EQ(body["usage"]["prompt_tokens"], 26);  // the prompt counts once
    EXPECT_EQ(body["usage"]["completion_tokens"], 9);
    EXPECT_EQ(body["usage"]["total_tokens"], 35);
}

TEST(HttpApi, ChoicesStream) {
    TestServer s({.fake = {.reply = "abc", .token_delay = 0ms, .eos_after = -1, .fail_after = -1}});
    json req = chat_body(3);
    req["n"] = 2;
    req["stream"] = true;
    req["stream_options"] = {{"include_usage", true}};
    const SseBody sse = parse_sse(s.post("/v1/chat/completions", req)->body);
    std::vector<std::string> text(2);
    std::vector<int> roles(2);
    std::vector<int> finals(2);
    json usage;
    for (const std::string& data : sse.data) {
        if (data == "[DONE]") {
            continue;
        }
        const json chunk = json::parse(data);
        if (chunk["choices"].empty()) {
            usage = chunk["usage"];
            continue;
        }
        ASSERT_EQ(chunk["choices"].size(), 1U);
        const json& c = chunk["choices"][0];
        const auto i = c["index"].get<std::size_t>();
        ASSERT_LT(i, 2U);
        roles[i] += c["delta"].contains("role") ? 1 : 0;
        EXPECT_EQ(finals[i], 0) << "a chunk after the choice ended";
        text[i] += c["delta"].value("content", "");
        finals[i] += c["finish_reason"] == "length" ? 1 : 0;
    }
    EXPECT_EQ(text, (std::vector<std::string>{"abc", "abc"}));
    EXPECT_EQ(roles, (std::vector<int>{1, 1}));
    EXPECT_EQ(finals, (std::vector<int>{1, 1}));
    EXPECT_EQ(usage["completion_tokens"], 6);
    EXPECT_EQ(usage["prompt_tokens"], 26);
    EXPECT_EQ(sse.data.back(), "[DONE]");
}

TEST(HttpApi, AStopStringEndsOnlyItsChoice) {
    TestServer s(
        {.fake = {
             .reply = "one two three", .token_delay = 0ms, .eos_after = -1, .fail_after = -1}});
    const auto res = s.post("/v1/completions",
                            json{{"prompt", "x"}, {"max_tokens", 13}, {"n", 3}, {"stop", {"two"}}});
    const json body = body_json(res);
    ASSERT_EQ(body["choices"].size(), 3U) << res->body;
    for (const json& c : body["choices"]) {
        EXPECT_EQ(c["text"], "one ");
        EXPECT_EQ(c["finish_reason"], "stop");
    }
    EXPECT_EQ(body["usage"]["completion_tokens"], 21);  // "one two" three times
}

TEST(HttpApi, KeepAliveCommentsWhileWaiting) {
    TestServer s({.fake = {},
                  .max_waiting = 8,
                  .with_key = true,
                  .max_body_bytes = 1 << 20,
                  .keep_alive = 30ms});
    s.fake().pause();
    std::thread release([&] {
        std::this_thread::sleep_for(200ms);
        s.fake().resume();
    });
    json req = chat_body(2);
    req["stream"] = true;
    const auto res = s.post("/v1/chat/completions", req);
    release.join();
    ASSERT_EQ(res->status, 200);
    EXPECT_NE(res->body.find(": keep-alive\n\n"), std::string::npos);
    const SseBody sse = parse_sse(res->body);
    EXPECT_GE(sse.comments, 2);
    EXPECT_EQ(sse.data.back(), "[DONE]");
}

TEST(HttpApi, FailureAfterStreamingStartsSendsAnErrorEvent) {
    TestServer s({.fake = {.reply = "abc", .token_delay = 0ms, .eos_after = -1, .fail_after = 2}});
    json req = chat_body(10);
    req["stream"] = true;
    const auto res = s.post("/v1/chat/completions", req);
    ASSERT_EQ(res->status, 200);
    const SseBody sse = parse_sse(res->body);
    ASSERT_FALSE(sse.data.empty());
    const json last = json::parse(sse.data.back());
    ASSERT_TRUE(last.contains("error")) << res->body;
    EXPECT_EQ(last["error"]["type"], "server_error");
    EXPECT_EQ(res->body.find("[DONE]"), std::string::npos);
    // The same failure without streaming is a 500 with the envelope and no internal detail.
    req["stream"] = false;
    const auto plain = s.post("/v1/chat/completions", req);
    expect_error(plain, 500, "server_error", "internal_error");
    EXPECT_EQ(plain->body.find("fake engine failure"), std::string::npos);
}

// ---- Backpressure, cancel, drain ---------------------------------------------------------------

TEST(HttpApi, FullQueueGets503WithRetryAfter) {
    TestServer s({.fake = {}, .max_waiting = 1});
    s.fake().pause();
    std::thread running(
        [&] { EXPECT_EQ(s.post("/v1/completions", json{{"prompt", "a"}})->status, 200); });
    ASSERT_TRUE(wait_until([&] { return s.fake().started() == 1; }));
    std::thread waiting(
        [&] { EXPECT_EQ(s.post("/v1/completions", json{{"prompt", "b"}})->status, 200); });
    ASSERT_TRUE(wait_until([&] { return s.engine().stats().waiting == 1; }));
    const auto rejected = s.post("/v1/completions", json{{"prompt", "c"}});
    expect_error(rejected, 503, "server_error", "server_is_overloaded");
    EXPECT_GE(std::stoi(rejected->get_header_value("Retry-After", "0")), 1);
    s.fake().resume();
    running.join();
    waiting.join();
}

TEST(HttpApi, StreamClientDisconnectCancelsTheRequest) {
    TestServer s({.fake = {.reply = "x", .token_delay = 5ms, .eos_after = -1, .fail_after = -1}});
    json req = chat_body(100);
    req["stream"] = true;
    const std::string body = req.dump();
    int chunks = 0;
    auto c = s.client();
    const auto res = c->Post(
        "/v1/chat/completions", TestServer::auth(), body.size(),
        [&body](std::size_t offset, std::size_t length, httplib::DataSink& sink) {
            sink.write(body.data() + offset, length);
            return true;
        },
        "application/json",
        [&chunks](const char* /*data*/, std::size_t /*len*/) { return ++chunks < 3; });
    EXPECT_FALSE(res);  // the client cancelled
    EXPECT_TRUE(wait_until([&] { return s.fake().aborted() == 1; }));
    EXPECT_TRUE(wait_until([&] { return s.engine().stats().running == 0; }));
    EXPECT_NE(s.logs().find("\"finish_reason\":\"abort\""), std::string::npos);
}

TEST(HttpApi, PlainClientDisconnectCancelsTheRequest) {
    TestServer s({.fake = {.reply = "x", .token_delay = 5ms, .eos_after = -1, .fail_after = -1}});
    auto c = s.client();
    c->set_read_timeout(0, 200000);  // give up after 0.2 s, long before 100 tokens
    const auto res = c->Post("/v1/completions", TestServer::auth(),
                             json{{"prompt", "x"}, {"max_tokens", 100}}.dump(), "application/json");
    EXPECT_FALSE(res);
    c.reset();
    EXPECT_TRUE(wait_until([&] { return s.fake().aborted() == 1; }));
}

TEST(HttpApi, DrainingRefusesNewWorkAndReadyGoesFalse) {
    TestServer s;
    s.api().set_draining();
    const auto ready = s.get("/ready", {});
    EXPECT_EQ(ready->status, 503);
    EXPECT_EQ(body_json(ready)["status"], "draining");
    EXPECT_EQ(s.get("/health", {})->status, 200);
    const auto res = s.post("/v1/chat/completions", chat_body());
    expect_error(res, 503, "server_error", "draining");
    EXPECT_FALSE(res->get_header_value("Retry-After").empty());
}

TEST(HttpApi, ShutdownDuringAStreamEndsItWithAnErrorEvent) {
    TestServer s({.fake = {.reply = "x", .token_delay = 5ms, .eos_after = -1, .fail_after = -1}});
    json req = chat_body(100);
    req["stream"] = true;
    std::thread stopper([&] {
        EXPECT_TRUE(wait_until([&] { return s.fake().started() == 1; }));
        std::this_thread::sleep_for(30ms);
        s.api().set_draining();
        static_cast<void>(s.engine().shutdown(0ms));
    });
    const auto res = s.post("/v1/chat/completions", req);
    stopper.join();
    ASSERT_EQ(res->status, 200);
    const SseBody sse = parse_sse(res->body);
    ASSERT_FALSE(sse.data.empty());
    EXPECT_EQ(json::parse(sse.data.back())["error"]["code"], "draining");
}

TEST(HttpApi, ConcurrentRequestsAllComplete) {
    TestServer s({.fake = {.reply = "abc", .token_delay = 1ms, .eos_after = -1, .fail_after = -1},
                  .max_waiting = 16});
    std::vector<std::thread> threads;
    std::atomic<int> ok{0};
    for (int i = 0; i < 6; ++i) {
        threads.emplace_back([&, i] {
            json req = chat_body(4);
            req["stream"] = i % 2 == 0;
            const auto res = s.post("/v1/chat/completions", req);
            if (res && res->status == 200) {
                ok.fetch_add(1);
            }
        });
    }
    for (std::thread& t : threads) {
        t.join();
    }
    EXPECT_EQ(ok.load(), 6);
}

}  // namespace
