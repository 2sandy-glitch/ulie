// SPDX-License-Identifier: Apache-2.0
// content_type_test.cpp: the POST endpoints read JSON only from a request that says it is JSON.
// A web page may send any other type, or none, to a local server without asking first (a CORS
// "simple" request). "application/json" makes the browser ask with OPTIONS, which ULIE refuses.

#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <utility>

#include <gtest/gtest.h>
#include <nlohmann/json.hpp>

#include "server/api_server.h"
#include "server/http/auth.h"
#include "server/http/http_server.h"
#include "server/runners/fake_runner.h"
#include "server/runners/serial_engine.h"
#include "server/text/byte_codec.h"

namespace {

using nlohmann::json;
using namespace ulie::server;

class ContentType : public ::testing::TestWithParam<const char*> {  // the path
protected:
    void SetUp() override { start({}); }

    void start(ApiKeys keys) {
        api_.reset();
        engine_ = std::make_unique<SerialEngine>(std::make_unique<FakeRunner>(FakeRunnerOptions{}),
                                                 /*max_waiting=*/1, /*log=*/nullptr);
        engine_->start();
        ApiServerOptions api;
        api.model.id = "tiny";
        api.limits.vocab_size = codec_.vocab_size();
        api.keys = std::move(keys);
        api_ = std::make_unique<ApiServer>(std::move(api), *engine_, codec_, nullptr);
    }

    [[nodiscard]] HttpResponse send(const std::optional<std::string>& type,
                                    const std::string& method = "POST",
                                    const std::string& body = "") {
        HttpRequest request;
        request.method = method;
        request.path = GetParam();
        if (type.has_value()) {
            request.headers = {{"Content-Type", *type}};
        }
        const json valid = {{"prompt", "hi"}, {"max_tokens", 1}};
        const json chat = {{"messages", {{{"role", "user"}, {"content", "hi"}}}},
                           {"max_tokens", 1}};
        const bool is_chat = std::string_view(GetParam()) == "/v1/chat/completions";
        request.body = !body.empty() ? body : (is_chat ? chat : valid).dump();
        return api_->handle(request);
    }

    static void expect_refused(const HttpResponse& res) {
        EXPECT_EQ(res.status, 415);
        const json error = json::parse(res.body)["error"];
        EXPECT_EQ(error["type"], "invalid_request_error");
        EXPECT_EQ(error["code"], "unsupported_content_type");
        EXPECT_EQ(error["param"], nullptr);
        EXPECT_EQ(error["message"],
                  "unsupported media type; send the header 'Content-Type: application/json'");
    }

private:
    ByteCodec codec_;
    std::unique_ptr<SerialEngine> engine_;
    std::unique_ptr<ApiServer> api_;
};

TEST_P(ContentType, JsonIsAccepted) {
    for (const char* type :
         {"application/json", "application/json; charset=utf-8", "application/json;charset=UTF-8",
          "application/json ; charset=utf-8", "Application/JSON", " application/json\t"}) {
        SCOPED_TRACE(type);
        EXPECT_EQ(send(type).status, 200);
    }
}

TEST_P(ContentType, OtherTypesAreRefused) {
    for (const char* type :
         {"text/plain", "text/plain;charset=UTF-8", "application/x-www-form-urlencoded",
          "multipart/form-data; boundary=x", "text/plain; application/json", "application/jsonp",
          "application/json, text/plain", "application/ld+json", "json", "", ";"}) {
        SCOPED_TRACE(type);
        expect_refused(send(type));
    }
}

// A page can send a body without any type: fetch() with an untyped Blob or an ArrayBuffer.
TEST_P(ContentType, AMissingHeaderIsRefused) {
    expect_refused(send(std::nullopt));
}

TEST_P(ContentType, TheTypeIsCheckedBeforeTheBodyAndAfterTheKey) {
    expect_refused(send("text/plain", "POST", "not json"));
    start(ApiKeys({"sk-test"}));
    EXPECT_EQ(send("text/plain").status, 401);
}

// The check protects only while the browser's question gets no "yes".
TEST_P(ContentType, ThePreflightIsNotAnswered) {
    const HttpResponse res = send(std::nullopt, "OPTIONS");
    EXPECT_EQ(res.status, 405);
    for (const auto& [name, value] : res.headers) {
        EXPECT_FALSE(name.starts_with("Access-Control-")) << name << ": " << value;
    }
}

INSTANTIATE_TEST_SUITE_P(Endpoints, ContentType,
                         ::testing::Values("/v1/chat/completions", "/v1/completions"),
                         [](const auto& path) {
                             return std::string(path.index == 0 ? "chat" : "completions");
                         });

}  // namespace
