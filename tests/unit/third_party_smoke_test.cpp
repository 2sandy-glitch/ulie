// SPDX-License-Identifier: Apache-2.0
// third_party_smoke_test.cpp: the pinned json, CLI11 and httplib headers build with ULIE's flags.

#include <array>
#include <string>

#include <CLI/CLI.hpp>
#include <gtest/gtest.h>
#include <httplib.h>
#include <nlohmann/json.hpp>

namespace {

TEST(ThirdParty, JsonParsesAndDumps) {
    const auto doc = nlohmann::json::parse(R"({"model": "demo", "max_tokens": 16})");
    EXPECT_EQ(doc.at("model").get<std::string>(), "demo");
    EXPECT_EQ(doc.at("max_tokens").get<int>(), 16);
    EXPECT_EQ(nlohmann::json::parse(doc.dump()), doc);
}

TEST(ThirdParty, Cli11ParsesArguments) {
    CLI::App app{"smoke"};
    int port = 0;
    std::string host;
    app.add_option("--port", port);
    app.add_option("--host", host);
    std::array<const char*, 5> argv{"ulie", "--port", "8080", "--host", "127.0.0.1"};
    app.parse(static_cast<int>(argv.size()), argv.data());
    EXPECT_EQ(port, 8080);
    EXPECT_EQ(host, "127.0.0.1");
}

TEST(ThirdParty, HttplibServerConstructsWithoutListening) {
    httplib::Server server;
    server.Get("/health", [](const httplib::Request&, httplib::Response& res) {
        res.set_content("ok", "text/plain");
    });
    EXPECT_TRUE(server.is_valid());
    EXPECT_FALSE(server.is_running());
}

}  // namespace
