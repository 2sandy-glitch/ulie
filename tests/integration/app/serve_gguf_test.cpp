// SPDX-License-Identifier: Apache-2.0
// serve_gguf_test.cpp: `ulie serve` on a GGUF file (RFC-0009): the answers of the safetensors twin
// over HTTP, and the refusals before anything listens.

#include <algorithm>
#include <atomic>
#include <chrono>
#include <csignal>
#include <cstddef>
#include <cstdint>
#include <mutex>
#include <ostream>
#include <streambuf>
#include <string>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

#include <gtest/gtest.h>
#include <httplib.h>
#include <nlohmann/json.hpp>

#include "backends/cpu/cpu_device.h"
#include "backends/cpu/usable_memory.h"
#include "cli.h"
#include "commands.h"
#include "gguf_command_util.h"
#include "gguf_test_util.h"

namespace {

using nlohmann::json;
using ulie::app::testing::expect_refusal;
using ulie::app::testing::join;
using ulie::app::testing::RunResult;
using Strings = std::vector<std::string>;

// A stream that one thread writes while another one reads its text.
class SharedText final : private std::streambuf {
public:
    std::ostream& stream() { return stream_; }

    [[nodiscard]] std::string text() const {
        const std::scoped_lock lock(mutex_);
        return text_;
    }

private:
    int_type overflow(int_type c) override {
        if (!traits_type::eq_int_type(c, traits_type::eof())) {
            const std::scoped_lock lock(mutex_);
            text_ += traits_type::to_char_type(c);
        }
        return traits_type::not_eof(c);
    }

    std::streamsize xsputn(const char* s, std::streamsize n) override {
        const std::scoped_lock lock(mutex_);
        text_.append(s, static_cast<std::size_t>(n));
        return n;
    }

    mutable std::mutex mutex_;
    std::string text_;
    std::ostream stream_{this};
};

// `ulie serve` in a thread of this process, on a free port. The constructor returns when it listens
// or has ended. The signal that stops it is the one a user sends; its handler is in place once the
// server has answered a request.
class Server {
public:
    explicit Server(const Strings& model, const std::string& kv_cache_mib = "8") {
        const Strings args =
            join(join({"--log-level", "error", "serve"}, model),
                 {"--host", "127.0.0.1", "--port", "0", "--kv-cache-mib", kv_cache_mib});
        thread_ = std::thread([this, args] {
            code_ = ulie::app::run_cli(args, {}, out_.stream(), err_.stream());
            ended_ = true;
        });
        const std::string start = "listening on http://127.0.0.1:";
        while (!ended_ && port_ == 0) {
            const std::string text = out_.text();
            const auto at = text.find(start);
            if (at != std::string::npos && text.find('\n', at) != std::string::npos) {
                port_ = std::stoi(text.substr(at + start.size()));
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(5));
        }
    }

    Server(const Server&) = delete;
    Server& operator=(const Server&) = delete;
    Server(Server&&) = delete;
    Server& operator=(Server&&) = delete;

    ~Server() { stop(); }

    // Ends the server, when it runs, and returns its exit code and what it printed.
    RunResult stop() {
        if (thread_.joinable()) {
            if (!ended_) {
                static_cast<void>(get("/health"));  // the handler is in place after this
                static_cast<void>(std::raise(SIGTERM));
            }
            thread_.join();
        }
        return {.code = code_, .out = out_.text(), .err = err_.text()};
    }

    [[nodiscard]] json get(const std::string& path) const {
        httplib::Client client("127.0.0.1", port_);
        return body(client.Get(path));
    }

    [[nodiscard]] json post(const std::string& path, const json& request) const {
        httplib::Client client("127.0.0.1", port_);
        client.set_read_timeout(60);
        return body(client.Post(path, request.dump(), "application/json"));
    }

private:
    static json body(const httplib::Result& r) {
        EXPECT_TRUE(r) << httplib::to_string(r.error());
        return r ? json::parse(r->body, nullptr, /*allow_exceptions=*/false) : json();
    }

    SharedText out_;
    SharedText err_;
    std::atomic<bool> ended_{false};
    int code_ = -1;
    int port_ = 0;
    std::thread thread_;
};

class ServeGguf : public ulie::app::testing::GgufCommandTest {
protected:
    // The answers to one plain and one chat request, without ids and times.
    static json answers(const Server& server) {
        json out = json::array();
        for (json r : {server.post("/v1/completions", {{"prompt", "the cat sat"},
                                                       {"max_tokens", 24},
                                                       {"temperature", 0},
                                                       {"logprobs", 3}}),
                       server.post("/v1/chat/completions",
                                   {{"messages", {{{"role", "user"}, {"content", "hi"}}}},
                                    {"max_tokens", 24},
                                    {"temperature", 0}})}) {
            if (r.is_object()) {
                for (const char* key : {"id", "created", "model"}) {
                    r.erase(key);
                }
                out.push_back(std::move(r));
            }
        }
        return out;
    }
};

TEST_F(ServeGguf, AnswersLikeItsTwin) {
    write_files();
    json of_file;
    json of_twin;
    {
        Server server(gguf_flags());
        of_file = answers(server);
        EXPECT_EQ(server.get("/v1/models")["data"][0]["id"], "tiny.gguf");
        const RunResult end = server.stop();
        EXPECT_EQ(end.code, ulie::app::kExitOk) << end.err;
    }
    {
        Server server(twin_flags());
        of_twin = answers(server);
        const RunResult end = server.stop();
        EXPECT_EQ(end.code, ulie::app::kExitOk) << end.err;
    }
    EXPECT_EQ(of_file, of_twin);
    ASSERT_TRUE(of_file.size() == 2U && of_file[1].contains("choices")) << of_file;
    EXPECT_FALSE(of_file[1]["choices"][0]["message"]["content"].get<std::string>().empty());
}

TEST_F(ServeGguf, RefusesTheTokenizerOfAnotherModel) {
    tiny.tokens[70] = "other";
    write_files();
    expect_refusal(Server(gguf_flags()).stop(), ulie::app::kExitModelLoad,
                   {"ulie serve: error", "id 70"});
}

TEST_F(ServeGguf, RefusesATokenizerFolderWithASafetensorsModel) {
    write_files();
    expect_refusal(Server(join(twin_flags(), {"--tokenizer", (dir / "text").string()})).stop(),
                   ulie::app::kExitUsage, {"--tokenizer"});
}

// The whole cache is taken at start, so one that does not fit is refused there, for both formats.
TEST_F(ServeGguf, ACacheThatDoesNotFitEndsTheStart) {
    constexpr uint64_t kMostMiB = 1048576;  // the largest kv-cache-mib
    // Eight times the RAM: if the check ever breaks, the first part of the cache is already more
    // than the system gives, so the test fails and does not fill the machine.
    const uint64_t mib = std::min(8 * (ulie::cpu::read_host_memory().total >> 20U), kMostMiB);
    const uint64_t free = ulie::cpu::read_usable_memory().available;
    if (free == 0 || free >> 20U >= mib) {
        GTEST_SKIP() << "the free memory is unknown, or larger than any KV cache";
    }
    write_files();
    for (const Strings& model : {gguf_flags(), twin_flags()}) {
        expect_refusal(
            Server(model, std::to_string(mib)).stop(), ulie::app::kExitOutOfMemory,
            {"cpu: the model does not fit", "KV cache " + std::to_string(mib) + " MiB (f32)",
             "settings that fit: kv-cache-mib "});
    }
}

// Before the weights are read: the extra tensor would stop the load with another message.
TEST_F(ServeGguf, RefusesANamedGpuForNow) {
    tiny.more = [](ulie::loader::testing::GgufBuilder& b) {
        b.tensor({.name = "extra.weight", .ne = {4}, .type = 0, .nbytes = 16});
    };
    write_files();
    for (const char* device : {"cuda:0", "hip:1"}) {
        expect_refusal(Server(join(gguf_flags(), {"--device", device})).stop(),
                       ulie::app::kExitUnsupported,
                       {std::string("--device ") + device, "GGUF", "--device cpu", "safetensors"});
    }
}

}  // namespace
