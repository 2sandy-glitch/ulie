// SPDX-License-Identifier: Apache-2.0
// server/runners/fake_runner.h: a deterministic SequenceRunner for tests and `ulie serve
// --fake-engine`. It needs no model: token ids are the bytes of a fixed reply (pair it with
// ByteCodec). FOR TESTS AND DEVELOPMENT ONLY.
#pragma once

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <mutex>
#include <string>

#include "server/runners/engine_channel.h"
#include "server/runners/serial_engine.h"
#include "ulie/status.h"

namespace ulie::server {

struct FakeRunnerOptions {
    // Token i is the byte reply[i % reply.size()]. Its log-probability is always -0.25; the top
    // list is the token itself, then the next byte values, each 1 lower.
    std::string reply = "This is a reply from the ULIE fake engine. ";
    std::chrono::milliseconds token_delay{0};
    std::int64_t eos_after = -1;   // >= 0: finish with kStop after this many tokens
    std::int64_t fail_after = -1;  // >= 0: fail with kInternal after this many tokens
};

class FakeRunner final : public SequenceRunner {
public:
    explicit FakeRunner(FakeRunnerOptions options) : options_(std::move(options)) {}

    [[nodiscard]] Result<FinishReason> run(const EngineRequest& request,
                                           const EmitFn& emit) override;

    // While paused, a request that starts waits before its first token (backpressure tests).
    void pause();
    void resume();

    [[nodiscard]] std::int64_t started() const noexcept { return started_.load(); }

    [[nodiscard]] std::int64_t aborted() const noexcept { return aborted_.load(); }

private:
    FakeRunnerOptions options_;
    std::mutex mutex_;
    std::condition_variable cv_;
    bool paused_ = false;
    std::atomic<std::int64_t> started_{0};
    std::atomic<std::int64_t> aborted_{0};
};

}  // namespace ulie::server
