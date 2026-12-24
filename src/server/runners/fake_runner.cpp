// SPDX-License-Identifier: Apache-2.0
// fake_runner.cpp: deterministic fake generation (tests and --fake-engine only).

#include "server/runners/fake_runner.h"

#include <cstddef>
#include <cstdint>
#include <mutex>
#include <optional>
#include <string>
#include <thread>

#include "sampler/token_logprobs.h"
#include "server/runners/engine_channel.h"
#include "ulie/status.h"

namespace ulie::server {

void FakeRunner::pause() {
    const std::scoped_lock lock(mutex_);
    paused_ = true;
}

void FakeRunner::resume() {
    {
        const std::scoped_lock lock(mutex_);
        paused_ = false;
    }
    cv_.notify_all();
}

Result<FinishReason> FakeRunner::run(const EngineRequest& request, const EmitFn& emit) {
    started_.fetch_add(1);
    {
        std::unique_lock lock(mutex_);
        cv_.wait(lock, [this] { return !paused_; });
    }
    const std::string& reply = options_.reply.empty() ? std::string(" ") : options_.reply;
    for (std::int64_t i = 0; i < request.max_tokens; ++i) {
        if (options_.fail_after >= 0 && i >= options_.fail_after) {
            return Status::internal("fake engine failure after " + std::to_string(i) + " tokens");
        }
        if (options_.eos_after >= 0 && i >= options_.eos_after) {
            return FinishReason::kStop;
        }
        if (options_.token_delay.count() > 0) {
            std::this_thread::sleep_for(options_.token_delay);
        }
        const auto byte =
            static_cast<unsigned char>(reply[static_cast<std::size_t>(i) % reply.size()]);
        std::optional<sampler::TokenLogprobs> logprobs;
        if (request.sampling.logprobs.has_value()) {
            logprobs.emplace();
            logprobs->logprob = -0.25;
            for (std::int32_t t = 0; t < *request.sampling.logprobs; ++t) {
                logprobs->top.push_back({.id = (byte + t) % 256, .logprob = -0.25 - t});
            }
        }
        if (!emit(static_cast<TokenId>(byte), logprobs.has_value() ? &*logprobs : nullptr)) {
            aborted_.fetch_add(1);
            return FinishReason::kAbort;
        }
    }
    return FinishReason::kLength;
}

}  // namespace ulie::server
