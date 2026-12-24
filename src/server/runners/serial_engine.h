// SPDX-License-Identifier: Apache-2.0
// server/runners/serial_engine.h: an EngineChannel that runs one request at a time on one engine
// thread, its choices (n > 1) one after the other, with a bounded wait queue. It serves until the
// T15 engine loop (continuous batching) lands.
#pragma once

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <functional>
#include <memory>
#include <mutex>
#include <optional>
#include <thread>

#include "sampler/token_logprobs.h"
#include "server/runners/engine_channel.h"
#include "ulie/log.h"
#include "ulie/status.h"

namespace ulie::server {

// Generates one request to the end on the engine thread.
class SequenceRunner {
public:
    // Hands one generated id to the client, with its log-probabilities when the request asked for
    // them (else nullptr). Returns false when the request was cancelled: the runner then stops
    // as soon as it can and returns kAbort.
    using EmitFn = std::function<bool(TokenId, const sampler::TokenLogprobs*)>;

    SequenceRunner() = default;
    SequenceRunner(const SequenceRunner&) = delete;
    SequenceRunner& operator=(const SequenceRunner&) = delete;
    SequenceRunner(SequenceRunner&&) = delete;
    SequenceRunner& operator=(SequenceRunner&&) = delete;
    virtual ~SequenceRunner() = default;

    // kStop, kLength or kAbort; an error fails only this request.
    [[nodiscard]] virtual Result<FinishReason> run(const EngineRequest& request,
                                                   const EmitFn& emit) = 0;
};

class SerialEngine final : public EngineChannel {
public:
    // `max_waiting` requests may wait while one runs; one more gets kResourceExhausted.
    // `log` may be null.
    SerialEngine(std::unique_ptr<SequenceRunner> runner, std::size_t max_waiting, Logger* log);
    SerialEngine(const SerialEngine&) = delete;
    SerialEngine& operator=(const SerialEngine&) = delete;
    SerialEngine(SerialEngine&&) = delete;
    SerialEngine& operator=(SerialEngine&&) = delete;
    ~SerialEngine() override;  // shutdown(0)

    // Starts the engine thread; the state becomes kReady.
    void start();

    [[nodiscard]] Result<std::shared_ptr<RequestStream>> submit(EngineRequest request) override;
    void cancel(RequestId id) override;
    void cancel_choice(RequestId id, std::int32_t choice) override;
    [[nodiscard]] EngineState state() const override;
    [[nodiscard]] EngineStats stats() const override;
    void begin_drain() override;
    bool shutdown(std::chrono::milliseconds timeout) override;

private:
    struct Pending {
        EngineRequest request;
        std::shared_ptr<RequestStream> stream;
        EngineTimes times;  // queued at submit; the rest set by run_one
    };

    void loop();
    void run_one(Pending& pending, std::int32_t choice);

    std::unique_ptr<SequenceRunner> runner_;
    const std::size_t max_waiting_;
    Logger* log_;

    mutable std::mutex mutex_;         // guards everything below except cancel_running_
    std::condition_variable work_cv_;  // wakes the engine thread
    std::condition_variable idle_cv_;  // wakes shutdown()
    std::deque<Pending> waiting_;
    std::optional<RequestId> running_;
    EngineState state_ = EngineState::kLoading;
    bool stop_ = false;
    std::uint64_t rejected_ = 0;  // submits refused by the full queue
    std::atomic<bool> cancel_running_{false};
    std::atomic<std::int32_t> cancel_choice_{-1};  // the running request's choice to stop
    std::thread thread_;
};

}  // namespace ulie::server
