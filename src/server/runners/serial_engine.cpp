// SPDX-License-Identifier: Apache-2.0
// serial_engine.cpp: one engine thread, a bounded wait queue, cancel and drain.

#include "server/runners/serial_engine.h"

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <memory>
#include <mutex>
#include <new>
#include <string>
#include <utility>

#include "sampler/token_logprobs.h"
#include "server/runners/engine_channel.h"
#include "ulie/log.h"
#include "ulie/status.h"

namespace ulie::server {

namespace {

EngineEvent final_event(std::int32_t choice, FinishReason reason, Status error,
                        std::int64_t completion_tokens, const EngineTimes& times) {
    EngineEvent event;
    event.choice = choice;
    event.finish = reason;
    event.error = std::move(error);
    event.completion_tokens = completion_tokens;
    event.times = times;
    return event;
}

// Ends every choice of a request that never ran.
void abort_all(RequestStream& stream, std::int32_t n, const EngineTimes& times) {
    for (std::int32_t c = 0; c < n; ++c) {
        stream.push(final_event(c, FinishReason::kAbort, {}, 0, times));
    }
}

}  // namespace

SerialEngine::SerialEngine(std::unique_ptr<SequenceRunner> runner, std::size_t max_waiting,
                           Logger* log)
    : runner_(std::move(runner)), max_waiting_(max_waiting), log_(log) {
}

SerialEngine::~SerialEngine() {
    shutdown(std::chrono::milliseconds(0));
}

void SerialEngine::start() {
    const std::scoped_lock lock(mutex_);
    if (thread_.joinable() || stop_) {
        return;
    }
    state_ = EngineState::kReady;
    thread_ = std::thread([this] { loop(); });
}

Result<std::shared_ptr<RequestStream>> SerialEngine::submit(EngineRequest request) {
    if (request.prompt.empty()) {
        return Status::invalid_argument("empty prompt");
    }
    if (request.max_tokens < 1) {
        return Status::invalid_argument("max_tokens must be at least 1");
    }
    if (request.n < 1) {
        return Status::invalid_argument("n must be at least 1");
    }
    auto stream = std::make_shared<RequestStream>();
    {
        const std::scoped_lock lock(mutex_);
        if (state_ != EngineState::kReady) {
            return Status::cancelled("the engine is " + std::string(engine_state_name(state_)));
        }
        if (waiting_.size() >= max_waiting_) {
            ++rejected_;
            return Status::resource_exhausted("the wait queue is full (" +
                                              std::to_string(max_waiting_) + " requests)");
        }
        waiting_.push_back({.request = std::move(request),
                            .stream = stream,
                            .times = {.queued = Clock::now(), .scheduled = {}, .first_token = {}}});
    }
    work_cv_.notify_one();
    return stream;
}

void SerialEngine::cancel(RequestId id) {
    const std::scoped_lock lock(mutex_);
    if (running_ == id) {
        cancel_running_.store(true);
        return;
    }
    const auto it =
        std::ranges::find_if(waiting_, [id](const Pending& p) { return p.request.id == id; });
    if (it != waiting_.end()) {
        abort_all(*it->stream, it->request.n, it->times);
        waiting_.erase(it);
        idle_cv_.notify_all();
    }
}

void SerialEngine::cancel_choice(RequestId id, std::int32_t choice) {
    const std::scoped_lock lock(mutex_);
    if (running_ == id) {
        cancel_choice_.store(choice);
    }
}

EngineState SerialEngine::state() const {
    const std::scoped_lock lock(mutex_);
    return state_;
}

EngineStats SerialEngine::stats() const {
    const std::scoped_lock lock(mutex_);
    return {.waiting = waiting_.size(),
            .running = running_.has_value() ? std::size_t{1} : std::size_t{0},
            .max_waiting = max_waiting_,
            .rejected_queue = rejected_};
}

void SerialEngine::begin_drain() {
    const std::scoped_lock lock(mutex_);
    if (state_ == EngineState::kReady || state_ == EngineState::kLoading) {
        state_ = EngineState::kDraining;
    }
}

bool SerialEngine::shutdown(std::chrono::milliseconds timeout) {
    bool clean = true;
    {
        std::unique_lock lock(mutex_);
        if (state_ != EngineState::kStopped) {
            state_ = EngineState::kDraining;
        }
        const bool idle = idle_cv_.wait_for(
            lock, timeout, [this] { return waiting_.empty() && !running_.has_value(); });
        if (!idle) {
            clean = false;
            for (const Pending& p : waiting_) {
                abort_all(*p.stream, p.request.n, p.times);
            }
            waiting_.clear();
            cancel_running_.store(true);
        }
        stop_ = true;
        state_ = EngineState::kStopped;
    }
    work_cv_.notify_all();
    if (thread_.joinable() && thread_.get_id() != std::this_thread::get_id()) {
        thread_.join();
    }
    return clean;
}

void SerialEngine::loop() {
    for (;;) {
        Pending pending;
        {
            std::unique_lock lock(mutex_);
            work_cv_.wait(lock, [this] { return stop_ || !waiting_.empty(); });
            if (waiting_.empty()) {
                return;  // stop_ and nothing left
            }
            pending = std::move(waiting_.front());
            waiting_.pop_front();
            running_ = pending.request.id;
            cancel_running_.store(false);
            cancel_choice_.store(-1);
        }
        for (std::int32_t c = 0; c < pending.request.n; ++c) {
            run_one(pending, c);
        }
        {
            const std::scoped_lock lock(mutex_);
            running_.reset();
        }
        idle_cv_.notify_all();
    }
}

void SerialEngine::run_one(Pending& pending, std::int32_t choice) {
    const auto cancelled = [this, choice] {
        return cancel_running_.load() || cancel_choice_.load() == choice;
    };
    EngineRequest request = pending.request;
    if (request.sampling.seed.has_value()) {
        *request.sampling.seed += static_cast<std::uint64_t>(choice);
    }
    std::int64_t generated = 0;
    pending.times.scheduled = Clock::now();
    pending.times.first_token = {};
    const SequenceRunner::EmitFn emit = [&](TokenId token, const sampler::TokenLogprobs* logprobs) {
        if (cancelled()) {
            return false;
        }
        ++generated;
        if (generated == 1) {
            pending.times.first_token = Clock::now();
        }
        EngineEvent event;
        event.choice = choice;
        event.tokens.push_back(token);
        if (logprobs != nullptr) {
            event.logprobs.push_back(*logprobs);
        }
        event.completion_tokens = generated;
        event.times = pending.times;
        pending.stream->push(std::move(event));
        return true;
    };
    Result<FinishReason> result = Status::internal("runner did not run");
    try {
        result = runner_->run(request, emit);
    } catch (const std::bad_alloc&) {
        result = Status::resource_exhausted("engine: out of memory while running the request");
    } catch (const std::exception& e) {
        result = Status::internal(std::string("engine exception: ") + e.what());
    } catch (...) {
        result = Status::internal("engine exception");
    }
    if (!result.ok()) {
        if (log_ != nullptr) {
            log_->error("engine", "request failed",
                        {{"request_id", pending.request.public_id},
                         {"error", result.status().to_string()}});
        }
        pending.stream->push(
            final_event(choice, FinishReason::kError, result.status(), generated, pending.times));
        return;
    }
    const FinishReason reason = cancelled() ? FinishReason::kAbort : *result;
    pending.stream->push(final_event(choice, reason, {}, generated, pending.times));
}

}  // namespace ulie::server
