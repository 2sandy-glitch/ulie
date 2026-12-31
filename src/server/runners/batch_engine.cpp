// SPDX-License-Identifier: Apache-2.0
// batch_engine.cpp: the server's EngineChannel over the T15 engine loop.

#include "server/runners/batch_engine.h"

#include <chrono>
#include <cstdint>
#include <memory>
#include <mutex>
#include <utility>

#include "engine/engine.h"
#include "sampler/sampling_params.h"
#include "server/runners/engine_channel.h"
#include "ulie/status.h"

namespace ulie::server {

namespace {

FinishReason to_server(engine::FinishReason r) {
    switch (r) {
        case engine::FinishReason::kNone:
            return FinishReason::kNone;
        case engine::FinishReason::kStop:
            return FinishReason::kStop;
        case engine::FinishReason::kLength:
            return FinishReason::kLength;
        case engine::FinishReason::kAbort:
            return FinishReason::kAbort;
        case engine::FinishReason::kError:
            return FinishReason::kError;
    }
    return FinishReason::kError;
}

}  // namespace

Result<std::unique_ptr<BatchEngine>> BatchEngine::create(const engine::EngineConfig& config,
                                                         const models::cpu::LlamaCpuModel& model,
                                                         Logger* log) {
    std::unique_ptr<BatchEngine> b(new BatchEngine());
    BatchEngine* self = b.get();
    ULIE_ASSIGN_OR_RETURN(
        b->engine_,
        engine::Engine::create(
            config, model, [self](engine::EngineOutput out) { self->on_output(std::move(out)); },
            log));
    return b;
}

Result<std::unique_ptr<BatchEngine>> BatchEngine::create(
    const engine::EngineConfig& config, const models::ModelConfig& model_config,
    const engine::Engine::RunnerFactory& make_runner, Logger* log) {
    std::unique_ptr<BatchEngine> b(new BatchEngine());
    BatchEngine* self = b.get();
    ULIE_ASSIGN_OR_RETURN(
        b->engine_,
        engine::Engine::create(
            config, model_config, make_runner,
            [self](engine::EngineOutput out) { self->on_output(std::move(out)); }, log));
    return b;
}

BatchEngine::~BatchEngine() {
    if (engine_) {  // null when create() failed
        shutdown(std::chrono::milliseconds(0));
    }
}

void BatchEngine::start() {
    engine_->start();
    state_.store(EngineState::kReady);
}

Result<std::shared_ptr<RequestStream>> BatchEngine::submit(EngineRequest request) {
    const EngineState s = state_.load();
    if (s == EngineState::kDraining || s == EngineState::kStopped) {
        return Status::cancelled("engine is draining");
    }
    engine::EngineRequest e;
    e.id = request.id;
    e.prompt = std::move(request.prompt);
    e.params.temperature = static_cast<float>(request.sampling.temperature);
    e.params.top_p = static_cast<float>(request.sampling.top_p);
    e.params.top_k = static_cast<int32_t>(request.sampling.top_k);
    e.params.seed = request.sampling.seed;
    e.n = request.n;
    e.params.max_tokens = request.max_tokens;
    e.params.logprobs = request.sampling.logprobs;
    auto stream = std::make_shared<RequestStream>();
    {
        const std::lock_guard<std::mutex> lock(mutex_);
        const Live live{.stream = stream, .open = request.n};
        if (!streams_.emplace(request.id, live).second) {
            return Status::invalid_argument("engine: request id already in use");
        }
    }
    const Status submitted = engine_->submit(std::move(e));
    if (!submitted.ok()) {
        const std::lock_guard<std::mutex> lock(mutex_);
        streams_.erase(request.id);
        return submitted;
    }
    return stream;
}

void BatchEngine::cancel(RequestId id) {
    engine_->cancel(id);
}

void BatchEngine::cancel_choice(RequestId id, std::int32_t choice) {
    engine_->cancel_choice(id, choice);
}

EngineState BatchEngine::state() const {
    return state_.load();
}

EngineStats BatchEngine::stats() const {
    const engine::EngineStats s = engine_->stats();
    return EngineStats{.waiting = s.waiting,
                       .running = s.running,
                       .max_waiting = s.max_waiting,
                       .kv_blocks_used = s.kv_blocks_used,
                       .kv_blocks_total = s.kv_blocks_total,
                       .preemptions = s.preemptions,
                       .prefix_query_tokens = s.prefix_query_tokens,
                       .prefix_hit_tokens = s.prefix_hit_tokens,
                       .rejected_queue = s.rejected_queue,
                       .rejected_kv = s.rejected_kv};
}

engine::EngineStats BatchEngine::engine_stats() const {
    return engine_->stats();
}

void BatchEngine::begin_drain() {
    EngineState expected = EngineState::kReady;
    state_.compare_exchange_strong(expected, EngineState::kDraining);
    engine_->begin_drain();
}

bool BatchEngine::shutdown(std::chrono::milliseconds timeout) {
    if (state_.load() == EngineState::kStopped) {
        return true;
    }
    begin_drain();
    const bool clean = engine_->shutdown(timeout);
    state_.store(EngineState::kStopped);
    return clean;
}

void BatchEngine::on_output(engine::EngineOutput out) {
    std::shared_ptr<RequestStream> stream;
    {
        const std::lock_guard<std::mutex> lock(mutex_);
        const auto it = streams_.find(out.id);
        if (it == streams_.end()) {
            return;
        }
        stream = it->second.stream;
        if (out.finish != engine::FinishReason::kNone && --it->second.open == 0) {
            streams_.erase(it);
        }
    }
    EngineEvent ev;
    ev.choice = out.choice;
    ev.tokens = std::move(out.tokens);
    ev.logprobs = std::move(out.logprobs);
    ev.finish = to_server(out.finish);
    ev.error = std::move(out.error);
    ev.completion_tokens = out.completion_tokens;
    ev.cached_tokens = out.cached_tokens;
    ev.times = {.queued = out.times.queued,
                .scheduled = out.times.scheduled,
                .first_token = out.times.first_token};
    stream->push(std::move(ev));
}

}  // namespace ulie::server
