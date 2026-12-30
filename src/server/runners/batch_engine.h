// SPDX-License-Identifier: Apache-2.0
// server/runners/batch_engine.h: BatchEngine, the EngineChannel over the T15 engine loop
// (continuous batching on the CPU). It maps the server's request and events to the engine's and
// keeps one RequestStream per live request; the engine thread pushes into the streams through the
// sink.
#pragma once

#include <atomic>
#include <chrono>
#include <cstdint>
#include <memory>
#include <mutex>
#include <unordered_map>

#include "engine/engine.h"
#include "models/cpu/llama_cpu_model.h"
#include "server/runners/engine_channel.h"
#include "ulie/log.h"
#include "ulie/status.h"

namespace ulie::server {

class BatchEngine final : public EngineChannel {
public:
    // `model` and `log` (may be null) must outlive the engine. Errors as engine::Engine::create.
    static Result<std::unique_ptr<BatchEngine>> create(const engine::EngineConfig& config,
                                                       const models::cpu::LlamaCpuModel& model,
                                                       Logger* log);

    // The same with any model runner (the GPU runner, T25); errors as engine::Engine::create.
    static Result<std::unique_ptr<BatchEngine>> create(
        const engine::EngineConfig& config, const models::ModelConfig& model_config,
        const engine::Engine::RunnerFactory& make_runner, Logger* log);
    BatchEngine(const BatchEngine&) = delete;
    BatchEngine& operator=(const BatchEngine&) = delete;
    BatchEngine(BatchEngine&&) = delete;
    BatchEngine& operator=(BatchEngine&&) = delete;
    ~BatchEngine() override;  // shutdown(0)

    // Starts the engine thread; the state becomes kReady.
    void start();

    [[nodiscard]] Result<std::shared_ptr<RequestStream>> submit(EngineRequest request) override;
    void cancel(RequestId id) override;
    void cancel_choice(RequestId id, std::int32_t choice) override;
    [[nodiscard]] EngineState state() const override;
    [[nodiscard]] EngineStats stats() const override;
    void begin_drain() override;
    bool shutdown(std::chrono::milliseconds timeout) override;

    // The engine's own counters (steps, preemptions, KV blocks), for /metrics (T18).
    [[nodiscard]] engine::EngineStats engine_stats() const;

private:
    BatchEngine() = default;
    void on_output(engine::EngineOutput out);

    std::unique_ptr<engine::Engine> engine_;
    mutable std::mutex mutex_;  // guards streams_

    struct Live {
        std::shared_ptr<RequestStream> stream;
        std::int32_t open = 0;  // choices that have not ended
    };

    std::unordered_map<RequestId, Live> streams_;
    std::atomic<EngineState> state_{EngineState::kLoading};
};

}  // namespace ulie::server
