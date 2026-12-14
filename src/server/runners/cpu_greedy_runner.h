// SPDX-License-Identifier: Apache-2.0
// server/runners/cpu_greedy_runner.h: a SequenceRunner over the T11 single-sequence CPU path
// (engine::greedy_generate). Greedy only: sampling settings are accepted by the API but this
// runner always takes the arg-max token until the T16 sampler and T15 engine loop replace it.
#pragma once

#include <cstdint>
#include <vector>

#include "models/cpu/llama_cpu_model.h"
#include "server/runners/engine_channel.h"
#include "server/runners/serial_engine.h"
#include "ulie/log.h"
#include "ulie/status.h"

namespace ulie::server {

class CpuGreedyRunner final : public SequenceRunner {
public:
    // Stops on the model's end-of-sequence ids (config stop_token_ids()). `log` may be null.
    CpuGreedyRunner(models::cpu::LlamaCpuModel model, Logger* log);

    [[nodiscard]] Result<FinishReason> run(const EngineRequest& request,
                                           const EmitFn& emit) override;

    [[nodiscard]] const models::cpu::LlamaCpuModel& model() const noexcept { return model_; }

private:
    models::cpu::LlamaCpuModel model_;
    std::vector<std::int64_t> stop_ids_;
    Logger* log_;
    bool warned_sampling_ = false;  // engine thread only
};

}  // namespace ulie::server
