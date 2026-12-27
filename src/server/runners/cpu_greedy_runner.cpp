// SPDX-License-Identifier: Apache-2.0
// cpu_greedy_runner.cpp: one request at a time through engine::greedy_generate (T11).

#include "server/runners/cpu_greedy_runner.h"

#include <cstddef>
#include <optional>
#include <span>
#include <utility>

#include "engine/generate/greedy_generate.h"
#include "sampler/token_logprobs.h"
#include "server/runners/engine_channel.h"
#include "ulie/log.h"
#include "ulie/status.h"

namespace ulie::server {

CpuGreedyRunner::CpuGreedyRunner(models::cpu::LlamaCpuModel model, Logger* log)
    : model_(std::move(model)), log_(log) {
    const std::span<const std::int64_t> stops = model_.config().stop_token_ids();
    stop_ids_.assign(stops.begin(), stops.end());
}

Result<FinishReason> CpuGreedyRunner::run(const EngineRequest& request, const EmitFn& emit) {
    if (request.sampling.temperature > 0.0 && !warned_sampling_ && log_ != nullptr) {
        warned_sampling_ = true;
        log_->warn("engine",
                   "sampling settings are not applied yet: the single-sequence CPU engine is "
                   "greedy until the sampler (T16) lands",
                   {{"request_id", request.public_id}});
    }
    engine::GreedyOptions options;
    options.max_new_tokens = static_cast<std::size_t>(request.max_tokens);
    options.stop_ids = stop_ids_;
    bool cancelled = false;
    const Result<engine::GreedyResult> result = engine::greedy_generate(
        model_, request.prompt, options, [&](const engine::GreedyStep& step) -> Status {
            std::optional<sampler::TokenLogprobs> logprobs;
            if (request.sampling.logprobs.has_value()) {
                logprobs =
                    sampler::token_logprobs(step.logits, step.token, *request.sampling.logprobs);
            }
            if (!emit(step.token, logprobs.has_value() ? &*logprobs : nullptr)) {
                cancelled = true;
                return Status::cancelled("request cancelled");
            }
            return {};
        });
    if (cancelled) {
        return FinishReason::kAbort;
    }
    if (!result.ok()) {
        return result.status();
    }
    return result->stopped ? FinishReason::kStop : FinishReason::kLength;
}

}  // namespace ulie::server
