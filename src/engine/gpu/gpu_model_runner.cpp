// SPDX-License-Identifier: Apache-2.0
// gpu_model_runner.cpp: one StepPlan on the GPU model, then sampling on the host (T25).

#include "engine/gpu/gpu_model_runner.h"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>

#include "kv_cache/blocks/block_table_diff.h"
#include "models/gpu/gpu_llama_model.h"
#include "ulie/status.h"

namespace ulie::engine {

Result<std::unique_ptr<GpuModelRunner>> GpuModelRunner::create(models::gpu::GpuLlamaModel& model,
                                                               const RowTable& rows,
                                                               int32_t num_blocks,
                                                               int32_t block_size) {
    const models::gpu::GpuModelLimits& lim = model.limits();
    if (num_blocks < 1 || block_size < 1 ||
        lim.num_blocks != static_cast<std::size_t>(num_blocks) ||
        lim.block_size != static_cast<std::size_t>(block_size)) {
        return Status::invalid_argument(
            "engine: the GPU model's KV pool differs from the engine's num_blocks and block_size");
    }
    return std::unique_ptr<GpuModelRunner>(new GpuModelRunner(model, rows));
}

Status GpuModelRunner::apply_diffs(std::span<const kv::BlockTableDiff> diffs) {
    return kv::apply_diffs(diffs, mirror_);
}

Result<scheduler::StepResult> GpuModelRunner::execute(const scheduler::StepPlan& plan,
                                                      const scheduler::Scheduler& scheduler,
                                                      const kv::KvManager& /*kv*/) {
    if (!plan.copies.empty()) {
        return Status::unsupported("engine: copy-on-write block copies need forked requests");
    }
    ULIE_RETURN_IF_ERROR(step_.build(plan, scheduler, *rows_, mirror_));
    if (step_.tokens() == 0) {
        return scheduler::StepResult{};
    }
    const auto vocab = static_cast<std::size_t>(model_->config().vocab_size);
    logits_.resize(step_.logit_rows() * vocab);
    ULIE_RETURN_IF_ERROR(model_->forward_paged(step_.batch(), logits_));
    return step_.sample(plan, scheduler, *rows_, logits_, vocab, sampler_);
}

}  // namespace ulie::engine
