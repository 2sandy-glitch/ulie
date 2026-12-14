// SPDX-License-Identifier: Apache-2.0
// engine/gpu/gpu_model_runner.h: GpuModelRunner, the engine's model runner on one GPU (T25). The
// host side of a step (batch, page table from the diff-built mirror, sampling) is the shared
// StepBatch, so a plan gives the GPU exactly the batch it gives the CPU; only the forward differs.
// Sampling runs on the host with the CPU sampler over the copied logits rows (the GPU sampler of
// T24 is wired in later).
#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <vector>

#include "engine/model_runner.h"
#include "engine/state_rows.h"
#include "kv_cache/blocks/block_table_diff.h"
#include "kv_cache/kv_manager.h"
#include "models/gpu/gpu_llama_model.h"
#include "sampler/sampler.h"
#include "scheduler/scheduler.h"
#include "scheduler/step_plan.h"
#include "ulie/status.h"

namespace ulie::engine {

class GpuModelRunner final : public ModelRunner {
public:
    // `model` and `rows` must outlive the runner. The model's KV pool must be the KvManager's:
    // num_blocks blocks of block_size tokens (kInvalidArgument otherwise).
    static Result<std::unique_ptr<GpuModelRunner>> create(models::gpu::GpuLlamaModel& model,
                                                          const RowTable& rows, int32_t num_blocks,
                                                          int32_t block_size);

    Status apply_diffs(std::span<const kv::BlockTableDiff> diffs) override;

    // Runs the plan: StepBatch::build, the GPU forward, StepBatch::sample. Copy-on-write copies
    // are kUnsupported (as on the CPU). Forward and sampler errors pass on.
    Result<scheduler::StepResult> execute(const scheduler::StepPlan& plan,
                                          const scheduler::Scheduler& scheduler,
                                          const kv::KvManager& kv) override;

    [[nodiscard]] const kv::PageTableMirror& mirror() const noexcept override { return mirror_; }

private:
    GpuModelRunner(models::gpu::GpuLlamaModel& model, const RowTable& rows)
        : model_(&model), rows_(&rows) {}

    models::gpu::GpuLlamaModel* model_;
    const RowTable* rows_;
    kv::PageTableMirror mirror_;
    sampler::Sampler sampler_;
    StepBatch step_;
    std::vector<float> logits_;
};

}  // namespace ulie::engine
