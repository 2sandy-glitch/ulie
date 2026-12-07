// SPDX-License-Identifier: Apache-2.0
// engine/model_runner.h: CpuModelRunner, the scheduler::Executor that runs one StepPlan on the
// paged CPU model and samples (T15).
//
// Per step: map batch slot -> state row (idx_mapping), flatten every item's tokens into one
// PagedBatch (positions, token -> slot), build the page table from the runner's own mirror, run
// forward_paged once, and sample one token for each item whose chunk reached the end of its
// known tokens. The mirror is changed only by the KvManager's staged diffs (D28): the engine
// hands them over once per step with apply_diffs(), the way a GPU runner patches its device page
// table instead of re-uploading every table. The draw for a token at sequence position p uses
// DrawKey{seed, stream 0, p}, as sample_generate does, so a request gets the same tokens alone or
// batched (with a row-invariant GEMM).
#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <vector>

#include "backends/cpu/paged_kv.h"
#include "engine/state_rows.h"
#include "kv_cache/block_table_diff.h"
#include "kv_cache/kv_manager.h"
#include "models/cpu/llama_cpu_model.h"
#include "sampler/sampler.h"
#include "scheduler/executor.h"
#include "scheduler/scheduler.h"
#include "scheduler/step_plan.h"
#include "ulie/status.h"

namespace ulie::engine {

class CpuModelRunner final : public scheduler::Executor {
public:
    // `model` and `rows` must outlive the runner. The paged storage holds num_blocks blocks of
    // block_size tokens, the same pool the KvManager hands out.
    static Result<std::unique_ptr<CpuModelRunner>> create(const models::cpu::LlamaCpuModel& model,
                                                          const RowTable& rows, int32_t num_blocks,
                                                          int32_t block_size);

    // Applies the KvManager's staged diffs to the mirror, oldest first (kv::apply_diffs).
    Status apply_diffs(std::span<const kv::BlockTableDiff> diffs);

    // Runs the plan. Every item's request must be running in `scheduler`, hold a state row and
    // have its table in the mirror (apply_diffs after schedule()). Copy-on-write copies are
    // kUnsupported until requests are forked (n > 1, T31). Forward and sampler errors pass on.
    Result<scheduler::StepResult> execute(const scheduler::StepPlan& plan,
                                          const scheduler::Scheduler& scheduler,
                                          const kv::KvManager& kv) override;

    // The page-table mirror built from diffs only. Tests compare it with KvManager::snapshot().
    [[nodiscard]] const kv::PageTableMirror& mirror() const noexcept { return mirror_; }

    // Batch slot -> state row of the last executed step.
    [[nodiscard]] std::span<const int32_t> slot_rows() const noexcept { return slot_rows_; }

    // Tokens run through the model by the last step (prefill chunks plus decode tokens).
    [[nodiscard]] std::size_t last_step_tokens() const noexcept { return ids_.size(); }

private:
    CpuModelRunner(const models::cpu::LlamaCpuModel& model, const RowTable& rows,
                   ulie::cpu::CpuPagedKvCache cache)
        : model_(&model), rows_(&rows), cache_(std::move(cache)) {}

    const models::cpu::LlamaCpuModel* model_;
    const RowTable* rows_;
    ulie::cpu::CpuPagedKvCache cache_;
    kv::PageTableMirror mirror_;
    sampler::Sampler sampler_;
    // Step buffers, reused so a step does not allocate once they have grown.
    std::vector<int32_t> ids_;
    std::vector<int32_t> positions_;
    std::vector<int32_t> token_seq_;
    std::vector<int32_t> indptr_;
    std::vector<int32_t> indices_;
    std::vector<int32_t> logit_tokens_;
    std::vector<int32_t> logit_slots_;
    std::vector<int32_t> slot_rows_;
    std::vector<float> logits_;
};

}  // namespace ulie::engine
