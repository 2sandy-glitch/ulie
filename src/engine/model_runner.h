// SPDX-License-Identifier: Apache-2.0
// engine/model_runner.h: ModelRunner, the runner interface of the engine; StepBatch, the host
// side of a step that every runner shares (T25); CpuModelRunner, the scheduler::Executor that runs
// one StepPlan on the paged CPU model and samples (T15).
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

#include "backends/cpu/attention/paged_kv.h"
#include "engine/state_rows.h"
#include "kv_cache/blocks/block_table_diff.h"
#include "kv_cache/kv_manager.h"
#include "models/cpu/llama_cpu_model.h"
#include "sampler/sampler.h"
#include "scheduler/executor.h"
#include "scheduler/scheduler.h"
#include "scheduler/step_plan.h"
#include "ulie/status.h"

namespace ulie::engine {

// What the engine needs from a model runner (CPU here, GPU in engine/gpu/): run a plan, and keep a
// page-table mirror that only the KvManager's staged diffs change (D28).
class ModelRunner : public scheduler::Executor {
public:
    // Applies the KvManager's staged diffs to the mirror, oldest first (kv::apply_diffs).
    virtual Status apply_diffs(std::span<const kv::BlockTableDiff> diffs) = 0;

    // The page-table mirror built from diffs only. Tests compare it with KvManager::snapshot().
    [[nodiscard]] virtual const kv::PageTableMirror& mirror() const noexcept = 0;
};

// The host side of one step, the same for every runner: flattens a plan into one PagedBatch
// (positions, token -> slot, the CSR page table from the mirror) and samples one token for each
// item whose chunk reached the end of its known tokens, with DrawKey{seed, 0, position}. An item
// that ends the prompt of a request with choices (ST3) gives one token per choice from the same
// logits, each with its own row's seed and settings.
class StepBatch {
public:
    // Fills the batch from `plan`. Every item's request must be running in `scheduler`, hold a
    // state row and have its table in `mirror`, else kInternal.
    Status build(const scheduler::StepPlan& plan, const scheduler::Scheduler& scheduler,
                 const RowTable& rows, const kv::PageTableMirror& mirror);

    // The batch of the last build(); its spans point into this object.
    [[nodiscard]] models::cpu::PagedBatch batch() const noexcept;

    // Tokens in the batch, and rows of logits the forward must return.
    [[nodiscard]] std::size_t tokens() const noexcept { return ids_.size(); }

    [[nodiscard]] std::size_t logit_rows() const noexcept { return logit_tokens_.size(); }

    // Samples every logit row ([logit_rows, vocab]) for its item, with log-probabilities for the
    // requests that asked. Sampler errors pass on.
    Result<scheduler::StepResult> sample(const scheduler::StepPlan& plan,
                                         const scheduler::Scheduler& scheduler,
                                         const RowTable& rows, std::span<const float> logits,
                                         std::size_t vocab, sampler::Sampler& sampler) const;

    // Batch slot -> state row of the last build().
    [[nodiscard]] std::span<const int32_t> slot_rows() const noexcept { return slot_rows_; }

private:
    // Reused so a step does not allocate once they have grown.
    std::vector<int32_t> ids_;
    std::vector<int32_t> positions_;
    std::vector<int32_t> token_seq_;
    std::vector<int32_t> indptr_;
    std::vector<int32_t> indices_;
    std::vector<int32_t> logit_tokens_;
    std::vector<int32_t> logit_slots_;
    std::vector<int32_t> slot_rows_;
};

class CpuModelRunner final : public ModelRunner {
public:
    // `model` and `rows` must outlive the runner. The paged storage holds num_blocks blocks of
    // block_size tokens, the same pool the KvManager hands out.
    static Result<std::unique_ptr<CpuModelRunner>> create(const models::cpu::LlamaCpuModel& model,
                                                          const RowTable& rows, int32_t num_blocks,
                                                          int32_t block_size);

    Status apply_diffs(std::span<const kv::BlockTableDiff> diffs) override;

    // Runs the plan's copy-on-write copies in order, then StepBatch::build, forward_paged and
    // StepBatch::sample. Forward and sampler errors pass on.
    Result<scheduler::StepResult> execute(const scheduler::StepPlan& plan,
                                          const scheduler::Scheduler& scheduler,
                                          const kv::KvManager& kv) override;

    [[nodiscard]] const kv::PageTableMirror& mirror() const noexcept override { return mirror_; }

    // Batch slot -> state row of the last executed step.
    [[nodiscard]] std::span<const int32_t> slot_rows() const noexcept { return step_.slot_rows(); }

    // Tokens run through the model by the last step (prefill chunks plus decode tokens).
    [[nodiscard]] std::size_t last_step_tokens() const noexcept { return step_.tokens(); }

private:
    CpuModelRunner(const models::cpu::LlamaCpuModel& model, const RowTable& rows,
                   ulie::cpu::CpuPagedKvCache cache)
        : model_(&model), rows_(&rows), cache_(std::move(cache)) {}

    const models::cpu::LlamaCpuModel* model_;
    const RowTable* rows_;
    ulie::cpu::CpuPagedKvCache cache_;
    kv::PageTableMirror mirror_;
    sampler::Sampler sampler_;
    StepBatch step_;
    std::vector<float> logits_;
};

}  // namespace ulie::engine
