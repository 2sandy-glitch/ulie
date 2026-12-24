// SPDX-License-Identifier: Apache-2.0
// model_runner.cpp: one StepPlan on the paged CPU model, then sampling (T15).

#include "engine/model_runner.h"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <string>
#include <utility>
#include <vector>

#include "backends/cpu/attention/paged_kv.h"
#include "kv_cache/blocks/block_table_diff.h"
#include "models/cpu/llama_cpu_model.h"
#include "sampler/philox.h"
#include "sampler/token_logprobs.h"
#include "scheduler/request.h"
#include "ulie/status.h"

namespace ulie::engine {

Result<std::unique_ptr<CpuModelRunner>> CpuModelRunner::create(
    const models::cpu::LlamaCpuModel& model, const RowTable& rows, int32_t num_blocks,
    int32_t block_size) {
    if (num_blocks < 1 || block_size < 1) {
        return Status::invalid_argument("engine: num_blocks and block_size must be at least 1");
    }
    ULIE_ASSIGN_OR_RETURN(ulie::cpu::CpuPagedKvCache cache,
                          model.new_paged_cache(static_cast<std::size_t>(num_blocks),
                                                static_cast<std::size_t>(block_size)));
    return std::unique_ptr<CpuModelRunner>(new CpuModelRunner(model, rows, std::move(cache)));
}

Status CpuModelRunner::apply_diffs(std::span<const kv::BlockTableDiff> diffs) {
    return kv::apply_diffs(diffs, mirror_);
}

Status StepBatch::build(const scheduler::StepPlan& plan, const scheduler::Scheduler& scheduler,
                        const RowTable& rows, const kv::PageTableMirror& mirror) {
    ids_.clear();
    positions_.clear();
    token_seq_.clear();
    indptr_.assign(1, 0);
    indices_.clear();
    logit_tokens_.clear();
    logit_slots_.clear();
    slot_rows_.clear();

    for (std::size_t slot = 0; slot < plan.items.size(); ++slot) {
        const scheduler::ScheduledItem& item = plan.items[slot];
        const scheduler::Request* req = scheduler.find(item.id);
        const int32_t row = rows.find(item.id);
        const auto table = mirror.find(item.id);
        if (req == nullptr || row < 0 || table == mirror.end()) {
            return Status::internal("engine: request " + std::to_string(item.id) +
                                    " in the plan has no scheduler entry, state row or page table");
        }
        slot_rows_.push_back(row);
        indices_.insert(indices_.end(), table->second.begin(), table->second.end());
        indptr_.push_back(static_cast<int32_t>(indices_.size()));
        const int64_t end = item.num_computed + item.num_tokens;
        for (int64_t p = item.num_computed; p < end; ++p) {
            ids_.push_back(req->token_at(p));
            positions_.push_back(static_cast<int32_t>(p));
            token_seq_.push_back(static_cast<int32_t>(slot));
        }
        if (end == req->num_tokens()) {  // the chunk reached the end: sample the next token
            logit_tokens_.push_back(static_cast<int32_t>(ids_.size() - 1));
            logit_slots_.push_back(static_cast<int32_t>(slot));
        }
    }
    return {};
}

models::cpu::PagedBatch StepBatch::batch() const noexcept {
    return models::cpu::PagedBatch{.token_ids = ids_,
                                   .positions = positions_,
                                   .token_seq = token_seq_,
                                   .indptr = indptr_,
                                   .indices = indices_,
                                   .logit_tokens = logit_tokens_};
}

Result<scheduler::StepResult> StepBatch::sample(const scheduler::StepPlan& plan,
                                                const scheduler::Scheduler& scheduler,
                                                const RowTable& rows, std::span<const float> logits,
                                                std::size_t vocab,
                                                sampler::Sampler& sampler) const {
    scheduler::StepResult result;
    result.sampled.reserve(logit_slots_.size());
    for (std::size_t r = 0; r < logit_slots_.size(); ++r) {
        const auto slot = static_cast<std::size_t>(logit_slots_[r]);
        const scheduler::ScheduledItem& item = plan.items[slot];
        const scheduler::Request* req = scheduler.find(item.id);
        const std::span<const float> row = logits.subspan(r * vocab, vocab);
        const auto sample_one = [&](RequestId id, int32_t state_row) -> Status {
            const RowState& state = rows.at(state_row);
            const sampler::DrawKey key{.seed = state.seed,
                                       .stream = 0,
                                       .position = static_cast<uint64_t>(req->num_tokens())};
            ULIE_ASSIGN_OR_RETURN(const int32_t token, sampler.sample(row, state.params, key));
            result.sampled.emplace_back(id, token);
            if (state.params.logprobs.has_value()) {
                result.logprobs.resize(result.sampled.size());
                result.logprobs.back() =
                    sampler::token_logprobs(row, token, *state.params.logprobs);
            }
            return {};
        };
        ULIE_RETURN_IF_ERROR(sample_one(item.id, slot_rows_[slot]));
        for (const RequestId choice : req->choices) {
            const int32_t choice_row = rows.find(choice);
            if (choice_row < 0) {
                return Status::internal("engine: choice " + std::to_string(choice) +
                                        " holds no state row");
            }
            ULIE_RETURN_IF_ERROR(sample_one(choice, choice_row));
        }
    }
    if (!result.logprobs.empty()) {
        result.logprobs.resize(result.sampled.size());
    }
    return result;
}

Result<scheduler::StepResult> CpuModelRunner::execute(const scheduler::StepPlan& plan,
                                                      const scheduler::Scheduler& scheduler,
                                                      const kv::KvManager& /*kv*/) {
    for (const kv::BlockCopy& c : plan.copies) {
        ULIE_RETURN_IF_ERROR(cache_.copy_block(c.src, c.dst));
    }
    ULIE_RETURN_IF_ERROR(step_.build(plan, scheduler, *rows_, mirror_));
    if (step_.tokens() == 0) {
        return scheduler::StepResult{};
    }
    const auto vocab = static_cast<std::size_t>(model_->config().vocab_size);
    logits_.resize(step_.logit_rows() * vocab);
    ULIE_RETURN_IF_ERROR(model_->forward_paged(step_.batch(), cache_, logits_));
    return step_.sample(plan, scheduler, *rows_, logits_, vocab, sampler_);
}

}  // namespace ulie::engine
