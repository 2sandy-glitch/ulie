// SPDX-License-Identifier: Apache-2.0
// sequence_runner.cpp: one sequence on the contiguous or the paged KV cache (T14).

#include "engine/sequence_runner.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <numeric>
#include <span>
#include <utility>
#include <vector>

#include "backends/cpu/attention/paged_kv.h"
#include "kv_cache/kv_manager.h"
#include "models/cpu/llama_cpu_model.h"
#include "ulie/status.h"

namespace ulie::engine {

SequenceRunner::SequenceRunner(const models::cpu::LlamaCpuModel& model, KvCacheKind kind)
    : model_(&model), kind_(kind) {
}

Result<SequenceRunner> SequenceRunner::create(const models::cpu::LlamaCpuModel& model,
                                              KvCacheKind kind, std::size_t block_size,
                                              std::size_t capacity) {
    if (block_size == 0) {
        return Status::invalid_argument("generate: block_size must be at least 1");
    }
    SequenceRunner r(model, kind);
    if (kind == KvCacheKind::kContiguous) {
        r.cache_ = model.new_cache(capacity);
        return r;
    }
    const std::size_t bs = block_size;
    const std::size_t blocks = (capacity + bs - 1) / bs;
    if (bs > static_cast<std::size_t>(kv::kMaxBlockSize) ||
        blocks > static_cast<std::size_t>(kv::kMaxBlocks)) {
        return Status::invalid_argument("generate: block size or block count too large");
    }
    ULIE_ASSIGN_OR_RETURN(kv::KvManager kv,
                          kv::KvManager::create({.num_blocks = static_cast<int32_t>(blocks),
                                                 .block_size = static_cast<int32_t>(bs)}));
    ULIE_ASSIGN_OR_RETURN(ulie::cpu::CpuPagedKvCache paged, model.new_paged_cache(blocks, bs));
    r.kv_ = std::make_unique<kv::KvManager>(std::move(kv));
    r.paged_ = std::make_unique<ulie::cpu::CpuPagedKvCache>(std::move(paged));
    return r;
}

Status SequenceRunner::forward(std::span<const int32_t> ids, std::span<float> logits,
                               const models::cpu::TraceFn* trace) {
    if (kind_ == KvCacheKind::kContiguous) {
        return model_->forward(ids, cache_, logits, trace);
    }
    constexpr kv::RequestId kRequest = 0;
    ULIE_ASSIGN_OR_RETURN(const std::vector<kv::BlockCopy> copies,
                          kv_->allocate_slots(kRequest, static_cast<int64_t>(ids.size())));
    if (!copies.empty()) {
        return Status::internal("generate: unexpected copy-on-write");
    }
    const std::array<kv::RequestId, 1> batch = {kRequest};
    ULIE_ASSIGN_OR_RETURN(const kv::CsrPageTable pages, kv_->export_csr(batch));
    positions_.resize(ids.size());
    std::iota(positions_.begin(), positions_.end(), static_cast<int32_t>(length_));
    token_seq_.assign(ids.size(), 0);
    const std::array<int32_t, 1> last = {static_cast<int32_t>(ids.size() - 1)};
    const models::cpu::PagedBatch step{.token_ids = ids,
                                       .positions = positions_,
                                       .token_seq = token_seq_,
                                       .indptr = pages.indptr,
                                       .indices = pages.indices,
                                       .logit_tokens = last};
    ULIE_RETURN_IF_ERROR(model_->forward_paged(step, *paged_, logits, trace));
    length_ += ids.size();
    // Sliding window (T37): blocks the next query can no longer see go back to the pool.
    ULIE_RETURN_IF_ERROR(
        kv_->free_outside_window(kRequest, static_cast<int64_t>(model_->kv_free_window()))
            .status());
    return {};
}

}  // namespace ulie::engine
