// SPDX-License-Identifier: Apache-2.0
// greedy_generate.cpp: prefill plus arg-max decode on the CPU reference model.

#include "engine/greedy_generate.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <numeric>
#include <span>
#include <utility>
#include <vector>

#include "backends/cpu/paged_kv.h"
#include "kv_cache/kv_manager.h"
#include "models/cpu/contiguous_kv_cache.h"
#include "models/cpu/llama_cpu_model.h"
#include "ulie/status.h"

namespace ulie::engine {

namespace {

double seconds_since(std::chrono::steady_clock::time_point start) {
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
}

// Runs the model over `ids` (the next positions of one sequence) on either cache and writes the
// last token's logits. The paged runner owns a one-request KvManager and the paged storage.
class SequenceRunner {
public:
    static Result<SequenceRunner> create(const models::cpu::LlamaCpuModel& model,
                                         const GreedyOptions& options, std::size_t capacity) {
        SequenceRunner r(model, options.kv_cache);
        if (options.kv_cache == KvCacheKind::kContiguous) {
            r.cache_ = model.new_cache(capacity);
            return r;
        }
        const std::size_t bs = options.block_size;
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

    Status forward(std::span<const int32_t> ids, std::span<float> logits,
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
        return {};
    }

private:
    SequenceRunner(const models::cpu::LlamaCpuModel& model, KvCacheKind kind)
        : model_(&model), kind_(kind) {}

    const models::cpu::LlamaCpuModel* model_;
    KvCacheKind kind_;
    models::cpu::ContiguousKvCache cache_{0, 0, 0, 0};
    std::unique_ptr<kv::KvManager> kv_;
    std::unique_ptr<ulie::cpu::CpuPagedKvCache> paged_;
    std::vector<int32_t> positions_;
    std::vector<int32_t> token_seq_;
    std::size_t length_ = 0;
};

}  // namespace

Result<GreedyResult> greedy_generate(const models::cpu::LlamaCpuModel& model,
                                     std::span<const int32_t> prompt, const GreedyOptions& options,
                                     const GreedyStepFn& on_step) {
    if (prompt.empty()) {
        return Status::invalid_argument("generate: the prompt has no tokens");
    }
    if (options.max_new_tokens == 0) {
        return Status::invalid_argument("generate: max_new_tokens must be at least 1");
    }
    if (options.block_size == 0) {
        return Status::invalid_argument("generate: block_size must be at least 1");
    }
    const auto vocab = static_cast<std::size_t>(model.config().vocab_size);
    // The last new token is never fed back, so the cache needs prompt + max_new_tokens - 1 rows.
    ULIE_ASSIGN_OR_RETURN(
        SequenceRunner runner,
        SequenceRunner::create(model, options, prompt.size() + options.max_new_tokens - 1));
    std::vector<float> logits(vocab);
    GreedyResult result;
    result.tokens.reserve(options.max_new_tokens);

    auto start = std::chrono::steady_clock::now();
    ULIE_RETURN_IF_ERROR(runner.forward(prompt, logits, options.prefill_trace));
    result.prefill_seconds = seconds_since(start);
    for (std::size_t step = 0;; ++step) {
        const auto token = static_cast<int32_t>(model.kernels().argmax(logits.data(), vocab));
        result.tokens.push_back(token);
        if (on_step) {
            ULIE_RETURN_IF_ERROR(
                on_step(GreedyStep{.step = step, .token = token, .logits = logits}));
        }
        if (std::ranges::find(options.stop_ids, static_cast<int64_t>(token)) !=
            options.stop_ids.end()) {
            result.stopped = true;
            break;
        }
        if (result.tokens.size() == options.max_new_tokens) {
            break;
        }
        start = std::chrono::steady_clock::now();
        ULIE_RETURN_IF_ERROR(runner.forward(std::span<const int32_t>(&token, 1), logits, nullptr));
        result.decode_seconds += seconds_since(start);
        ++result.decode_forwards;
    }
    return result;
}

}  // namespace ulie::engine
