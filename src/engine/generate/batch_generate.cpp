// SPDX-License-Identifier: Apache-2.0
// batch_generate.cpp: many prompts through the paged CPU forward, one flattened batch per step.

#include "engine/generate/batch_generate.h"

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

#include "backends/cpu/attention/paged_kv.h"
#include "kv_cache/kv_manager.h"
#include "models/cpu/llama_cpu_model.h"
#include "ulie/status.h"

namespace ulie::engine {

namespace {

struct SeqState {
    std::size_t fed = 0;  // tokens already in the KV cache
    bool admitted = false;
    bool done = false;
};

Status check_options(std::span<const std::vector<int32_t>> prompts, const BatchGreedyOptions& o) {
    if (prompts.empty()) {
        return Status::invalid_argument("batch generate: no prompts");
    }
    for (const auto& p : prompts) {
        if (p.empty()) {
            return Status::invalid_argument("batch generate: a prompt has no tokens");
        }
    }
    if (o.max_new_tokens == 0 || o.block_size == 0 ||
        o.block_size > static_cast<std::size_t>(kv::kMaxBlockSize)) {
        return Status::invalid_argument(
            "batch generate: max_new_tokens and block_size must be "
            "at least 1 (block_size at most kMaxBlockSize)");
    }
    if (!o.order.empty()) {
        std::vector<std::size_t> sorted = o.order;
        std::ranges::sort(sorted);
        for (std::size_t i = 0; i < sorted.size(); ++i) {
            if (sorted.size() != prompts.size() || sorted[i] != i) {
                return Status::invalid_argument("batch generate: order is not a permutation");
            }
        }
    }
    return {};
}

}  // namespace

Result<BatchResult> greedy_generate_batch(const models::cpu::LlamaCpuModel& model,
                                          std::span<const std::vector<int32_t>> prompts,
                                          const BatchGreedyOptions& options,
                                          const BatchTokenFn& on_token) {
    ULIE_RETURN_IF_ERROR(check_options(prompts, options));
    const std::size_t n = prompts.size();
    const std::size_t bs = options.block_size;
    std::vector<std::size_t> order = options.order;
    if (order.empty()) {
        for (std::size_t i = 0; i < n; ++i) {
            order.push_back(i);
        }
    }
    // Enough blocks for every sequence at full length: this schedule never preempts.
    std::size_t blocks = 0;
    for (const auto& p : prompts) {
        blocks += (p.size() + options.max_new_tokens - 1 + bs - 1) / bs;
    }
    if (blocks > static_cast<std::size_t>(kv::kMaxBlocks)) {
        return Status::invalid_argument("batch generate: too many KV blocks");
    }
    ULIE_ASSIGN_OR_RETURN(kv::KvManager kv,
                          kv::KvManager::create({.num_blocks = static_cast<int32_t>(blocks),
                                                 .block_size = static_cast<int32_t>(bs)}));
    ULIE_ASSIGN_OR_RETURN(ulie::cpu::CpuPagedKvCache cache, model.new_paged_cache(blocks, bs));
    const auto vocab = static_cast<std::size_t>(model.config().vocab_size);
    const auto argmax = model.kernels().argmax;

    BatchResult result;
    result.tokens.resize(n);
    std::vector<SeqState> state(n);
    std::size_t next_admit = 0;
    std::size_t finished = 0;
    // Per step: the batch, and which sequence each page-table row and logits row belongs to.
    std::vector<int32_t> ids;
    std::vector<int32_t> positions;
    std::vector<int32_t> token_seq;
    std::vector<int32_t> logit_tokens;
    std::vector<kv::RequestId> rows;
    std::vector<std::size_t> logit_seq;
    std::vector<float> logits;

    while (finished < n) {
        const std::size_t admit = options.admit_per_step == 0 ? n : options.admit_per_step;
        for (std::size_t a = 0; a < admit && next_admit < n; ++a) {
            state[order[next_admit++]].admitted = true;
        }
        ids.clear();
        positions.clear();
        token_seq.clear();
        logit_tokens.clear();
        rows.clear();
        logit_seq.clear();
        const std::size_t budget =
            options.max_step_tokens == 0 ? SIZE_MAX : options.max_step_tokens;
        // Two passes in admission order: decode tokens first, then prefill chunks.
        for (const bool decode_pass : {true, false}) {
            for (const std::size_t s : order) {
                SeqState& st = state[s];
                const std::vector<int32_t>& prompt = prompts[s];
                const bool decoding = st.fed >= prompt.size();
                if (!st.admitted || st.done || decoding != decode_pass || ids.size() >= budget) {
                    continue;
                }
                std::size_t take = decoding ? 1 : prompt.size() - st.fed;
                if (!decoding && options.max_prefill_chunk != 0) {
                    take = std::min(take, options.max_prefill_chunk);
                }
                take = std::min(take, budget - ids.size());
                ULIE_ASSIGN_OR_RETURN(const auto copies,
                                      kv.allocate_slots(s, static_cast<int64_t>(take)));
                if (!copies.empty()) {
                    return Status::internal("batch generate: unexpected copy-on-write");
                }
                const auto row = static_cast<int32_t>(rows.size());
                rows.push_back(s);
                for (std::size_t i = 0; i < take; ++i) {
                    const std::size_t pos = st.fed + i;
                    ids.push_back(decoding ? result.tokens[s].back() : prompt[pos]);
                    positions.push_back(static_cast<int32_t>(pos));
                    token_seq.push_back(row);
                }
                st.fed += take;
                if (st.fed >= prompt.size()) {  // the last prompt token or a decode token
                    logit_tokens.push_back(static_cast<int32_t>(ids.size() - 1));
                    logit_seq.push_back(s);
                }
            }
        }
        ULIE_ASSIGN_OR_RETURN(const kv::CsrPageTable pages, kv.export_csr(rows));
        logits.resize(logit_tokens.size() * vocab);
        const models::cpu::PagedBatch batch{.token_ids = ids,
                                            .positions = positions,
                                            .token_seq = token_seq,
                                            .indptr = pages.indptr,
                                            .indices = pages.indices,
                                            .logit_tokens = logit_tokens};
        const auto start = std::chrono::steady_clock::now();
        ULIE_RETURN_IF_ERROR(model.forward_paged(batch, cache, logits));
        result.seconds +=
            std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
        ++result.forwards;
        result.tokens_processed += ids.size();

        for (std::size_t r = 0; r < logit_seq.size(); ++r) {
            const std::size_t s = logit_seq[r];
            const std::span<const float> row(logits.data() + (r * vocab), vocab);
            const auto token = static_cast<int32_t>(argmax(row.data(), vocab));
            result.tokens[s].push_back(token);
            if (on_token) {
                ULIE_RETURN_IF_ERROR(on_token(BatchToken{
                    .seq = s, .step = result.tokens[s].size() - 1, .token = token, .logits = row}));
            }
            if (result.tokens[s].size() == options.max_new_tokens) {
                state[s].done = true;
                ++finished;
                ULIE_RETURN_IF_ERROR(kv.free(s));
            }
        }
    }
    return result;
}

}  // namespace ulie::engine
