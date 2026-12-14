// SPDX-License-Identifier: Apache-2.0
// engine/sequence_runner.h: runs one sequence of the CPU reference model on either KV cache, for
// the single-sequence generators (greedy_generate, sample_generate). The paged runner owns a
// one-request KvManager and the CPU backend's paged storage (T14).
#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <vector>

#include "backends/cpu/attention/paged_kv.h"
#include "kv_cache/kv_manager.h"
#include "models/cpu/contiguous_kv_cache.h"
#include "models/cpu/llama_cpu_model.h"
#include "ulie/status.h"

namespace ulie::engine {

// Which KV cache a single-sequence generator uses. Both give bit-identical tokens and logits (T14).
enum class KvCacheKind : uint8_t {
    kPaged,       // the CPU backend's paged storage through a KvManager page table (default)
    kContiguous,  // the T11 reference: one contiguous buffer per layer
};

// Runs the model over the next positions of one sequence and writes the last token's logits.
class SequenceRunner {
public:
    // capacity: the most positions the sequence will hold. kInvalidArgument for block_size == 0
    // or a block count over the KV manager's limits (paged only).
    static Result<SequenceRunner> create(const models::cpu::LlamaCpuModel& model, KvCacheKind kind,
                                         std::size_t block_size, std::size_t capacity);

    // `ids` are the next positions; `logits` gets the last one's scores ([vocab]).
    Status forward(std::span<const int32_t> ids, std::span<float> logits,
                   const models::cpu::TraceFn* trace);

private:
    SequenceRunner(const models::cpu::LlamaCpuModel& model, KvCacheKind kind);

    const models::cpu::LlamaCpuModel* model_;
    KvCacheKind kind_;
    models::cpu::ContiguousKvCache cache_{0, 0, 0, 0};
    std::unique_ptr<kv::KvManager> kv_;
    std::unique_ptr<ulie::cpu::CpuPagedKvCache> paged_;
    std::vector<int32_t> positions_;
    std::vector<int32_t> token_seq_;
    std::size_t length_ = 0;
};

}  // namespace ulie::engine
