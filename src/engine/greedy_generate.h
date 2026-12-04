// SPDX-License-Identifier: Apache-2.0
// engine/greedy_generate.h: greedy (arg-max) generation for one sequence on the CPU reference
// model: one prefill, then one forward per new token. The T11 reference path; the engine loop with
// the scheduler and paged KV (T13-T15) and the full sampler (T16) replace it for serving.
#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <span>
#include <vector>

#include "models/cpu/llama_cpu_model.h"
#include "ulie/status.h"

namespace ulie::engine {

// Which KV cache greedy_generate uses. Both give bit-identical tokens and logits (T14).
enum class KvCacheKind : uint8_t {
    kPaged,       // the CPU backend's paged storage through a KvManager page table (default)
    kContiguous,  // the T11 reference: one contiguous buffer per layer
};

struct GreedyOptions {
    std::size_t max_new_tokens = 16;
    // Ids that end generation (after the id is emitted). Empty: never stop early, the golden mode
    // (the goldens ignore EOS).
    std::vector<int64_t> stop_ids;
    // Traces the prefill step's activations (debug and golden tests); nullptr: none.
    const models::cpu::TraceFn* prefill_trace = nullptr;
    KvCacheKind kv_cache = KvCacheKind::kPaged;
    std::size_t block_size = 16;  // tokens per KV block (paged only), >= 1
};

// One generated token. logits are the scores it was picked from ([vocab]); valid only during the
// callback. step 0 is the prefill.
struct GreedyStep {
    std::size_t step = 0;
    int32_t token = 0;
    std::span<const float> logits;
};

// Called once per generated token. A non-OK status stops generation and is returned.
using GreedyStepFn = std::function<Status(const GreedyStep&)>;

struct GreedyResult {
    std::vector<int32_t> tokens;  // generated ids, without the prompt
    bool stopped = false;         // ended on a stop id before max_new_tokens
    double prefill_seconds = 0.0;
    double decode_seconds = 0.0;  // all forwards after the prefill
    std::size_t decode_forwards = 0;
};

// Prefill `prompt`, then pick arg-max tokens (the lowest id on ties, as torch.argmax) until
// max_new_tokens or a stop id. kInvalidArgument for an empty prompt, max_new_tokens == 0 or
// block_size == 0;
// forward errors are passed on.
Result<GreedyResult> greedy_generate(const models::cpu::LlamaCpuModel& model,
                                     std::span<const int32_t> prompt, const GreedyOptions& options,
                                     const GreedyStepFn& on_step = {});

}  // namespace ulie::engine
