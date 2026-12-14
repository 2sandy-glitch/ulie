// SPDX-License-Identifier: Apache-2.0
// engine/generate/batch_generate.h: greedy generation for many prompts at once over the paged CPU
// forward (T14): every step is one flattened batch that mixes prefill chunks and decode tokens. A
// fixed, simple schedule used to prove batch invariance and measure batch throughput; the engine
// loop with the real scheduler (T13, T15) replaces it for serving.
#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <span>
#include <vector>

#include "models/cpu/llama_cpu_model.h"
#include "ulie/status.h"

namespace ulie::engine {

struct BatchGreedyOptions {
    std::size_t max_new_tokens = 16;  // per prompt; no stop ids (the golden mode)
    std::size_t block_size = 16;      // tokens per KV block, >= 1
    // Most tokens one step may carry; 0 = no limit. Decode tokens are taken first, then prefill
    // chunks, both in admission order; a step always carries at least one token.
    std::size_t max_step_tokens = 0;
    std::size_t max_prefill_chunk = 0;  // most prompt tokens per sequence per step; 0 = all
    std::size_t admit_per_step = 0;     // sequences started per step; 0 = all in the first step
    // Admission order as indexes into the prompts (a permutation); empty = 0, 1, 2, ...
    std::vector<std::size_t> order;
};

// One generated token of prompt `seq`. logits ([vocab]) are valid only during the callback.
struct BatchToken {
    std::size_t seq = 0;
    std::size_t step = 0;  // 0 = the token after the prompt
    int32_t token = 0;
    std::span<const float> logits;
};

using BatchTokenFn = std::function<Status(const BatchToken&)>;

struct BatchResult {
    std::vector<std::vector<int32_t>> tokens;  // per prompt, in the prompts' order
    std::size_t forwards = 0;                  // batched forward steps
    std::size_t tokens_processed = 0;          // prompt + fed-back tokens over all steps
    double seconds = 0.0;                      // wall time of all forwards
};

// kInvalidArgument for no prompts, an empty prompt, max_new_tokens or block_size == 0, or an
// order that is not a permutation; model errors are passed on.
Result<BatchResult> greedy_generate_batch(const models::cpu::LlamaCpuModel& model,
                                          std::span<const std::vector<int32_t>> prompts,
                                          const BatchGreedyOptions& options,
                                          const BatchTokenFn& on_token = {});

}  // namespace ulie::engine
