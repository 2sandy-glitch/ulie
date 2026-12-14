// SPDX-License-Identifier: Apache-2.0
// greedy_generate.cpp: prefill plus arg-max decode on the CPU reference model.

#include "engine/generate/greedy_generate.h"

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

#include "engine/sequence_runner.h"
#include "models/cpu/llama_cpu_model.h"
#include "ulie/status.h"

namespace ulie::engine {

namespace {

double seconds_since(std::chrono::steady_clock::time_point start) {
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
}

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
    ULIE_ASSIGN_OR_RETURN(SequenceRunner runner,
                          SequenceRunner::create(model, options.kv_cache, options.block_size,
                                                 prompt.size() + options.max_new_tokens - 1));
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
