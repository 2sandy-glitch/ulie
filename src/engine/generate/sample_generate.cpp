// SPDX-License-Identifier: Apache-2.0
// sample_generate.cpp: prefill plus sampled decode on the CPU reference model.

#include "engine/generate/sample_generate.h"

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

#include "engine/sequence_runner.h"
#include "models/cpu/llama_cpu_model.h"
#include "sampler/philox.h"
#include "sampler/sampler.h"
#include "sampler/sampling_params.h"
#include "sampler/stop_checker.h"
#include "ulie/status.h"

namespace ulie::engine {

namespace {

double seconds_since(std::chrono::steady_clock::time_point start) {
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
}

}  // namespace

Result<SampleResult> sample_generate(const models::cpu::LlamaCpuModel& model,
                                     std::span<const int32_t> prompt,
                                     const sampler::SamplingParams& params, uint64_t seed,
                                     sampler::StopChecker& stop, const SampleStepFn& on_step,
                                     const SampleOptions& options) {
    if (prompt.empty()) {
        return Status::invalid_argument("generate: the prompt has no tokens");
    }
    const int64_t vocab = model.config().vocab_size;
    ULIE_RETURN_IF_ERROR(sampler::validate(params, vocab));
    const auto max_tokens = static_cast<std::size_t>(params.max_tokens);
    // The last new token is never fed back, so the cache needs prompt + max_tokens - 1 rows.
    ULIE_ASSIGN_OR_RETURN(SequenceRunner runner,
                          SequenceRunner::create(model, options.kv_cache, options.block_size,
                                                 prompt.size() + max_tokens - 1));
    std::vector<float> logits(static_cast<std::size_t>(vocab));
    sampler::Sampler sampler;
    SampleResult result;
    result.tokens.reserve(max_tokens);

    auto start = std::chrono::steady_clock::now();
    ULIE_RETURN_IF_ERROR(runner.forward(prompt, logits, nullptr));
    result.prefill_seconds = seconds_since(start);
    for (std::size_t step = 0;; ++step) {
        const sampler::DrawKey key{.seed = seed, .stream = 0, .position = prompt.size() + step};
        ULIE_ASSIGN_OR_RETURN(const int32_t token, sampler.sample(logits, params, key));
        result.tokens.push_back(token);
        const bool emit = stop.accept_token(token);
        if (on_step) {
            ULIE_RETURN_IF_ERROR(
                on_step(SampleStep{.step = step, .token = token, .emit = emit, .logits = logits}));
        }
        if (stop.finished() || result.tokens.size() >= max_tokens) {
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
