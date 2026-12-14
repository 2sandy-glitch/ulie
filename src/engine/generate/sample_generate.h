// SPDX-License-Identifier: Apache-2.0
// engine/generate/sample_generate.h: one sequence on the CPU reference model with the full sampler
// (T16): one prefill, then one forward per new token; tokens come from sampler::Sampler and the
// stop rules from sampler::StopChecker. The single-sequence path behind `ulie generate`; the engine
// loop (T15) calls the same sampler for batches.
#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <span>
#include <vector>

#include "engine/sequence_runner.h"
#include "models/cpu/llama_cpu_model.h"
#include "sampler/sampling_params.h"
#include "sampler/stop_checker.h"
#include "ulie/status.h"

namespace ulie::engine {

// One generated token. emit is false for a stop id (EOS or stop_token_ids), whose text is not part
// of the output. logits are the raw scores it was picked from ([vocab]); valid only during the
// callback. step 0 is the prefill.
struct SampleStep {
    std::size_t step = 0;
    int32_t token = 0;
    bool emit = true;
    std::span<const float> logits;
};

// Called once per token, after stop.accept_token(); a text consumer decodes the token and passes
// it to stop.add_text() here. A non-OK status stops generation and is returned.
using SampleStepFn = std::function<Status(const SampleStep&)>;

// KV cache for sample_generate; the tokens are the same on either (T14).
struct SampleOptions {
    KvCacheKind kv_cache = KvCacheKind::kPaged;
    std::size_t block_size = 16;  // tokens per KV block (paged only), >= 1
};

struct SampleResult {
    std::vector<int32_t> tokens;  // generated ids (a final stop id included), without the prompt
    double prefill_seconds = 0.0;
    double decode_seconds = 0.0;  // all forwards after the prefill
    std::size_t decode_forwards = 0;
};

// Prefill `prompt`, then sample until `stop` is finished (stop id, stop string, max_tokens).
// The draw for the token at sequence position p uses DrawKey{seed, stream 0, p}, so the same seed
// gives the same tokens. `stop` must be built from the same params. kInvalidArgument for an empty
// prompt or params that fail sampler::validate; sampler and forward errors are passed on.
Result<SampleResult> sample_generate(const models::cpu::LlamaCpuModel& model,
                                     std::span<const int32_t> prompt,
                                     const sampler::SamplingParams& params, uint64_t seed,
                                     sampler::StopChecker& stop, const SampleStepFn& on_step = {},
                                     const SampleOptions& options = {});

}  // namespace ulie::engine
