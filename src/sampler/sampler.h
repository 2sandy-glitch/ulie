// SPDX-License-Identifier: Apache-2.0
// sampler/sampler.h: picks the next token of one sequence from its FP32 logits.
#pragma once

#include <cstdint>
#include <span>
#include <vector>

#include "sampler/logit_filters.h"
#include "sampler/philox.h"
#include "sampler/sampling_params.h"
#include "ulie/status.h"

namespace ulie::sampler {

// The CPU sampler. Stateless between calls apart from scratch buffers, so one Sampler may serve
// many requests in any order: the token depends only on the logits, the params and the DrawKey.
// Not thread-safe (the scratch buffers); use one per thread.
class Sampler {
public:
    // Picks a token from `logits` ([vocab], FP32) in the FR-D03 order:
    //   1. `allowed` mask (FR-D12; empty = every token allowed, else one byte per token, non-zero
    //      = allowed) and params.logit_bias,
    //   2. penalties (not yet: v0.2),
    //   3. greedy arg-max if is_greedy(params) (ties to the lowest id), else temperature,
    //      top-k, top-p, min-p and a draw with uniform_double(key).
    // `params` must have passed validate() for this vocabulary.
    // Errors (they end only this request): kInvalidArgument for a NaN or infinite logit (named by
    // token id and position), for a mask of the wrong size, or for a mask that allows no token.
    [[nodiscard]] Result<int32_t> sample(std::span<const float> logits,
                                         const SamplingParams& params, const DrawKey& key,
                                         std::span<const uint8_t> allowed = {});

private:
    std::vector<float> work_;  // logits plus bias
    std::vector<Candidate> candidates_;
};

}  // namespace ulie::sampler
