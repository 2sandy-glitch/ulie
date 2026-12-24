// SPDX-License-Identifier: Apache-2.0
// sampler/token_logprobs.h: log-probabilities of one sampled token and of the best tokens of its
// row (FR-D10, ST4).
//
// They describe the model, not the sampler: the natural-log softmax of the raw FP32 logits, before
// the token mask, logit bias, penalties, temperature, top-k, top-p and min-p. So the values of a
// step do not depend on the request's sampling settings, and a token that a filter removed still
// shows its real probability.
#pragma once

#include <cstdint>
#include <span>
#include <vector>

namespace ulie::sampler {

struct TokenLogprob {
    int32_t id = 0;
    double logprob = 0.0;

    friend bool operator==(const TokenLogprob&, const TokenLogprob&) = default;
};

struct TokenLogprobs {
    double logprob = 0.0;           // of the sampled token
    std::vector<TokenLogprob> top;  // the best tokens, highest first, ties to the lower id
};

// `logits` is one finite row, `token` an id in it. `top_n` tokens are listed (0: none), at most the
// whole row. Computed in double with the largest logit subtracted first.
[[nodiscard]] TokenLogprobs token_logprobs(std::span<const float> logits, int32_t token,
                                           int32_t top_n);

}  // namespace ulie::sampler
