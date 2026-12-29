// SPDX-License-Identifier: Apache-2.0
// tools/quality/divergence.h: how far one next-token distribution is from another (T50). A row is
// the model's output at one position: one log-probability per token of the vocabulary, in nats.
#pragma once

#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

#include "ulie/status.h"

namespace ulie::quality {

// The likely tokens of a reference row, and the rest of the vocabulary as one lump. This is what
// the reference file keeps of a row.
struct HeadRow {
    std::vector<int32_t> ids;     // ascending
    std::vector<float> logprobs;  // of ids
    float rest = 0.0F;            // log of the summed probability of every other token; -inf: none
};

// The parts of a row that need no second model.
struct RowFacts {
    int32_t top1 = 0;           // the most likely token; the lowest id on a tie, as greedy decoding
    float top2_gap = 0.0F;      // best logit minus second best
    float next_logprob = 0.0F;  // of the token that really comes next
};

// Log-probabilities of a row of logits. kInvalidArgument when a logit is not finite or the sizes
// differ.
Status log_softmax(std::span<const float> logits, std::span<float> logprobs);

// `next` must be inside the row.
RowFacts row_facts(std::span<const float> logits, std::span<const float> logprobs, int32_t next);

// The most likely tokens, taken until at most `rest_mass` of the probability is left over.
// rest_mass <= 0 keeps the whole vocabulary.
HeadRow keep_head(std::span<const float> logprobs, double rest_mass);

// KL(reference || candidate) in nats: the mean, over the tokens the reference would pick, of how
// much less likely the candidate makes them. Exact when the reference keeps every token; otherwise
// the lump counts as one token, which can only make the result smaller (the log-sum inequality).
// Exactly 0 for the same row. `candidate` holds the whole vocabulary.
double kl_divergence(const HeadRow& reference, std::span<const float> candidate);

}  // namespace ulie::quality
