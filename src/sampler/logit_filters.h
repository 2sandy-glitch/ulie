// SPDX-License-Identifier: Apache-2.0
// sampler/logit_filters.h: the steps of the sampling chain on a candidate list (FR-D02, FR-D03).
#pragma once

#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

// The chain runs on FP32 logits in one fixed order (FR-D03), the same on every backend:
//   mask and logit bias -> penalties (v0.2) -> temperature -> top-k -> top-p -> min-p -> draw.
// Each step takes and returns the surviving candidates in ascending id order, so the draw always
// walks the survivors from the lowest id up. Probabilities are computed in double, with the
// largest logit subtracted first.

namespace ulie::sampler {

struct Candidate {
    int32_t id = 0;
    float logit = 0.0F;
};

// The rank order: higher logit first, lower id on ties (the greedy tie rule).
[[nodiscard]] bool ranks_before(const Candidate& a, const Candidate& b) noexcept;

// logit /= temperature (temperature > 0).
void apply_temperature(std::vector<Candidate>& c, float temperature);

// Keeps exactly the k best by rank order (ties at the boundary go to the lower id). k <= 0 or
// k >= size: no change.
void apply_top_k(std::vector<Candidate>& c, int32_t k);

// Keeps the smallest rank-order prefix whose probability reaches top_p, at least one token.
// top_p >= 1: no change.
void apply_top_p(std::vector<Candidate>& c, float top_p);

// Keeps tokens with probability >= min_p * the largest probability, that is
// logit >= max_logit + log(min_p). min_p <= 0: no change.
void apply_min_p(std::vector<Candidate>& c, float min_p);

// Inverse-CDF draw: the first candidate (ascending id) whose cumulative softmax probability
// exceeds u * total. u in [0, 1). c must not be empty.
[[nodiscard]] std::size_t draw_index(std::span<const Candidate> c, double u);

}  // namespace ulie::sampler
