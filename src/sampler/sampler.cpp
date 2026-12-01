// SPDX-License-Identifier: Apache-2.0
// sampler.cpp: the sampling chain for one sequence on the CPU.

#include "sampler/sampler.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <span>
#include <string>

#include "sampler/logit_filters.h"
#include "sampler/philox.h"
#include "sampler/sampling_params.h"
#include "ulie/status.h"

namespace ulie::sampler {

namespace {

// The first non-finite logit, as an error that names it; OK when all are finite.
Status check_finite(std::span<const float> logits, uint64_t position) {
    const auto bad = std::ranges::find_if(logits, [](float x) { return !std::isfinite(x); });
    if (bad == logits.end()) {
        return {};
    }
    const auto id = std::distance(logits.begin(), bad);
    return Status::invalid_argument("sampler: the logits hold " +
                                    std::string(std::isnan(*bad) ? "NaN" : "an infinite value") +
                                    " at token id " + std::to_string(id) + " (position " +
                                    std::to_string(position) + "); this request is stopped");
}

}  // namespace

Result<int32_t> Sampler::sample(std::span<const float> logits, const SamplingParams& params,
                                const DrawKey& key, std::span<const uint8_t> allowed) {
    if (logits.empty()) {
        return Status::invalid_argument("sampler: empty logits");
    }
    if (!allowed.empty() && allowed.size() != logits.size()) {
        return Status::invalid_argument("sampler: the token mask has " +
                                        std::to_string(allowed.size()) + " entries for " +
                                        std::to_string(logits.size()) + " logits");
    }
    ULIE_RETURN_IF_ERROR(check_finite(logits, key.position));

    // 1. Mask and logit bias.
    work_.assign(logits.begin(), logits.end());
    for (const auto& [id, bias] : params.logit_bias) {
        work_[static_cast<std::size_t>(id)] += bias;
    }
    candidates_.clear();
    for (std::size_t i = 0; i < work_.size(); ++i) {
        if (allowed.empty() || allowed[i] != 0) {
            candidates_.push_back({.id = static_cast<int32_t>(i), .logit = work_[i]});
        }
    }
    if (candidates_.empty()) {
        return Status::invalid_argument("sampler: the token mask allows no token");
    }
    // 2. Penalties (presence, frequency, repetition) go here in v0.2 (FR-D09).

    // 3. Greedy, or temperature -> top-k -> top-p -> min-p -> draw.
    if (is_greedy(params)) {
        return std::ranges::min(candidates_, ranks_before).id;
    }
    apply_temperature(candidates_, params.temperature);
    apply_top_k(candidates_, params.top_k);
    apply_top_p(candidates_, params.top_p);
    apply_min_p(candidates_, params.min_p);
    return candidates_[draw_index(candidates_, uniform_double(key))].id;
}

}  // namespace ulie::sampler
