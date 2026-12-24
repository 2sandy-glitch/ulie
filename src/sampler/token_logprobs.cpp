// SPDX-License-Identifier: Apache-2.0
// token_logprobs.cpp: log-softmax of the sampled token and the best tokens of one row.

#include "sampler/token_logprobs.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

#include "sampler/logit_filters.h"
#include "ulie/check.h"

namespace ulie::sampler {

TokenLogprobs token_logprobs(std::span<const float> logits, int32_t token, int32_t top_n) {
    ULIE_CHECK(token >= 0 && static_cast<std::size_t>(token) < logits.size(),
               "token_logprobs: token outside the row");
    const auto top = static_cast<double>(*std::ranges::max_element(logits));
    double sum = 0.0;
    for (const float x : logits) {
        sum += std::exp(static_cast<double>(x) - top);
    }
    const double log_sum = std::log(sum);
    const auto logprob = [&](float x) {
        return static_cast<double>(x) - top - log_sum;
    };

    TokenLogprobs out;
    out.logprob = logprob(logits[static_cast<std::size_t>(token)]);
    const std::size_t n =
        std::min(logits.size(), static_cast<std::size_t>(std::max<int32_t>(top_n, 0)));
    if (n == 0) {
        return out;
    }
    // The n best so far, best first. n is small, so an insertion beats sorting the whole row.
    std::vector<Candidate> best;
    best.reserve(n + 1);
    for (std::size_t i = 0; i < logits.size(); ++i) {
        const Candidate c{.id = static_cast<int32_t>(i), .logit = logits[i]};
        if (best.size() == n && !ranks_before(c, best.back())) {
            continue;
        }
        best.insert(std::ranges::upper_bound(best, c, ranks_before), c);
        if (best.size() > n) {
            best.pop_back();
        }
    }
    out.top.reserve(n);
    for (const Candidate& c : best) {
        out.top.push_back({.id = c.id, .logprob = logprob(c.logit)});
    }
    return out;
}

}  // namespace ulie::sampler
