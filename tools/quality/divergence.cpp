// SPDX-License-Identifier: Apache-2.0
// divergence.cpp: log-softmax, the kept part of a row, and the KL divergence.

#include "divergence.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <numeric>
#include <span>
#include <string>
#include <vector>

#include "ulie/status.h"

namespace ulie::quality {

namespace {

// log(sum of exp(logprobs[i])) over the tokens that are not in `ids` (ascending). The writer and
// the reader of a reference use this one function, so the same row gives the same bits.
float log_rest(std::span<const float> logprobs, std::span<const int32_t> ids) {
    const auto for_rest = [&](const auto& use) {
        std::size_t next = 0;
        for (std::size_t i = 0; i < logprobs.size(); ++i) {
            if (next < ids.size() && static_cast<std::size_t>(ids[next]) == i) {
                ++next;
            } else {
                use(static_cast<double>(logprobs[i]));
            }
        }
    };
    double top = -std::numeric_limits<double>::infinity();
    for_rest([&top](double x) { top = std::max(top, x); });
    if (std::isinf(top)) {
        return -std::numeric_limits<float>::infinity();
    }
    double sum = 0.0;  // scaled by the largest, so a tiny rest does not become 0
    for_rest([&sum, top](double x) { sum += std::exp(x - top); });
    return static_cast<float>(top + std::log(sum));
}

// One outcome's share of the divergence, p log(p / q) - p + q. The extra q - p adds up to 0 over
// a whole row. With it no share is negative, and rounding enters squared, not directly.
double share(double log_p, double log_q) {
    if (std::isinf(log_p)) {
        return std::exp(log_q);
    }
    const double p = std::exp(log_p);
    const double u = log_q - log_p;
    if (std::fabs(u) < 1.0) {
        return p * (std::expm1(u) - u);
    }
    return std::exp(log_q) - p - (p * u);
}

}  // namespace

Status log_softmax(std::span<const float> logits, std::span<float> logprobs) {
    if (logits.empty() || logits.size() != logprobs.size()) {
        return Status::invalid_argument("log_softmax: empty row or wrong output size");
    }
    float top = logits[0];
    for (std::size_t i = 0; i < logits.size(); ++i) {
        if (!std::isfinite(logits[i])) {
            return Status::invalid_argument("the logit of token " + std::to_string(i) +
                                            " is not a finite number");
        }
        top = std::max(top, logits[i]);
    }
    double sum = 0.0;
    for (const float x : logits) {
        sum += std::exp(static_cast<double>(x) - static_cast<double>(top));
    }
    const double log_sum = static_cast<double>(top) + std::log(sum);
    for (std::size_t i = 0; i < logits.size(); ++i) {
        logprobs[i] = static_cast<float>(static_cast<double>(logits[i]) - log_sum);
    }
    return {};
}

RowFacts row_facts(std::span<const float> logits, std::span<const float> logprobs, int32_t next) {
    std::size_t best = 0;
    float second = -std::numeric_limits<float>::infinity();
    for (std::size_t i = 1; i < logits.size(); ++i) {
        if (logits[i] > logits[best]) {
            second = logits[best];
            best = i;
        } else {
            second = std::max(second, logits[i]);
        }
    }
    return {.top1 = static_cast<int32_t>(best),
            .top2_gap = logits[best] - second,
            .next_logprob = logprobs[static_cast<std::size_t>(next)]};
}

HeadRow keep_head(std::span<const float> logprobs, double rest_mass) {
    HeadRow row;
    row.ids.resize(logprobs.size());
    std::iota(row.ids.begin(), row.ids.end(), 0);
    if (rest_mass > 0.0) {
        const auto likelier = [&logprobs](int32_t a, int32_t b) {
            const float x = logprobs[static_cast<std::size_t>(a)];
            const float y = logprobs[static_cast<std::size_t>(b)];
            return x != y ? x > y : a < b;
        };
        // Sorts the likely end only, four times as much of it whenever that is not enough.
        double kept = 0.0;
        std::size_t n = 0;
        for (std::size_t sorted = 0; sorted < row.ids.size() && kept < 1.0 - rest_mass;) {
            const std::size_t end = std::min(row.ids.size(), std::max<std::size_t>(64, sorted * 4));
            const auto from = row.ids.begin() + static_cast<std::ptrdiff_t>(sorted);
            const auto to = row.ids.begin() + static_cast<std::ptrdiff_t>(end);
            std::partial_sort(from, to, row.ids.end(), likelier);
            while (n < end && kept < 1.0 - rest_mass) {
                kept +=
                    std::exp(static_cast<double>(logprobs[static_cast<std::size_t>(row.ids[n])]));
                ++n;
            }
            sorted = end;
        }
        row.ids.resize(n);
        std::ranges::sort(row.ids);
    }
    row.logprobs.reserve(row.ids.size());
    for (const int32_t id : row.ids) {
        row.logprobs.push_back(logprobs[static_cast<std::size_t>(id)]);
    }
    row.rest = log_rest(logprobs, row.ids);
    return row;
}

double kl_divergence(const HeadRow& reference, std::span<const float> candidate) {
    double sum = 0.0;
    for (std::size_t i = 0; i < reference.ids.size(); ++i) {
        sum += share(static_cast<double>(reference.logprobs[i]),
                     static_cast<double>(candidate[static_cast<std::size_t>(reference.ids[i])]));
    }
    return sum + share(static_cast<double>(reference.rest),
                       static_cast<double>(log_rest(candidate, reference.ids)));
}

}  // namespace ulie::quality
