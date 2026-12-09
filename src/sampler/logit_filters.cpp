// SPDX-License-Identifier: Apache-2.0
// logit_filters.cpp: temperature, top-k, top-p, min-p and the draw on a candidate list.

#include "sampler/logit_filters.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <iterator>
#include <span>
#include <vector>

#include "ulie/check.h"

namespace ulie::sampler {

namespace {

bool by_id(const Candidate& a, const Candidate& b) noexcept {
    return a.id < b.id;
}

float max_logit(std::span<const Candidate> c) {
    return std::ranges::max(c, {}, &Candidate::logit).logit;
}

}  // namespace

bool ranks_before(const Candidate& a, const Candidate& b) noexcept {
    return a.logit > b.logit || (a.logit == b.logit && a.id < b.id);
}

void apply_temperature(std::vector<Candidate>& c, float temperature) {
    ULIE_CHECK(temperature > 0.0F, "apply_temperature: temperature must be positive");
    for (Candidate& x : c) {
        x.logit /= temperature;
    }
}

void apply_top_k(std::vector<Candidate>& c, int32_t k) {
    if (k <= 0 || static_cast<std::size_t>(k) >= c.size()) {
        return;
    }
    const auto keep = std::next(c.begin(), k);
    std::nth_element(c.begin(), keep - 1, c.end(), ranks_before);
    c.erase(keep, c.end());
    std::ranges::sort(c, by_id);
}

void apply_top_p(std::vector<Candidate>& c, float top_p) {
    if (top_p >= 1.0F || c.size() <= 1) {
        return;
    }
    std::ranges::sort(c, ranks_before);
    const auto top = static_cast<double>(c.front().logit);  // the largest, after the sort
    double total = 0.0;
    for (const Candidate& x : c) {
        total += std::exp(static_cast<double>(x.logit) - top);
    }
    const double target = static_cast<double>(top_p) * total;
    double cumulative = 0.0;
    std::size_t keep = 0;
    while (keep < c.size() && (keep == 0 || cumulative < target)) {
        cumulative += std::exp(static_cast<double>(c[keep].logit) - top);
        ++keep;
    }
    c.resize(keep);
    std::ranges::sort(c, by_id);
}

void apply_min_p(std::vector<Candidate>& c, float min_p) {
    if (min_p <= 0.0F || c.empty()) {
        return;
    }
    // p_i / p_max = exp(l_i - l_max); compare in the log domain so no softmax is needed.
    const double floor = static_cast<double>(max_logit(c)) + std::log(static_cast<double>(min_p));
    std::erase_if(c, [floor](const Candidate& x) { return static_cast<double>(x.logit) < floor; });
}

std::size_t draw_index(std::span<const Candidate> c, double u) {
    ULIE_CHECK(!c.empty(), "draw_index: no candidates");
    const auto top = static_cast<double>(max_logit(c));
    double total = 0.0;
    for (const Candidate& x : c) {
        total += std::exp(static_cast<double>(x.logit) - top);
    }
    const double target = u * total;
    double cumulative = 0.0;
    std::size_t last_positive = 0;
    for (std::size_t i = 0; i < c.size(); ++i) {
        const double w = std::exp(static_cast<double>(c[i].logit) - top);
        if (w > 0.0) {
            last_positive = i;
        }
        cumulative += w;
        if (cumulative > target) {
            return i;
        }
    }
    // Rounding left u * total at or past the sum: the last candidate with a non-zero weight.
    return last_positive;
}

}  // namespace ulie::sampler
