// SPDX-License-Identifier: Apache-2.0
// logit_filters_test.cpp: each step of the chain against a brute-force reference on small
// vocabularies (full sort, explicit softmax), plus tie rules and the draw's inverse CDF.

#include "sampler/logit_filters.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <numbers>
#include <random>
#include <utility>
#include <vector>

#include <gtest/gtest.h>

namespace {

using ulie::sampler::apply_min_p;
using ulie::sampler::apply_temperature;
using ulie::sampler::apply_top_k;
using ulie::sampler::apply_top_p;
using ulie::sampler::Candidate;
using ulie::sampler::draw_index;

std::vector<Candidate> random_candidates(std::mt19937& rng, std::size_t n) {
    std::normal_distribution<float> dist(0.0F, 2.0F);
    std::vector<Candidate> c(n);
    for (std::size_t i = 0; i < n; ++i) {
        c[i] = {.id = static_cast<int32_t>(i), .logit = dist(rng)};
    }
    return c;
}

std::vector<int32_t> ids(const std::vector<Candidate>& c) {
    std::vector<int32_t> out;
    out.reserve(c.size());
    for (const Candidate& x : c) {
        out.push_back(x.id);
    }
    return out;
}

// Reference: indices sorted by logit descending, id ascending; then a softmax in double.
std::vector<int32_t> ranked(const std::vector<Candidate>& c) {
    std::vector<int32_t> order = ids(c);
    std::ranges::sort(order, [&](int32_t a, int32_t b) {
        const float la = c[static_cast<std::size_t>(a)].logit;
        const float lb = c[static_cast<std::size_t>(b)].logit;
        return la > lb || (la == lb && a < b);
    });
    return order;
}

std::vector<double> probs(const std::vector<Candidate>& c) {
    double top = -1e300;
    for (const Candidate& x : c) {
        top = std::max(top, static_cast<double>(x.logit));
    }
    std::vector<double> p;
    double total = 0.0;
    for (const Candidate& x : c) {
        p.push_back(std::exp(static_cast<double>(x.logit) - top));
        total += p.back();
    }
    for (double& v : p) {
        v /= total;
    }
    return p;
}

TEST(LogitFilters, TemperatureDividesEveryLogit) {
    std::vector<Candidate> c = {{.id = 0, .logit = 1.0F}, {.id = 1, .logit = -3.0F}};
    apply_temperature(c, 0.5F);
    EXPECT_EQ(c[0].logit, 2.0F);
    EXPECT_EQ(c[1].logit, -6.0F);
}

TEST(LogitFilters, TopKMatchesFullSort) {
    std::mt19937 rng(11);
    for (int trial = 0; trial < 200; ++trial) {
        const std::size_t n = 1 + (rng() % 40);
        const auto k = static_cast<int32_t>(rng() % (n + 3));
        std::vector<Candidate> c = random_candidates(rng, n);
        std::vector<int32_t> expected = ranked(c);
        if (k > 0 && std::cmp_less(k, n)) {
            expected.resize(static_cast<std::size_t>(k));
        }
        std::ranges::sort(expected);
        apply_top_k(c, k);
        EXPECT_EQ(ids(c), expected) << "n " << n << " k " << k;
    }
}

TEST(LogitFilters, TopKTiesGoToTheLowerId) {
    std::vector<Candidate> c = {{.id = 0, .logit = 1.0F},
                                {.id = 1, .logit = 2.0F},
                                {.id = 2, .logit = 1.0F},
                                {.id = 3, .logit = 1.0F}};
    apply_top_k(c, 2);
    EXPECT_EQ(ids(c), (std::vector<int32_t>{0, 1}));
}

TEST(LogitFilters, TopPMatchesSmallestPrefixReachingP) {
    std::mt19937 rng(12);
    std::uniform_real_distribution<float> pdist(0.01F, 0.999F);
    for (int trial = 0; trial < 300; ++trial) {
        const std::size_t n = 1 + (rng() % 40);
        const float top_p = pdist(rng);
        std::vector<Candidate> c = random_candidates(rng, n);
        const std::vector<int32_t> order = ranked(c);
        const std::vector<double> p = probs(c);
        std::vector<int32_t> expected;
        double cumulative = 0.0;
        for (const int32_t id : order) {
            expected.push_back(id);
            cumulative += p[static_cast<std::size_t>(id)];
            if (cumulative >= static_cast<double>(top_p)) {
                break;
            }
        }
        std::ranges::sort(expected);
        apply_top_p(c, top_p);
        EXPECT_EQ(ids(c), expected) << "n " << n << " top_p " << top_p;
    }
}

TEST(LogitFilters, TopPKeepsAtLeastOneAndOneIsOff) {
    std::vector<Candidate> c = {{.id = 0, .logit = 0.0F}, {.id = 1, .logit = 10.0F}};
    apply_top_p(c, 1e-6F);
    EXPECT_EQ(ids(c), (std::vector<int32_t>{1}));
    std::vector<Candidate> d = {{.id = 0, .logit = 0.0F}, {.id = 1, .logit = 10.0F}};
    apply_top_p(d, 1.0F);
    EXPECT_EQ(ids(d), (std::vector<int32_t>{0, 1}));
}

TEST(LogitFilters, MinPMatchesProbabilityThreshold) {
    std::mt19937 rng(13);
    std::uniform_real_distribution<float> mdist(0.0F, 1.0F);
    for (int trial = 0; trial < 300; ++trial) {
        const std::size_t n = 1 + (rng() % 40);
        const float min_p = mdist(rng);
        std::vector<Candidate> c = random_candidates(rng, n);
        const std::vector<double> p = probs(c);
        const double p_max = *std::ranges::max_element(p);
        std::vector<int32_t> expected;
        for (std::size_t i = 0; i < n; ++i) {
            if (p[i] >= static_cast<double>(min_p) * p_max) {
                expected.push_back(static_cast<int32_t>(i));
            }
        }
        apply_min_p(c, min_p);
        EXPECT_EQ(ids(c), expected) << "n " << n << " min_p " << min_p;
    }
}

TEST(LogitFilters, MinPZeroIsOffAndOneKeepsOnlyTheMax) {
    std::vector<Candidate> c = {{.id = 0, .logit = 0.0F}, {.id = 1, .logit = 1.0F}};
    apply_min_p(c, 0.0F);
    EXPECT_EQ(c.size(), 2U);
    apply_min_p(c, 1.0F);
    EXPECT_EQ(ids(c), (std::vector<int32_t>{1}));
}

TEST(LogitFilters, DrawIsTheInverseCdfInIdOrder) {
    // Probabilities 1/6, 2/6, 3/6 (logits are logs of 1, 2, 3).
    const std::vector<Candidate> c = {{.id = 4, .logit = 0.0F},
                                      {.id = 7, .logit = std::numbers::ln2_v<float>},
                                      {.id = 9, .logit = std::log(3.0F)}};
    EXPECT_EQ(draw_index(c, 0.0), 0U);
    EXPECT_EQ(draw_index(c, 0.16), 0U);
    EXPECT_EQ(draw_index(c, 0.17), 1U);
    EXPECT_EQ(draw_index(c, 0.49), 1U);
    EXPECT_EQ(draw_index(c, 0.51), 2U);
    EXPECT_EQ(draw_index(c, 0.999999), 2U);
}

TEST(LogitFilters, DrawNeverPicksAZeroWeightTail) {
    // The last candidate's weight underflows to 0; u near 1 must still land on a real candidate.
    const std::vector<Candidate> c = {{.id = 0, .logit = 0.0F}, {.id = 1, .logit = -2000.0F}};
    EXPECT_EQ(draw_index(c, 0.9999999999999999), 0U);
}

}  // namespace
