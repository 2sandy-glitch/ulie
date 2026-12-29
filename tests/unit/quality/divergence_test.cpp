// SPDX-License-Identifier: Apache-2.0
// divergence_test.cpp: the KL divergence against distributions worked out by hand, what the lump
// of unlikely tokens costs, and the summary of many positions (T50).

#include "divergence.h"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <numeric>
#include <random>
#include <span>
#include <sstream>
#include <string>
#include <vector>

#include <gtest/gtest.h>

#include "report.h"

namespace {

using ulie::quality::HeadRow;
using ulie::quality::keep_head;
using ulie::quality::kl_divergence;
using ulie::quality::log_softmax;
using ulie::quality::PositionScore;
using ulie::quality::row_facts;
using ulie::quality::RowFacts;
using ulie::quality::summarize;
using ulie::quality::Summary;

const double kLn2 = std::log(2.0);

std::vector<float> logs(const std::vector<double>& probabilities) {
    std::vector<float> out;
    for (const double p : probabilities) {
        out.push_back(static_cast<float>(std::log(p)));
    }
    return out;
}

std::vector<float> normalised(const std::vector<float>& logits) {
    std::vector<float> out(logits.size());
    EXPECT_TRUE(log_softmax(logits, out).ok());
    return out;
}

// p log(p / q) summed in long double, straight from the definition.
double plain_kl(const std::vector<float>& p, const std::vector<float>& q) {
    long double sum = 0.0L;
    for (std::size_t i = 0; i < p.size(); ++i) {
        const auto lp = static_cast<long double>(p[i]);
        sum += std::exp(lp) * (lp - static_cast<long double>(q[i]));
    }
    return static_cast<double>(sum);
}

TEST(Divergence, LogSoftmaxOfKnownOdds) {
    // e^logit = 1, 2, 5: probabilities 1/8, 2/8, 5/8, whatever is added to all logits.
    for (const float shift : {0.0F, 500.0F, -500.0F}) {
        const std::vector<float> got =
            normalised({shift, shift + std::log(2.0F), shift + std::log(5.0F)});
        EXPECT_NEAR(got[0], std::log(1.0 / 8.0), 4e-5);  // float logits near 500 step by 3e-5
        EXPECT_NEAR(got[1], std::log(2.0 / 8.0), 4e-5);
        EXPECT_NEAR(got[2], std::log(5.0 / 8.0), 4e-5);
    }
}

TEST(Divergence, LogSoftmaxRefusesBrokenRows) {
    std::vector<float> out(2);
    const float inf = std::numeric_limits<float>::infinity();
    EXPECT_FALSE(log_softmax(std::vector<float>{0.0F, std::nanf("")}, out).ok());
    EXPECT_FALSE(log_softmax(std::vector<float>{inf, 0.0F}, out).ok());
    EXPECT_FALSE(log_softmax(std::vector<float>{0.0F, -inf}, out).ok());
    EXPECT_FALSE(log_softmax(std::vector<float>{0.0F}, out).ok());
}

TEST(Divergence, HandWorkedValues) {
    struct Case {
        std::vector<double> p, q;
        double kl;
    };

    const std::vector<Case> cases = {
        // 1/2 log 2 + 1/4 log(1/2) + 0
        {{0.5, 0.25, 0.25}, {0.25, 0.5, 0.25}, 0.25 * kLn2},
        // log 4 - log 2: a sure-of-two-tokens model against a uniform one
        {{0.5, 0.5, 1e-30, 1e-30}, {0.25, 0.25, 0.25, 0.25}, kLn2},
        // 3/4 log 3 + 1/4 log(1/3)
        {{0.75, 0.25}, {0.25, 0.75}, 0.5 * std::log(3.0)},
        // Not symmetric: 1/2 log(5) + 1/2 log(5/9), then 1/10 log(1/5) + 9/10 log(9/5)
        {{0.5, 0.5}, {0.1, 0.9}, 0.5 * std::log(25.0 / 9.0)},
        {{0.1, 0.9}, {0.5, 0.5}, 0.1 * std::log(0.2) + 0.9 * std::log(1.8)},
    };
    for (const Case& c : cases) {
        EXPECT_NEAR(kl_divergence(keep_head(logs(c.p), 0.0), logs(c.q)), c.kl, 1e-6);
    }
}

TEST(Divergence, LumpCountsAsOneToken) {
    // Keeps 1/2 and 1/4; the lump is 1/4. Reference (1/2, 1/4, 1/4), candidate (1/4, 1/4, 1/2).
    const std::vector<float> p = logs({0.125, 0.5, 0.125, 0.25});
    const std::vector<float> q = logs({0.375, 0.25, 0.125, 0.25});
    const HeadRow head = keep_head(p, 0.26);
    EXPECT_EQ(head.ids, (std::vector<int32_t>{1, 3}));
    EXPECT_NEAR(head.rest, std::log(0.25), 1e-6);
    EXPECT_NEAR(kl_divergence(head, q), 0.25 * kLn2, 1e-6);
    // The whole row: 1/8 log(1/3) + 1/2 log 2.
    EXPECT_NEAR(kl_divergence(keep_head(p, 0.0), q), (0.5 * kLn2) - (0.125 * std::log(3.0)), 1e-6);
}

TEST(Divergence, KeepsNoMoreThanNeeded) {
    const std::vector<float> p = logs({0.05, 0.6, 0.05, 0.3});
    EXPECT_EQ(keep_head(p, 0.45).ids, (std::vector<int32_t>{1}));
    EXPECT_EQ(keep_head(p, 0.11).ids, (std::vector<int32_t>{1, 3}));
    EXPECT_EQ(keep_head(p, 0.06).ids, (std::vector<int32_t>{0, 1, 3}));  // a tie: the lower id
    EXPECT_EQ(keep_head(p, 0.0).ids, (std::vector<int32_t>{0, 1, 2, 3}));
    EXPECT_TRUE(std::isinf(keep_head(p, 0.0).rest));
}

// Rows shaped like a real model's: a few likely tokens and a long tail. What the lump hides is its
// probability P times the divergence inside it, sum p log(p / q) - P log(P / Q): never negative,
// and at most `rest_mass` of what the tail alone would show.
TEST(Divergence, LumpHidesOnlyTheDivergenceInsideIt) {
    std::mt19937 rng(7);
    std::normal_distribution<float> spread(0.0F, 3.0F);
    std::normal_distribution<float> noise(0.0F, 0.1F);
    for (int round = 0; round < 20; ++round) {
        std::vector<float> a(5000);
        std::vector<float> b(5000);
        for (std::size_t i = 0; i < a.size(); ++i) {
            a[i] = spread(rng);
            b[i] = a[i] + noise(rng);
        }
        const std::vector<float> p = normalised(a);
        const std::vector<float> q = normalised(b);
        const double exact = kl_divergence(keep_head(p, 0.0), q);
        EXPECT_NEAR(exact, plain_kl(p, q), 1e-6);
        for (const double mass : {1e-4, 1e-3, 1e-2, 0.1}) {
            const HeadRow head = keep_head(p, mass);
            std::vector<bool> kept(p.size(), false);
            for (const int32_t id : head.ids) {
                kept[static_cast<std::size_t>(id)] = true;
            }
            double rest_p = 0.0;
            double rest_q = 0.0;
            double inside = 0.0;
            for (std::size_t i = 0; i < p.size(); ++i) {
                if (!kept[i]) {
                    const double x = std::exp(static_cast<double>(p[i]));
                    rest_p += x;
                    rest_q += std::exp(static_cast<double>(q[i]));
                    inside += x * (static_cast<double>(p[i]) - static_cast<double>(q[i]));
                }
            }
            const double hidden = inside - (rest_p * std::log(rest_p / rest_q));
            const double lumped = kl_divergence(head, q);
            EXPECT_LE(rest_p, mass + 1e-6);  // float log-probabilities add up to 1 +- 1e-7
            EXPECT_GT(hidden, 0.0);
            EXPECT_NEAR(exact - lumped, hidden, 1e-8);
        }
    }
}

TEST(Divergence, SameRowGivesExactlyZero) {
    std::mt19937 rng(11);
    std::normal_distribution<float> spread(0.0F, 4.0F);
    std::vector<float> a(3000);
    for (float& x : a) {
        x = spread(rng);
    }
    const std::vector<float> p = normalised(a);
    for (const double mass : {0.0, 1e-3, 0.1}) {
        EXPECT_EQ(kl_divergence(keep_head(p, mass), p), 0.0);
    }
}

TEST(Divergence, NeverNegativeForTinyChanges) {
    std::vector<float> a(1000);
    std::iota(a.begin(), a.end(), 0.0F);
    for (float& x : a) {
        x = std::sin(x) * 5.0F;
    }
    std::vector<float> b = a;
    b[17] = std::nextafter(b[17], 10.0F);
    const double kl = kl_divergence(keep_head(normalised(a), 1e-3), normalised(b));
    EXPECT_GE(kl, 0.0);
    EXPECT_LT(kl, 1e-9);
}

TEST(Divergence, StaysFiniteWhenTheCandidateRulesATokenOut) {
    const std::vector<float> p = normalised({0.0F, 0.0F, -2000.0F});
    const std::vector<float> q = normalised({0.0F, -3000.0F, 0.0F});
    // 1/2 log(1/2 / 1/2) + 1/2 (log 1/2 - (-3000 - log 2)) = 1500
    EXPECT_NEAR(kl_divergence(keep_head(p, 0.0), q), 1500.0, 1e-3);
    EXPECT_NEAR(kl_divergence(keep_head(p, 0.51), q), 0.0, 1e-6);  // both tokens in the lump
}

TEST(Divergence, RowFacts) {
    const std::vector<float> logits = {1.0F, 3.5F, 3.0F, 3.5F};
    const std::vector<float> lp = normalised(logits);
    const RowFacts tie = row_facts(logits, lp, 2);
    EXPECT_EQ(tie.top1, 1);  // the first of two equal tokens
    EXPECT_EQ(tie.top2_gap, 0.0F);
    EXPECT_EQ(tie.next_logprob, lp[2]);
    EXPECT_EQ(row_facts(std::vector<float>{4.0F, 1.0F, 3.5F}, lp, 0).top2_gap, 0.5F);
}

TEST(QualityReport, SummaryOfKnownScores) {
    // Two chunks of two positions; mean KL 1 and 3 per chunk.
    const std::vector<PositionScore> scores = {{.kl = 0.5,
                                                .same_top1 = true,
                                                .top2_gap = 2.0F,
                                                .reference_logprob = -1.0F,
                                                .candidate_logprob = -1.0F},
                                               {.kl = 1.5,
                                                .same_top1 = false,
                                                .top2_gap = 5e-4F,
                                                .reference_logprob = -1.0F,
                                                .candidate_logprob = -2.0F},
                                               {.kl = 5.0,
                                                .same_top1 = false,
                                                .top2_gap = 0.25F,
                                                .reference_logprob = -1.0F,
                                                .candidate_logprob = -4.0F},
                                               {.kl = 1.0,
                                                .same_top1 = true,
                                                .top2_gap = 1.0F,
                                                .reference_logprob = -1.0F,
                                                .candidate_logprob = -1.0F}};
    const Summary s = summarize(scores, 2);
    EXPECT_DOUBLE_EQ(s.kl.mean, 2.0);
    EXPECT_DOUBLE_EQ(s.kl.error, 1.0);  // sd of {1, 3} is sqrt 2, over sqrt 2 chunks
    EXPECT_DOUBLE_EQ(s.kl_median, 1.0);
    EXPECT_DOUBLE_EQ(s.kl_p99, 5.0);
    EXPECT_DOUBLE_EQ(s.kl_max, 5.0);
    EXPECT_EQ(s.kl_max_position, 2U);
    EXPECT_DOUBLE_EQ(s.agreement(), 0.5);
    EXPECT_EQ(s.disagreements, 2U);
    EXPECT_EQ(s.near_ties, 1U);
    EXPECT_DOUBLE_EQ(s.gap_max, 0.25);
    EXPECT_NEAR(s.reference_perplexity, std::exp(1.0), 1e-12);
    EXPECT_NEAR(s.candidate_perplexity, std::exp(2.0), 1e-12);
    EXPECT_DOUBLE_EQ(s.nll_change.mean, 1.0);

    const nlohmann::json j = to_json(s);
    EXPECT_EQ(j["top1"]["near_ties"], 1);
    EXPECT_EQ(j["kl_nats"]["max_chunk"], 1);
    EXPECT_EQ(j["kl_nats"]["max_scored_token"], 0);
    std::ostringstream table;
    print_table(s, table);
    EXPECT_NE(table.str().find("50%"), std::string::npos) << table.str();
    EXPECT_NE(table.str().find("1 of them near-ties"), std::string::npos) << table.str();

    // One chunk says nothing about the spread.
    EXPECT_TRUE(to_json(summarize(scores, 1))["kl_nats"]["standard_error"].is_null());
}

}  // namespace
