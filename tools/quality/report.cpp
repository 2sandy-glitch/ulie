// SPDX-License-Identifier: Apache-2.0
// report.cpp: statistics of a comparison and their two output forms.

#include "report.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <ostream>
#include <span>
#include <sstream>
#include <string>
#include <vector>

#include <nlohmann/json.hpp>

#include "testkit/roofline.h"

namespace ulie::quality {

namespace {

Estimate estimate(std::span<const double> chunk_means) {
    const auto n = static_cast<double>(chunk_means.size());
    Estimate e;
    for (const double m : chunk_means) {
        e.mean += m / n;
    }
    if (chunk_means.size() > 1) {
        double squares = 0.0;
        for (const double m : chunk_means) {
            squares += (m - e.mean) * (m - e.mean);
        }
        e.error = std::sqrt(squares / (n - 1.0) / n);
    }
    return e;
}

// `digits` significant ones.
std::string number(double value, int digits) {
    std::ostringstream text;
    text.precision(digits);
    text << value;
    return text.str();
}

}  // namespace

Summary summarize(std::span<const PositionScore> scores, std::size_t chunks) {
    Summary s;
    s.positions = scores.size();
    s.chunks = chunks;
    const std::size_t per_chunk = scores.size() / chunks;
    std::vector<double> kl;
    std::vector<double> gaps;
    std::vector<double> chunk_change;
    double reference_nll = 0.0;
    double candidate_nll = 0.0;
    for (std::size_t c = 0; c < chunks; ++c) {
        double kl_sum = 0.0;
        double change = 0.0;
        for (std::size_t i = c * per_chunk; i < (c + 1) * per_chunk; ++i) {
            const PositionScore& p = scores[i];
            kl.push_back(p.kl);
            kl_sum += p.kl;
            if (p.kl > s.kl_max) {
                s.kl_max = p.kl;
                s.kl_max_position = i;
            }
            if (!p.same_top1) {
                gaps.push_back(static_cast<double>(p.top2_gap));
                s.near_ties += static_cast<double>(p.top2_gap) < kNearTieGap ? 1 : 0;
            }
            reference_nll -= static_cast<double>(p.reference_logprob);
            candidate_nll -= static_cast<double>(p.candidate_logprob);
            change +=
                static_cast<double>(p.reference_logprob) - static_cast<double>(p.candidate_logprob);
        }
        s.chunk_kl.push_back(kl_sum / static_cast<double>(per_chunk));
        chunk_change.push_back(change / static_cast<double>(per_chunk));
    }
    s.kl = estimate(s.chunk_kl);
    s.nll_change = estimate(chunk_change);
    s.kl_median = testkit::percentile(kl, 50);
    s.kl_p99 = testkit::percentile(kl, 99);
    s.disagreements = gaps.size();
    s.gap_median = testkit::percentile(gaps, 50);
    s.gap_max = testkit::percentile(gaps, 100);
    const auto n = static_cast<double>(s.positions);
    s.reference_perplexity = std::exp(reference_nll / n);
    s.candidate_perplexity = std::exp(candidate_nll / n);
    return s;
}

nlohmann::json to_json(const Summary& s) {
    using nlohmann::json;
    const bool has_error = s.chunks > 1;
    const auto with_error = [has_error](const Estimate& e) {
        return json{{"mean", e.mean}, {"standard_error", has_error ? json(e.error) : json()}};
    };
    json kl = with_error(s.kl);
    kl["median"] = s.kl_median;
    kl["p99"] = s.kl_p99;
    kl["max"] = s.kl_max;
    kl["max_chunk"] = s.kl_max_position / (s.positions / s.chunks);
    kl["max_scored_token"] = s.kl_max_position % (s.positions / s.chunks);
    return {{"positions", s.positions},
            {"chunks", s.chunks},
            {"kl_nats", kl},
            {"top1",
             {{"agreement", s.agreement()},
              {"disagreements", s.disagreements},
              {"near_ties", s.near_ties},
              {"near_tie_gap", kNearTieGap},
              {"disagreement_gap_median", s.disagreements > 0 ? json(s.gap_median) : json()},
              {"disagreement_gap_max", s.disagreements > 0 ? json(s.gap_max) : json()}}},
            {"perplexity",
             {{"reference", s.reference_perplexity}, {"candidate", s.candidate_perplexity}}},
            {"nll_change_nats", with_error(s.nll_change)},
            {"chunk_mean_kl", s.chunk_kl}};
}

void print_table(const Summary& s, std::ostream& out) {
    const auto line = [&out](std::string name, const std::string& value) {
        name.resize(34, ' ');
        out << name << value << '\n';
    };
    const auto with_error = [&s](const Estimate& e) {
        return number(e.mean, 4) +
               (s.chunks > 1 ? " +- " + number(e.error, 2) + " (standard error)" : "");
    };
    line("positions scored",
         std::to_string(s.positions) + " in " + std::to_string(s.chunks) + " chunks");
    line("KL divergence, mean (nats)", with_error(s.kl));
    line("KL divergence, median", number(s.kl_median, 4));
    line("KL divergence, p99", number(s.kl_p99, 4));
    line("KL divergence, max", number(s.kl_max, 4));
    line("same best token", number(100.0 * s.agreement(), 5) + "%");
    line("different best token", std::to_string(s.disagreements) + ", " +
                                     std::to_string(s.near_ties) + " of them near-ties (gap < " +
                                     number(kNearTieGap, 2) + ")");
    if (s.disagreements > 0) {
        line("  reference gap there (logits)",
             "median " + number(s.gap_median, 3) + ", max " + number(s.gap_max, 3));
    }
    line("perplexity, reference", number(s.reference_perplexity, 6));
    line("perplexity, candidate", number(s.candidate_perplexity, 6));
    line("change in nats per token", with_error(s.nll_change));
}

}  // namespace ulie::quality
