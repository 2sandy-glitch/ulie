// SPDX-License-Identifier: Apache-2.0
// tools/quality/report.h: the numbers of one comparison, as a table and as JSON (T50).
#pragma once

#include <cstddef>
#include <iosfwd>
#include <span>
#include <vector>

#include <nlohmann/json.hpp>

namespace ulie::quality {

// "gpu" "near_tie_gap_abs" of tests/golden/tolerances.json: a change of the best token under this
// lead (in logits) is a near-tie in the golden checks. It only labels disagreements here.
inline constexpr double kNearTieGap = 1e-3;

// One scored position of both models.
struct PositionScore {
    double kl = 0.0;  // KL(reference || candidate), nats
    bool same_top1 = false;
    float top2_gap = 0.0F;           // the reference's lead, in logits
    float reference_logprob = 0.0F;  // of the token that comes next in the text
    float candidate_logprob = 0.0F;
};

// A mean, and its standard error from the spread of the chunk means. Positions of one chunk share
// their text, so counting them as independent would make the error too small.
struct Estimate {
    double mean = 0.0;
    double error = 0.0;  // 0 with fewer than two chunks (see Summary::chunks)
};

struct Summary {
    std::size_t positions = 0;
    std::size_t chunks = 0;
    Estimate kl;
    double kl_median = 0.0;
    double kl_p99 = 0.0;  // nearest rank
    double kl_max = 0.0;
    std::size_t kl_max_position = 0;
    std::size_t disagreements = 0;  // the best token differs
    std::size_t near_ties = 0;      // of those, with a reference lead under kNearTieGap
    double gap_median = 0.0;        // reference lead at the disagreements, in logits
    double gap_max = 0.0;
    double reference_perplexity = 0.0;
    double candidate_perplexity = 0.0;
    Estimate nll_change;  // candidate minus reference, nats per token
    std::vector<double> chunk_kl;

    [[nodiscard]] double agreement() const {
        return 1.0 - (static_cast<double>(disagreements) / static_cast<double>(positions));
    }
};

// `scores` holds the same number of positions for each of `chunks` chunks (>= 1).
Summary summarize(std::span<const PositionScore> scores, std::size_t chunks);

// The "result" object of the report.
nlohmann::json to_json(const Summary& s);

void print_table(const Summary& s, std::ostream& out);

}  // namespace ulie::quality
