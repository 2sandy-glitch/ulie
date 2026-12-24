// SPDX-License-Identifier: Apache-2.0
// logprob_golden.h: checks an engine's log-probabilities against the locked Hugging Face goldens
// (ST4), shared by the CPU and the GPU golden tests. No new golden and no new tolerance:
//
// Reference. The goldens store raw logits, and a log-probability is log_softmax(logits). For the
// steps with all logits stored ("logits_full") the reference is their log_softmax in double. For
// every step the golden top-20 logits give the reference of differences: log_softmax subtracts
// one number from the whole row, so lp[a] - lp[b] = logit[a] - logit[b].
//
// Limit. The locked FP32 rule allows every logit an error d = atol + rtol * max|golden|. The
// normaliser logsumexp(logits) is monotone, and adding d to every logit adds exactly d to it, so it
// moves by at most d when no logit moves by more than d. A log-probability is a logit minus the
// normaliser, and a difference is a logit minus a logit, so both move by at most 2 d. That is the
// limit here.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <map>
#include <span>
#include <string>
#include <vector>

#include <gtest/gtest.h>

#include "engine/engine.h"
#include "sampler/token_logprobs.h"

namespace ulie_golden {

// log_softmax of one golden row, in double.
inline std::vector<double> log_softmax(std::span<const float> logits) {
    const double top = *std::ranges::max_element(logits);
    double sum = 0.0;
    for (const float x : logits) {
        sum += std::exp(static_cast<double>(x) - top);
    }
    std::vector<double> out;
    out.reserve(logits.size());
    for (const float x : logits) {
        out.push_back(static_cast<double>(x) - top - std::log(sum));
    }
    return out;
}

// The golden values of one prompt.
struct LogprobGolden {
    std::string id;
    std::span<const int32_t> generated;  // [steps]
    std::span<const int32_t> topk_ids;   // [steps, k]
    std::span<const float> topk_values;  // [steps, k], raw logits
    std::span<const float> logits_full;  // [full steps, vocab]; empty when not stored
    std::size_t k = 0;
    std::size_t vocab = 0;
    double rtol = 0.0;  // the locked logit rule
    double atol = 0.0;
};

struct LogprobStat {
    double worst_ratio = 0.0;  // largest error / limit
    std::size_t absolute = 0;  // values judged against log_softmax of the full logits
    std::size_t relative = 0;  // values judged as a difference to the golden top-1
};

// Judges the `got` entries (one per generated token, top list of at least k) of a greedy run whose
// first `steps` ids equal the golden ones.
inline void check_logprobs(const LogprobGolden& g,
                           const std::vector<ulie::sampler::TokenLogprobs>& got, std::size_t steps,
                           LogprobStat& stat) {
    SCOPED_TRACE("logprobs of prompt " + g.id);
    ASSERT_GE(got.size(), steps);
    const auto judge = [&](double value, double want, double limit, std::size_t step, int32_t id) {
        const double ratio = std::fabs(value - want) / limit;
        EXPECT_LE(ratio, 1.0) << "step " << step << ", id " << id << ": " << value << ", HF "
                              << want << ", limit " << limit;
        stat.worst_ratio = std::max(stat.worst_ratio, std::isnan(ratio) ? HUGE_VAL : ratio);
    };
    for (std::size_t s = 0; s < steps; ++s) {
        std::map<int32_t, double> lp;
        for (const auto& t : got[s].top) {
            lp[t.id] = t.logprob;
        }
        ASSERT_EQ(lp.size(), g.k) << "step " << s;
        // Greedy: the chosen token is the best one, and its value is the top list's.
        EXPECT_EQ(got[s].logprob, lp.at(g.generated[s])) << "step " << s;

        const auto ids = g.topk_ids.subspan(s * g.k, g.k);
        const auto values = g.topk_values.subspan(s * g.k, g.k);
        double biggest = 0.0;
        for (const float v : values) {
            biggest = std::max(biggest, std::fabs(static_cast<double>(v)));
        }
        const double limit = 2.0 * (g.atol + (g.rtol * biggest));
        const auto first = lp.find(ids[0]);
        ASSERT_NE(first, lp.end()) << "step " << s << ": the golden top-1 is not in the top list";
        for (std::size_t j = 1; j < g.k; ++j) {
            const auto it = lp.find(ids[j]);
            if (it == lp.end()) {
                // Only an id tied with the last place, within the limit, may be missing.
                EXPECT_LE(std::fabs(static_cast<double>(values[j]) -
                                    static_cast<double>(values[g.k - 1])),
                          limit)
                    << "step " << s << ": golden top id " << ids[j] << " is missing";
                continue;
            }
            const double want = static_cast<double>(values[j]) - static_cast<double>(values[0]);
            judge(it->second - first->second, want, limit, s, ids[j]);
            ++stat.relative;
        }

        if ((s + 1) * g.vocab <= g.logits_full.size()) {
            const std::span<const float> row = g.logits_full.subspan(s * g.vocab, g.vocab);
            double row_max = 0.0;
            for (const float v : row) {
                row_max = std::max(row_max, std::fabs(static_cast<double>(v)));
            }
            const std::vector<double> want = log_softmax(row);
            for (const auto& [id, value] : lp) {
                judge(value, want[static_cast<std::size_t>(id)],
                      2.0 * (g.atol + (g.rtol * row_max)), s, id);
                ++stat.absolute;
            }
        }
    }
}

// Collects what each request got; add() is the engine's sink.
struct LogprobRun {
    std::map<ulie::engine::RequestId, std::vector<int32_t>> ids;
    std::map<ulie::engine::RequestId, std::vector<ulie::sampler::TokenLogprobs>> logprobs;
    std::size_t finished = 0;

    void add(const ulie::engine::EngineOutput& out) {
        EXPECT_TRUE(out.error.ok()) << out.error.to_string();
        EXPECT_EQ(out.logprobs.size(), out.tokens.size());
        auto& i = ids[out.id];
        i.insert(i.end(), out.tokens.begin(), out.tokens.end());
        auto& l = logprobs[out.id];
        l.insert(l.end(), out.logprobs.begin(), out.logprobs.end());
        finished += out.finish != ulie::engine::FinishReason::kNone ? 1U : 0U;
    }
};

// Request index + 1: greedy, EOS ignored (the goldens run past it), 20 log-probabilities.
inline ulie::engine::EngineRequest logprob_request(std::size_t index,
                                                   const std::vector<int32_t>& prompt,
                                                   std::size_t steps) {
    ulie::engine::EngineRequest r;
    r.id = static_cast<ulie::engine::RequestId>(index + 1);
    r.prompt = prompt;
    r.params.temperature = 0.0F;
    r.params.ignore_eos = true;
    r.params.max_tokens = static_cast<int64_t>(steps);
    r.params.logprobs = 20;
    return r;
}

// Steps `engine` on this thread until `requests` requests have finished.
inline void step_until(ulie::engine::Engine& engine, const LogprobRun& run, std::size_t requests) {
    for (int steps = 0; run.finished < requests; ++steps) {
        ASSERT_LT(steps, 100000) << "the engine stopped making progress";
        auto more = engine.step();
        ASSERT_TRUE(more.ok()) << more.status().to_string();
    }
}

}  // namespace ulie_golden
