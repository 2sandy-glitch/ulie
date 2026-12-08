// SPDX-License-Identifier: Apache-2.0
// scheduler_property_test.cpp: seeded random workloads (S3's `fake` stress in C++). Invariants
// and plan limits after every step, every request finishes, outputs equal the cache-free fake
// reference, recompute preemption happens, and no-evict admission never preempts.

#include <algorithm>
#include <cstdint>
#include <random>
#include <vector>

#include <gtest/gtest.h>

#include "engine_driver.h"
#include "scheduler/fake_executor.h"

namespace ulie::scheduler {
namespace {

constexpr int32_t kVocab = 50000;

// Only raw std::mt19937 output (fixed by the standard), so the workloads are the same everywhere.
uint32_t pick(std::mt19937& rng, uint32_t lo, uint32_t hi) {
    return lo + (static_cast<uint32_t>(rng()) % (hi - lo + 1));
}

template <class T, size_t N>
T choose(std::mt19937& rng, const T (&values)[N]) {
    return values[static_cast<size_t>(rng()) % N];
}

struct Totals {
    uint64_t requests = 0;
    uint64_t preemptions = 0;
    uint64_t chunked = 0;  // plan items that stopped short of the request's tokens
    uint64_t hits = 0;     // requests whose first step started past token 0 (prefix cache hit)
};

// prefix_cache: turn on prefix caching (T31) and build prompts from 3 shared random prefixes plus
// a random tail, so requests really share blocks. Off keeps the original workloads unchanged.
void run_trials(AdmissionMode mode, int trials, uint32_t seed, Totals& totals,
                bool prefix_cache = false) {
    std::mt19937 rng(seed);
    const int32_t block_sizes[] = {1, 2, 4, 16, 64};
    const int64_t budgets[] = {1, 3, 8, 32, 256, 2048};
    const int32_t seqs[] = {1, 4, 16, 128};
    const int32_t slacks[] = {0, 2, 10, 1000};
    const int64_t thresholds[] = {0, 0, 0, 5};
    for (int trial = 0; trial < trials; ++trial) {
        const int32_t bs = choose(rng, block_sizes);
        const SchedulerConfig cfg{.max_num_batched_tokens = choose(rng, budgets),
                                  .max_num_seqs = choose(rng, seqs),
                                  .long_prefill_token_threshold = choose(rng, thresholds),
                                  .admission = mode,
                                  .enable_prefix_caching = prefix_cache};
        const uint32_t max_arrival = choose(rng, {0U, 5U, 50U});
        std::vector<testing::TimedRequest> reqs;
        int64_t biggest = 0;
        std::vector<std::vector<TokenId>> bases;
        if (prefix_cache) {
            for (int b = 0; b < 3; ++b) {
                std::vector<TokenId> base(pick(rng, 1, 100));
                for (TokenId& tok : base) {
                    tok = static_cast<TokenId>(rng() % static_cast<uint32_t>(kVocab));
                }
                bases.push_back(std::move(base));
            }
        }
        for (RequestId id = 0; id < 30; ++id) {
            testing::TimedRequest t;
            t.request.id = id;
            if (prefix_cache) {
                t.request.prompt = bases[pick(rng, 0, 2)];
            }
            const size_t shared = t.request.prompt.size();
            t.request.prompt.resize(shared + pick(rng, prefix_cache ? 0 : 1, 120));
            if (t.request.prompt.empty()) {
                t.request.prompt.push_back(1);
            }
            for (size_t i = shared; i < t.request.prompt.size(); ++i) {
                t.request.prompt[i] = static_cast<TokenId>(rng() % static_cast<uint32_t>(kVocab));
            }
            t.request.max_new_tokens = pick(rng, 1, 30);
            t.arrival_step = pick(rng, 0, max_arrival);
            biggest = std::max(biggest, t.request.max_tokens());
            reqs.push_back(std::move(t));
        }
        // S3's tight_pool: the largest request plus a little slack, so preemption happens.
        const auto blocks = static_cast<int32_t>(((biggest + bs - 1) / bs) + choose(rng, slacks));
        FakeExecutor exec(kVocab);
        const auto run =
            testing::run_engine(cfg, {.num_blocks = blocks, .block_size = bs}, reqs, exec);
        ASSERT_TRUE(run.status.ok()) << run.status.to_string() << " (trial " << trial << ")";
        ASSERT_EQ(run.finished.size(), reqs.size());
        for (const Request& r : run.finished) {
            ASSERT_EQ(r.output, fake_reference(r.prompt, r.max_new_tokens, kVocab))
                << "trial " << trial << " request " << r.id;
        }
        std::vector<bool> started(reqs.size(), false);
        for (const auto& s : run.steps) {
            for (const ScheduledItem& it : s.plan.items) {
                const auto i = static_cast<size_t>(it.id);
                if (!started[i]) {
                    started[i] = true;
                    totals.hits += it.num_computed > 0 ? 1 : 0;
                }
                if (it.num_computed + it.num_tokens <
                    static_cast<int64_t>(run.finished[it.id].prompt.size())) {
                    ++totals.chunked;
                }
            }
        }
        totals.requests += run.finished.size();
        totals.preemptions += run.preemptions;
    }
}

TEST(SchedulerProperty, RecomputeModeRandomWorkloads) {
    Totals t;
    run_trials(AdmissionMode::kRecompute, 40, 1, t);
    EXPECT_EQ(t.requests, 40U * 30U);
    EXPECT_GT(t.preemptions, 0U);
    EXPECT_GT(t.chunked, 0U);
}

TEST(SchedulerProperty, PrefixCachingKeepsOutputsInBothModes) {
    // Shared prefixes with the cache on: every output still equals the fake reference (the fake
    // executor reads tokens back through the page table, so a wrong attached block shows), the
    // invariants hold after every step, and hits really happen.
    for (const AdmissionMode mode : {AdmissionMode::kRecompute, AdmissionMode::kNoEvict}) {
        Totals t;
        run_trials(mode, 40, 3, t, /*prefix_cache=*/true);
        EXPECT_EQ(t.requests, 40U * 30U);
        EXPECT_GT(t.hits, 0U);
    }
}

TEST(SchedulerProperty, NoEvictModeNeverPreempts) {
    Totals t;
    run_trials(AdmissionMode::kNoEvict, 40, 2, t);
    EXPECT_EQ(t.requests, 40U * 30U);
    EXPECT_EQ(t.preemptions, 0U);
}

}  // namespace
}  // namespace ulie::scheduler
