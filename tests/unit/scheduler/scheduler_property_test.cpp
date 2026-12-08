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
};

void run_trials(AdmissionMode mode, int trials, uint32_t seed, Totals& totals) {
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
                                  .admission = mode};
        const uint32_t max_arrival = choose(rng, {0U, 5U, 50U});
        std::vector<testing::TimedRequest> reqs;
        int64_t biggest = 0;
        for (RequestId id = 0; id < 30; ++id) {
            testing::TimedRequest t;
            t.request.id = id;
            t.request.prompt.resize(pick(rng, 1, 120));
            for (TokenId& tok : t.request.prompt) {
                tok = static_cast<TokenId>(rng() % static_cast<uint32_t>(kVocab));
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
        for (const auto& s : run.steps) {
            for (const ScheduledItem& it : s.plan.items) {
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

TEST(SchedulerProperty, NoEvictModeNeverPreempts) {
    Totals t;
    run_trials(AdmissionMode::kNoEvict, 40, 2, t);
    EXPECT_EQ(t.requests, 40U * 30U);
    EXPECT_EQ(t.preemptions, 0U);
}

}  // namespace
}  // namespace ulie::scheduler
