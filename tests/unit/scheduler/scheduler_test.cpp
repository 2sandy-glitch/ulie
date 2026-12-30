// SPDX-License-Identifier: Apache-2.0
// scheduler_test.cpp: the token-budget step rules one at a time (budget split, decode-first,
// chunked prefill, preemption choice, finish frees blocks, max_num_seqs, caps, admission).

#include "scheduler/scheduler.h"

#include <cstdint>
#include <memory>
#include <numeric>
#include <utility>
#include <vector>

#include <gtest/gtest.h>

#include "kv_cache/kv_manager.h"
#include "scheduler/fake_executor.h"

namespace ulie::scheduler {
namespace {

Request make_req(RequestId id, int32_t prompt_len, int64_t max_new) {
    Request r;
    r.id = id;
    r.prompt.resize(static_cast<size_t>(prompt_len));
    std::iota(r.prompt.begin(), r.prompt.end(), static_cast<TokenId>(100 * id));
    r.max_new_tokens = max_new;
    return r;
}

// Owns a KV manager (stable address) and a scheduler over it; step() runs one fake step.
class Harness {
public:
    Harness(const SchedulerConfig& config, int32_t num_blocks, int32_t block_size)
        : kv_(std::make_unique<kv::KvManager>(
              kv::KvManager::create({.num_blocks = num_blocks, .block_size = block_size}).value())),
          sched_(Scheduler::create(config, *kv_).value()) {}

    Scheduler& sched() { return sched_; }

    kv::KvManager& kv() { return *kv_; }

    // schedule + fake execute + update; returns the plan, appends finished ids.
    StepPlan step(std::vector<RequestId>* finished = nullptr) {
        StepPlan plan = sched_.schedule().value();
        EXPECT_TRUE(check_plan_limits(plan, sched_.config()).ok());
        const StepResult res = exec_.execute(plan, sched_, *kv_).value();
        auto done = sched_.update(plan, res).value();
        for (const Request& r : done) {
            if (finished != nullptr) {
                finished->push_back(r.id);
            }
        }
        const Status inv = sched_.check_invariants();
        EXPECT_TRUE(inv.ok()) << inv.to_string();
        return plan;
    }

private:
    std::unique_ptr<kv::KvManager> kv_;
    Scheduler sched_;
    FakeExecutor exec_{50000};
};

std::vector<ScheduledItem> items(std::initializer_list<ScheduledItem> list) {
    return list;
}

TEST(Scheduler, BudgetSplitsAcrossWaitingRequests) {
    Harness h({.max_num_batched_tokens = 10, .max_num_seqs = 8}, 64, 4);
    ASSERT_TRUE(h.sched().add(make_req(1, 4, 3)).ok());
    ASSERT_TRUE(h.sched().add(make_req(2, 8, 3)).ok());
    ASSERT_TRUE(h.sched().add(make_req(3, 2, 3)).ok());
    const StepPlan p = h.step();
    EXPECT_EQ(p.items, items({{.id = 1, .num_computed = 0, .num_tokens = 4},
                              {.id = 2, .num_computed = 0, .num_tokens = 6}}));
    EXPECT_EQ(p.total_tokens(), 10);
    EXPECT_EQ(h.sched().waiting().size(), 1U);  // request 3 waits: budget used up
}

TEST(Scheduler, DecodeFirstThenWaiting) {
    Harness h({.max_num_batched_tokens = 8, .max_num_seqs = 8}, 64, 4);
    ASSERT_TRUE(h.sched().add(make_req(1, 3, 5)).ok());
    ASSERT_TRUE(h.sched().add(make_req(2, 3, 5)).ok());
    h.step();  // both prefilled, both sampled
    ASSERT_TRUE(h.sched().add(make_req(3, 20, 2)).ok());
    const StepPlan p = h.step();
    EXPECT_EQ(p.items, items({{.id = 1, .num_computed = 3, .num_tokens = 1},
                              {.id = 2, .num_computed = 3, .num_tokens = 1},
                              {.id = 3, .num_computed = 0, .num_tokens = 6}}));
}

TEST(Scheduler, ChunkedPrefillSamplesOnlyAtTheEnd) {
    Harness h({.max_num_batched_tokens = 4, .max_num_seqs = 8}, 64, 4);
    ASSERT_TRUE(h.sched().add(make_req(1, 10, 2)).ok());
    EXPECT_EQ(h.step().items, items({{.id = 1, .num_computed = 0, .num_tokens = 4}}));
    EXPECT_TRUE(h.sched().find(1)->output.empty());
    EXPECT_EQ(h.step().items, items({{.id = 1, .num_computed = 4, .num_tokens = 4}}));
    EXPECT_EQ(h.step().items, items({{.id = 1, .num_computed = 8, .num_tokens = 2}}));
    EXPECT_EQ(h.sched().find(1)->output.size(), 1U);
    std::vector<RequestId> finished;
    EXPECT_EQ(h.step(&finished).items, items({{.id = 1, .num_computed = 10, .num_tokens = 1}}));
    EXPECT_EQ(finished, std::vector<RequestId>{1});
}

TEST(Scheduler, PreemptsTheLatestAdmittedAndRecomputesIt) {
    // 4 blocks of 2 tokens: A and B take 2 blocks each; at step 2 A needs a third block.
    Harness h({.max_num_batched_tokens = 100, .max_num_seqs = 8}, 4, 2);
    ASSERT_TRUE(h.sched().add(make_req(1, 3, 5)).ok());
    ASSERT_TRUE(h.sched().add(make_req(2, 3, 5)).ok());
    h.step();
    h.step();
    const StepPlan p = h.step();
    EXPECT_EQ(p.items, items({{.id = 1, .num_computed = 4, .num_tokens = 1}}));
    EXPECT_EQ(p.preempted, std::vector<RequestId>{2});
    const Request* b = h.sched().find(2);
    ASSERT_NE(b, nullptr);
    EXPECT_EQ(b->state, RequestState::kPreempted);
    EXPECT_EQ(b->num_computed, 0);
    EXPECT_EQ(b->output.size(), 2U);  // keeps its output; recomputes prompt + output
    EXPECT_EQ(b->preemptions, 1);
    EXPECT_EQ(h.kv().table(2), nullptr);
    EXPECT_EQ(h.sched().waiting().front(), 2U);
    EXPECT_EQ(h.sched().num_preemptions(), 1U);
}

TEST(Scheduler, NoAdmissionInAStepThatPreempted) {
    // Budget 2, 3 blocks of 2. At step 2 request 1 takes the last block and request 2 is its own
    // victim. A 1-token chunk of request 2 would fit in the block it just freed, but a step that
    // preempted admits nothing (S3); it is admitted again one step later.
    Harness h({.max_num_batched_tokens = 2, .max_num_seqs = 8}, 3, 2);
    ASSERT_TRUE(h.sched().add(make_req(1, 1, 4)).ok());
    ASSERT_TRUE(h.sched().add(make_req(2, 1, 4)).ok());
    h.step();
    h.step();
    StepPlan p = h.step();
    EXPECT_EQ(p.items, items({{.id = 1, .num_computed = 2, .num_tokens = 1}}));
    EXPECT_EQ(p.preempted, std::vector<RequestId>{2});
    EXPECT_EQ(h.kv().pool().num_free(), 1);
    p = h.step();
    EXPECT_EQ(p.items, items({{.id = 1, .num_computed = 3, .num_tokens = 1},
                              {.id = 2, .num_computed = 0, .num_tokens = 1}}));
    EXPECT_TRUE(p.preempted.empty());
}

TEST(Scheduler, SelfPreemptionStopsTheRunningPass) {
    // Requests 1 and 2 both decode; with a full pool 1 fits in its block, 2 needs a new one and
    // is the last running request, so it is its own victim.
    Harness h({.max_num_batched_tokens = 100, .max_num_seqs = 8}, 3, 2);
    ASSERT_TRUE(h.sched().add(make_req(1, 1, 3)).ok());  // 1 block for its prompt
    ASSERT_TRUE(h.sched().add(make_req(2, 4, 2)).ok());  // 2 blocks for its prompt
    h.step();  // 1: 1 token in block a; 2: 4 tokens in blocks b, c. Pool empty
    const StepPlan p = h.sched().schedule().value();
    EXPECT_EQ(p.items, items({{.id = 1, .num_computed = 1, .num_tokens = 1}}));
    EXPECT_EQ(p.preempted, std::vector<RequestId>{2});
}

TEST(Scheduler, FinishFreesBlocks) {
    Harness h({.max_num_batched_tokens = 100, .max_num_seqs = 8}, 8, 4);
    ASSERT_TRUE(h.sched().add(make_req(1, 6, 2)).ok());
    std::vector<RequestId> finished;
    h.step(&finished);
    EXPECT_EQ(h.kv().pool().num_free(), 6);
    h.step(&finished);
    EXPECT_EQ(finished, std::vector<RequestId>{1});
    EXPECT_FALSE(h.sched().has_work());
    EXPECT_EQ(h.kv().num_requests(), 0U);
    EXPECT_EQ(h.kv().pool().num_free(), 8);
}

TEST(Scheduler, FinishedOutputMatchesTheFakeReference) {
    const Request r = make_req(7, 5, 4);
    std::vector<Request> done;
    FakeExecutor exec(50000);
    Harness h({.max_num_batched_tokens = 3, .max_num_seqs = 8}, 8, 2);
    ASSERT_TRUE(h.sched().add(r).ok());
    for (int guard = 0; guard < 100 && h.sched().has_work(); ++guard) {  // a deadlock fails
        const StepPlan plan = h.sched().schedule().value();
        const StepResult res = exec.execute(plan, h.sched(), h.kv()).value();
        std::vector<Request> finished = h.sched().update(plan, res).value();
        for (Request& d : finished) {
            done.push_back(std::move(d));
        }
    }
    ASSERT_EQ(done.size(), 1U);
    EXPECT_EQ(done[0].output, fake_reference(r.prompt, r.max_new_tokens, 50000));
    EXPECT_EQ(done[0].state, RequestState::kFinished);
}

TEST(Scheduler, MaxNumSeqsCapsAdmission) {
    Harness h({.max_num_batched_tokens = 100, .max_num_seqs = 2}, 64, 4);
    for (RequestId id = 1; id <= 3; ++id) {
        ASSERT_TRUE(h.sched().add(make_req(id, 2, 4)).ok());
    }
    EXPECT_EQ(h.step().items.size(), 2U);
    EXPECT_EQ(h.step().items.size(), 2U);
    EXPECT_EQ(h.sched().running().size(), 2U);
    EXPECT_EQ(h.sched().waiting().front(), 3U);
}

TEST(Scheduler, AdmissionIsFcfsAndStopsAtTheFirstMiss) {
    // Request 1 cannot fit its chunk (needs 3 blocks, 2 free); request 2 would fit but waits.
    Harness h({.max_num_batched_tokens = 100, .max_num_seqs = 8}, 4, 2);
    ASSERT_TRUE(h.sched().add(make_req(9, 4, 1)).ok());   // takes 2 blocks
    h.step();                                             // ... and finishes; pool free again
    ASSERT_TRUE(h.sched().add(make_req(10, 3, 2)).ok());  // 2 blocks
    h.step();
    ASSERT_TRUE(h.sched().add(make_req(1, 5, 1)).ok());  // 3 blocks: no room now
    ASSERT_TRUE(h.sched().add(make_req(2, 1, 1)).ok());  // 1 block: would fit
    const StepPlan p = h.step();
    EXPECT_EQ(p.items, items({{.id = 10, .num_computed = 3, .num_tokens = 1}}));
    EXPECT_EQ(h.sched().waiting().size(), 2U);
}

TEST(Scheduler, LongPrefillCapLimitsAChunk) {
    Harness h({.max_num_batched_tokens = 100, .max_num_seqs = 8, .long_prefill_token_threshold = 3},
              64, 4);
    ASSERT_TRUE(h.sched().add(make_req(1, 7, 1)).ok());
    ASSERT_TRUE(h.sched().add(make_req(2, 2, 1)).ok());
    EXPECT_EQ(h.step().items, items({{.id = 1, .num_computed = 0, .num_tokens = 3},
                                     {.id = 2, .num_computed = 0, .num_tokens = 2}}));
    EXPECT_EQ(h.step().items, items({{.id = 1, .num_computed = 3, .num_tokens = 3}}));
}

TEST(Scheduler, ChunkingOffSchedulesAllRemainingTokensOrWaits) {
    const SchedulerConfig on{.max_num_batched_tokens = 10, .max_num_seqs = 8};
    SchedulerConfig off = on;
    off.enable_chunked_prefill = false;
    Harness chunked(on, 64, 4);
    Harness whole(off, 64, 4);
    for (Harness* h : {&chunked, &whole}) {
        ASSERT_TRUE(h->sched().add(make_req(1, 4, 3)).ok());
        ASSERT_TRUE(h->sched().add(make_req(2, 5, 2)).ok());
        ASSERT_TRUE(h->sched().add(make_req(3, 3, 1)).ok());
    }
    // On: request 3 gets the last budget token as a chunk. Off: it waits for room for all 3.
    EXPECT_EQ(chunked.step().items, items({{.id = 1, .num_computed = 0, .num_tokens = 4},
                                           {.id = 2, .num_computed = 0, .num_tokens = 5},
                                           {.id = 3, .num_computed = 0, .num_tokens = 1}}));
    EXPECT_EQ(whole.step().items, items({{.id = 1, .num_computed = 0, .num_tokens = 4},
                                         {.id = 2, .num_computed = 0, .num_tokens = 5}}));
    std::vector<RequestId> finished;
    EXPECT_EQ(whole.step(&finished).items, items({{.id = 1, .num_computed = 4, .num_tokens = 1},
                                                  {.id = 2, .num_computed = 5, .num_tokens = 1},
                                                  {.id = 3, .num_computed = 0, .num_tokens = 3}}));
    // Never a part-done prefill with chunking off.
    for (int guard = 0; guard < 100 && whole.sched().has_work(); ++guard) {
        for (const ScheduledItem& it : whole.step(&finished).items) {
            const Request* r = whole.sched().find(it.id);
            if (r != nullptr && it.num_computed < static_cast<int64_t>(r->prompt.size())) {
                EXPECT_EQ(it.num_computed + it.num_tokens, r->num_tokens());
            }
        }
    }
    EXPECT_EQ(finished.size(), 3U);
}

TEST(Scheduler, ChunkingOffRefusesWhatCouldNeverBeScheduledWhole) {
    SchedulerConfig off{.max_num_batched_tokens = 8, .max_num_seqs = 8};
    off.enable_chunked_prefill = false;
    Harness h(off, 64, 4);
    EXPECT_EQ(h.sched().add(make_req(1, 6, 3)).code(), ErrorCode::kInvalidArgument);  // 9 > 8
    EXPECT_TRUE(h.sched().add(make_req(2, 6, 2)).ok());                               // 8 fits
    SchedulerConfig bad = off;
    bad.long_prefill_token_threshold = 4;  // a chunk cap without chunking
    auto kv = kv::KvManager::create({.num_blocks = 4, .block_size = 2}).value();
    EXPECT_EQ(Scheduler::create(bad, kv).status().code(), ErrorCode::kInvalidArgument);
}

TEST(Scheduler, PrefixCacheSkipsTheCachedBlocksOfALaterRequest) {
    SchedulerConfig cfg{.max_num_batched_tokens = 64, .max_num_seqs = 8};
    cfg.enable_prefix_caching = true;
    Harness h(cfg, 64, 4);
    Request a = make_req(1, 10, 2);  // tokens 100..109
    Request b = a;
    b.id = 2;
    b.prompt.push_back(7);  // same 10 tokens, then one more
    Request same = a;
    same.id = 3;  // the very same prompt: only 2 full blocks may attach, the rest is computed
    ASSERT_TRUE(h.sched().add(a).ok());
    EXPECT_EQ(h.step().items, items({{.id = 1, .num_computed = 0, .num_tokens = 10}}));
    ASSERT_TRUE(h.sched().add(b).ok());
    ASSERT_TRUE(h.sched().add(same).ok());
    // Blocks [100..103] and [104..107] are cached; 8 tokens of each new request are skipped.
    EXPECT_EQ(h.step().items, items({{.id = 1, .num_computed = 10, .num_tokens = 1},
                                     {.id = 2, .num_computed = 8, .num_tokens = 3},
                                     {.id = 3, .num_computed = 8, .num_tokens = 2}}));
    EXPECT_EQ(h.sched().prefix_query_tokens(), 10U + 11U + 10U);
    EXPECT_EQ(h.sched().prefix_hit_tokens(), 16U);
}

TEST(Scheduler, PrefixCacheAlwaysComputesTheLastToken) {
    SchedulerConfig cfg{.max_num_batched_tokens = 64, .max_num_seqs = 8};
    cfg.enable_prefix_caching = true;
    Harness h(cfg, 64, 4);
    std::vector<RequestId> finished;
    ASSERT_TRUE(h.sched().add(make_req(1, 8, 1)).ok());  // exactly 2 blocks
    (void)h.step(&finished);
    ASSERT_EQ(finished.size(), 1U);
    ASSERT_TRUE(h.sched().add(make_req(1, 8, 1)).ok());  // same id and prompt, after it ended
    // A whole-prompt hit would leave nothing to compute: the last block is computed again.
    EXPECT_EQ(h.step(&finished).items, items({{.id = 1, .num_computed = 4, .num_tokens = 4}}));
}

TEST(Scheduler, PrefixCacheOffSchedulesFromZero) {
    Harness h({.max_num_batched_tokens = 64, .max_num_seqs = 8}, 64, 4);
    ASSERT_TRUE(h.sched().add(make_req(1, 10, 2)).ok());
    (void)h.step();
    Request b = make_req(1, 10, 2);
    b.id = 2;
    ASSERT_TRUE(h.sched().add(b).ok());
    EXPECT_EQ(h.step().items, items({{.id = 1, .num_computed = 10, .num_tokens = 1},
                                     {.id = 2, .num_computed = 0, .num_tokens = 10}}));
    EXPECT_EQ(h.sched().prefix_hit_tokens(), 0U);
}

TEST(Scheduler, NoEvictAdmitsOnlyWhatCanFinish) {
    // 4 blocks of 2: each request needs 3 blocks at max_tokens (3 + 3 = 6 tokens).
    Harness h(
        {.max_num_batched_tokens = 100, .max_num_seqs = 8, .admission = AdmissionMode::kNoEvict}, 4,
        2);
    ASSERT_TRUE(h.sched().add(make_req(1, 3, 3)).ok());
    ASSERT_TRUE(h.sched().add(make_req(2, 3, 3)).ok());
    std::vector<RequestId> finished;
    EXPECT_EQ(h.step(&finished).items.size(), 1U);  // recompute mode would admit both
    for (int guard = 0; guard < 100 && h.sched().has_work(); ++guard) {  // a deadlock fails
        EXPECT_TRUE(h.step(&finished).preempted.empty());
    }
    EXPECT_EQ(finished, (std::vector<RequestId>{1, 2}));
    EXPECT_EQ(h.sched().num_preemptions(), 0U);
}

TEST(Scheduler, AddRejectsBadRequests) {
    Harness h({}, 4, 2);
    EXPECT_EQ(h.sched().add(make_req(1, 0, 1)).code(), ErrorCode::kInvalidArgument);
    EXPECT_EQ(h.sched().add(make_req(1, 2, 0)).code(), ErrorCode::kInvalidArgument);
    EXPECT_EQ(h.sched().add(make_req(1, 8, 1)).code(), ErrorCode::kResourceExhausted);
    ASSERT_TRUE(h.sched().add(make_req(1, 7, 1)).ok());  // exactly fills the pool
    EXPECT_EQ(h.sched().add(make_req(1, 2, 1)).code(), ErrorCode::kAlreadyExists);
    Request half = make_req(2, 2, 1);
    half.num_computed = 1;
    EXPECT_EQ(h.sched().add(half).code(), ErrorCode::kInvalidArgument);
}

TEST(Scheduler, ConfigIsValidated) {
    auto kv = kv::KvManager::create({.num_blocks = 4, .block_size = 2}).value();
    EXPECT_FALSE(Scheduler::create({.max_num_batched_tokens = 0}, kv).ok());
    EXPECT_FALSE(Scheduler::create({.max_num_seqs = 0}, kv).ok());
    EXPECT_FALSE(Scheduler::create({.long_prefill_token_threshold = -1}, kv).ok());
}

TEST(Scheduler, AbortFreesBlocksAtAStepBoundary) {
    Harness h({.max_num_batched_tokens = 4, .max_num_seqs = 8}, 16, 2);
    ASSERT_TRUE(h.sched().add(make_req(1, 9, 3)).ok());
    ASSERT_TRUE(h.sched().add(make_req(2, 3, 3)).ok());
    h.step();  // 1 is mid-prompt (4 of 9)
    ASSERT_TRUE(h.sched().abort(1).ok());
    ASSERT_TRUE(h.sched().abort(2).ok());  // still waiting
    EXPECT_EQ(h.sched().abort(2).code(), ErrorCode::kNotFound);
    EXPECT_FALSE(h.sched().has_work());
    EXPECT_EQ(h.kv().pool().num_free(), 16);
    EXPECT_TRUE(h.sched().check_invariants().ok());
}

TEST(Scheduler, UpdateRejectsResultsThatDoNotMatchThePlan) {
    Harness h({.max_num_batched_tokens = 4, .max_num_seqs = 8}, 16, 2);
    ASSERT_TRUE(h.sched().add(make_req(1, 2, 3)).ok());
    ASSERT_TRUE(h.sched().add(make_req(2, 5, 3)).ok());
    const StepPlan plan = h.sched().schedule().value();  // 1: 2 tokens (ends), 2: 2 of 5
    EXPECT_EQ(h.sched().update(plan, {}).status().code(), ErrorCode::kInvalidArgument);
    EXPECT_EQ(h.sched().update(plan, {.sampled = {{1, 5}, {2, 6}}}).status().code(),
              ErrorCode::kInvalidArgument);
    EXPECT_EQ(h.sched().update(plan, {.sampled = {{1, 5}, {9, 6}}}).status().code(),
              ErrorCode::kInvalidArgument);
    EXPECT_EQ(h.sched().update(plan, {.sampled = {{1, 5}, {1, 6}}}).status().code(),
              ErrorCode::kInvalidArgument);
    EXPECT_EQ(h.sched().find(1)->num_computed, 0);  // nothing applied
    ASSERT_TRUE(h.sched().update(plan, {.sampled = {{1, 5}}}).ok());
    EXPECT_EQ(h.sched().find(1)->output, std::vector<TokenId>{5});
    EXPECT_EQ(h.sched().find(2)->num_computed, 2);
    // The same plan again no longer matches the requests' progress.
    EXPECT_EQ(h.sched().update(plan, {.sampled = {{1, 5}}}).status().code(),
              ErrorCode::kInvalidArgument);
}

TEST(Scheduler, StateNames) {
    EXPECT_EQ(request_state_name(RequestState::kWaiting), "waiting");
    EXPECT_EQ(request_state_name(RequestState::kRunning), "running");
    EXPECT_EQ(request_state_name(RequestState::kPreempted), "preempted");
    EXPECT_EQ(request_state_name(RequestState::kFinished), "finished");
}

// ---- n > 1: one prompt, several sequences (ST3) ------------------------------------------------

Request make_group(RequestId id, int32_t prompt_len, int64_t max_new,
                   std::vector<RequestId> choices) {
    Request r = make_req(id, prompt_len, max_new);
    r.choices = std::move(choices);
    return r;
}

TEST(SchedulerChoices, ThePromptIsPrefilledOnceThenEveryChoiceDecodes) {
    Harness h({.max_num_batched_tokens = 6, .max_num_seqs = 8}, 64, 4);
    ASSERT_TRUE(h.sched().add(make_group(1, 10, 3, {11, 12, 13})).ok());
    EXPECT_EQ(h.sched().waiting_sequences(), 4U);
    EXPECT_EQ(h.step().items, items({{.id = 1, .num_computed = 0, .num_tokens = 6}}));
    EXPECT_EQ(h.sched().running_sequences(), 4U);  // the slots are taken from the start
    EXPECT_EQ(h.sched().find(11), nullptr);        // no sequence before the prompt is done
    EXPECT_EQ(h.step().items, items({{.id = 1, .num_computed = 6, .num_tokens = 4}}));

    // Forked: 10 tokens in 3 blocks, each held by all four sequences, no block copied yet.
    ASSERT_EQ(h.sched().running(), (std::vector<RequestId>{1, 11, 12, 13}));
    EXPECT_EQ(h.kv().pool().num_used(), 3);
    for (const kv::BlockId b : h.kv().table(1)->blocks()) {
        EXPECT_EQ(h.kv().pool().ref_count(b).value(), 4);
    }
    // Every choice got its own first token.
    EXPECT_NE(h.sched().find(1)->output, h.sched().find(11)->output);

    // The next step writes into the shared partial block: all but the last holder copy it.
    const StepPlan p = h.step();
    EXPECT_EQ(p.items, items({{.id = 1, .num_computed = 10, .num_tokens = 1},
                              {.id = 11, .num_computed = 10, .num_tokens = 1},
                              {.id = 12, .num_computed = 10, .num_tokens = 1},
                              {.id = 13, .num_computed = 10, .num_tokens = 1}}));
    EXPECT_EQ(p.copies.size(), 3U);
    EXPECT_EQ(h.kv().pool().num_used(), 2 + 4);  // two shared full blocks, one own block each
    std::vector<RequestId> finished;
    h.step(&finished);
    EXPECT_EQ(finished, (std::vector<RequestId>{1, 11, 12, 13}));
    EXPECT_EQ(h.kv().pool().num_used(), 0);
}

TEST(SchedulerChoices, AWholeNumberOfBlocksNeedsNoCopyAndOneTokenEndsAtTheFork) {
    Harness h({.max_num_batched_tokens = 64, .max_num_seqs = 8}, 64, 4);
    ASSERT_TRUE(h.sched().add(make_group(1, 8, 2, {11})).ok());
    h.step();
    EXPECT_TRUE(h.step().copies.empty());
    ASSERT_TRUE(h.sched().add(make_group(2, 5, 1, {21, 22})).ok());
    std::vector<RequestId> finished;
    h.step(&finished);  // max_new_tokens = 1: done with the prompt
    EXPECT_EQ(finished, (std::vector<RequestId>{2, 21, 22}));
    EXPECT_FALSE(h.sched().has_work());
    EXPECT_EQ(h.kv().pool().num_used(), 0);
}

TEST(SchedulerChoices, AGroupWaitsForAllItsSlots) {
    Harness h({.max_num_batched_tokens = 64, .max_num_seqs = 4}, 64, 4);
    ASSERT_TRUE(h.sched().add(make_req(1, 4, 2)).ok());
    ASSERT_TRUE(h.sched().add(make_req(2, 4, 9)).ok());
    ASSERT_TRUE(h.sched().add(make_group(3, 4, 2, {31, 32})).ok());
    h.step();
    EXPECT_EQ(h.sched().waiting_sequences(), 3U);  // 2 slots free, 3 needed
    h.step();                                      // request 1 ends
    EXPECT_EQ(h.step().items.back().id, 3U);
}

TEST(SchedulerChoices, NoEvictReservesEveryChoiceAndSharesThePrompt) {
    // Prompt 8 (2 shared blocks), 8 new tokens (2 blocks per choice): 3 choices need 8 blocks.
    const SchedulerConfig cfg{
        .max_num_batched_tokens = 64, .max_num_seqs = 8, .admission = AdmissionMode::kNoEvict};
    Harness tight(cfg, 7, 4);
    EXPECT_EQ(tight.sched().add(make_group(1, 8, 8, {11, 12})).code(),
              ErrorCode::kResourceExhausted);
    Harness fits(cfg, 8, 4);
    ASSERT_TRUE(fits.sched().add(make_group(1, 8, 8, {11, 12})).ok());
    ASSERT_TRUE(fits.sched().add(make_req(2, 1, 1)).ok());
    std::vector<RequestId> finished;
    while (fits.sched().has_work()) {
        ASSERT_FALSE(fits.step(&finished).items.empty());
    }
    EXPECT_EQ(finished, (std::vector<RequestId>{1, 11, 12, 2}));  // 2 waited for the blocks
    EXPECT_EQ(fits.sched().num_preemptions(), 0U);
}

TEST(SchedulerChoices, AbortBeforeAndAfterTheFork) {
    Harness h({.max_num_batched_tokens = 4, .max_num_seqs = 8}, 64, 4);
    ASSERT_TRUE(h.sched().add(make_group(1, 6, 5, {11, 12})).ok());
    h.step();
    ASSERT_TRUE(h.sched().abort(1).ok());  // half the prompt done: the whole group goes
    EXPECT_FALSE(h.sched().has_work());
    EXPECT_EQ(h.kv().pool().num_used(), 0);
    ASSERT_TRUE(h.sched().add(make_group(2, 6, 5, {21, 22})).ok());
    h.step();
    h.step();
    ASSERT_TRUE(h.sched().abort(2).ok());  // forked: only this sequence
    EXPECT_EQ(h.sched().running(), (std::vector<RequestId>{21, 22}));
    EXPECT_TRUE(h.sched().check_invariants().ok());
}

TEST(SchedulerChoices, BadGroupsAreRefused) {
    Harness h({.max_num_batched_tokens = 64, .max_num_seqs = 2}, 64, 4);
    EXPECT_EQ(h.sched().add(make_group(1, 4, 2, {11, 12})).code(), ErrorCode::kInvalidArgument);
    EXPECT_EQ(h.sched().add(make_group(1, 4, 2, {1})).code(), ErrorCode::kAlreadyExists);
    ASSERT_TRUE(h.sched().add(make_group(1, 4, 2, {11})).ok());
    EXPECT_EQ(h.sched().add(make_req(11, 4, 2)).code(), ErrorCode::kAlreadyExists);
}

}  // namespace
}  // namespace ulie::scheduler
