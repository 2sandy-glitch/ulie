// SPDX-License-Identifier: Apache-2.0
// scheduler/scheduler.h: Scheduler, the token-budget step scheduler (ported from spike S3).
#pragma once

#include <cstddef>
#include <cstdint>
#include <deque>
#include <unordered_map>
#include <vector>

#include "kv_cache/kv_manager.h"
#include "scheduler/executor.h"
#include "scheduler/request.h"
#include "scheduler/scheduler_config.h"
#include "scheduler/step_plan.h"
#include "ulie/status.h"

// One token budget per step, vLLM V1 style (credited; Apache-2.0), as proven in spike S3
// (spikes/s3-paged-scheduler/engine.py, the oracle of the trace-replay test):
//   1. Running requests first, in admission order. Each gets min(remaining tokens, budget left):
//      1 for a decode, a chunk for a part-done prefill. If its KV slots cannot be reserved, the
//      latest admitted running request is preempted (recompute: blocks freed, num_computed = 0,
//      back to the FRONT of the waiting queue) until they can, or until the request itself is
//      the victim.
//   2. Only if nobody was preempted this step: waiting requests in FCFS order while budget is
//      left and fewer than max_num_seqs are running. A prompt longer than the budget left gets a
//      chunk (chunked prefill). The first request whose slots do not fit stops admission.
// Pure CPU logic, no device calls. One engine thread owns it and the KvManager (D28).

namespace ulie::scheduler {

class Scheduler {
public:
    // kv must outlive the scheduler; the scheduler is its only user of allocate_slots/free.
    static Result<Scheduler> create(const SchedulerConfig& config, kv::KvManager& kv);

    // Queues a request (FCFS). kInvalidArgument for an empty prompt, max_new_tokens < 1 or more
    // sequences (Request::choices) than max_num_seqs; kAlreadyExists for an id already queued or
    // running; kResourceExhausted when its max_tokens() could never fit in the whole pool
    // (rejected at the door, as S3 does), in no-evict mode with all its choices.
    Status add(Request request);

    // Removes a waiting or running request at a step boundary and frees its blocks. kNotFound
    // when unknown. Returns nothing else: the caller already knows the id. Before the fork this
    // drops the request's choices too; after it, each sequence is aborted by its own id.
    Status abort(RequestId id);

    // Plans the next step. An empty plan with has_work() true means no request can make progress
    // (a deadlock); the caller reports it. kInternal if the KV manager fails unexpectedly.
    Result<StepPlan> schedule();

    // Applies one executed step: num_computed += n for every item, appends the sampled token of
    // each item whose chunk reached the end of its tokens, then finishes requests that reached
    // max_new_tokens (blocks freed) and returns them, in plan order. A request with choices that
    // completed its prompt is forked first: each choice becomes a running request right behind it,
    // with the same prompt, its own first token and shared KV blocks. kInvalidArgument if a sample
    // is missing for a completed chunk or given for an incomplete one or unknown request.
    Result<std::vector<Request>> update(const StepPlan& plan, const StepResult& result);

    [[nodiscard]] bool has_work() const noexcept { return !waiting_.empty() || !running_.empty(); }

    // nullptr when the id is not waiting or running.
    [[nodiscard]] const Request* find(RequestId id) const;

    [[nodiscard]] const std::vector<RequestId>& running() const noexcept { return running_; }

    [[nodiscard]] const std::deque<RequestId>& waiting() const noexcept { return waiting_; }

    // The same in sequences: a request with choices counts as all of them.
    [[nodiscard]] std::size_t running_sequences() const;
    [[nodiscard]] std::size_t waiting_sequences() const;

    [[nodiscard]] const SchedulerConfig& config() const noexcept { return config_; }

    [[nodiscard]] uint64_t num_steps() const noexcept { return steps_; }

    [[nodiscard]] uint64_t num_preemptions() const noexcept { return preemptions_; }

    // Prefix caching counters since start, in tokens: tokens of admitted requests looked up, and
    // tokens served from the cache (vLLM's prefix_cache_queries and prefix_cache_hits).
    [[nodiscard]] uint64_t prefix_query_tokens() const noexcept { return prefix_queries_; }

    [[nodiscard]] uint64_t prefix_hit_tokens() const noexcept { return prefix_hits_; }

    // Scheduler and KV invariants, checked between steps (after update): the KV manager's own
    // check; every request in exactly one queue with a matching state; a running request's KV
    // table holds exactly num_computed tokens; a waiting or preempted request holds no table;
    // num_computed <= num_tokens; output <= max_new_tokens; running sequences <= max_num_seqs.
    // kInternal naming the first broken rule.
    [[nodiscard]] Status check_invariants() const;

private:
    Scheduler(const SchedulerConfig& config, kv::KvManager& kv) : config_(config), kv_(&kv) {}

    [[nodiscard]] int64_t tokens_for(const Request& r, int64_t budget) const;
    [[nodiscard]] bool fits_no_evict(const Request& candidate) const;
    [[nodiscard]] int64_t blocks_to_finish(const Request& r) const;
    Status preempt(RequestId victim);
    Status fork_choices(RequestId id, const std::unordered_map<RequestId, TokenId>& sampled);

    SchedulerConfig config_;
    kv::KvManager* kv_;
    std::unordered_map<RequestId, Request> requests_;  // waiting and running only
    std::deque<RequestId> waiting_;
    std::vector<RequestId> running_;  // admission order; the back is the latest admitted
    uint64_t steps_ = 0;
    uint64_t preemptions_ = 0;
    uint64_t prefix_queries_ = 0;
    uint64_t prefix_hits_ = 0;
};

}  // namespace ulie::scheduler
