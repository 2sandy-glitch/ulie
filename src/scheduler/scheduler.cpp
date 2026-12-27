// SPDX-License-Identifier: Apache-2.0
// scheduler.cpp: the token-budget step scheduler, a faithful port of spike S3's Scheduler
// (spikes/s3-paged-scheduler/engine.py), itself after the vLLM V1 scheduler (Apache-2.0).

#include "scheduler/scheduler.h"

#include <algorithm>
#include <numeric>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace ulie::scheduler {
namespace {

std::string req_str(RequestId id) {
    return "request " + std::to_string(id);
}

int64_t blocks_for(int64_t tokens, int64_t block_size) {
    return (tokens + block_size - 1) / block_size;
}

// The first n tokens of prompt + output.
std::vector<TokenId> leading_tokens(const Request& r, int64_t n) {
    std::vector<TokenId> t;
    t.reserve(static_cast<size_t>(n));
    for (int64_t i = 0; i < n; ++i) {
        t.push_back(r.token_at(i));
    }
    return t;
}

}  // namespace

Result<Scheduler> Scheduler::create(const SchedulerConfig& config, kv::KvManager& kv) {
    ULIE_RETURN_IF_ERROR(validate(config));
    return Scheduler(config, kv);
}

Status Scheduler::add(Request request) {
    if (request.prompt.empty() || request.max_new_tokens < 1) {
        return Status::invalid_argument(req_str(request.id) +
                                        ": needs a prompt and max_new_tokens >= 1");
    }
    if (request.num_computed != 0 || request.done()) {
        return Status::invalid_argument(req_str(request.id) +
                                        ": must have no computed tokens and output left to make");
    }
    if (std::cmp_greater(request.width(), config_.max_num_seqs)) {
        return Status::invalid_argument(
            req_str(request.id) + ": " + std::to_string(request.width()) +
            " choices exceed max_num_seqs (" + std::to_string(config_.max_num_seqs) + ")");
    }
    std::unordered_set<RequestId> ids(request.choices.begin(), request.choices.end());
    ids.insert(request.id);
    const auto taken = [this](RequestId id) {
        return requests_.contains(id) || std::ranges::any_of(requests_, [id](const auto& r) {
                   return std::ranges::find(r.second.choices, id) != r.second.choices.end();
               });
    };
    if (ids.size() != request.width() || std::ranges::any_of(ids, taken)) {
        return Status::already_exists(req_str(request.id) + " is already queued or running");
    }
    // Reject at the door anything that could never fit (S3, memory F9).
    const int64_t least = config_.admission == AdmissionMode::kNoEvict
                              ? blocks_to_finish(request)
                              : blocks_for(request.max_tokens(), kv_->pool().block_size());
    if (least > kv_->pool().num_blocks()) {
        return Status::resource_exhausted(req_str(request.id) + ": " +
                                          std::to_string(request.max_tokens()) +
                                          " tokens can never fit in the KV pool");
    }
    if (!config_.enable_chunked_prefill && request.max_tokens() > config_.max_num_batched_tokens) {
        return Status::invalid_argument(
            req_str(request.id) + ": " + std::to_string(request.max_tokens()) +
            " tokens exceed max_num_batched_tokens (" +
            std::to_string(config_.max_num_batched_tokens) +
            ") with chunked prefill off, so it could never be scheduled whole");
    }
    request.state = RequestState::kWaiting;
    const RequestId id = request.id;
    requests_.emplace(id, std::move(request));
    waiting_.push_back(id);
    return {};
}

Status Scheduler::abort(RequestId id) {
    const auto it = requests_.find(id);
    if (it == requests_.end()) {
        return Status::not_found("abort: unknown " + req_str(id));
    }
    if (it->second.state == RequestState::kRunning) {
        std::erase(running_, id);
        ULIE_RETURN_IF_ERROR(kv_->free(id));
    } else {
        std::erase(waiting_, id);
    }
    requests_.erase(it);
    return {};
}

const Request* Scheduler::find(RequestId id) const {
    const auto it = requests_.find(id);
    return it == requests_.end() ? nullptr : &it->second;
}

int64_t Scheduler::tokens_for(const Request& r, int64_t budget) const {
    const int64_t remaining = r.num_tokens() - r.num_computed;
    if (!config_.enable_chunked_prefill) {
        return remaining;  // all or nothing; the caller checks it against the budget
    }
    int64_t n = std::min(remaining, budget);
    const int64_t cap = config_.long_prefill_token_threshold;
    if (cap > 0 && n > cap) {
        n = cap;
    }
    return n;
}

int64_t Scheduler::blocks_to_finish(const Request& r) const {
    // A table's blocks are already held (after a prefix-cache attach too), so they are not counted
    // again. A shared last block costs one more: the copy before the next write (the last holder
    // will not need it, so forked choices reserve one block too many for one step).
    const int64_t bs = kv_->pool().block_size();
    const int64_t whole = blocks_for(r.max_tokens(), bs);
    const kv::BlockTable* t = kv_->table(r.id);
    const auto held = t != nullptr ? static_cast<int64_t>(t->blocks().size()) : 0;
    const int64_t copy = t != nullptr && t->needs_copy_before_write(kv_->pool()) ? 1 : 0;
    // Each choice still to be forked shares the prompt's full blocks and owns the rest.
    const int64_t own = whole - (static_cast<int64_t>(r.prompt.size()) / bs);
    return std::max<int64_t>(0, whole - held) + copy +
           (static_cast<int64_t>(r.choices.size()) * own);
}

bool Scheduler::fits_no_evict(const Request& candidate) const {
    // Blocks still to take for every running request and the candidate to reach max_tokens.
    int64_t reserve = blocks_to_finish(candidate);
    for (const RequestId id : running_) {
        reserve += blocks_to_finish(requests_.at(id));
    }
    return reserve <= kv_->pool().num_available();
}

std::size_t Scheduler::running_sequences() const {
    return std::accumulate(
        running_.begin(), running_.end(), std::size_t{0},
        [this](std::size_t n, RequestId id) { return n + requests_.at(id).width(); });
}

std::size_t Scheduler::waiting_sequences() const {
    return std::accumulate(
        waiting_.begin(), waiting_.end(), std::size_t{0},
        [this](std::size_t n, RequestId id) { return n + requests_.at(id).width(); });
}

Status Scheduler::preempt(RequestId victim) {
    // Recompute-style preemption: drop all KV, go to the FRONT of the waiting queue (D28).
    Request& r = requests_.at(victim);
    ULIE_RETURN_IF_ERROR(kv_->free(victim));
    r.num_computed = 0;
    ++r.preemptions;
    r.state = RequestState::kPreempted;
    waiting_.push_front(victim);
    ++preemptions_;
    return {};
}

Result<StepPlan> Scheduler::schedule() {
    StepPlan plan;
    plan.step_id = steps_;
    int64_t budget = config_.max_num_batched_tokens;

    const auto reserve = [&](RequestId id, int64_t n) -> Status {
        ULIE_ASSIGN_OR_RETURN(std::vector<kv::BlockCopy> copies, kv_->allocate_slots(id, n));
        plan.copies.insert(plan.copies.end(), copies.begin(), copies.end());
        plan.items.push_back(
            {.id = id, .num_computed = requests_.at(id).num_computed, .num_tokens = n});
        return {};
    };

    // 1. Running requests first (decodes and part-done prefills).
    size_t i = 0;
    while (i < running_.size() && budget > 0) {
        const RequestId id = running_[i];
        const int64_t n = tokens_for(requests_.at(id), budget);
        if (n > budget) {
            break;  // chunking off: this request waits for a step with room for all of it
        }
        bool scheduled = true;
        while (!kv_->can_allocate(id, n)) {
            // FCFS: the victim is the LAST running request. It is never one already scheduled
            // this step (those sit before index i).
            const RequestId victim = running_.back();
            running_.pop_back();
            ULIE_RETURN_IF_ERROR(preempt(victim));
            plan.preempted.push_back(victim);
            if (victim == id) {
                scheduled = false;
                break;
            }
        }
        if (!scheduled) {
            break;
        }
        ULIE_RETURN_IF_ERROR(reserve(id, n));
        budget -= n;
        ++i;
    }

    // 2. Waiting requests, only if nobody was preempted this step.
    if (plan.preempted.empty()) {
        size_t sequences = running_sequences();
        while (!waiting_.empty() && budget > 0) {
            const RequestId id = waiting_.front();
            Request& r = requests_.at(id);
            // Slots for every choice at once, so the fork can never exceed max_num_seqs.
            if (sequences + r.width() > static_cast<size_t>(config_.max_num_seqs)) {
                break;
            }
            int64_t hit = 0;
            if (config_.enable_prefix_caching) {
                // Whole cached blocks, but never every token: the last one is computed so the
                // step has logits to sample from.
                ULIE_ASSIGN_OR_RETURN(hit, kv_->attach_prefix(id, leading_tokens(r, r.num_tokens()),
                                                              {}, r.num_tokens() - 1));
                r.num_computed = hit;
            }
            const int64_t n = tokens_for(r, budget);  // chunk if needed
            const bool admit = n <= budget &&  // chunking off: FCFS, nobody behind jumps ahead
                               (config_.admission != AdmissionMode::kNoEvict || fits_no_evict(r)) &&
                               kv_->can_allocate(id, n);
            if (!admit) {
                if (hit > 0) {  // give the cached blocks back; they stay cached
                    ULIE_RETURN_IF_ERROR(kv_->free(id));
                    r.num_computed = 0;
                }
                break;
            }
            if (config_.enable_prefix_caching) {
                // A preempted request finds its own blocks again: that is not a cached prompt.
                r.cached_tokens = r.preemptions == 0 ? hit : r.cached_tokens;
                prefix_queries_ += static_cast<uint64_t>(r.num_tokens());
                prefix_hits_ += static_cast<uint64_t>(hit);
            }
            ULIE_RETURN_IF_ERROR(reserve(id, n));
            waiting_.pop_front();
            running_.push_back(id);
            r.state = RequestState::kRunning;
            sequences += r.width();
            budget -= n;
        }
    }
    return plan;
}

Result<std::vector<Request>> Scheduler::update(const StepPlan& plan, const StepResult& result) {
    // Check everything first, so a bad result changes nothing.
    std::unordered_map<RequestId, TokenId> sampled;
    for (const auto& [id, token] : result.sampled) {
        if (!sampled.emplace(id, token).second) {
            return Status::invalid_argument("update: two samples for " + req_str(id));
        }
    }
    size_t used = 0;
    for (const ScheduledItem& it : plan.items) {
        const auto r = requests_.find(it.id);
        if (r == requests_.end() || r->second.state != RequestState::kRunning ||
            r->second.num_computed != it.num_computed) {
            return Status::invalid_argument("update: the plan does not match " + req_str(it.id));
        }
        const bool completes = it.num_computed + it.num_tokens == r->second.num_tokens();
        const bool has_sample = sampled.contains(it.id);
        const auto choices = static_cast<size_t>(std::ranges::count_if(
            r->second.choices, [&](RequestId c) { return sampled.contains(c); }));
        if (completes != has_sample || choices != (completes ? r->second.choices.size() : 0)) {
            return Status::invalid_argument(
                "update: " + req_str(it.id) +
                (completes ? " reached its end but has no sample" : " got a sample mid-prompt"));
        }
        used += (has_sample ? 1 : 0) + choices;
    }
    if (used != sampled.size()) {
        return Status::invalid_argument("update: a sample names a request not in the plan");
    }

    const int64_t bs = kv_->pool().block_size();
    for (const ScheduledItem& it : plan.items) {
        Request& r = requests_.at(it.id);
        const int64_t before = r.num_computed;
        r.num_computed += it.num_tokens;
        // Cache the blocks this step filled (their KV is now written), before a finished request
        // frees them below; freed keyed blocks stay findable until reused.
        if (config_.enable_prefix_caching && r.num_computed / bs > before / bs) {
            ULIE_RETURN_IF_ERROR(
                kv_->register_full_blocks(it.id, leading_tokens(r, r.num_computed), {}));
        }
        if (const auto s = sampled.find(it.id); s != sampled.end()) {
            r.output.push_back(s->second);
        }
        // Sliding window (T37): blocks the request's next token can no longer see go back.
        if (config_.kv_free_window > 0 && !r.done()) {
            ULIE_RETURN_IF_ERROR(kv_->free_outside_window(it.id, config_.kv_free_window).status());
        }
    }
    std::vector<RequestId> stepped;
    for (const ScheduledItem& it : plan.items) {
        stepped.push_back(it.id);
        if (sampled.contains(it.id) && !requests_.at(it.id).choices.empty()) {
            const std::vector<RequestId>& choices = requests_.at(it.id).choices;
            stepped.insert(stepped.end(), choices.begin(), choices.end());
            ULIE_RETURN_IF_ERROR(fork_choices(it.id, sampled));
        }
    }
    std::vector<Request> done;
    for (const RequestId id : stepped) {
        const auto r = requests_.find(id);
        if (r == requests_.end() || !r->second.done()) {
            continue;
        }
        std::erase(running_, id);
        ULIE_RETURN_IF_ERROR(kv_->free(id));
        r->second.state = RequestState::kFinished;
        done.push_back(std::move(r->second));
        requests_.erase(r);
    }
    ++steps_;
    return done;
}

Status Scheduler::fork_choices(RequestId id,
                               const std::unordered_map<RequestId, TokenId>& sampled) {
    const std::vector<RequestId> choices = std::exchange(requests_.at(id).choices, {});
    auto at = std::ranges::find(running_, id) - running_.begin();
    for (const RequestId child : choices) {
        ULIE_RETURN_IF_ERROR(kv_->fork(id, child));
        Request c = requests_.at(id);  // the prompt, its progress and the running state
        c.id = child;
        c.output = {sampled.at(child)};
        c.preemptions = 0;
        requests_.emplace(child, std::move(c));
        running_.insert(running_.begin() + ++at, child);
    }
    return {};
}

Status Scheduler::check_invariants() const {
    ULIE_RETURN_IF_ERROR(kv_->check_invariants());
    if (running_sequences() > static_cast<size_t>(config_.max_num_seqs)) {
        return Status::internal("more running requests than max_num_seqs");
    }
    if (running_.size() + waiting_.size() != requests_.size()) {
        return Status::internal("queues and request map disagree (a request in two queues?)");
    }
    std::unordered_map<RequestId, int> seen;
    for (const RequestId id : running_) {
        ++seen[id];
        const auto r = requests_.find(id);
        if (r == requests_.end() || r->second.state != RequestState::kRunning) {
            return Status::internal(req_str(id) + " is in the running queue but not running");
        }
        const kv::BlockTable* t = kv_->table(id);
        if (t == nullptr || t->num_tokens() != r->second.num_computed) {
            return Status::internal(req_str(id) + " KV slots differ from num_computed");
        }
    }
    for (const RequestId id : waiting_) {
        ++seen[id];
        const auto r = requests_.find(id);
        if (r == requests_.end() || (r->second.state != RequestState::kWaiting &&
                                     r->second.state != RequestState::kPreempted)) {
            return Status::internal(req_str(id) + " is in the waiting queue but not waiting");
        }
        if (kv_->table(id) != nullptr || r->second.num_computed != 0) {
            return Status::internal(req_str(id) + " is waiting but holds KV");
        }
    }
    for (const auto& [id, count] : seen) {
        if (count != 1) {
            return Status::internal(req_str(id) + " is queued more than once");
        }
    }
    if (kv_->num_requests() != running_.size()) {
        return Status::internal("the KV manager holds tables of requests that are not running");
    }
    for (const auto& [id, r] : requests_) {
        if (r.num_computed > r.num_tokens() ||
            std::cmp_greater(r.output.size(), r.max_new_tokens)) {
            return Status::internal(req_str(id) + " computed or generated too many tokens");
        }
    }
    return {};
}

}  // namespace ulie::scheduler
