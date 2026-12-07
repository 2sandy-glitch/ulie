// SPDX-License-Identifier: Apache-2.0
// scheduler.cpp: the token-budget step scheduler, a faithful port of spike S3's Scheduler
// (spikes/s3-paged-scheduler/engine.py), itself after the vLLM V1 scheduler (Apache-2.0).

#include "scheduler/scheduler.h"

#include <algorithm>
#include <string>
#include <unordered_map>
#include <utility>

namespace ulie::scheduler {
namespace {

std::string req_str(RequestId id) {
    return "request " + std::to_string(id);
}

int64_t blocks_for(int64_t tokens, int64_t block_size) {
    return (tokens + block_size - 1) / block_size;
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
    if (requests_.contains(request.id)) {
        return Status::already_exists(req_str(request.id) + " is already queued or running");
    }
    // Reject at the door anything that could never fit (S3, memory F9).
    if (blocks_for(request.max_tokens(), kv_->pool().block_size()) > kv_->pool().num_blocks()) {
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

bool Scheduler::fits_no_evict(const Request& candidate) const {
    const int64_t bs = kv_->pool().block_size();
    int64_t reserve = blocks_for(candidate.max_tokens(), bs);
    for (const RequestId id : running_) {
        const kv::BlockTable* t = kv_->table(id);
        const auto held = t != nullptr ? static_cast<int64_t>(t->blocks().size()) : 0;
        reserve += std::max<int64_t>(0, blocks_for(requests_.at(id).max_tokens(), bs) - held);
    }
    return reserve <= kv_->pool().num_available();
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
        while (!waiting_.empty() && budget > 0 &&
               running_.size() < static_cast<size_t>(config_.max_num_seqs)) {
            const RequestId id = waiting_.front();
            Request& r = requests_.at(id);
            const int64_t n = tokens_for(r, budget);  // chunk if needed
            if (n > budget) {
                break;  // chunking off: FCFS, so nobody behind it jumps ahead
            }
            if (config_.admission == AdmissionMode::kNoEvict && !fits_no_evict(r)) {
                break;
            }
            if (!kv_->can_allocate(id, n)) {
                break;
            }
            ULIE_RETURN_IF_ERROR(reserve(id, n));
            waiting_.pop_front();
            running_.push_back(id);
            r.state = RequestState::kRunning;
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
        if (completes != has_sample) {
            return Status::invalid_argument(
                "update: " + req_str(it.id) +
                (completes ? " reached its end but has no sample" : " got a sample mid-prompt"));
        }
        used += has_sample ? 1 : 0;
    }
    if (used != sampled.size()) {
        return Status::invalid_argument("update: a sample names a request not in the plan");
    }

    for (const ScheduledItem& it : plan.items) {
        Request& r = requests_.at(it.id);
        r.num_computed += it.num_tokens;
        if (const auto s = sampled.find(it.id); s != sampled.end()) {
            r.output.push_back(s->second);
        }
    }
    std::vector<Request> done;
    for (const ScheduledItem& it : plan.items) {
        const auto r = requests_.find(it.id);
        if (r == requests_.end() || !r->second.done()) {
            continue;
        }
        std::erase(running_, it.id);
        ULIE_RETURN_IF_ERROR(kv_->free(it.id));
        r->second.state = RequestState::kFinished;
        done.push_back(std::move(r->second));
        requests_.erase(r);
    }
    ++steps_;
    return done;
}

Status Scheduler::check_invariants() const {
    ULIE_RETURN_IF_ERROR(kv_->check_invariants());
    if (running_.size() > static_cast<size_t>(config_.max_num_seqs)) {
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
