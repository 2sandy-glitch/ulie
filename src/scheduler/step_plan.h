// SPDX-License-Identifier: Apache-2.0
// scheduler/step_plan.h: StepPlan, one step's {request -> tokens} decision, and its JSON form.
#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include "kv_cache/kv_types.h"
#include "scheduler/request.h"
#include "scheduler/scheduler_config.h"
#include "ulie/status.h"

// Plain data, so it can cross a process boundary later (ADR-0017 "Seam") and be compared with
// the spike S3 trace. Items keep schedule order: running requests first, then newly admitted.

namespace ulie::scheduler {

struct ScheduledItem {
    RequestId id = 0;
    int64_t num_computed = 0;  // tokens already in the KV cache before this step
    int64_t num_tokens = 0;    // tokens this step computes: [num_computed, num_computed + n)

    friend bool operator==(const ScheduledItem&, const ScheduledItem&) = default;
};

struct StepPlan {
    uint64_t step_id = 0;  // executed steps before this one (S3 trace field "step")
    std::vector<ScheduledItem> items;
    std::vector<RequestId> preempted;  // preempted while planning this step, in order
    // Copy-on-write block copies the engine runs before this step's KV write (forked requests
    // only; always empty until n>1 or prefix sharing lands).
    std::vector<kv::BlockCopy> copies;

    [[nodiscard]] int64_t total_tokens() const noexcept;

    // {"step":N,"items":[[id,num_computed,num_tokens],...],"preempted":[id,...]}: the S3 trace
    // "step" row without its kind/trace/engine_step fields. Compact, fixed key order. A non-empty
    // `copies` adds "copies":[[src,dst],...] at the end.
    [[nodiscard]] std::string to_json() const;

    friend bool operator==(const StepPlan&, const StepPlan&) = default;
};

// The limits every plan must keep: total tokens <= max_num_batched_tokens, items <= max_num_seqs,
// each item 1..threshold tokens (when the threshold is on), no request twice, no item preempted.
// kInternal naming the first broken rule.
Status check_plan_limits(const StepPlan& plan, const SchedulerConfig& config);

}  // namespace ulie::scheduler
