// SPDX-License-Identifier: Apache-2.0
// step_plan.cpp: StepPlan JSON form and the per-plan limit check.

#include "scheduler/step_plan.h"

#include <string>
#include <unordered_set>

namespace ulie::scheduler {

int64_t StepPlan::total_tokens() const noexcept {
    int64_t total = 0;
    for (const ScheduledItem& it : items) {
        total += it.num_tokens;
    }
    return total;
}

std::string StepPlan::to_json() const {
    std::string out = "{\"step\":" + std::to_string(step_id) + ",\"items\":[";
    for (size_t i = 0; i < items.size(); ++i) {
        const ScheduledItem& it = items[i];
        out += (i == 0 ? "[" : ",[") + std::to_string(it.id) + "," +
               std::to_string(it.num_computed) + "," + std::to_string(it.num_tokens) + "]";
    }
    out += "],\"preempted\":[";
    for (size_t i = 0; i < preempted.size(); ++i) {
        out += (i == 0 ? "" : ",") + std::to_string(preempted[i]);
    }
    out += "]";
    if (!copies.empty()) {
        out += ",\"copies\":[";
        for (size_t i = 0; i < copies.size(); ++i) {
            out += (i == 0 ? "[" : ",[") + std::to_string(copies[i].src) + "," +
                   std::to_string(copies[i].dst) + "]";
        }
        out += "]";
    }
    out += "}";
    return out;
}

Status check_plan_limits(const StepPlan& plan, const SchedulerConfig& config) {
    const std::string where = "step " + std::to_string(plan.step_id) + ": ";
    if (plan.total_tokens() > config.max_num_batched_tokens) {
        return Status::internal(where + std::to_string(plan.total_tokens()) +
                                " tokens exceed the budget " +
                                std::to_string(config.max_num_batched_tokens));
    }
    if (plan.items.size() > static_cast<size_t>(config.max_num_seqs)) {
        return Status::internal(where + std::to_string(plan.items.size()) +
                                " requests exceed max_num_seqs");
    }
    std::unordered_set<RequestId> seen;
    for (const ScheduledItem& it : plan.items) {
        if (it.num_tokens < 1 || it.num_computed < 0) {
            return Status::internal(where + "request " + std::to_string(it.id) +
                                    " has a bad token count");
        }
        if (config.long_prefill_token_threshold > 0 &&
            it.num_tokens > config.long_prefill_token_threshold) {
            return Status::internal(where + "request " + std::to_string(it.id) +
                                    " exceeds long_prefill_token_threshold");
        }
        if (!seen.insert(it.id).second) {
            return Status::internal(where + "request " + std::to_string(it.id) + " planned twice");
        }
    }
    for (const RequestId id : plan.preempted) {
        if (seen.contains(id)) {
            return Status::internal(where + "request " + std::to_string(id) +
                                    " both planned and preempted");
        }
    }
    return {};
}

}  // namespace ulie::scheduler
