// SPDX-License-Identifier: Apache-2.0
// scheduler/request.h: Request, one sequence's scheduling state (tokens, progress, lifecycle).
#pragma once

#include <cstddef>
#include <cstdint>
#include <string_view>
#include <utility>
#include <vector>

#include "kv_cache/kv_types.h"

// A request's tokens are prompt + output. num_computed counts the leading tokens whose KV is in the
// cache. After a step's update num_computed equals the request's reserved KV slots, so the next
// step computes tokens [num_computed, num_tokens()). A preempted request keeps its output; its
// KV is dropped and it recomputes prompt + output later (D28: preemption = finish + re-add).

namespace ulie::scheduler {

using RequestId = kv::RequestId;
using TokenId = int32_t;

enum class RequestState : uint8_t {
    kWaiting,    // in the waiting queue, never admitted
    kRunning,    // admitted; holds KV blocks; scheduled every step while budget lasts
    kPreempted,  // back in the waiting queue after a recompute preemption; holds no KV
    kFinished,   // reached max_new_tokens or was aborted; no longer in the scheduler
};

// "waiting", "running", "preempted", "finished".
std::string_view request_state_name(RequestState s) noexcept;

struct Request {
    RequestId id = 0;
    std::vector<TokenId> prompt;
    int64_t max_new_tokens = 1;
    std::vector<TokenId> output;
    int64_t num_computed = 0;   // tokens whose KV is cached
    int64_t cached_tokens = 0;  // prompt tokens the prefix cache served at the first admission
    int32_t preemptions = 0;
    // n > 1 (ST3): the ids of the further sequences this request becomes. Its prompt is prefilled
    // once; the step that ends the prompt samples one token per sequence, and each id here becomes
    // a running request of its own that shares the prompt's KV blocks. Empty from then on.
    std::vector<RequestId> choices;
    RequestState state = RequestState::kWaiting;

    [[nodiscard]] int64_t num_tokens() const noexcept {
        return static_cast<int64_t>(prompt.size() + output.size());
    }

    // Running slots this request takes: one per sequence, from admission on.
    [[nodiscard]] std::size_t width() const noexcept { return 1 + choices.size(); }

    // The largest token count this request can reach: prompt + max_new_tokens.
    [[nodiscard]] int64_t max_tokens() const noexcept {
        return static_cast<int64_t>(prompt.size()) + max_new_tokens;
    }

    // Token at position i of prompt + output; i must be < num_tokens().
    [[nodiscard]] TokenId token_at(int64_t i) const noexcept {
        const auto p = static_cast<int64_t>(prompt.size());
        return i < p ? prompt[static_cast<size_t>(i)] : output[static_cast<size_t>(i - p)];
    }

    [[nodiscard]] bool done() const noexcept {
        return std::cmp_greater_equal(output.size(), max_new_tokens);
    }
};

}  // namespace ulie::scheduler
