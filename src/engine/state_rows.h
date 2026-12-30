// SPDX-License-Identifier: Apache-2.0
// engine/state_rows.h: RowTable, fixed per-request state rows kept apart from batch slots (D28).
//
// A request gets one row when the engine admits it and keeps that row until it finishes, however
// the scheduler orders it in each step's batch. Each step the model runner maps batch slot ->
// row (the idx_mapping of the design), so the per-request data (sampling settings, seed, stop
// ids) is read from a fixed place. On the GPU the same rows become device tables (T25); on the
// CPU they are host structs. One engine thread owns the table; it is not thread-safe.
#pragma once

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <unordered_map>
#include <vector>

#include "kv_cache/kv_types.h"
#include "sampler/sampling_params.h"
#include "ulie/status.h"

namespace ulie::engine {

using RequestId = kv::RequestId;
using Clock = std::chrono::steady_clock;

// When a request reached the engine (submit), was first put in a step's batch, and got its first
// token (T18). A point not reached yet is Clock::time_point{}. A preempted request keeps its
// first scheduled time, as in vLLM.
struct RequestTimes {
    Clock::time_point queued{};
    Clock::time_point scheduled{};
    Clock::time_point first_token{};
};

struct RowState {
    RequestId request = 0;           // the sequence's id in the scheduler
    RequestId owner = 0;             // the engine request it belongs to (== request for choice 0)
    int32_t choice = 0;              // its place in that request, 0 to n - 1 (ST3)
    sampler::SamplingParams params;  // validated at submit
    uint64_t seed = 0;               // of this choice: the request's (or a fresh one) + choice
    std::vector<int32_t> eos_ids;    // finish with "stop" on these; empty with ignore_eos
    RequestTimes times;
    int64_t cached_tokens = 0;  // prompt tokens served from the prefix cache
    int64_t kv_charge = 0;  // given back when the row is released; 0 with n > 1 (Group holds it)
    bool in_use = false;
};

class RowTable {
public:
    explicit RowTable(std::size_t capacity);

    // Gives `request` a free row. kResourceExhausted when every row is in use, kAlreadyExists
    // when the request already holds one.
    Result<int32_t> acquire(RequestId request);

    // Frees the request's row. kNotFound when it holds none.
    Status release(RequestId request);

    // The request's row, or -1.
    [[nodiscard]] int32_t find(RequestId request) const;

    [[nodiscard]] RowState& at(int32_t row) { return rows_.at(static_cast<std::size_t>(row)); }

    [[nodiscard]] const RowState& at(int32_t row) const {
        return rows_.at(static_cast<std::size_t>(row));
    }

    [[nodiscard]] std::size_t capacity() const noexcept { return rows_.size(); }

    [[nodiscard]] std::size_t in_use() const noexcept { return index_.size(); }

    // Every in-use row is indexed under its request and every indexed row is in use; free rows
    // are exactly the rest. kInternal naming the first broken rule.
    [[nodiscard]] Status check_invariants() const;

private:
    std::vector<RowState> rows_;
    std::vector<int32_t> free_;  // LIFO, so a hot row is reused first
    std::unordered_map<RequestId, int32_t> index_;
};

}  // namespace ulie::engine
