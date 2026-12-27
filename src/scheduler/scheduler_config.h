// SPDX-License-Identifier: Apache-2.0
// scheduler/scheduler_config.h: SchedulerConfig, the step limits and the admission mode.
#pragma once

#include <cstdint>

#include "ulie/status.h"

namespace ulie::scheduler {

enum class AdmissionMode : uint8_t {
    // vLLM V1 / spike S3: admit while this step's chunk fits; when KV runs out, preempt the latest
    // admitted request (recompute). The GPU default.
    kRecompute,
    // Admit only when the pool can hold every running request at its max_tokens() plus the new
    // one at its max_tokens() (TensorRT-LLM's GUARANTEED_NO_EVICT). Preemption then never happens.
    // The CPU default (ADR-0017), because recompute is slow on CPU. The engine (T15) picks it.
    kNoEvict,
};

struct SchedulerConfig {
    int64_t max_num_batched_tokens = 2048;  // token budget of one step
    int32_t max_num_seqs = 128;             // running requests at most
    // A request gets at most this many tokens in one step (vLLM's long_prefill_token_threshold),
    // so one long prompt cannot take a whole step from the waiting queue. 0 = off (as in S3).
    int64_t long_prefill_token_threshold = 0;
    AdmissionMode admission = AdmissionMode::kRecompute;
    // Chunked prefill (T30, vLLM's enable_chunked_prefill). Off: a request gets all its remaining
    // tokens in one step or waits, and a request whose max_tokens() exceeds the step budget is
    // refused at add() because it could never be scheduled whole (vLLM's rule: the budget must
    // hold the model length). The threshold above needs chunking on.
    bool enable_chunked_prefill = true;
    // Prefix caching (T31, vLLM's enable_prefix_caching). On: a newly admitted (or re-admitted
    // preempted) request starts from the cached KV blocks of its longest cached prefix, and full
    // blocks are cached as their KV is written. At least one token is always computed. Off by
    // default here so the S3 trace replay stays exact; the `prefix-caching` setting turns it on.
    bool enable_prefix_caching = false;
    // Sliding window (T37, T38 on the GPU): when every layer of the model uses this window, after
    // each step a running request gives back the KV blocks its next token can no longer see
    // (KvManager::free_outside_window). 0 = off. The engine sets it from the model.
    int64_t kv_free_window = 0;
};

// kInvalidArgument naming the bad field: budget and max_num_seqs must be >= 1, the threshold and
// kv_free_window >= 0.
Status validate(const SchedulerConfig& config);

}  // namespace ulie::scheduler
