// SPDX-License-Identifier: Apache-2.0
// server/runners/engine_channel.h: the narrow interface between the HTTP layer and an engine
// (FR-A04): submit a request, read its stream of output events, cancel it, read the engine state.
//
// Implementations: SerialEngine (one engine thread, bounded queue) with a FakeRunner (tests and
// `ulie serve --fake-engine`) or a CpuGreedyRunner (the T11 single-sequence CPU path). The T15
// engine loop with continuous batching implements this same interface.
#pragma once

#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "sampler/token_logprobs.h"
#include "ulie/status.h"

namespace ulie::server {

using RequestId = std::uint64_t;
using TokenId = std::int32_t;

// What the sampler should do. The server checks the ranges; the engine may assume them.
struct SamplingParams {
    double temperature = 1.0;  // 0: greedy
    double top_p = 1.0;        // (0, 1]
    std::int64_t top_k = 0;    // 0: off
    std::optional<std::uint64_t> seed;
    // Empty: no log-probabilities; N: the sampled token's and the N best tokens' (0 to 20).
    std::optional<std::int32_t> logprobs;
};

struct EngineRequest {
    RequestId id = 0;              // unique per server process, picked by the server
    std::string public_id;         // the response id ("chatcmpl-..."), for logs only
    std::vector<TokenId> prompt;   // never empty; every id < the model's vocabulary
    std::int64_t max_tokens = 16;  // >= 1; prompt + max_tokens fits the context
    std::int32_t n = 1;            // choices to generate; choice c samples with seed + c (ST3)
    SamplingParams sampling;
};

enum class FinishReason : std::uint8_t {
    kNone = 0,    // more events follow
    kStop = 1,    // end-of-sequence id (or a stop string, decided by the server)
    kLength = 2,  // max_tokens reached
    kAbort = 3,   // cancelled, or the engine shut down
    kError = 4,   // the engine failed; EngineEvent::error says why
};

// "stop", "length", "abort", "error", "" for kNone.
std::string_view finish_reason_name(FinishReason reason) noexcept;

using Clock = std::chrono::steady_clock;

// When the engine queued the request, first scheduled it and produced its first token (T18
// metrics). A point not reached yet is Clock::time_point{}.
struct EngineTimes {
    Clock::time_point queued{};
    Clock::time_point scheduled{};
    Clock::time_point first_token{};
};

// One step of one choice's output. The last event of each choice has finish != kNone; a request
// has n of those.
struct EngineEvent {
    std::int32_t choice = 0;
    std::vector<TokenId> tokens;  // new ids, in order (may be empty on the last event)
    std::vector<sampler::TokenLogprobs> logprobs;  // one per token when asked for, else empty
    FinishReason finish = FinishReason::kNone;
    Status error;                        // set when finish == kError
    std::int64_t completion_tokens = 0;  // ids the choice generated so far, these included
    std::int64_t cached_tokens = 0;      // of the prompt, served from the prefix cache
    EngineTimes times;                   // the choice's engine times so far
};

// The per-request event queue. The engine thread pushes; one HTTP thread pops. Thread-safe.
class RequestStream {
public:
    void push(EngineEvent event);

    // The next event, or nullopt when none arrives within `timeout`.
    [[nodiscard]] std::optional<EngineEvent> next(std::chrono::milliseconds timeout);

private:
    std::mutex mutex_;
    std::condition_variable cv_;
    std::deque<EngineEvent> events_;
};

enum class EngineState : std::uint8_t {
    kLoading = 0,
    kReady = 1,
    kDraining = 2,  // admits nothing new; running and queued work continues
    kStopped = 3,
};

// "loading", "ready", "draining", "stopped".
std::string_view engine_state_name(EngineState state) noexcept;

// waiting and running count sequences: a request with n choices counts n times.
struct EngineStats {
    std::size_t waiting = 0;  // admitted, not started
    std::size_t running = 0;
    std::size_t max_waiting = 0;
    // Engines with a paged KV pool report it (0 total: not reported).
    std::int64_t kv_blocks_used = 0;
    std::int64_t kv_blocks_total = 0;
    std::uint64_t preemptions = 0;  // since start
    // Prefix caching, in tokens since start (0 when the engine has no prefix cache).
    std::uint64_t prefix_query_tokens = 0;
    std::uint64_t prefix_hit_tokens = 0;
    // Submits refused since start, by the limit that was full (T40).
    std::uint64_t rejected_queue = 0;
    std::uint64_t rejected_kv = 0;
};

class EngineChannel {
public:
    EngineChannel() = default;
    EngineChannel(const EngineChannel&) = delete;
    EngineChannel& operator=(const EngineChannel&) = delete;
    EngineChannel(EngineChannel&&) = delete;
    EngineChannel& operator=(EngineChannel&&) = delete;
    virtual ~EngineChannel() = default;

    // Admits a request; its events arrive on the returned stream. Errors:
    //   kResourceExhausted  the wait queue or the KV budget is full; the message says which (the
    //                       server answers 503 + Retry-After)
    //   kCancelled          draining or stopped (503 draining)
    //   kInvalidArgument    a request the server should have rejected (empty prompt, ...)
    [[nodiscard]] virtual Result<std::shared_ptr<RequestStream>> submit(EngineRequest request) = 0;

    // Stops the request soon; its open choices end with kAbort. Unknown or finished ids are
    // ignored.
    virtual void cancel(RequestId id) = 0;

    // The same for one choice that has produced output; the others go on.
    virtual void cancel_choice(RequestId id, std::int32_t choice) = 0;

    [[nodiscard]] virtual EngineState state() const = 0;
    [[nodiscard]] virtual EngineStats stats() const = 0;

    // Stops admitting new requests; admitted ones still run.
    virtual void begin_drain() = 0;

    // Drains: waits up to `timeout` for admitted work to finish, then cancels what is left and
    // stops the engine thread. True when nothing had to be cancelled. Safe to call twice.
    virtual bool shutdown(std::chrono::milliseconds timeout) = 0;
};

}  // namespace ulie::server
