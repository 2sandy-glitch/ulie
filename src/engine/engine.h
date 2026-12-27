// SPDX-License-Identifier: Apache-2.0
// engine/engine.h: Engine, the engine loop with continuous batching on the CPU (T15).
//
// One engine thread owns the scheduler, the KV manager, the state rows and the model runner
// (D28). Other threads only call submit(), cancel(), begin_drain(), shutdown() and stats(); those
// go through a locked inbox that the engine thread drains at the start of each step. One step:
//   1. admit submitted requests (a state row each, then Scheduler::add) and apply cancels;
//   2. Scheduler::schedule() picks this step's tokens (running first, then FCFS admission,
//      chunked prefill, the CPU default admission mode is no-evict, ADR-0017);
//   3. the model runner takes the staged block-table diffs, runs the plan in one forward and
//      samples;
//   4. Scheduler::update(); a sampled stop id finishes the request with "stop", max tokens with
//      "length"; blocks and rows go back to their pools; every request with new tokens gets one
//      EngineOutput through the sink.
// Loop depth is 1 (`loop_depth`): the next step is planned only after this one is applied. Depth
// 2 (overlap) is T55 and is refused here. The sink runs on the engine thread and must not block.
#pragma once

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <functional>
#include <memory>
#include <mutex>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>

#include "engine/model_runner.h"
#include "engine/state_rows.h"
#include "kv_cache/kv_manager.h"
#include "models/cpu/llama_cpu_model.h"
#include "sampler/sampling_params.h"
#include "sampler/token_logprobs.h"
#include "scheduler/scheduler.h"
#include "scheduler/scheduler_config.h"
#include "ulie/log.h"
#include "ulie/model_config.h"
#include "ulie/status.h"

namespace ulie::engine {

struct EngineConfig {
    scheduler::SchedulerConfig scheduler{.max_num_batched_tokens = 512,
                                         .max_num_seqs = 16,
                                         .long_prefill_token_threshold = 0,
                                         .admission = scheduler::AdmissionMode::kNoEvict};
    int32_t num_blocks = 1024;     // KV pool, blocks of block_size tokens
    int32_t block_size = 16;       // tokens per KV block
    std::size_t max_waiting = 64;  // sequences submitted but not running; more: kResourceExhausted
    // Admission (T40): the KV blocks that all accepted requests, running or waiting, may need up to
    // their max_tokens, in percent of the pool. One more is kResourceExhausted. Over 100 lets
    // requests queue for blocks. One request counts as at most a quarter of the pool, so a few
    // long ones cannot shut out the rest. 0: off, only max_waiting limits the queue.
    int64_t admission_kv_percent = 0;
    int32_t loop_depth = 1;  // only 1 in v0.1.0 (D28); 2 is T55
};

// kInvalidArgument naming the field (scheduler limits as scheduler::validate; blocks >= 1;
// max_waiting >= 1; admission_kv_percent 0 to 100000); kUnsupported for loop_depth != 1.
Status validate(const EngineConfig& config);

struct EngineRequest {
    RequestId id = 0;               // unique among live requests, below 2^63
    std::vector<int32_t> prompt;    // not empty; ids below the vocabulary
    Clock::time_point queued_at{};  // set by submit(); callers leave it
    int64_t kv_charge = 0;          // blocks counted against the KV budget; set by submit()
    // Answers to generate (ST3), 1 to max_num_seqs. The prompt is prefilled once, then each choice
    // runs as its own sequence over the shared prompt KV. Choice c samples with seed + c, so it
    // equals a single request with that seed.
    int32_t n = 1;
    // Sampling; params.max_tokens is the new-token limit. stop strings are the caller's (they
    // need text); stop_token_ids are added to the model's EOS ids unless ignore_eos.
    sampler::SamplingParams params;
};

enum class FinishReason : uint8_t {
    kNone = 0,    // more outputs follow
    kStop = 1,    // a stop id (EOS or stop_token_ids) was sampled; it is the last token
    kLength = 2,  // max_tokens reached
    kAbort = 3,   // cancelled, or the engine shut down
    kError = 4,   // this request failed; EngineOutput::error says why
};

// "stop", "length", "abort", "error", "" for kNone.
std::string_view finish_reason_name(FinishReason reason) noexcept;

struct EngineOutput {
    RequestId id = 0;
    int32_t choice = 0;           // which of the request's n choices
    std::vector<int32_t> tokens;  // new ids this step, in order (empty on abort or error)
    // One per token when params.logprobs is set, else empty.
    std::vector<sampler::TokenLogprobs> logprobs;
    FinishReason finish = FinishReason::kNone;
    Status error;                   // set when finish == kError
    int64_t completion_tokens = 0;  // ids this choice generated so far, these included
    int64_t cached_tokens = 0;      // of the prompt, served from the prefix cache (whole blocks)
    uint64_t seed = 0;              // the seed this choice draws with
    RequestTimes times;             // the choice's times so far (T18 metrics)
};

// Called on the engine thread, once per choice per step with new tokens, and exactly once with
// finish != kNone for every choice of every accepted request.
using OutputSink = std::function<void(EngineOutput)>;

// waiting and running count sequences: a request with n choices counts n times.
struct EngineStats {
    std::size_t waiting = 0;  // submitted, not yet running (inbox plus scheduler queue)
    std::size_t running = 0;
    std::size_t max_waiting = 0;
    uint64_t steps = 0;
    uint64_t preemptions = 0;
    uint64_t prefix_query_tokens = 0;  // prefix caching (T31), tokens since start
    uint64_t prefix_hit_tokens = 0;
    int32_t kv_blocks_used = 0;
    int32_t kv_blocks_total = 0;
    int64_t kv_blocks_reserved = 0;  // counted against the KV budget by the accepted requests
    uint64_t rejected_queue = 0;     // submits refused since start, by the limit that was full
    uint64_t rejected_kv = 0;
};

class Engine {
public:
    // Makes the engine's model runner once its state rows exist (the GPU runner of T25 comes
    // this way); the runner's KV pool must hold config.num_blocks blocks of config.block_size.
    using RunnerFactory = std::function<Result<std::unique_ptr<ModelRunner>>(const RowTable& rows)>;

    // `model` and `log` (may be null) must outlive the engine. Runs on the CPU (CpuModelRunner).
    static Result<std::unique_ptr<Engine>> create(const EngineConfig& config,
                                                  const models::cpu::LlamaCpuModel& model,
                                                  OutputSink sink, Logger* log);

    // The same with any runner. `model_config` (vocabulary, positions, stop ids) and `log` must
    // outlive the engine. Errors as above, and the factory's.
    static Result<std::unique_ptr<Engine>> create(const EngineConfig& config,
                                                  const models::ModelConfig& model_config,
                                                  const RunnerFactory& make_runner, OutputSink sink,
                                                  Logger* log);
    Engine(const Engine&) = delete;
    Engine& operator=(const Engine&) = delete;
    Engine(Engine&&) = delete;
    Engine& operator=(Engine&&) = delete;
    ~Engine();  // shutdown(0)

    // Thread-safe. Checks the request (prompt, ids, sampling params, prompt + max_tokens within
    // the model's positions, KV need within the whole pool) and queues it. kInvalidArgument for a
    // bad request, kResourceExhausted when more than max_waiting sequences would wait or the KV
    // budget is full (the message says which), kCancelled when draining or stopped. The request's
    // outputs arrive through the sink.
    Status submit(EngineRequest request);

    // Thread-safe. Every choice of the request still running ends with kAbort at the next step
    // boundary. Unknown or finished ids are ignored.
    void cancel(RequestId id);

    // Thread-safe. The same for one choice, once it has produced a token (ignored before that:
    // the prompt work is still shared). The other choices go on.
    void cancel_choice(RequestId id, int32_t choice);

    // Starts the engine thread. Without it, tests drive the loop with step().
    void start();

    // One loop iteration on the calling thread (only when start() was not called): true when a
    // step ran, false when there was nothing to do. Errors are reported to the affected
    // requests through the sink; a returned error means the engine itself is broken.
    Result<bool> step();

    // Thread-safe. Refuses new submits; accepted requests still run.
    void begin_drain();

    // Thread-safe. Drains: waits up to `timeout` for accepted work to finish, cancels what is left
    // and stops the engine thread. True when nothing had to be cancelled. Safe to call twice.
    bool shutdown(std::chrono::milliseconds timeout);

    [[nodiscard]] bool draining() const noexcept { return draining_.load(); }

    // Thread-safe snapshot, updated at the end of every step.
    [[nodiscard]] EngineStats stats() const;

    // Engine-thread only (tests between steps): scheduler, KV manager and row invariants, the
    // diff-built page-table mirror equals the KV manager's tables, and every running or waiting
    // request holds a row and nothing else does.
    [[nodiscard]] Status check_invariants() const;

private:
    Engine(const EngineConfig& config, const models::ModelConfig& model_config, OutputSink sink,
           Logger* log);

    // Choices after the first need scheduler ids of their own; callers' ids stay below this.
    static constexpr RequestId kFirstChoiceSequence = RequestId{1} << 63U;
    static constexpr int32_t kAllChoices = -1;

    struct Inbox {
        std::vector<EngineRequest> submits;
        std::size_t sequences = 0;                           // choices of all submits
        std::vector<std::pair<RequestId, int32_t>> cancels;  // id and choice (or kAllChoices)
        bool cancel_all = false;
    };

    // The sequences of a live request with n > 1, by choice.
    struct Group {
        std::vector<RequestId> sequences;
        std::size_t open = 0;  // not ended yet
        int64_t kv_charge = 0;
    };

    void loop();
    void check_owner();
    void admit(EngineRequest& request);
    void cancel_now(RequestId id, int32_t choice);
    // Aborts one scheduler request and ends it, or every choice it has not forked yet, with
    // `finish` through the sink. Unknown ids are ignored.
    void end_sequence(RequestId sequence, FinishReason finish, const Status& error);
    Status release_row(RequestId sequence);
    void fail_all(const Status& error);
    Status finish_step(const scheduler::StepPlan& plan, scheduler::StepResult& result,
                       std::vector<scheduler::Request>& finished);
    void publish_stats();
    [[nodiscard]] bool idle_locked() const;
    // Blocks the request needs in the pool to reach max_tokens: full prompt blocks once, the rest
    // per choice (in recompute mode one choice, since they can take turns).
    [[nodiscard]] int64_t kv_need(const EngineRequest& request) const;

    const EngineConfig config_;
    const models::ModelConfig* model_config_;
    OutputSink sink_;
    Logger* log_;
    std::vector<int32_t> model_eos_;

    // Engine-thread state.
    std::unique_ptr<kv::KvManager> kv_;
    std::unique_ptr<scheduler::Scheduler> scheduler_;
    RowTable rows_;
    std::unordered_map<RequestId, Group> groups_;
    RequestId next_sequence_ = kFirstChoiceSequence;
    std::unique_ptr<ModelRunner> runner_;
    std::thread::id owner_;
    int64_t released_ = 0;   // KV charges of requests that ended since the last publish_stats()
    std::size_t ended_ = 0;  // sequences that ended since then

    // Shared with other threads.
    mutable std::mutex mutex_;
    std::condition_variable work_cv_;  // wakes the engine thread
    std::condition_variable idle_cv_;  // wakes shutdown()
    Inbox inbox_;
    EngineStats stats_;
    std::size_t open_sequences_ = 0;  // accepted and not ended: each has or will take a state row
    int64_t reserved_ = 0;            // KV charges of every accepted request
    uint64_t rejected_queue_ = 0;
    uint64_t rejected_kv_ = 0;
    bool has_work_ = false;  // the scheduler holds requests (published by the engine thread)
    bool stop_ = false;
    std::atomic<bool> draining_{false};
    std::thread thread_;
};

}  // namespace ulie::engine
