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
    std::size_t max_waiting = 64;  // submitted but not running; one more is kResourceExhausted
    int32_t loop_depth = 1;        // only 1 in v0.1.0 (D28); 2 is T55
};

// kInvalidArgument naming the field (scheduler limits as scheduler::validate; blocks >= 1;
// max_waiting >= 1); kUnsupported for loop_depth != 1.
Status validate(const EngineConfig& config);

struct EngineRequest {
    RequestId id = 0;               // unique among live requests
    std::vector<int32_t> prompt;    // not empty; ids below the vocabulary
    Clock::time_point queued_at{};  // set by submit(); callers leave it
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
    std::vector<int32_t> tokens;  // new ids this step, in order (empty on abort or error)
    // One per token when params.logprobs is set, else empty.
    std::vector<sampler::TokenLogprobs> logprobs;
    FinishReason finish = FinishReason::kNone;
    Status error;                   // set when finish == kError
    int64_t completion_tokens = 0;  // ids generated so far, these included
    int64_t cached_tokens = 0;      // prompt tokens served from the prefix cache (whole blocks)
    uint64_t seed = 0;              // the seed the draws use (params.seed or the drawn one)
    RequestTimes times;             // the request's times so far (T18 metrics)
};

// Called on the engine thread, once per request per step with new tokens, and exactly once with
// finish != kNone for every accepted request.
using OutputSink = std::function<void(EngineOutput)>;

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
    // the model's positions) and queues it. kInvalidArgument for a bad request,
    // kResourceExhausted when max_waiting requests already wait, kCancelled when draining or
    // stopped. The request's outputs arrive through the sink.
    Status submit(EngineRequest request);

    // Thread-safe. The request ends with kAbort at the next step boundary. Unknown or finished
    // ids are ignored.
    void cancel(RequestId id);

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

    struct Inbox {
        std::vector<EngineRequest> submits;
        std::vector<RequestId> cancels;
        bool cancel_all = false;
    };

    void loop();
    void check_owner();
    void admit(EngineRequest& request);
    void cancel_now(RequestId id);
    void fail(RequestId id, const Status& error);
    void fail_all(const Status& error);
    Status finish_step(const scheduler::StepPlan& plan, scheduler::StepResult& result,
                       std::vector<scheduler::Request>& finished);
    void publish_stats();
    [[nodiscard]] bool idle_locked() const;

    const EngineConfig config_;
    const models::ModelConfig* model_config_;
    OutputSink sink_;
    Logger* log_;
    std::vector<int32_t> model_eos_;

    // Engine-thread state.
    std::unique_ptr<kv::KvManager> kv_;
    std::unique_ptr<scheduler::Scheduler> scheduler_;
    RowTable rows_;
    std::unique_ptr<ModelRunner> runner_;
    std::thread::id owner_;

    // Shared with other threads.
    mutable std::mutex mutex_;
    std::condition_variable work_cv_;  // wakes the engine thread
    std::condition_variable idle_cv_;  // wakes shutdown()
    Inbox inbox_;
    EngineStats stats_;
    bool has_work_ = false;  // the scheduler holds requests (published by the engine thread)
    bool stop_ = false;
    std::atomic<bool> draining_{false};
    std::thread thread_;
};

}  // namespace ulie::engine
