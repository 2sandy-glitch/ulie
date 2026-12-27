// SPDX-License-Identifier: Apache-2.0
// engine.cpp: the engine loop at depth 1 with continuous batching on the CPU (T15).

#include "engine/engine.h"

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <new>
#include <string>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

#include "engine/model_runner.h"
#include "engine/state_rows.h"
#include "kv_cache/kv_manager.h"
#include "models/attention_window.h"
#include "sampler/sampling_params.h"
#include "scheduler/request.h"
#include "scheduler/scheduler.h"
#include "ulie/check.h"
#include "ulie/log.h"
#include "ulie/status.h"

namespace ulie::engine {

namespace {

// One output with every field set (the struct has defaults; this keeps -Wextra quiet).
EngineOutput output(RequestId id, std::vector<int32_t> tokens, FinishReason finish, Status error,
                    int64_t completion_tokens, uint64_t seed, RequestTimes times = {}) {
    EngineOutput o;
    o.id = id;
    o.tokens = std::move(tokens);
    o.finish = finish;
    o.error = std::move(error);
    o.completion_tokens = completion_tokens;
    o.seed = seed;
    o.times = times;
    return o;
}

}  // namespace

std::string_view finish_reason_name(FinishReason reason) noexcept {
    switch (reason) {
        case FinishReason::kNone:
            return "";
        case FinishReason::kStop:
            return "stop";
        case FinishReason::kLength:
            return "length";
        case FinishReason::kAbort:
            return "abort";
        case FinishReason::kError:
            return "error";
    }
    return "";
}

Status validate(const EngineConfig& config) {
    ULIE_RETURN_IF_ERROR(scheduler::validate(config.scheduler));
    if (config.num_blocks < 1) {
        return Status::invalid_argument("engine: num_blocks must be at least 1");
    }
    if (config.block_size < 1) {
        return Status::invalid_argument("engine: block_size must be at least 1");
    }
    if (config.max_waiting < 1) {
        return Status::invalid_argument("engine: max_waiting must be at least 1");
    }
    if (config.loop_depth != 1) {
        return Status::unsupported("engine: loop depth " + std::to_string(config.loop_depth) +
                                   " is not built; v0.1.0 runs depth 1 (depth 2 is T55)");
    }
    return {};
}

Engine::Engine(const EngineConfig& config, const models::ModelConfig& model_config, OutputSink sink,
               Logger* log)
    : config_(config),
      model_config_(&model_config),
      sink_(std::move(sink)),
      log_(log),
      rows_(static_cast<std::size_t>(config.scheduler.max_num_seqs) + config.max_waiting) {
    for (const int64_t id : model_config.stop_token_ids()) {
        model_eos_.push_back(static_cast<int32_t>(id));
    }
}

Result<std::unique_ptr<Engine>> Engine::create(const EngineConfig& config,
                                               const models::cpu::LlamaCpuModel& model,
                                               OutputSink sink, Logger* log) {
    const RunnerFactory cpu =
        [&model, &config](const RowTable& rows) -> Result<std::unique_ptr<ModelRunner>> {
        ULIE_ASSIGN_OR_RETURN(
            std::unique_ptr<CpuModelRunner> r,
            CpuModelRunner::create(model, rows, config.num_blocks, config.block_size));
        return std::unique_ptr<ModelRunner>(std::move(r));
    };
    return create(config, model.config(), cpu, std::move(sink), log);
}

Result<std::unique_ptr<Engine>> Engine::create(const EngineConfig& config,
                                               const models::ModelConfig& model_config,
                                               const RunnerFactory& make_runner, OutputSink sink,
                                               Logger* log) {
    ULIE_RETURN_IF_ERROR(validate(config));
    if (!sink) {
        return Status::invalid_argument("engine: an output sink is required");
    }
    if (!make_runner) {
        return Status::invalid_argument("engine: a runner factory is required");
    }
    // Blocks outside a window every layer shares go back after each step, on the CPU (T37) and the
    // GPU (T38). Safe on both: execute() returns only when the step's reads and writes are done,
    // and a later step's attention neither reads nor checks blocks before the window.
    EngineConfig effective = config;
    effective.scheduler.kv_free_window = models::kv_free_window(model_config);
    std::unique_ptr<Engine> e(new Engine(effective, model_config, std::move(sink), log));
    ULIE_ASSIGN_OR_RETURN(
        kv::KvManager kv,
        kv::KvManager::create({.num_blocks = config.num_blocks, .block_size = config.block_size}));
    e->kv_ = std::make_unique<kv::KvManager>(std::move(kv));
    ULIE_ASSIGN_OR_RETURN(scheduler::Scheduler sched,
                          scheduler::Scheduler::create(effective.scheduler, *e->kv_));
    e->scheduler_ = std::make_unique<scheduler::Scheduler>(std::move(sched));
    ULIE_ASSIGN_OR_RETURN(e->runner_, make_runner(e->rows_));
    e->stats_.max_waiting = config.max_waiting;
    e->stats_.kv_blocks_total = config.num_blocks;
    return e;
}

Engine::~Engine() {
    shutdown(std::chrono::milliseconds(0));
}

Status Engine::submit(EngineRequest request) {
    const int64_t vocab = model_config_->vocab_size;
    if (request.prompt.empty()) {
        return Status::invalid_argument("engine: the prompt has no tokens");
    }
    for (const int32_t id : request.prompt) {
        if (id < 0 || id >= vocab) {
            return Status::invalid_argument("engine: prompt token " + std::to_string(id) +
                                            " is outside the vocabulary");
        }
    }
    ULIE_RETURN_IF_ERROR(sampler::validate(request.params, vocab));
    const int64_t max_pos = model_config_->max_position_embeddings;
    const auto total = static_cast<int64_t>(request.prompt.size()) + request.params.max_tokens;
    if (max_pos > 0 && total > max_pos) {
        return Status::invalid_argument("engine: prompt plus max_tokens (" + std::to_string(total) +
                                        ") exceeds the model's " + std::to_string(max_pos) +
                                        " positions");
    }
    const int64_t budget = config_.scheduler.max_num_batched_tokens;
    if (!config_.scheduler.enable_chunked_prefill && total > budget) {
        return Status::invalid_argument("engine: prompt plus max_tokens (" + std::to_string(total) +
                                        ") exceeds max_num_batched_tokens (" +
                                        std::to_string(budget) + ") with chunked prefill off");
    }
    {
        const std::lock_guard<std::mutex> lock(mutex_);
        if (stop_ || draining_.load()) {
            return Status::cancelled("engine: draining, not accepting requests");
        }
        // Requests not yet admitted take the free running slots first; only the rest count
        // against max_waiting. stats_ is from the last step, so this is a bound, not exact.
        const auto seqs = static_cast<std::size_t>(config_.scheduler.max_num_seqs);
        const std::size_t free_slots = seqs > stats_.running ? seqs - stats_.running : 0;
        if (inbox_.submits.size() + stats_.waiting >= config_.max_waiting + free_slots) {
            return Status::resource_exhausted("engine: the wait queue is full");
        }
        request.queued_at = Clock::now();
        inbox_.submits.push_back(std::move(request));
    }
    work_cv_.notify_one();
    return {};
}

void Engine::cancel(RequestId id) {
    {
        const std::lock_guard<std::mutex> lock(mutex_);
        inbox_.cancels.push_back(id);
    }
    work_cv_.notify_one();
}

void Engine::start() {
    const std::lock_guard<std::mutex> lock(mutex_);
    if (thread_.joinable() || stop_) {
        return;
    }
    thread_ = std::thread([this] { loop(); });
}

void Engine::begin_drain() {
    draining_.store(true);
}

bool Engine::idle_locked() const {
    return inbox_.submits.empty() && inbox_.cancels.empty() && !inbox_.cancel_all && !has_work_;
}

bool Engine::shutdown(std::chrono::milliseconds timeout) {
    begin_drain();
    std::unique_lock<std::mutex> lock(mutex_);
    if (!thread_.joinable()) {
        // Never started (tests drive step()): cancel what is left on this thread.
        if (stop_) {
            return true;
        }
        stop_ = true;
        const bool clean = idle_locked();
        if (!clean && (owner_ == std::thread::id{} || owner_ == std::this_thread::get_id())) {
            inbox_.cancel_all = true;
            lock.unlock();
            while (true) {
                const Result<bool> ran = step();
                if (!ran.ok() || !*ran) {
                    break;
                }
            }
        }
        return clean;
    }
    const bool clean = idle_cv_.wait_for(lock, timeout, [this] { return idle_locked(); });
    if (!clean) {
        inbox_.cancel_all = true;
    }
    stop_ = true;
    lock.unlock();
    work_cv_.notify_one();
    thread_.join();
    return clean;
}

EngineStats Engine::stats() const {
    const std::lock_guard<std::mutex> lock(mutex_);
    EngineStats s = stats_;
    s.waiting += inbox_.submits.size();
    return s;
}

void Engine::loop() {
    while (true) {
        {
            std::unique_lock<std::mutex> lock(mutex_);
            work_cv_.wait(lock, [this] { return stop_ || !idle_locked(); });
            if (stop_ && idle_locked()) {
                break;
            }
        }
        const Result<bool> ran = step();
        if (!ran.ok()) {
            if (log_ != nullptr) {
                log_->error("engine", "engine step failed", {{"error", ran.status().to_string()}});
            }
            fail_all(ran.status());
            publish_stats();
        }
    }
}

void Engine::check_owner() {
    if (owner_ == std::thread::id{}) {
        owner_ = std::this_thread::get_id();
    }
    ULIE_CHECK(owner_ == std::this_thread::get_id(),
               "engine state touched from a thread other than the engine thread");
}

void Engine::admit(EngineRequest& request) {
    const RequestId id = request.id;
    const Result<int32_t> row = rows_.acquire(id);
    if (!row.ok()) {
        sink_(output(id, {}, FinishReason::kError, row.status(), 0, 0));
        return;
    }
    RowState& state = rows_.at(*row);
    state.params = request.params;
    state.seed = sampler::resolve_seed(request.params);
    state.times.queued = request.queued_at;
    if (!request.params.ignore_eos) {
        state.eos_ids = model_eos_;
    }
    for (const int32_t s : request.params.stop_token_ids) {
        if (std::ranges::find(state.eos_ids, s) == state.eos_ids.end()) {
            state.eos_ids.push_back(s);
        }
    }
    scheduler::Request req;
    req.id = id;
    req.prompt = std::move(request.prompt);
    req.max_new_tokens = request.params.max_tokens;
    const Status added = scheduler_->add(std::move(req));
    if (!added.ok()) {
        const uint64_t seed = state.seed;
        (void)rows_.release(id);
        sink_(output(id, {}, FinishReason::kError, added, 0, seed));
    }
}

void Engine::cancel_now(RequestId id) {
    const scheduler::Request* req = scheduler_->find(id);
    if (req == nullptr) {
        return;  // unknown or already finished
    }
    const auto done = static_cast<int64_t>(req->output.size());
    const int32_t row = rows_.find(id);
    const uint64_t seed = row >= 0 ? rows_.at(row).seed : 0;
    const RequestTimes times = row >= 0 ? rows_.at(row).times : RequestTimes{};
    (void)scheduler_->abort(id);
    (void)rows_.release(id);
    sink_(output(id, {}, FinishReason::kAbort, {}, done, seed, times));
}

void Engine::fail(RequestId id, const Status& error) {
    const scheduler::Request* req = scheduler_->find(id);
    if (req == nullptr) {
        return;
    }
    const auto done = static_cast<int64_t>(req->output.size());
    const int32_t row = rows_.find(id);
    const uint64_t seed = row >= 0 ? rows_.at(row).seed : 0;
    const RequestTimes times = row >= 0 ? rows_.at(row).times : RequestTimes{};
    (void)scheduler_->abort(id);
    (void)rows_.release(id);
    if (log_ != nullptr) {
        log_->warn("engine", "request failed",
                   {{"request", std::to_string(id)}, {"error", error.to_string()}});
    }
    sink_(output(id, {}, FinishReason::kError, error, done, seed, times));
}

void Engine::fail_all(const Status& error) {
    std::vector<RequestId> ids(scheduler_->running().begin(), scheduler_->running().end());
    ids.insert(ids.end(), scheduler_->waiting().begin(), scheduler_->waiting().end());
    for (const RequestId id : ids) {
        fail(id, error);
    }
}

Result<bool> Engine::step() {
    check_owner();
    Inbox in;
    {
        const std::lock_guard<std::mutex> lock(mutex_);
        std::swap(in, inbox_);
    }
    for (EngineRequest& r : in.submits) {
        admit(r);
    }
    for (const RequestId id : in.cancels) {
        cancel_now(id);
    }
    if (in.cancel_all) {
        std::vector<RequestId> ids(scheduler_->running().begin(), scheduler_->running().end());
        ids.insert(ids.end(), scheduler_->waiting().begin(), scheduler_->waiting().end());
        for (const RequestId id : ids) {
            cancel_now(id);
        }
    }

    bool ran = false;
    if (scheduler_->has_work()) {
        ran = true;
        Result<scheduler::StepPlan> plan = scheduler_->schedule();
        if (!plan.ok()) {
            return plan.status();  // the KV manager failed: the engine is broken
        }
        ULIE_RETURN_IF_ERROR(runner_->apply_diffs(kv_->take_diffs()));
        const Clock::time_point now = Clock::now();
        for (const scheduler::ScheduledItem& item : plan->items) {
            const int32_t row = rows_.find(item.id);
            if (row >= 0 && rows_.at(row).times.scheduled == Clock::time_point{}) {
                rows_.at(row).times.scheduled = now;
            }
        }
        if (plan->items.empty()) {
            fail_all(Status::resource_exhausted(
                "engine: no request can make progress (KV pool too small for the running "
                "requests)"));
        } else {
            // Out of memory in the step fails this step's requests with a typed error; the
            // engine keeps serving. Prefix-cache keys are added only after a step succeeds, so no
            // half-written block is ever reused.
            Result<scheduler::StepResult> result = [&]() -> Result<scheduler::StepResult> {
                try {
                    return runner_->execute(*plan, *scheduler_, *kv_);
                } catch (const std::bad_alloc&) {
                    return Status::resource_exhausted("engine: out of memory in a model step");
                }
            }();
            if (!result.ok()) {
                fail_all(result.status());
            } else {
                ULIE_ASSIGN_OR_RETURN(std::vector<scheduler::Request> finished,
                                      scheduler_->update(*plan, *result));
                ULIE_RETURN_IF_ERROR(finish_step(*plan, *result, finished));
            }
        }
    }
    // Frees and aborts of this step staged more diffs: apply them so the mirror matches the
    // KV manager at the step boundary.
    ULIE_RETURN_IF_ERROR(runner_->apply_diffs(kv_->take_diffs()));
    publish_stats();
    return ran || !in.submits.empty() || !in.cancels.empty() || in.cancel_all;
}

Status Engine::finish_step(const scheduler::StepPlan& /*plan*/, scheduler::StepResult& result,
                           std::vector<scheduler::Request>& finished) {
    for (std::size_t i = 0; i < result.sampled.size(); ++i) {
        const auto [id, token] = result.sampled[i];
        const scheduler::Request* live = scheduler_->find(id);
        const auto fin = std::ranges::find_if(
            finished, [want = id](const scheduler::Request& r) { return r.id == want; });
        if (live == nullptr && fin == finished.end()) {
            return Status::internal("engine: sampled request " + std::to_string(id) +
                                    " is neither running nor finished");
        }
        const int32_t row = rows_.find(id);
        if (row < 0) {
            return Status::internal("engine: sampled request " + std::to_string(id) +
                                    " holds no state row");
        }
        RowState& state = rows_.at(row);
        if (state.times.first_token == Clock::time_point{}) {
            state.times.first_token = Clock::now();
        }
        const uint64_t seed = state.seed;
        const RequestTimes times = state.times;
        const bool logprobs = state.params.logprobs.has_value();
        const auto done =
            static_cast<int64_t>(live != nullptr ? live->output.size() : fin->output.size());
        const bool stop = std::ranges::find(state.eos_ids, token) != state.eos_ids.end();
        FinishReason finish = FinishReason::kNone;
        if (stop) {
            finish = FinishReason::kStop;
            if (live != nullptr) {
                ULIE_RETURN_IF_ERROR(scheduler_->abort(id));
            }
        } else if (fin != finished.end()) {
            finish = FinishReason::kLength;
        }
        if (finish != FinishReason::kNone) {
            ULIE_RETURN_IF_ERROR(rows_.release(id));
        }
        EngineOutput out = output(id, {token}, finish, {}, done, seed, times);
        if (logprobs) {
            out.logprobs.push_back(std::move(result.logprobs[i]));
        }
        sink_(std::move(out));
    }
    return {};
}

void Engine::publish_stats() {
    EngineStats s;
    s.waiting = scheduler_->waiting().size();
    s.running = scheduler_->running().size();
    s.max_waiting = config_.max_waiting;
    s.steps = scheduler_->num_steps();
    s.preemptions = scheduler_->num_preemptions();
    s.prefix_query_tokens = scheduler_->prefix_query_tokens();
    s.prefix_hit_tokens = scheduler_->prefix_hit_tokens();
    s.kv_blocks_total = kv_->pool().num_blocks();
    s.kv_blocks_used = s.kv_blocks_total - kv_->pool().num_available();
    bool idle = false;
    {
        const std::lock_guard<std::mutex> lock(mutex_);
        stats_ = s;
        has_work_ = scheduler_->has_work();
        idle = idle_locked();
    }
    if (idle) {
        idle_cv_.notify_all();
    }
}

Status Engine::check_invariants() const {
    ULIE_RETURN_IF_ERROR(scheduler_->check_invariants());
    ULIE_RETURN_IF_ERROR(rows_.check_invariants());
    if (runner_->mirror() != kv_->snapshot()) {
        return Status::internal("engine: the diff-built page table differs from the KV manager");
    }
    const std::size_t live = scheduler_->running().size() + scheduler_->waiting().size();
    if (rows_.in_use() != live) {
        return Status::internal("engine: " + std::to_string(rows_.in_use()) + " rows in use for " +
                                std::to_string(live) + " live requests");
    }
    for (const RequestId id : scheduler_->running()) {
        if (rows_.find(id) < 0) {
            return Status::internal("engine: running request " + std::to_string(id) +
                                    " holds no row");
        }
    }
    for (const RequestId id : scheduler_->waiting()) {
        if (rows_.find(id) < 0) {
            return Status::internal("engine: waiting request " + std::to_string(id) +
                                    " holds no row");
        }
    }
    return {};
}

}  // namespace ulie::engine
