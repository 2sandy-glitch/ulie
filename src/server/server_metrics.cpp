// SPDX-License-Identifier: Apache-2.0
// server_metrics.cpp: the vLLM-style serving metrics (T18).

#include "server/server_metrics.h"

#include <chrono>
#include <cstdint>
#include <mutex>
#include <optional>
#include <string>
#include <string_view>

#include "observability/metrics.h"

namespace ulie::server {

namespace {

constexpr std::string_view kFinishedHelp =
    "Requests that ended, by finish reason (stop, length, abort).";

constexpr std::string_view kRejectedHelp =
    "Requests refused with 503 at the door, by the limit that was full (queue, kv).";

std::optional<double> seconds(Clock::time_point from, Clock::time_point to) {
    if (from == Clock::time_point{} || to == Clock::time_point{} || to < from) {
        return std::nullopt;
    }
    return std::chrono::duration<double>(to - from).count();
}

}  // namespace

RequestTiming request_timing(Clock::time_point received, Clock::time_point first_token_seen,
                             Clock::time_point last_token_seen, Clock::time_point finished,
                             std::int64_t completion_tokens, const EngineTimes& engine) {
    RequestTiming t;
    t.queue_s = seconds(engine.queued, engine.scheduled);
    t.prefill_s = seconds(engine.scheduled, engine.first_token);
    t.ttft_s = seconds(received, first_token_seen);
    t.decode_s = seconds(first_token_seen, last_token_seen);
    t.e2e_s = seconds(received, finished).value_or(0.0);
    if (t.decode_s.has_value() && completion_tokens >= 2) {
        t.itl_mean_s = *t.decode_s / static_cast<double>(completion_tokens - 1);
    }
    return t;
}

ServerMetrics::ServerMetrics(std::string_view model_name, std::string_view backend,
                             std::string_view device)
    : registry_({{"model_name", std::string(model_name)},
                 {"backend", std::string(backend)},
                 {"device", std::string(device)},
                 {"worker", "0"}}),
      running_(registry_.gauge("ulie_num_requests_running", "Requests the engine is running.")),
      waiting_(registry_.gauge("ulie_num_requests_waiting",
                               "Requests admitted and waiting for the engine.")),
      kv_usage_(registry_.gauge("ulie_kv_cache_usage_perc",
                                "Share of KV cache blocks in use, 0 to 1 (0 without a paged KV "
                                "pool).")),
      preemptions_(registry_.counter("ulie_num_preemptions_total",
                                     "Requests preempted by the scheduler since start.")),
      prefix_queries_(registry_.counter("ulie_prefix_cache_queries_total",
                                        "Prompt tokens looked up in the prefix cache.")),
      prefix_hits_(registry_.counter("ulie_prefix_cache_hits_total",
                                     "Prompt tokens served from the prefix cache.")),
      prompt_tokens_(
          registry_.counter("ulie_prompt_tokens_total", "Prompt tokens of ended requests.")),
      generation_tokens_(
          registry_.counter("ulie_generation_tokens_total", "Generated tokens of ended requests.")),
      finished_stop_(registry_.counter("ulie_request_success_total", kFinishedHelp,
                                       {{"finished_reason", "stop"}})),
      finished_length_(registry_.counter("ulie_request_success_total", kFinishedHelp,
                                         {{"finished_reason", "length"}})),
      finished_abort_(registry_.counter("ulie_request_success_total", kFinishedHelp,
                                        {{"finished_reason", "abort"}})),
      failed_(
          registry_.counter("ulie_request_failure_total", "Requests that ended with an error.")),
      rejected_queue_(
          registry_.counter("ulie_request_rejected_total", kRejectedHelp, {{"reason", "queue"}})),
      rejected_kv_(
          registry_.counter("ulie_request_rejected_total", kRejectedHelp, {{"reason", "kv"}})),
      queue_(registry_.histogram("ulie_request_queue_time_seconds",
                                 "Time from engine queue to first schedule.",
                                 obs::latency_buckets())),
      prefill_(registry_.histogram("ulie_request_prefill_time_seconds",
                                   "Time from first schedule to first token (all prefill chunks).",
                                   obs::latency_buckets())),
      ttft_(registry_.histogram("ulie_time_to_first_token_seconds",
                                "Time from request received to first token.",
                                obs::latency_buckets())),
      itl_(registry_.histogram("ulie_inter_token_latency_seconds",
                               "Gap between consecutive output tokens.", obs::token_gap_buckets())),
      decode_(registry_.histogram("ulie_request_decode_time_seconds",
                                  "Time from first token to last token.", obs::latency_buckets())),
      e2e_(registry_.histogram("ulie_e2e_request_latency_seconds",
                               "Time from request received to request end.",
                               obs::latency_buckets())) {
}

void ServerMetrics::observe_token_gap(double gap_s, std::int64_t tokens) {
    if (tokens < 1) {
        return;
    }
    const double each = gap_s / static_cast<double>(tokens);
    for (std::int64_t i = 0; i < tokens; ++i) {
        itl_.observe(each);
    }
}

void ServerMetrics::record_finish(const RequestTiming& timing, std::string_view finish,
                                  std::int64_t prompt_tokens, std::int64_t completion_tokens) {
    if (timing.queue_s.has_value()) {
        queue_.observe(*timing.queue_s);
    }
    if (timing.prefill_s.has_value()) {
        prefill_.observe(*timing.prefill_s);
    }
    if (timing.ttft_s.has_value()) {
        ttft_.observe(*timing.ttft_s);
    }
    if (timing.decode_s.has_value()) {
        decode_.observe(*timing.decode_s);
    }
    e2e_.observe(timing.e2e_s);
    prompt_tokens_.inc(static_cast<std::uint64_t>(prompt_tokens > 0 ? prompt_tokens : 0));
    generation_tokens_.inc(
        static_cast<std::uint64_t>(completion_tokens > 0 ? completion_tokens : 0));
    if (finish == "stop") {
        finished_stop_.inc();
    } else if (finish == "length") {
        finished_length_.inc();
    } else if (finish == "abort") {
        finished_abort_.inc();
    } else {
        failed_.inc();
    }
}

std::string ServerMetrics::render(const EngineStats& stats) {
    const std::lock_guard<std::mutex> lock(render_mutex_);
    running_.set(static_cast<double>(stats.running));
    waiting_.set(static_cast<double>(stats.waiting));
    kv_usage_.set(stats.kv_blocks_total > 0 ? static_cast<double>(stats.kv_blocks_used) /
                                                  static_cast<double>(stats.kv_blocks_total)
                                            : 0.0);
    // Engine totals are cumulative; move each counter up to them.
    const auto catch_up = [](obs::Counter& c, std::uint64_t total) {
        if (total > c.value()) {
            c.inc(total - c.value());
        }
    };
    catch_up(preemptions_, stats.preemptions);
    catch_up(prefix_queries_, stats.prefix_query_tokens);
    catch_up(prefix_hits_, stats.prefix_hit_tokens);
    catch_up(rejected_queue_, stats.rejected_queue);
    catch_up(rejected_kv_, stats.rejected_kv);
    return registry_.write_prometheus();
}

}  // namespace ulie::server
