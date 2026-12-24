// SPDX-License-Identifier: Apache-2.0
// server/server_metrics.h: the serving metrics behind /metrics (T18, ADR-0019). Names are vLLM's
// with the ulie_ prefix, so vLLM dashboards carry over by search and replace. Every series has
// the labels model_name, backend, device and worker; finished_reason comes from a closed set.
//
// Request timings (seconds), recorded once when a request ends:
//   queue time    engine queued -> first scheduled
//   prefill time  first scheduled -> first token (all prefill chunks)
//   TTFT          HTTP request received -> first token seen by the server
//   inter-token   gap between token events seen by the server, one sample per token
//   decode time   first token -> last token
//   end to end    HTTP request received -> request finished
// So TTFT is about the server's own time (parse, tokenize, submit) + queue + prefill.
#pragma once

#include <cstdint>
#include <mutex>
#include <optional>
#include <string>
#include <string_view>

#include "observability/metrics.h"
#include "server/runners/engine_channel.h"

namespace ulie::server {

// One request's timings in seconds; nullopt where the request never got that far.
struct RequestTiming {
    std::optional<double> queue_s;
    std::optional<double> prefill_s;
    std::optional<double> ttft_s;
    std::optional<double> decode_s;
    double e2e_s = 0.0;
    double itl_mean_s = 0.0;  // 0 with fewer than two tokens
};

// From the server's own clock points and the engine's times (any may be unset).
[[nodiscard]] RequestTiming request_timing(Clock::time_point received,
                                           Clock::time_point first_token_seen,
                                           Clock::time_point last_token_seen,
                                           Clock::time_point finished,
                                           std::int64_t completion_tokens,
                                           const EngineTimes& engine);

class ServerMetrics {
public:
    ServerMetrics(std::string_view model_name, std::string_view backend, std::string_view device);

    // A gap between two token events; `tokens` new ids arrived after `gap_s` (one sample each).
    void observe_token_gap(double gap_s, std::int64_t tokens);

    // A request ended: its histograms, token counters and the finish counter. `finish` is
    // "stop", "length", "abort" or "error".
    void record_finish(const RequestTiming& timing, std::string_view finish,
                       std::int64_t prompt_tokens, std::int64_t completion_tokens);

    // Sets the engine gauges from `stats`, then the Prometheus text.
    [[nodiscard]] std::string render(const EngineStats& stats);

    [[nodiscard]] obs::Registry& registry() { return registry_; }

private:
    obs::Registry registry_;
    obs::Gauge& running_;
    obs::Gauge& waiting_;
    obs::Gauge& kv_usage_;
    obs::Counter& preemptions_;
    obs::Counter& prefix_queries_;
    obs::Counter& prefix_hits_;
    obs::Counter& prompt_tokens_;
    obs::Counter& generation_tokens_;
    obs::Counter& finished_stop_;
    obs::Counter& finished_length_;
    obs::Counter& finished_abort_;
    obs::Counter& failed_;
    obs::Counter& rejected_queue_;
    obs::Counter& rejected_kv_;
    obs::Histogram& queue_;
    obs::Histogram& prefill_;
    obs::Histogram& ttft_;
    obs::Histogram& itl_;
    obs::Histogram& decode_;
    obs::Histogram& e2e_;
    std::mutex render_mutex_;  // the preemption counter follows the engine's total
};

}  // namespace ulie::server
