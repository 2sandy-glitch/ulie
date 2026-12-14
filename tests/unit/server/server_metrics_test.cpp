// SPDX-License-Identifier: Apache-2.0
// server_metrics_test.cpp: request timings from clock points (T18) and the serving metric set.

#include "server/server_metrics.h"

#include <chrono>
#include <string>

#include <gtest/gtest.h>

#include "prometheus_text_check.h"
#include "server/runners/engine_channel.h"

namespace {

using std::chrono::milliseconds;
using ulie::server::Clock;
using ulie::server::EngineStats;
using ulie::server::EngineTimes;
using ulie::server::request_timing;
using ulie::server::RequestTiming;
using ulie::server::ServerMetrics;

TEST(RequestTiming, TtftIsServerTimePlusQueuePlusPrefill) {
    const Clock::time_point received = Clock::now();
    const EngineTimes engine{.queued = received + milliseconds(5),
                             .scheduled = received + milliseconds(105),
                             .first_token = received + milliseconds(405)};
    const Clock::time_point first_seen = received + milliseconds(406);
    const Clock::time_point last_seen = first_seen + milliseconds(90);
    const RequestTiming t =
        request_timing(received, first_seen, last_seen, last_seen + milliseconds(1), 10, engine);
    ASSERT_TRUE(t.queue_s && t.prefill_s && t.ttft_s && t.decode_s);
    EXPECT_NEAR(*t.queue_s, 0.100, 1e-9);
    EXPECT_NEAR(*t.prefill_s, 0.300, 1e-9);
    EXPECT_NEAR(*t.ttft_s, 0.406, 1e-9);
    EXPECT_NEAR(*t.decode_s, 0.090, 1e-9);
    EXPECT_NEAR(t.itl_mean_s, 0.010, 1e-9);  // 90 ms over 9 gaps
    EXPECT_NEAR(t.e2e_s, 0.497, 1e-9);
    // TTFT = server time before submit (5 ms) + queue + prefill + hand-off (1 ms).
    EXPECT_NEAR(*t.ttft_s - (*t.queue_s + *t.prefill_s), 0.006, 1e-9);
}

TEST(RequestTiming, PointsNotReachedAreLeftOut) {
    const Clock::time_point received = Clock::now();
    const EngineTimes queued_only{.queued = received, .scheduled = {}, .first_token = {}};
    const RequestTiming t =
        request_timing(received, {}, {}, received + milliseconds(50), 0, queued_only);
    EXPECT_FALSE(t.queue_s.has_value());
    EXPECT_FALSE(t.prefill_s.has_value());
    EXPECT_FALSE(t.ttft_s.has_value());
    EXPECT_FALSE(t.decode_s.has_value());
    EXPECT_EQ(t.itl_mean_s, 0.0);
    EXPECT_NEAR(t.e2e_s, 0.050, 1e-9);
}

TEST(ServerMetrics, GaugesFollowTheEngineAndTextStaysValid) {
    ServerMetrics m("org/model", "cpu", "cpu");
    const std::string labels = R"(model_name="org/model",backend="cpu",device="cpu",worker="0")";
    std::string text = m.render(EngineStats{.waiting = 3,
                                            .running = 2,
                                            .max_waiting = 8,
                                            .kv_blocks_used = 25,
                                            .kv_blocks_total = 100,
                                            .preemptions = 4,
                                            .prefix_query_tokens = 120,
                                            .prefix_hit_tokens = 64});
    EXPECT_EQ(ulie_test::check_prometheus_text(text), "") << text;
    EXPECT_NE(text.find("ulie_num_requests_running{" + labels + "} 2\n"), std::string::npos);
    EXPECT_NE(text.find("ulie_num_requests_waiting{" + labels + "} 3\n"), std::string::npos);
    EXPECT_NE(text.find("ulie_kv_cache_usage_perc{" + labels + "} 0.25\n"), std::string::npos);
    EXPECT_NE(text.find("ulie_num_preemptions_total{" + labels + "} 4\n"), std::string::npos);
    EXPECT_NE(text.find("ulie_prefix_cache_queries_total{" + labels + "} 120\n"),
              std::string::npos);
    EXPECT_NE(text.find("ulie_prefix_cache_hits_total{" + labels + "} 64\n"), std::string::npos);
    // The preemption counter follows the engine's total and never goes back.
    text = m.render(EngineStats{.waiting = 0,
                                .running = 0,
                                .max_waiting = 8,
                                .kv_blocks_used = 0,
                                .kv_blocks_total = 0,
                                .preemptions = 6});
    EXPECT_NE(text.find("ulie_num_preemptions_total{" + labels + "} 6\n"), std::string::npos);
    EXPECT_NE(text.find("ulie_kv_cache_usage_perc{" + labels + "} 0\n"), std::string::npos);

    m.observe_token_gap(0.3, 3);  // three tokens in one event: three samples of 0.1 s
    m.record_finish(RequestTiming{.queue_s = 0.5,
                                  .prefill_s = std::nullopt,
                                  .ttft_s = std::nullopt,
                                  .decode_s = std::nullopt,
                                  .e2e_s = 1.0,
                                  .itl_mean_s = 0.0},
                    "error", 7, 0);
    text = m.render(EngineStats{});
    EXPECT_EQ(ulie_test::check_prometheus_text(text), "") << text;
    EXPECT_NE(text.find("ulie_inter_token_latency_seconds_count{" + labels + "} 3\n"),
              std::string::npos);
    EXPECT_NE(text.find("ulie_request_queue_time_seconds_count{" + labels + "} 1\n"),
              std::string::npos);
    EXPECT_NE(text.find("ulie_time_to_first_token_seconds_count{" + labels + "} 0\n"),
              std::string::npos);
    EXPECT_NE(text.find("ulie_request_failure_total{" + labels + "} 1\n"), std::string::npos);
    EXPECT_NE(text.find("ulie_prompt_tokens_total{" + labels + "} 7\n"), std::string::npos);
}

}  // namespace
