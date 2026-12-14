// SPDX-License-Identifier: Apache-2.0
// metrics_test.cpp: the T18 metrics registry. The Prometheus text passes a strict format check
// (promtool's rules for 0.0.4 text), histograms stay right under concurrent observes (run under
// ThreadSanitizer too), and bad names are refused.

#include "observability/metrics.h"

#include <cmath>
#include <cstdint>
#include <string>
#include <thread>
#include <vector>

#include <gtest/gtest.h>

#include "prometheus_text_check.h"

namespace {

using ulie::obs::Histogram;
using ulie::obs::Registry;

TEST(Metrics, CountersGaugesAndHistogramsWriteValidText) {
    Registry reg({{"model_name", "Qwen/Qwen3-0.6B"}, {"backend", "cpu"}});
    reg.counter("ulie_prompt_tokens_total", "Prompt tokens processed.").inc(12);
    reg.counter("ulie_request_success_total", "Finished requests.", {{"finished_reason", "stop"}})
        .inc();
    reg.counter("ulie_request_success_total", "Finished requests.", {{"finished_reason", "length"}})
        .inc(2);
    reg.gauge("ulie_kv_cache_usage_perc", "KV cache use, 0 to 1.").set(0.25);
    Histogram& h = reg.histogram("ulie_time_to_first_token_seconds", "TTFT.", {0.1, 1.0});
    h.observe(0.05);
    h.observe(0.5);
    h.observe(7.0);

    const std::string text = reg.write_prometheus();
    const std::string problem = ulie_test::check_prometheus_text(text);
    EXPECT_EQ(problem, "") << text;

    const std::string labels = R"(model_name="Qwen/Qwen3-0.6B",backend="cpu")";
    EXPECT_NE(text.find("ulie_prompt_tokens_total{" + labels + "} 12\n"), std::string::npos);
    EXPECT_NE(text.find("ulie_request_success_total{" + labels + R"(,finished_reason="length"} 2)"),
              std::string::npos);
    EXPECT_NE(text.find("ulie_kv_cache_usage_perc{" + labels + "} 0.25\n"), std::string::npos);
    EXPECT_NE(text.find("ulie_time_to_first_token_seconds_bucket{" + labels + R"(,le="0.1"} 1)"),
              std::string::npos);
    EXPECT_NE(text.find("ulie_time_to_first_token_seconds_bucket{" + labels + R"(,le="1"} 2)"),
              std::string::npos);
    EXPECT_NE(text.find("ulie_time_to_first_token_seconds_bucket{" + labels + R"(,le="+Inf"} 3)"),
              std::string::npos);
    EXPECT_NE(text.find("ulie_time_to_first_token_seconds_sum{" + labels + "} 7.55\n"),
              std::string::npos);
    EXPECT_NE(text.find("ulie_time_to_first_token_seconds_count{" + labels + "} 3\n"),
              std::string::npos);
    // One HELP and TYPE per family, even with two label sets.
    EXPECT_EQ(text.find("# TYPE ulie_request_success_total counter"),
              text.rfind("# TYPE ulie_request_success_total counter"));
}

TEST(Metrics, RegisteringAgainReturnsTheSameSeries) {
    Registry reg({});
    ulie::obs::Counter& a = reg.counter("ulie_x_total", "x");
    ulie::obs::Counter& b = reg.counter("ulie_x_total", "x");
    EXPECT_EQ(&a, &b);
    ulie::obs::Counter& c = reg.counter("ulie_x_total", "x", {{"kind", "y"}});
    EXPECT_NE(&a, &c);
    EXPECT_EQ(ulie_test::check_prometheus_text(reg.write_prometheus()), "");
}

TEST(Metrics, LabelValuesAndHelpAreEscaped) {
    Registry reg({{"model_name", "a\"b\\c\nd"}});
    reg.gauge("ulie_g", "line one\nback\\slash").set(1);
    const std::string text = reg.write_prometheus();
    EXPECT_EQ(ulie_test::check_prometheus_text(text), "") << text;
    // Raw strings outside the macros: MSVC's preprocessor mis-reads them inside macro arguments.
    const std::string help = R"(# HELP ulie_g line one\nback\\slash)";
    const std::string sample = R"(ulie_g{model_name="a\"b\\c\nd"} 1)";
    EXPECT_NE(text.find(help), std::string::npos);
    EXPECT_NE(text.find(sample), std::string::npos);
}

TEST(Metrics, HistogramBucketEdgesAndSpecialValues) {
    Histogram h({1.0, 2.0});
    h.observe(1.0);  // a value on a bound goes in that bucket (le is "less or equal")
    h.observe(2.0);
    h.observe(2.0000001);
    h.observe(std::nan(""));  // ignored
    h.observe(-5.0);          // first bucket
    const Histogram::Snapshot s = h.snapshot();
    ASSERT_EQ(s.cumulative.size(), 3U);
    EXPECT_EQ(s.cumulative[0], 2U);
    EXPECT_EQ(s.cumulative[1], 3U);
    EXPECT_EQ(s.cumulative[2], 4U);
    EXPECT_EQ(s.count, 4U);
}

TEST(Metrics, ConcurrentObservesGiveExactTotals) {
    Registry reg({});
    Histogram& h = reg.histogram("ulie_h_seconds", "h", ulie::obs::latency_buckets());
    ulie::obs::Counter& c = reg.counter("ulie_c_total", "c");
    constexpr int kThreads = 8;
    constexpr int kEach = 20000;
    std::vector<std::thread> threads;
    std::string last_scrape;
    threads.reserve(kThreads);
    for (int t = 0; t < kThreads; ++t) {
        threads.emplace_back([&h, &c, t] {
            for (int i = 0; i < kEach; ++i) {
                h.observe(0.25 * ((t + i) % 4));  // 0, 0.25, 0.5, 0.75: sums exactly
                c.inc();
            }
        });
    }
    // Scrapes while the threads run must stay valid text.
    for (int i = 0; i < 20; ++i) {
        last_scrape = reg.write_prometheus();
        ASSERT_EQ(ulie_test::check_prometheus_text(last_scrape), "");
    }
    for (std::thread& th : threads) {
        th.join();
    }
    const Histogram::Snapshot s = h.snapshot();
    EXPECT_EQ(s.count, static_cast<std::uint64_t>(kThreads) * kEach);
    EXPECT_EQ(c.value(), static_cast<std::uint64_t>(kThreads) * kEach);
    EXPECT_DOUBLE_EQ(s.sum, 0.375 * kThreads * kEach);
}

TEST(Metrics, NameRules) {
    EXPECT_TRUE(ulie::obs::valid_metric_name("ulie_time_to_first_token_seconds"));
    EXPECT_TRUE(ulie::obs::valid_metric_name("ulie:x"));
    EXPECT_FALSE(ulie::obs::valid_metric_name(""));
    EXPECT_FALSE(ulie::obs::valid_metric_name("1abc"));
    EXPECT_FALSE(ulie::obs::valid_metric_name("a-b"));
    EXPECT_TRUE(ulie::obs::valid_label_name("model_name"));
    EXPECT_FALSE(ulie::obs::valid_label_name("__name"));
    EXPECT_FALSE(ulie::obs::valid_label_name("a:b"));
}

TEST(MetricsDeath, BadRegistrationsStopTheProgram) {
    GTEST_FLAG_SET(death_test_style, "threadsafe");
    EXPECT_DEATH(
        {
            Registry reg({});
            reg.counter("bad-name", "x");
        },
        "bad metric name");
    EXPECT_DEATH(
        {
            Registry reg({});
            reg.counter("ulie_x", "x");
            reg.gauge("ulie_x", "x");
        },
        "registered twice");
    EXPECT_DEATH(Histogram({2.0, 1.0}), "strictly increasing");
}

TEST(PrometheusTextCheck, CatchesBrokenText) {
    // The checker itself must refuse what promtool refuses.
    EXPECT_NE(ulie_test::check_prometheus_text("x 1\n# TYPE x counter\n"), "");  // TYPE late
    EXPECT_NE(ulie_test::check_prometheus_text("# TYPE x counter\nx{a=\"1} 1\n"), "");
    EXPECT_NE(ulie_test::check_prometheus_text("# TYPE x counter\nx -1\n"), "");
    EXPECT_NE(ulie_test::check_prometheus_text(
                  "# TYPE h histogram\nh_bucket{le=\"1\"} 2\nh_bucket{le=\"+Inf\"} 1\n"
                  "h_sum 1\nh_count 1\n"),
              "");  // not cumulative
    EXPECT_NE(ulie_test::check_prometheus_text("# TYPE h histogram\nh_bucket{le=\"1\"} 1\n"
                                               "h_sum 1\nh_count 1\n"),
              "");                                                           // no +Inf
    EXPECT_NE(ulie_test::check_prometheus_text("# TYPE x gauge\nx 1"), "");  // no final newline
    EXPECT_EQ(ulie_test::check_prometheus_text("# HELP x y\n# TYPE x gauge\nx NaN\n"), "");
}

}  // namespace
