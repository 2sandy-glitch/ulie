// SPDX-License-Identifier: Apache-2.0
// observability/metrics.h: the metrics registry (ADR-0019 A1). Counters, gauges and fixed-bucket
// histograms with lock-free updates, written as Prometheus text (format 0.0.4).
//
// Series are registered at start-up (registration takes a lock); the returned references stay
// valid for the registry's life and are updated from any thread without a lock. Label values
// come from the registry's constant labels and from the caller's closed sets, never from
// request input.
#pragma once

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace ulie::obs {

using Labels = std::vector<std::pair<std::string, std::string>>;

class Counter {
public:
    void inc(std::uint64_t n = 1) noexcept { value_.fetch_add(n, std::memory_order_relaxed); }

    [[nodiscard]] std::uint64_t value() const noexcept {
        return value_.load(std::memory_order_relaxed);
    }

private:
    std::atomic<std::uint64_t> value_{0};
};

class Gauge {
public:
    void set(double v) noexcept { value_.store(v, std::memory_order_relaxed); }

    [[nodiscard]] double value() const noexcept { return value_.load(std::memory_order_relaxed); }

private:
    std::atomic<double> value_{0.0};
};

class Histogram {
public:
    // `bounds`: upper bounds, finite, strictly increasing, at least one. +Inf is implied.
    explicit Histogram(std::vector<double> bounds);

    // Adds one observation. NaN is ignored.
    void observe(double v) noexcept;

    struct Snapshot {
        std::vector<double> bounds;
        std::vector<std::uint64_t> cumulative;  // one per bound, then the +Inf bucket
        std::uint64_t count = 0;                // equals the +Inf bucket
        double sum = 0.0;
    };

    // Counts read bucket by bucket: under concurrent observes the snapshot may miss the newest
    // observations, but the buckets stay cumulative and count equals the +Inf bucket.
    [[nodiscard]] Snapshot snapshot() const;

    [[nodiscard]] const std::vector<double>& bounds() const noexcept { return bounds_; }

private:
    std::vector<double> bounds_;
    std::unique_ptr<std::atomic<std::uint64_t>[]> buckets_;  // bounds_.size() + 1, not cumulative
    std::atomic<double> sum_{0.0};
};

// Bucket bounds for request latencies in seconds: the OpenTelemetry GenAI boundaries (0.01 s to
// 81.92 s), extended up to 640 s for slow CPU runs.
[[nodiscard]] std::vector<double> latency_buckets();
// Bucket bounds for per-token gaps in seconds (1 ms to 80 s).
[[nodiscard]] std::vector<double> token_gap_buckets();

class Registry {
public:
    // `constant_labels` go on every series (ADR-0019: model_name, backend, device, worker).
    explicit Registry(Labels constant_labels);
    Registry(const Registry&) = delete;
    Registry& operator=(const Registry&) = delete;
    Registry(Registry&&) = delete;
    Registry& operator=(Registry&&) = delete;
    ~Registry();

    // Registers a series, or returns the one already registered with the same name and labels.
    // A name used before with another type, help text or bucket list, or a bad metric or label
    // name, is a programming error (ULIE_CHECK).
    Counter& counter(std::string_view name, std::string_view help, const Labels& labels = {});
    Gauge& gauge(std::string_view name, std::string_view help, const Labels& labels = {});
    Histogram& histogram(std::string_view name, std::string_view help, std::vector<double> bounds,
                         const Labels& labels = {});

    // Every family in registration order: # HELP, # TYPE, then its samples.
    [[nodiscard]] std::string write_prometheus() const;

private:
    struct Family;
    Family& family(std::string_view name, std::string_view help, int kind,
                   const std::vector<double>* bounds);

    Labels constant_;
    mutable std::mutex mutex_;  // guards families_ (registration and writing)
    std::vector<std::unique_ptr<Family>> families_;
};

// Prometheus names: [a-zA-Z_:][a-zA-Z0-9_:]* for metrics, [a-zA-Z_][a-zA-Z0-9_]* for labels
// (and not starting with "__").
[[nodiscard]] bool valid_metric_name(std::string_view name) noexcept;
[[nodiscard]] bool valid_label_name(std::string_view name) noexcept;

}  // namespace ulie::obs
