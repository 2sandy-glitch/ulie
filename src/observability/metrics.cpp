// SPDX-License-Identifier: Apache-2.0
// metrics.cpp: counters, gauges, histograms and the Prometheus text writer (T18).

#include "observability/metrics.h"

#include <algorithm>
#include <array>
#include <charconv>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "ulie/check.h"

namespace ulie::obs {

namespace {

enum Kind : std::uint8_t { kCounter = 0, kGauge = 1, kHistogram = 2 };

constexpr std::array<std::string_view, 3> kTypeNames = {"counter", "gauge", "histogram"};

bool name_char(char c, bool first, bool colon) {
    const bool alpha = (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || c == '_';
    return alpha || (colon && c == ':') || (!first && c >= '0' && c <= '9');
}

// Prometheus floats: shortest round-trip digits, +Inf, -Inf, NaN.
void append_number(std::string& out, double v) {
    if (std::isnan(v)) {
        out += "NaN";
        return;
    }
    if (std::isinf(v)) {
        out += v > 0 ? "+Inf" : "-Inf";
        return;
    }
    std::array<char, 32> buf{};
    const auto [end, ec] = std::to_chars(buf.data(), buf.data() + buf.size(), v);
    out.append(buf.data(), ec == std::errc{} ? end : buf.data());
}

void append_escaped(std::string& out, std::string_view text, bool quote) {
    for (const char c : text) {
        if (c == '\\') {
            out += "\\\\";
        } else if (c == '\n') {
            out += "\\n";
        } else if (quote && c == '"') {
            out += "\\\"";
        } else {
            out += c;
        }
    }
}

// {a="x",b="y"} from the constant labels, the series labels and an optional extra pair.
void append_labels(std::string& out, const Labels& a, const Labels& b,
                   std::string_view extra_name = {}, std::string_view extra_value = {}) {
    if (a.empty() && b.empty() && extra_name.empty()) {
        return;
    }
    out += '{';
    bool first = true;
    const auto one = [&](std::string_view name, std::string_view value) {
        out += first ? "" : ",";
        first = false;
        out += name;
        out += "=\"";
        append_escaped(out, value, /*quote=*/true);
        out += '"';
    };
    for (const auto& [n, v] : a) {
        one(n, v);
    }
    for (const auto& [n, v] : b) {
        one(n, v);
    }
    if (!extra_name.empty()) {
        one(extra_name, extra_value);
    }
    out += '}';
}

void check_labels(const Labels& labels) {
    for (const auto& [name, value] : labels) {
        ULIE_CHECK(valid_label_name(name), "metrics: bad label name");
        ULIE_CHECK(name != "le", "metrics: the label name le is reserved for histograms");
    }
}

}  // namespace

bool valid_metric_name(std::string_view name) noexcept {
    if (name.empty()) {
        return false;
    }
    for (std::size_t i = 0; i < name.size(); ++i) {
        if (!name_char(name[i], i == 0, /*colon=*/true)) {
            return false;
        }
    }
    return true;
}

bool valid_label_name(std::string_view name) noexcept {
    if (name.empty() || name.starts_with("__")) {
        return false;
    }
    for (std::size_t i = 0; i < name.size(); ++i) {
        if (!name_char(name[i], i == 0, /*colon=*/false)) {
            return false;
        }
    }
    return true;
}

Histogram::Histogram(std::vector<double> bounds) : bounds_(std::move(bounds)) {
    ULIE_CHECK(!bounds_.empty(), "metrics: a histogram needs at least one bucket bound");
    for (std::size_t i = 0; i < bounds_.size(); ++i) {
        ULIE_CHECK(std::isfinite(bounds_[i]), "metrics: bucket bounds must be finite");
        ULIE_CHECK(i == 0 || bounds_[i] > bounds_[i - 1],
                   "metrics: bucket bounds must be strictly increasing");
    }
    buckets_ = std::make_unique<std::atomic<std::uint64_t>[]>(bounds_.size() + 1);
}

void Histogram::observe(double v) noexcept {
    if (std::isnan(v)) {
        return;
    }
    // The first bound >= v; past the end is the +Inf bucket.
    const auto i = static_cast<std::size_t>(std::ranges::lower_bound(bounds_, v) - bounds_.begin());
    buckets_[i].fetch_add(1, std::memory_order_relaxed);
    sum_.fetch_add(v, std::memory_order_relaxed);
}

Histogram::Snapshot Histogram::snapshot() const {
    Snapshot s;
    s.bounds = bounds_;
    s.cumulative.resize(bounds_.size() + 1);
    std::uint64_t total = 0;
    for (std::size_t i = 0; i <= bounds_.size(); ++i) {
        total += buckets_[i].load(std::memory_order_relaxed);
        s.cumulative[i] = total;
    }
    s.count = total;
    s.sum = sum_.load(std::memory_order_relaxed);
    return s;
}

std::vector<double> latency_buckets() {
    return {0.01, 0.02,  0.04,  0.08,  0.16,  0.32,  0.64,  1.28, 2.56,
            5.12, 10.24, 20.48, 40.96, 81.92, 160.0, 320.0, 640.0};
}

std::vector<double> token_gap_buckets() {
    return {0.001, 0.0025, 0.005, 0.01, 0.025, 0.05, 0.075, 0.1,  0.15, 0.2,  0.3,
            0.4,   0.5,    0.75,  1.0,  2.5,   5.0,  7.5,   10.0, 20.0, 40.0, 80.0};
}

struct Registry::Family {
    std::string name;
    std::string help;
    int kind = kCounter;
    std::vector<double> bounds;

    // One entry per label set; exactly one of the pointers is set, by kind.
    struct Series {
        Labels labels;
        std::unique_ptr<Counter> counter;
        std::unique_ptr<Gauge> gauge;
        std::unique_ptr<Histogram> histogram;
    };

    std::vector<Series> series;

    Series* find(const Labels& labels) {
        const auto it =
            std::ranges::find_if(series, [&](const Series& s) { return s.labels == labels; });
        return it == series.end() ? nullptr : &*it;
    }
};

Registry::Registry(Labels constant_labels) : constant_(std::move(constant_labels)) {
    check_labels(constant_);
}

Registry::~Registry() = default;

Registry::Family& Registry::family(std::string_view name, std::string_view help, int kind,
                                   const std::vector<double>* bounds) {
    ULIE_CHECK(valid_metric_name(name), "metrics: bad metric name");
    for (const auto& f : families_) {
        if (f->name == name) {
            ULIE_CHECK(
                f->kind == kind && f->help == help && (bounds == nullptr || f->bounds == *bounds),
                "metrics: a metric name was registered twice with different settings");
            return *f;
        }
    }
    auto f = std::make_unique<Family>();
    f->name = std::string(name);
    f->help = std::string(help);
    f->kind = kind;
    if (bounds != nullptr) {
        f->bounds = *bounds;
    }
    families_.push_back(std::move(f));
    return *families_.back();
}

Counter& Registry::counter(std::string_view name, std::string_view help, const Labels& labels) {
    check_labels(labels);
    const std::lock_guard<std::mutex> lock(mutex_);
    Family& f = family(name, help, kCounter, nullptr);
    if (Family::Series* s = f.find(labels)) {
        return *s->counter;
    }
    f.series.push_back(
        {.labels = labels, .counter = std::make_unique<Counter>(), .gauge = {}, .histogram = {}});
    return *f.series.back().counter;
}

Gauge& Registry::gauge(std::string_view name, std::string_view help, const Labels& labels) {
    check_labels(labels);
    const std::lock_guard<std::mutex> lock(mutex_);
    Family& f = family(name, help, kGauge, nullptr);
    if (Family::Series* s = f.find(labels)) {
        return *s->gauge;
    }
    f.series.push_back(
        {.labels = labels, .counter = {}, .gauge = std::make_unique<Gauge>(), .histogram = {}});
    return *f.series.back().gauge;
}

Histogram& Registry::histogram(std::string_view name, std::string_view help,
                               std::vector<double> bounds, const Labels& labels) {
    check_labels(labels);
    const std::lock_guard<std::mutex> lock(mutex_);
    Family& f = family(name, help, kHistogram, &bounds);
    if (Family::Series* s = f.find(labels)) {
        return *s->histogram;
    }
    f.series.push_back({.labels = labels,
                        .counter = {},
                        .gauge = {},
                        .histogram = std::make_unique<Histogram>(std::move(bounds))});
    return *f.series.back().histogram;
}

std::string Registry::write_prometheus() const {
    const std::lock_guard<std::mutex> lock(mutex_);
    std::string out;
    out.reserve(families_.size() * 256);
    for (const auto& f : families_) {
        out += "# HELP ";
        out += f->name;
        out += ' ';
        append_escaped(out, f->help, /*quote=*/false);
        out += "\n# TYPE ";
        out += f->name;
        out += ' ';
        out += kTypeNames[static_cast<std::size_t>(f->kind)];
        out += '\n';
        for (const Family::Series& s : f->series) {
            if (f->kind == kCounter || f->kind == kGauge) {
                out += f->name;
                append_labels(out, constant_, s.labels);
                out += ' ';
                if (f->kind == kCounter) {
                    out += std::to_string(s.counter->value());
                } else {
                    append_number(out, s.gauge->value());
                }
                out += '\n';
                continue;
            }
            const Histogram::Snapshot snap = s.histogram->snapshot();
            for (std::size_t i = 0; i <= snap.bounds.size(); ++i) {
                std::string le;
                append_number(le, i < snap.bounds.size() ? snap.bounds[i] : HUGE_VAL);
                out += f->name;
                out += "_bucket";
                append_labels(out, constant_, s.labels, "le", le);
                out += ' ';
                out += std::to_string(snap.cumulative[i]);
                out += '\n';
            }
            out += f->name;
            out += "_sum";
            append_labels(out, constant_, s.labels);
            out += ' ';
            append_number(out, snap.sum);
            out += '\n';
            out += f->name;
            out += "_count";
            append_labels(out, constant_, s.labels);
            out += ' ';
            out += std::to_string(snap.count);
            out += '\n';
        }
    }
    return out;
}

}  // namespace ulie::obs
