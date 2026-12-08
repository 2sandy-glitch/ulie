// SPDX-License-Identifier: Apache-2.0
// prometheus_text_check.h: a strict checker for the Prometheus text format 0.0.4, for tests (T18).
// It follows the rules `promtool check metrics` enforces on structure: TYPE before samples, one
// TYPE and HELP per family, a family's samples together, valid names and label syntax, counters
// not negative, histogram buckets with increasing le, cumulative counts, a +Inf bucket equal to
// _count. Returns "" when the text is valid, else the first problem with its line number.
#pragma once

#include <charconv>
#include <cmath>
#include <cstddef>
#include <map>
#include <optional>
#include <set>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace ulie_test {

namespace prom_detail {

inline bool name_ok(std::string_view n, bool colon) {
    if (n.empty()) {
        return false;
    }
    for (std::size_t i = 0; i < n.size(); ++i) {
        const char c = n[i];
        const bool ok = (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || c == '_' ||
                        (colon && c == ':') || (i > 0 && c >= '0' && c <= '9');
        if (!ok) {
            return false;
        }
    }
    return true;
}

inline std::optional<double> number(std::string_view s) {
    if (s == "NaN") {
        return std::nan("");
    }
    if (s == "+Inf") {
        return HUGE_VAL;
    }
    if (s == "-Inf") {
        return -HUGE_VAL;
    }
    double v = 0;
    const auto [end, ec] = std::from_chars(s.data(), s.data() + s.size(), v);
    if (ec != std::errc{} || end != s.data() + s.size()) {
        return std::nullopt;
    }
    return v;
}

struct Sample {
    std::string name;
    std::vector<std::pair<std::string, std::string>> labels;
    double value = 0;
};

// name{a="x",b="y"} value [timestamp]
inline std::string parse_sample(std::string_view line, Sample& out) {
    std::size_t i = 0;
    while (i < line.size() && line[i] != '{' && line[i] != ' ') {
        ++i;
    }
    out.name = std::string(line.substr(0, i));
    if (!name_ok(out.name, true)) {
        return "bad metric name";
    }
    if (i < line.size() && line[i] == '{') {
        ++i;
        while (i < line.size() && line[i] != '}') {
            const std::size_t eq = line.find('=', i);
            if (eq == std::string_view::npos) {
                return "label without =";
            }
            const std::string label(line.substr(i, eq - i));
            if (!name_ok(label, false)) {
                return "bad label name";
            }
            i = eq + 1;
            if (i >= line.size() || line[i] != '"') {
                return "label value not quoted";
            }
            ++i;
            std::string value;
            for (;;) {
                if (i >= line.size()) {
                    return "unterminated label value";
                }
                const char c = line[i++];
                if (c == '"') {
                    break;
                }
                if (c == '\\') {
                    if (i >= line.size()) {
                        return "bad escape";
                    }
                    const char e = line[i++];
                    if (e != '\\' && e != '"' && e != 'n') {
                        return "bad escape";
                    }
                    value += e == 'n' ? '\n' : e;
                } else {
                    value += c;
                }
            }
            for (const auto& [n, v] : out.labels) {
                if (n == label) {
                    return "duplicate label";
                }
            }
            out.labels.emplace_back(label, value);
            if (i < line.size() && line[i] == ',') {
                ++i;
            } else if (i >= line.size() || line[i] != '}') {
                return "expected , or } after a label";
            }
        }
        if (i >= line.size()) {
            return "unterminated labels";
        }
        ++i;  // '}'
    }
    if (i >= line.size() || line[i] != ' ') {
        return "no value";
    }
    std::string_view rest = line.substr(i + 1);
    const std::size_t sp = rest.find(' ');
    const std::optional<double> v = number(rest.substr(0, sp));
    if (!v.has_value()) {
        return "bad value";
    }
    if (sp != std::string_view::npos) {
        long long ts = 0;
        const std::string_view t = rest.substr(sp + 1);
        const auto [end, ec] = std::from_chars(t.data(), t.data() + t.size(), ts);
        if (ec != std::errc{} || end != t.data() + t.size()) {
            return "bad timestamp";
        }
    }
    out.value = *v;
    return "";
}

}  // namespace prom_detail

inline std::string check_prometheus_text(std::string_view text) {
    using prom_detail::Sample;
    if (!text.empty() && text.back() != '\n') {
        return "the text does not end with a newline";
    }
    std::map<std::string, std::string> types;  // family -> type
    std::set<std::string> helps;
    std::set<std::string> closed;  // families whose samples ended
    std::set<std::string> series;  // name + labels, to catch duplicates
    std::string current;           // family of the previous sample

    // Histogram state per (family, labels without le).
    struct Hist {
        double last_le = -HUGE_VAL;
        double last_count = 0;
        std::optional<double> inf;
        std::optional<double> count;
        bool sum = false;
    };

    std::map<std::string, Hist> hists;

    std::size_t line_no = 0;
    std::size_t pos = 0;
    while (pos < text.size()) {
        const std::size_t nl = text.find('\n', pos);
        const std::string_view line = text.substr(pos, nl - pos);
        pos = nl + 1;
        ++line_no;
        const std::string at = "line " + std::to_string(line_no) + ": ";
        if (line.empty()) {
            continue;
        }
        if (line.starts_with("# HELP ") || line.starts_with("# TYPE ")) {
            const std::string_view body = line.substr(7);
            const std::size_t sp = body.find(' ');
            const std::string name(body.substr(0, sp));
            if (!prom_detail::name_ok(name, true) || sp == std::string_view::npos) {
                return at + "bad HELP or TYPE line";
            }
            if (closed.contains(name) || current == name) {
                return at + "HELP or TYPE after the samples of " + name;
            }
            if (line[2] == 'H') {
                if (!helps.insert(name).second) {
                    return at + "second HELP for " + name;
                }
            } else {
                const std::string type(body.substr(sp + 1));
                if (type != "counter" && type != "gauge" && type != "histogram" &&
                    type != "summary" && type != "untyped") {
                    return at + "unknown type " + type;
                }
                if (!types.emplace(name, type).second) {
                    return at + "second TYPE for " + name;
                }
            }
            continue;
        }
        if (line.starts_with('#')) {
            continue;
        }
        Sample s;
        if (std::string problem = prom_detail::parse_sample(line, s); !problem.empty()) {
            return at + problem;
        }
        // The family: a histogram's _bucket/_sum/_count belong to the histogram's name.
        std::string family = s.name;
        std::string part;
        for (const std::string_view suffix : {"_bucket", "_sum", "_count"}) {
            if (s.name.ends_with(suffix)) {
                const std::string base = s.name.substr(0, s.name.size() - suffix.size());
                if (types.contains(base) && types[base] == "histogram") {
                    family = base;
                    part = std::string(suffix);
                }
            }
        }
        if (!types.contains(family)) {
            return at + "sample before its TYPE: " + s.name;
        }
        if (family != current) {
            if (closed.contains(family)) {
                return at + "the samples of " + family + " are split";
            }
            if (!current.empty()) {
                closed.insert(current);
            }
            current = family;
        }
        std::string key = s.name;
        std::string no_le;
        bool has_le = false;
        double le = 0;
        for (const auto& [n, v] : s.labels) {
            key += "|" + n + "=" + v;
            if (n == "le") {
                const std::optional<double> parsed = prom_detail::number(v);
                if (!parsed.has_value() || std::isnan(*parsed)) {
                    return at + "bad le value";
                }
                has_le = true;
                le = *parsed;
            } else {
                no_le += "|" + n + "=" + v;
            }
        }
        if (!series.insert(key).second) {
            return at + "duplicate series " + s.name;
        }
        const std::string& type = types[family];
        if (type == "counter" && (std::isnan(s.value) || s.value < 0)) {
            return at + "counter " + s.name + " is negative or NaN";
        }
        if (type == "histogram") {
            Hist& h = hists[family + no_le];
            if (part == "_bucket") {
                if (!has_le) {
                    return at + "bucket without le";
                }
                if (h.sum || h.count.has_value() || le <= h.last_le) {
                    return at + "buckets out of order";
                }
                if (s.value < h.last_count) {
                    return at + "buckets are not cumulative";
                }
                h.last_le = le;
                h.last_count = s.value;
                if (std::isinf(le) && le > 0) {
                    h.inf = s.value;
                }
            } else if (part == "_sum") {
                h.sum = true;
            } else if (part == "_count") {
                h.count = s.value;
            } else {
                return at + "histogram sample without _bucket, _sum or _count";
            }
        }
    }
    for (const auto& [key, h] : hists) {
        if (!h.inf.has_value()) {
            return "histogram " + key + " has no +Inf bucket";
        }
        if (!h.count.has_value() || !h.sum) {
            return "histogram " + key + " has no _sum or _count";
        }
        if (*h.count != *h.inf) {
            return "histogram " + key + ": _count differs from the +Inf bucket";
        }
    }
    return "";
}

}  // namespace ulie_test
