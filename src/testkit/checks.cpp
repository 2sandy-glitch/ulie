// SPDX-License-Identifier: Apache-2.0
// testkit/checks.cpp: comparisons and results for the selftest kernel checks.

#include "testkit/checks.h"

#include <cmath>
#include <limits>
#include <sstream>

namespace ulie::testkit {

nlohmann::json Check::to_json() const {
    nlohmann::json j = {{"name", name}, {"device", device}, {"status", status}, {"detail", detail}};
    j["max_error"] = max_error ? nlohmann::json(*max_error) : nlohmann::json(nullptr);
    return j;
}

Comparison compare(const std::vector<float>& got, const std::vector<float>& want,
                   const std::vector<float>& bound) {
    Comparison c;
    if (got.size() != want.size()) {
        c.ok = false;
        return c;
    }
    for (std::size_t i = 0; i < got.size(); ++i) {
        if (std::isnan(want[i]) || std::isnan(got[i])) {
            if (std::isnan(want[i]) != std::isnan(got[i]) && c.ok) {
                c.ok = false;
                c.first_bad = i;
            }
            continue;
        }
        const double err = std::fabs(static_cast<double>(got[i]) - static_cast<double>(want[i]));
        c.max_error = std::max(c.max_error, err);
        const auto b = static_cast<double>(bound[i]);
        if (err > 0.0) {
            c.worst =
                std::max(c.worst, b > 0.0 ? err / b : std::numeric_limits<double>::infinity());
        }
        if (err > b && c.ok) {
            c.ok = false;
            c.first_bad = i;
        }
    }
    return c;
}

Comparison compare_exact(const std::vector<float>& got, const std::vector<float>& want) {
    return compare(got, want, std::vector<float>(want.size(), 0.0F));
}

void add_result(std::vector<Check>& checks, const std::string& name, const std::string& device,
                const std::vector<Comparison>& cases, const std::string& shapes) {
    Check check{.name = name, .device = device, .status = "pass", .detail = {}, .max_error = 0.0};
    double worst = 0.0;
    std::size_t failed = 0;
    std::size_t first_failed_case = 0;
    for (std::size_t i = 0; i < cases.size(); ++i) {
        check.max_error = std::max(*check.max_error, cases[i].max_error);
        worst = std::max(worst, cases[i].worst);
        if (!cases[i].ok) {
            if (failed == 0) {
                first_failed_case = i;
            }
            ++failed;
        }
    }
    std::ostringstream detail;
    detail << cases.size() << " cases (" << shapes << "); worst error/bound " << worst;
    if (failed > 0) {
        check.status = "fail";
        detail << "; " << failed << " case(s) over the bound, first is case " << first_failed_case
               << " at element " << cases[first_failed_case].first_bad;
    }
    check.detail = detail.str();
    checks.push_back(std::move(check));
}

std::vector<float> random_floats(std::mt19937& rng, std::size_t n, float lo, float hi) {
    std::uniform_real_distribution<float> dist(lo, hi);
    std::vector<float> v(n);
    for (float& x : v) {
        x = dist(rng);
    }
    return v;
}

std::vector<float> gemm_bound(const std::vector<float>& a, const std::vector<float>& b,
                              std::size_t m, std::size_t n, std::size_t k) {
    const double unit = std::ldexp(1.0, -24);
    std::vector<float> bound(m * n);
    for (std::size_t i = 0; i < m; ++i) {
        for (std::size_t j = 0; j < n; ++j) {
            double s = 0.0;
            for (std::size_t l = 0; l < k; ++l) {
                s += std::fabs(static_cast<double>(a[i * k + l]) *
                               static_cast<double>(b[l * n + j]));
            }
            bound[i * n + j] =
                static_cast<float>(2.0 * static_cast<double>(k + 2) * unit * s + 1e-30);
        }
    }
    return bound;
}

}  // namespace ulie::testkit
