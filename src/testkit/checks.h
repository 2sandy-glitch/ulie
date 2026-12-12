// SPDX-License-Identifier: Apache-2.0
// testkit/checks.h: one selftest check result, and the comparison every kernel check uses. The
// error bounds are the ones the unit tests use for the same kernels (cited where each is used);
// selftest runs the same rules on the user's machine with smaller grids.
#pragma once

#include <cstddef>
#include <optional>
#include <random>
#include <string>
#include <vector>

#include <nlohmann/json.hpp>

namespace ulie::testkit {

struct Check {
    std::string name;    // "kernel.rms_norm", "golden.qwen3-0.6b.ascii"
    std::string device;  // "cpu", "cuda:0"
    std::string status;  // "pass", "fail" or "skipped"
    std::string detail;  // the shapes, the worst ratio to the bound, or why it skipped or failed
    std::optional<double> max_error;  // max |got - want| over the check, when one was measured

    [[nodiscard]] nlohmann::json to_json() const;
};

// got against want, element by element, within bound[i] (NaN must meet NaN). Fills max_error and
// worst (the largest |got - want| / bound); ok is false at the first element over its bound.
struct Comparison {
    bool ok = true;
    double max_error = 0.0;
    double worst = 0.0;  // largest error / bound; 0 when every element is exact
    std::size_t first_bad = 0;
};

Comparison compare(const std::vector<float>& got, const std::vector<float>& want,
                   const std::vector<float>& bound);

// Exact (bit for bit up to the sign of zero) element comparison.
Comparison compare_exact(const std::vector<float>& got, const std::vector<float>& want);

// Adds one result to `checks` for `name` on `device` from the comparisons of its grid cases.
void add_result(std::vector<Check>& checks, const std::string& name, const std::string& device,
                const std::vector<Comparison>& cases, const std::string& shapes);

// Seeded uniform values in [lo, hi).
std::vector<float> random_floats(std::mt19937& rng, std::size_t n, float lo, float hi);

// The doubled standard bound of a length-k dot product (Higham): both sides round, so
// |err| <= 2 (k + 2) u (|alpha| sum |a||b| + |beta| |c0|), u = 2^-24. Row-major, no transposes:
// a is [m, k], b is [k, n].
std::vector<float> gemm_bound(const std::vector<float>& a, const std::vector<float>& b,
                              std::size_t m, std::size_t n, std::size_t k);

}  // namespace ulie::testkit
