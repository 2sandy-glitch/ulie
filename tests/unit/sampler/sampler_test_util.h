// SPDX-License-Identifier: Apache-2.0
// sampler_test_util.h: helpers for the sampler tests: the chi-square p-value, softmax in double,
// a UTF-8 validity check.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <span>
#include <string_view>
#include <vector>

namespace ulie::sampler::testing {

// Regularised upper incomplete gamma Q(a, x): a series for x < a + 1, else Lentz's continued
// fraction (Numerical Recipes, section 6.2).
inline double gamma_q(double a, double x) {
    if (x <= 0.0) {
        return 1.0;
    }
    const double log_prefix = (a * std::log(x)) - x - std::lgamma(a);
    if (x < a + 1.0) {
        double term = 1.0 / a;
        double sum = term;
        for (int n = 1; n < 1000; ++n) {
            term *= x / (a + n);
            sum += term;
            if (std::fabs(term) < std::fabs(sum) * 1e-15) {
                break;
            }
        }
        return 1.0 - (sum * std::exp(log_prefix));
    }
    constexpr double kTiny =
        std::numeric_limits<double>::min() / std::numeric_limits<double>::epsilon();
    double b = x + 1.0 - a;
    double c = 1.0 / kTiny;
    double d = 1.0 / b;
    double h = d;
    for (int i = 1; i < 1000; ++i) {
        const double an = -i * (i - a);
        b += 2.0;
        d = (an * d) + b;
        d = std::fabs(d) < kTiny ? kTiny : d;
        c = b + (an / c);
        c = std::fabs(c) < kTiny ? kTiny : c;
        d = 1.0 / d;
        const double delta = d * c;
        h *= delta;
        if (std::fabs(delta - 1.0) < 1e-15) {
            break;
        }
    }
    return std::exp(log_prefix) * h;
}

// p-value of Pearson's chi-square test of `observed` counts against `expected` probabilities.
// Categories with zero expected probability must have zero counts (else p = 0).
inline double chi_square_p(std::span<const std::size_t> observed,
                           std::span<const double> expected) {
    std::size_t n = 0;
    for (const std::size_t o : observed) {
        n += o;
    }
    double chi2 = 0.0;
    int categories = 0;
    for (std::size_t i = 0; i < observed.size(); ++i) {
        const double e = expected[i] * static_cast<double>(n);
        if (e == 0.0) {
            if (observed[i] != 0) {
                return 0.0;
            }
            continue;
        }
        const double diff = static_cast<double>(observed[i]) - e;
        chi2 += diff * diff / e;
        ++categories;
    }
    return gamma_q((categories - 1) / 2.0, chi2 / 2.0);
}

// softmax(logits / temperature) in double, with masked-out entries (keep[i] == false) at 0.
inline std::vector<double> softmax(std::span<const float> logits, double temperature,
                                   const std::vector<bool>& keep) {
    double top = -std::numeric_limits<double>::infinity();
    for (std::size_t i = 0; i < logits.size(); ++i) {
        if (keep[i]) {
            top = std::max(top, static_cast<double>(logits[i]) / temperature);
        }
    }
    std::vector<double> p(logits.size(), 0.0);
    double total = 0.0;
    for (std::size_t i = 0; i < logits.size(); ++i) {
        if (keep[i]) {
            p[i] = std::exp((static_cast<double>(logits[i]) / temperature) - top);
            total += p[i];
        }
    }
    for (double& v : p) {
        v /= total;
    }
    return p;
}

// True when `s` is well-formed UTF-8 (no split or stray bytes).
inline bool valid_utf8(std::string_view s) {
    std::size_t i = 0;
    while (i < s.size()) {
        const auto c = static_cast<unsigned char>(s[i]);
        std::size_t len = 0;
        if (c < 0x80U) {
            len = 1;
        } else if ((c & 0xE0U) == 0xC0U) {
            len = 2;
        } else if ((c & 0xF0U) == 0xE0U) {
            len = 3;
        } else if ((c & 0xF8U) == 0xF0U) {
            len = 4;
        } else {
            return false;
        }
        if (i + len > s.size()) {
            return false;
        }
        for (std::size_t k = 1; k < len; ++k) {
            if ((static_cast<unsigned char>(s[i + k]) & 0xC0U) != 0x80U) {
                return false;
            }
        }
        i += len;
    }
    return true;
}

}  // namespace ulie::sampler::testing
