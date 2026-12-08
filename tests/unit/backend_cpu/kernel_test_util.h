// SPDX-License-Identifier: Apache-2.0
// kernel_test_util.h: shared helpers for the CPU kernel tests: the size grid, seeded random data,
// the tolerance check, and a dispatch table forced to one SIMD level.
#pragma once

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <ostream>
#include <random>
#include <string>
#include <vector>

#include <gtest/gtest.h>

#include "backends/cpu/cpu_features.h"
#include "backends/cpu/cpu_kernels.h"
#include "ops/simd_level.h"

namespace ulie::ops {

// GoogleTest prints parameters through PrintTo (found by ADL), so test names read ".../avx2".
inline void PrintTo(SimdLevel level, std::ostream* os) {
    *os << simd_level_name(level);
}

}  // namespace ulie::ops

namespace ulie_test {

// Sizes with odd tails around every vector width (4, 8, 16) and two model-sized rows.
inline constexpr std::array<size_t, 12> kSizes = {1, 3, 7, 8, 15, 16, 17, 63, 64, 65, 1000, 4096};

// Uniform values in [lo, hi), from a fixed seed so every run sees the same data.
inline std::vector<float> random_vector(size_t n, uint32_t seed, float lo = -1.0F,
                                        float hi = 1.0F) {
    std::mt19937 gen(seed);
    std::uniform_real_distribution<float> dist(lo, hi);
    std::vector<float> v(n);
    for (float& x : v) {
        x = dist(gen);
    }
    return v;
}

// |got - want| <= rtol * |want| + atol. Reports the first few mismatches with their index.
inline ::testing::AssertionResult all_near(const std::vector<float>& got,
                                           const std::vector<float>& want, double rtol,
                                           double atol) {
    if (got.size() != want.size()) {
        return ::testing::AssertionFailure() << "size " << got.size() << " vs " << want.size();
    }
    int bad = 0;
    ::testing::AssertionResult result = ::testing::AssertionSuccess();
    for (size_t i = 0; i < got.size(); ++i) {
        const auto g = static_cast<double>(got[i]);
        const auto w = static_cast<double>(want[i]);
        const bool ok =
            std::isnan(w) ? std::isnan(g) : std::abs(g - w) <= rtol * std::abs(w) + atol;
        if (!ok) {
            if (bad == 0) {
                result = ::testing::AssertionFailure();
            }
            if (bad < 5) {
                result << "[" << i << "] got " << g << " want " << w << " diff " << std::abs(g - w)
                       << "; ";
            }
            ++bad;
        }
    }
    if (bad > 0) {
        result << bad << " of " << got.size() << " outside rtol " << rtol << " atol " << atol;
    }
    return result;
}

// The table forced to `level`, or nullptr after GTEST_SKIP-worthy reasons are written to *why
// (this build has no kernels for the level, or this CPU cannot run it).
inline bool level_runs_here(ulie::ops::SimdLevel level, std::string* why) {
    if (!ulie::cpu::compiled_simd_levels().has(level)) {
        *why = "this build has no " + std::string(ulie::ops::simd_level_name(level)) + " kernels";
        return false;
    }
    if (!ulie::cpu::detect_cpu_features().simd_set().has(level)) {
        *why = "this CPU cannot run " + std::string(ulie::ops::simd_level_name(level));
        return false;
    }
    return true;
}

inline ulie::cpu::CpuKernels table_for(ulie::ops::SimdLevel level) {
    return ulie::cpu::select_cpu_kernels(ulie::cpu::detect_cpu_features(),
                                         ulie::ops::simd_level_name(level), nullptr);
}

inline constexpr std::array<ulie::ops::SimdLevel, 4> kAllLevels = {
    ulie::ops::SimdLevel::kScalar, ulie::ops::SimdLevel::kAvx2, ulie::ops::SimdLevel::kAvx512,
    ulie::ops::SimdLevel::kNeon};

inline std::string level_param_name(const ::testing::TestParamInfo<ulie::ops::SimdLevel>& info) {
    return std::string(ulie::ops::simd_level_name(info.param));
}

}  // namespace ulie_test
