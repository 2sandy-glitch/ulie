// SPDX-License-Identifier: Apache-2.0
// simd_level.cpp: names and parsers for SimdLevel, and SimdSet::to_string.

#include "simd_level.h"

#include <optional>
#include <string>
#include <string_view>

#include "ulie/status.h"

namespace ulie::ops {

namespace {

constexpr SimdLevel kAllLevels[] = {SimdLevel::kScalar, SimdLevel::kAvx2, SimdLevel::kAvx512,
                                    SimdLevel::kNeon};

}  // namespace

std::string_view simd_level_name(SimdLevel level) noexcept {
    switch (level) {
        case SimdLevel::kScalar:
            return "scalar";
        case SimdLevel::kAvx2:
            return "avx2";
        case SimdLevel::kAvx512:
            return "avx512";
        case SimdLevel::kNeon:
            return "neon";
    }
    return "unknown";
}

Result<SimdLevel> parse_simd_level(std::string_view text) {
    for (const SimdLevel level : kAllLevels) {
        if (text == simd_level_name(level)) {
            return level;
        }
    }
    return Status::parse_error("unknown SIMD level \"" + std::string(text) +
                               "\"; expected one of scalar, avx2, avx512, neon");
}

Result<std::optional<SimdLevel>> parse_simd_request(std::string_view text) {
    if (text.empty() || text == "auto") {
        return std::optional<SimdLevel>();
    }
    ULIE_ASSIGN_OR_RETURN(const SimdLevel level, parse_simd_level(text));
    return std::optional<SimdLevel>(level);
}

std::string SimdSet::to_string() const {
    std::string out;
    for (const SimdLevel level : kAllLevels) {
        if (has(level)) {
            if (!out.empty()) {
                out += ',';
            }
            out += simd_level_name(level);
        }
    }
    return out;
}

}  // namespace ulie::ops
