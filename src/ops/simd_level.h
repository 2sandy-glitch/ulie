// SPDX-License-Identifier: Apache-2.0
// ops/simd_level.h: SimdLevel (scalar, avx2, avx512, neon) and SimdSet, the levels a CPU can run.
#pragma once

#include <cstdint>
#include <optional>
#include <string>
#include <string_view>

#include "ulie/status.h"

namespace ulie::ops {

// The CPU instruction-set level a kernel variant needs. Part of the device capability record
// (docs/design/README.md section 4.2). kAvx2 means AVX2 plus FMA; kAvx512 means AVX-512F (and
// AVX2 plus FMA, which every AVX-512 CPU has).
enum class SimdLevel : uint8_t {
    kScalar = 0,  // plain C++; runs on every CPU
    kAvx2 = 1,
    kAvx512 = 2,
    kNeon = 3,
};

// "scalar", "avx2", "avx512", "neon"; "unknown" for other values.
std::string_view simd_level_name(SimdLevel level) noexcept;

// Exact lower-case names above; anything else is a kParseError.
Result<SimdLevel> parse_simd_level(std::string_view text);

// A request for one SIMD level, as ULIE_CPU_SIMD spells it: "" or "auto" is no request
// (nullopt); a level name forces that level. Anything else is a kParseError.
Result<std::optional<SimdLevel>> parse_simd_request(std::string_view text);

// The set of levels a CPU can run. kScalar is always in it.
class SimdSet {
public:
    constexpr SimdSet() noexcept = default;

    constexpr void add(SimdLevel level) noexcept { bits_ |= bit(level); }

    [[nodiscard]] constexpr bool has(SimdLevel level) const noexcept {
        return (bits_ & bit(level)) != 0;
    }

    // "scalar,avx2" style list, in enum order.
    [[nodiscard]] std::string to_string() const;

private:
    static constexpr uint8_t bit(SimdLevel level) noexcept {
        return static_cast<uint8_t>(1U << static_cast<unsigned>(level));
    }

    uint8_t bits_ = bit(SimdLevel::kScalar);
};

}  // namespace ulie::ops
