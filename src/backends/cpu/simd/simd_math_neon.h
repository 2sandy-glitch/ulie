// SPDX-License-Identifier: Apache-2.0
// backends/cpu/simd/simd_math_neon.h: NEON helpers (exp) for arm64. Private.
#pragma once

#include "backends/cpu/simd/simd_exp_constants.h"
#include "backends/cpu/simd/simd_target.h"

#if ULIE_CPU_NEON
#include <cstddef>
#include <numbers>

#include <arm_neon.h>

namespace ulie::cpu::detail {

// Intrinsics are the point of this file: it is one SIMD variant behind run-time dispatch.
// NOLINTBEGIN(portability-simd-intrinsics)

inline constexpr size_t kNeonWidth = 4;

// exp(x) per lane; same method, constants and limits as avx2_exp (simd_math_avx2.h).
// vmaxq/vminq return NaN when either input is NaN, so NaN stays NaN.
inline float32x4_t neon_exp(float32x4_t x) noexcept {
    const float32x4_t lo = vdupq_n_f32(kExpLo);
    const uint32x4_t underflow = vcltq_f32(x, lo);
    x = vminq_f32(vdupq_n_f32(kExpHi), vmaxq_f32(lo, x));
    const float32x4_t fx =
        vrndmq_f32(vfmaq_f32(vdupq_n_f32(0.5F), x, vdupq_n_f32(std::numbers::log2e_v<float>)));
    x = vfmsq_f32(x, fx, vdupq_n_f32(kLn2Hi));
    x = vfmsq_f32(x, fx, vdupq_n_f32(kLn2Lo));
    float32x4_t y = vdupq_n_f32(kExpP0);
    y = vfmaq_f32(vdupq_n_f32(kExpP1), y, x);
    y = vfmaq_f32(vdupq_n_f32(kExpP2), y, x);
    y = vfmaq_f32(vdupq_n_f32(kExpP3), y, x);
    y = vfmaq_f32(vdupq_n_f32(kExpP4), y, x);
    y = vfmaq_f32(vdupq_n_f32(kExpP5), y, x);
    y = vfmaq_f32(x, y, vmulq_f32(x, x));
    y = vaddq_f32(y, vdupq_n_f32(1.0F));
    const int32x4_t n = vshlq_n_s32(vaddq_s32(vcvtq_s32_f32(fx), vdupq_n_s32(127)), 23);
    y = vmulq_f32(y, vreinterpretq_f32_s32(n));
    return vbslq_f32(underflow, vdupq_n_f32(0.0F), y);
}

// NOLINTEND(portability-simd-intrinsics)

}  // namespace ulie::cpu::detail

#endif  // ULIE_CPU_NEON
