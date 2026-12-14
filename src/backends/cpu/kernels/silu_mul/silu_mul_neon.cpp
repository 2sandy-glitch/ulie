// SPDX-License-Identifier: Apache-2.0
// silu_mul_neon.cpp: SwiGLU, NEON, with neon_exp. The tail is copied into a 4-lane buffer so it
// runs the same vector maths as the body.

#include "backends/cpu/simd/simd_target.h"

#if ULIE_CPU_NEON
#include <algorithm>
#include <cstddef>

#include <arm_neon.h>

#include "backends/cpu/kernel_variants.h"
#include "backends/cpu/simd/simd_math_neon.h"

namespace ulie::cpu::detail {

// Intrinsics are the point of this file: it is one SIMD variant behind run-time dispatch.
// NOLINTBEGIN(portability-simd-intrinsics)

namespace {

inline float32x4_t silu_mul4(float32x4_t g, float32x4_t u) noexcept {
    const float32x4_t e = neon_exp(vnegq_f32(g));
    return vmulq_f32(vdivq_f32(g, vaddq_f32(vdupq_n_f32(1.0F), e)), u);
}

}  // namespace

void silu_mul_neon(const float* gate, const float* up, float* out, size_t n) {
    size_t i = 0;
    for (; i + kNeonWidth <= n; i += kNeonWidth) {
        vst1q_f32(out + i, silu_mul4(vld1q_f32(gate + i), vld1q_f32(up + i)));
    }
    if (i < n) {
        const size_t rem = n - i;
        float g[kNeonWidth] = {};
        float u[kNeonWidth] = {};
        float o[kNeonWidth] = {};
        std::copy(gate + i, gate + n, g);
        std::copy(up + i, up + n, u);
        vst1q_f32(o, silu_mul4(vld1q_f32(g), vld1q_f32(u)));
        std::copy(o, o + rem, out + i);
    }
}

// NOLINTEND(portability-simd-intrinsics)

}  // namespace ulie::cpu::detail
#endif  // ULIE_CPU_NEON
