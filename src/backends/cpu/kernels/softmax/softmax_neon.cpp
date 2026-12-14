// SPDX-License-Identifier: Apache-2.0
// softmax_neon.cpp: stable softmax of one row, NEON. The exp tail is padded with -inf lanes
// (exp gives 0 there), so it runs the same vector maths as the body.

#include "backends/cpu/simd/simd_target.h"

#if ULIE_CPU_NEON
#include <algorithm>
#include <cstddef>
#include <limits>

#include <arm_neon.h>

#include "backends/cpu/kernel_variants.h"
#include "backends/cpu/simd/simd_math_neon.h"

namespace ulie::cpu::detail {

// Intrinsics are the point of this file: it is one SIMD variant behind run-time dispatch.
// NOLINTBEGIN(portability-simd-intrinsics)

void softmax_neon(float* x, size_t n, size_t valid, const float* mask) {
    if (mask != nullptr) {
        add_neon(x, mask, x, valid);
    }
    constexpr float kNegInf = -std::numeric_limits<float>::infinity();
    float32x4_t vmax = vdupq_n_f32(kNegInf);
    size_t i = 0;
    for (; i + kNeonWidth <= valid; i += kNeonWidth) {
        vmax = vmaxq_f32(vmax, vld1q_f32(x + i));
    }
    float max_value = vmaxvq_f32(vmax);
    for (size_t j = i; j < valid; ++j) {
        max_value = std::max(max_value, x[j]);
    }
    if (valid == 0 || max_value == kNegInf) {
        std::fill(x, x + n, 0.0F);
        return;
    }
    const float32x4_t vm = vdupq_n_f32(max_value);
    float32x4_t vsum = vdupq_n_f32(0.0F);
    i = 0;
    for (; i + kNeonWidth <= valid; i += kNeonWidth) {
        const float32x4_t e = neon_exp(vsubq_f32(vld1q_f32(x + i), vm));
        vst1q_f32(x + i, e);
        vsum = vaddq_f32(vsum, e);
    }
    if (i < valid) {
        float tail[kNeonWidth] = {kNegInf, kNegInf, kNegInf, kNegInf};
        std::copy(x + i, x + valid, tail);
        const float32x4_t e = neon_exp(vsubq_f32(vld1q_f32(tail), vm));
        vst1q_f32(tail, e);
        std::copy(tail, tail + (valid - i), x + i);
        vsum = vaddq_f32(vsum, e);
    }
    const float inv = 1.0F / vaddvq_f32(vsum);
    const float32x4_t inv_sum = vdupq_n_f32(inv);
    i = 0;
    for (; i + kNeonWidth <= valid; i += kNeonWidth) {
        vst1q_f32(x + i, vmulq_f32(vld1q_f32(x + i), inv_sum));
    }
    for (; i < valid; ++i) {
        x[i] *= inv;
    }
    std::fill(x + valid, x + n, 0.0F);
}

// NOLINTEND(portability-simd-intrinsics)

}  // namespace ulie::cpu::detail
#endif  // ULIE_CPU_NEON
