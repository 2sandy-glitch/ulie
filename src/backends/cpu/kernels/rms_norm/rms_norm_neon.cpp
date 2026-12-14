// SPDX-License-Identifier: Apache-2.0
// rms_norm_neon.cpp: RMSNorm, NEON (4 lanes, scalar tail).

#include "backends/cpu/simd/simd_target.h"

#if ULIE_CPU_NEON
#include <cmath>
#include <cstddef>

#include <arm_neon.h>

#include "backends/cpu/kernel_variants.h"
#include "backends/cpu/simd/simd_math_neon.h"

namespace ulie::cpu::detail {

// Intrinsics are the point of this file: it is one SIMD variant behind run-time dispatch.
// NOLINTBEGIN(portability-simd-intrinsics)

void rms_norm_neon(const float* x, const float* w, float* y, size_t rows, size_t n, float eps) {
    for (size_t r = 0; r < rows; ++r) {
        const float* xr = x + r * n;
        float* yr = y + r * n;
        float32x4_t acc = vdupq_n_f32(0.0F);
        size_t i = 0;
        for (; i + kNeonWidth <= n; i += kNeonWidth) {
            const float32x4_t v = vld1q_f32(xr + i);
            acc = vfmaq_f32(acc, v, v);
        }
        float sum_sq = vaddvq_f32(acc);
        for (size_t j = i; j < n; ++j) {
            sum_sq += xr[j] * xr[j];
        }
        const float inv = 1.0F / std::sqrt(sum_sq / static_cast<float>(n) + eps);
        const float32x4_t inv_rms = vdupq_n_f32(inv);
        i = 0;
        for (; i + kNeonWidth <= n; i += kNeonWidth) {
            vst1q_f32(yr + i, vmulq_f32(vmulq_f32(vld1q_f32(xr + i), inv_rms), vld1q_f32(w + i)));
        }
        for (; i < n; ++i) {
            yr[i] = (xr[i] * inv) * w[i];
        }
    }
}

// NOLINTEND(portability-simd-intrinsics)

}  // namespace ulie::cpu::detail
#endif  // ULIE_CPU_NEON
