// SPDX-License-Identifier: Apache-2.0
// dot_axpy_neon.cpp: dot and axpy, NEON (4 lanes, scalar tail).

#include "backends/cpu/simd/simd_target.h"

#if ULIE_CPU_NEON
#include <cstddef>

#include <arm_neon.h>

#include "backends/cpu/kernel_variants.h"
#include "backends/cpu/simd/simd_math_neon.h"

namespace ulie::cpu::detail {

// Intrinsics are the point of this file: it is one SIMD variant behind run-time dispatch.
// NOLINTBEGIN(portability-simd-intrinsics)

float dot_neon(const float* a, const float* b, size_t n) {
    float32x4_t acc = vdupq_n_f32(0.0F);
    size_t i = 0;
    for (; i + kNeonWidth <= n; i += kNeonWidth) {
        acc = vfmaq_f32(acc, vld1q_f32(a + i), vld1q_f32(b + i));
    }
    float sum = vaddvq_f32(acc);
    for (; i < n; ++i) {
        sum += a[i] * b[i];
    }
    return sum;
}

void axpy_neon(float alpha, const float* x, float* y, size_t n) {
    const float32x4_t va = vdupq_n_f32(alpha);
    size_t i = 0;
    for (; i + kNeonWidth <= n; i += kNeonWidth) {
        vst1q_f32(y + i, vfmaq_f32(vld1q_f32(y + i), va, vld1q_f32(x + i)));
    }
    for (; i < n; ++i) {
        y[i] += alpha * x[i];
    }
}

// NOLINTEND(portability-simd-intrinsics)

}  // namespace ulie::cpu::detail
#endif  // ULIE_CPU_NEON
