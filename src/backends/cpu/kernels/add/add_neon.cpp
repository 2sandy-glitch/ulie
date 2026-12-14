// SPDX-License-Identifier: Apache-2.0
// add_neon.cpp: residual add, NEON (4 lanes; scalar tail, which is exact for an add).

#include "backends/cpu/simd/simd_target.h"

#if ULIE_CPU_NEON
#include <cstddef>

#include <arm_neon.h>

#include "backends/cpu/kernel_variants.h"
#include "backends/cpu/simd/simd_math_neon.h"

namespace ulie::cpu::detail {

// Intrinsics are the point of this file: it is one SIMD variant behind run-time dispatch.
// NOLINTBEGIN(portability-simd-intrinsics)

void add_neon(const float* a, const float* b, float* out, size_t n) {
    size_t i = 0;
    for (; i + kNeonWidth <= n; i += kNeonWidth) {
        vst1q_f32(out + i, vaddq_f32(vld1q_f32(a + i), vld1q_f32(b + i)));
    }
    for (; i < n; ++i) {
        out[i] = a[i] + b[i];
    }
}

// NOLINTEND(portability-simd-intrinsics)

}  // namespace ulie::cpu::detail
#endif  // ULIE_CPU_NEON
