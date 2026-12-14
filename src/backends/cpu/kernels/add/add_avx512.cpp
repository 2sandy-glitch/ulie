// SPDX-License-Identifier: Apache-2.0
// add_avx512.cpp: residual add, AVX-512F (16 lanes; masked tail).

#include "backends/cpu/simd/simd_target.h"

#if ULIE_CPU_X86_SIMD
#include <cstddef>

#include <immintrin.h>

#include "backends/cpu/kernel_variants.h"
#include "backends/cpu/simd/simd_math_avx512.h"

namespace ulie::cpu::detail {

// Intrinsics are the point of this file: it is one SIMD variant behind run-time dispatch.
// NOLINTBEGIN(portability-simd-intrinsics)

ULIE_TARGET_AVX512 void add_avx512(const float* a, const float* b, float* out, size_t n) {
    size_t i = 0;
    for (; i + kAvx512Width <= n; i += kAvx512Width) {
        _mm512_storeu_ps(out + i, _mm512_add_ps(_mm512_loadu_ps(a + i), _mm512_loadu_ps(b + i)));
    }
    if (i < n) {
        const __mmask16 m = avx512_tail_mask(n - i);
        _mm512_mask_storeu_ps(
            out + i, m,
            _mm512_add_ps(_mm512_maskz_loadu_ps(m, a + i), _mm512_maskz_loadu_ps(m, b + i)));
    }
}

// NOLINTEND(portability-simd-intrinsics)

}  // namespace ulie::cpu::detail
#endif  // ULIE_CPU_X86_SIMD
