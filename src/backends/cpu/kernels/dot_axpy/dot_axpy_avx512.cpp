// SPDX-License-Identifier: Apache-2.0
// dot_axpy_avx512.cpp: dot and axpy, AVX-512F, masked tails.

#include "backends/cpu/simd/simd_target.h"

#if ULIE_CPU_X86_SIMD
#include <cstddef>

#include <immintrin.h>

#include "backends/cpu/kernel_variants.h"
#include "backends/cpu/simd/simd_math_avx512.h"

namespace ulie::cpu::detail {

// Intrinsics are the point of this file: it is one SIMD variant behind run-time dispatch.
// NOLINTBEGIN(portability-simd-intrinsics)

ULIE_TARGET_AVX512 float dot_avx512(const float* a, const float* b, size_t n) {
    __m512 acc = _mm512_setzero_ps();
    size_t i = 0;
    for (; i + kAvx512Width <= n; i += kAvx512Width) {
        acc = _mm512_fmadd_ps(_mm512_loadu_ps(a + i), _mm512_loadu_ps(b + i), acc);
    }
    if (i < n) {
        const __mmask16 m = avx512_tail_mask(n - i);
        acc =
            _mm512_fmadd_ps(_mm512_maskz_loadu_ps(m, a + i), _mm512_maskz_loadu_ps(m, b + i), acc);
    }
    return _mm512_reduce_add_ps(acc);
}

ULIE_TARGET_AVX512 void axpy_avx512(float alpha, const float* x, float* y, size_t n) {
    const __m512 va = _mm512_set1_ps(alpha);
    size_t i = 0;
    for (; i + kAvx512Width <= n; i += kAvx512Width) {
        _mm512_storeu_ps(y + i,
                         _mm512_fmadd_ps(va, _mm512_loadu_ps(x + i), _mm512_loadu_ps(y + i)));
    }
    if (i < n) {
        const __mmask16 m = avx512_tail_mask(n - i);
        _mm512_mask_storeu_ps(
            y + i, m,
            _mm512_fmadd_ps(va, _mm512_maskz_loadu_ps(m, x + i), _mm512_maskz_loadu_ps(m, y + i)));
    }
}

// NOLINTEND(portability-simd-intrinsics)

}  // namespace ulie::cpu::detail
#endif  // ULIE_CPU_X86_SIMD
