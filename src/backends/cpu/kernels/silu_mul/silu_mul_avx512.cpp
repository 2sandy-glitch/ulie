// SPDX-License-Identifier: Apache-2.0
// silu_mul_avx512.cpp: SwiGLU, AVX-512F, with avx512_exp and a masked tail.

#include "backends/cpu/simd/simd_target.h"

#if ULIE_CPU_X86_SIMD
#include <cstddef>

#include <immintrin.h>

#include "backends/cpu/kernel_variants.h"
#include "backends/cpu/simd/simd_math_avx512.h"

namespace ulie::cpu::detail {

// Intrinsics are the point of this file: it is one SIMD variant behind run-time dispatch.
// NOLINTBEGIN(portability-simd-intrinsics)

namespace {

ULIE_TARGET_AVX512 inline __m512 silu_mul16(__m512 g, __m512 u) noexcept {
    const __m512 e = avx512_exp(_mm512_sub_ps(_mm512_setzero_ps(), g));
    return _mm512_mul_ps(_mm512_div_ps(g, _mm512_add_ps(_mm512_set1_ps(1.0F), e)), u);
}

}  // namespace

ULIE_TARGET_AVX512 void silu_mul_avx512(const float* gate, const float* up, float* out, size_t n) {
    size_t i = 0;
    for (; i + kAvx512Width <= n; i += kAvx512Width) {
        _mm512_storeu_ps(out + i, silu_mul16(_mm512_loadu_ps(gate + i), _mm512_loadu_ps(up + i)));
    }
    if (i < n) {
        const __mmask16 m = avx512_tail_mask(n - i);
        _mm512_mask_storeu_ps(
            out + i, m,
            silu_mul16(_mm512_maskz_loadu_ps(m, gate + i), _mm512_maskz_loadu_ps(m, up + i)));
    }
}

// NOLINTEND(portability-simd-intrinsics)

}  // namespace ulie::cpu::detail
#endif  // ULIE_CPU_X86_SIMD
