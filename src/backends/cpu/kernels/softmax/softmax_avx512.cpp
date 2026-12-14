// SPDX-License-Identifier: Apache-2.0
// softmax_avx512.cpp: stable softmax of one row, AVX-512F, same passes as the AVX2 variant.

#include "backends/cpu/simd/simd_target.h"

#if ULIE_CPU_X86_SIMD
#include <algorithm>
#include <cstddef>
#include <limits>

#include <immintrin.h>

#include "backends/cpu/kernel_variants.h"
#include "backends/cpu/simd/simd_math_avx512.h"

namespace ulie::cpu::detail {

// Intrinsics are the point of this file: it is one SIMD variant behind run-time dispatch.
// NOLINTBEGIN(portability-simd-intrinsics)

ULIE_TARGET_AVX512 void softmax_avx512(float* x, size_t n, size_t valid, const float* mask) {
    if (mask != nullptr) {
        add_avx512(x, mask, x, valid);
    }
    constexpr float kNegInf = -std::numeric_limits<float>::infinity();
    const __m512 neg_inf = _mm512_set1_ps(kNegInf);
    __m512 vmax = neg_inf;
    size_t i = 0;
    for (; i + kAvx512Width <= valid; i += kAvx512Width) {
        vmax = _mm512_max_ps(vmax, _mm512_loadu_ps(x + i));
    }
    if (i < valid) {
        vmax =
            _mm512_max_ps(vmax, _mm512_mask_loadu_ps(neg_inf, avx512_tail_mask(valid - i), x + i));
    }
    const float max_value = _mm512_reduce_max_ps(vmax);
    if (valid == 0 || max_value == kNegInf) {
        std::fill(x, x + n, 0.0F);
        return;
    }
    const __m512 vm = _mm512_set1_ps(max_value);
    __m512 vsum = _mm512_setzero_ps();
    i = 0;
    for (; i + kAvx512Width <= valid; i += kAvx512Width) {
        const __m512 e = avx512_exp(_mm512_sub_ps(_mm512_loadu_ps(x + i), vm));
        _mm512_storeu_ps(x + i, e);
        vsum = _mm512_add_ps(vsum, e);
    }
    if (i < valid) {
        const __mmask16 m = avx512_tail_mask(valid - i);
        const __m512 e =
            _mm512_maskz_mov_ps(m, avx512_exp(_mm512_sub_ps(_mm512_maskz_loadu_ps(m, x + i), vm)));
        _mm512_mask_storeu_ps(x + i, m, e);
        vsum = _mm512_add_ps(vsum, e);
    }
    const __m512 inv_sum = _mm512_set1_ps(1.0F / _mm512_reduce_add_ps(vsum));
    i = 0;
    for (; i + kAvx512Width <= valid; i += kAvx512Width) {
        _mm512_storeu_ps(x + i, _mm512_mul_ps(_mm512_loadu_ps(x + i), inv_sum));
    }
    if (i < valid) {
        const __mmask16 m = avx512_tail_mask(valid - i);
        _mm512_mask_storeu_ps(x + i, m, _mm512_mul_ps(_mm512_maskz_loadu_ps(m, x + i), inv_sum));
    }
    std::fill(x + valid, x + n, 0.0F);
}

// NOLINTEND(portability-simd-intrinsics)

}  // namespace ulie::cpu::detail
#endif  // ULIE_CPU_X86_SIMD
