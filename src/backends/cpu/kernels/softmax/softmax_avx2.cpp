// SPDX-License-Identifier: Apache-2.0
// softmax_avx2.cpp: stable softmax of one row, AVX2 + FMA: a max pass, an exp-and-sum pass with
// avx2_exp, a scale pass. Masked-off tail lanes are kept out of the max and the sum.

#include "backends/cpu/simd/simd_target.h"

#if ULIE_CPU_X86_SIMD
#include <algorithm>
#include <cstddef>
#include <limits>

#include <immintrin.h>

#include "backends/cpu/kernel_variants.h"
#include "backends/cpu/simd/simd_math_avx2.h"

namespace ulie::cpu::detail {

// Intrinsics are the point of this file: it is one SIMD variant behind run-time dispatch.
// NOLINTBEGIN(portability-simd-intrinsics)

ULIE_TARGET_AVX2 void softmax_avx2(float* x, size_t n, size_t valid, const float* mask) {
    if (mask != nullptr) {
        add_avx2(x, mask, x, valid);
    }
    constexpr float kNegInf = -std::numeric_limits<float>::infinity();
    const __m256 neg_inf = _mm256_set1_ps(kNegInf);
    __m256 vmax = neg_inf;
    size_t i = 0;
    for (; i + kAvx2Width <= valid; i += kAvx2Width) {
        vmax = _mm256_max_ps(vmax, _mm256_loadu_ps(x + i));
    }
    if (i < valid) {
        const __m256i m = avx2_tail_mask(valid - i);
        const __m256 v =
            _mm256_blendv_ps(neg_inf, _mm256_maskload_ps(x + i, m), _mm256_castsi256_ps(m));
        vmax = _mm256_max_ps(vmax, v);
    }
    const float max_value = avx2_hmax(vmax);
    if (valid == 0 || max_value == kNegInf) {
        std::fill(x, x + n, 0.0F);
        return;
    }
    const __m256 vm = _mm256_set1_ps(max_value);
    __m256 vsum = _mm256_setzero_ps();
    i = 0;
    for (; i + kAvx2Width <= valid; i += kAvx2Width) {
        const __m256 e = avx2_exp(_mm256_sub_ps(_mm256_loadu_ps(x + i), vm));
        _mm256_storeu_ps(x + i, e);
        vsum = _mm256_add_ps(vsum, e);
    }
    if (i < valid) {
        const __m256i m = avx2_tail_mask(valid - i);
        __m256 e = avx2_exp(_mm256_sub_ps(_mm256_maskload_ps(x + i, m), vm));
        e = _mm256_and_ps(e, _mm256_castsi256_ps(m));
        _mm256_maskstore_ps(x + i, m, e);
        vsum = _mm256_add_ps(vsum, e);
    }
    const __m256 inv_sum = _mm256_set1_ps(1.0F / avx2_hsum(vsum));
    i = 0;
    for (; i + kAvx2Width <= valid; i += kAvx2Width) {
        _mm256_storeu_ps(x + i, _mm256_mul_ps(_mm256_loadu_ps(x + i), inv_sum));
    }
    if (i < valid) {
        const __m256i m = avx2_tail_mask(valid - i);
        _mm256_maskstore_ps(x + i, m, _mm256_mul_ps(_mm256_maskload_ps(x + i, m), inv_sum));
    }
    std::fill(x + valid, x + n, 0.0F);
}

// NOLINTEND(portability-simd-intrinsics)

}  // namespace ulie::cpu::detail
#endif  // ULIE_CPU_X86_SIMD
