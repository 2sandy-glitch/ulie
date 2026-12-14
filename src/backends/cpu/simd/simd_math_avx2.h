// SPDX-License-Identifier: Apache-2.0
// backends/cpu/simd/simd_math_avx2.h: AVX2 + FMA helpers (exp, reductions, tail masks). Private.
#pragma once

#include "backends/cpu/simd/simd_exp_constants.h"
#include "backends/cpu/simd/simd_target.h"

#if ULIE_CPU_X86_SIMD
#include <cstddef>
#include <cstdint>
#include <numbers>

#include <immintrin.h>

namespace ulie::cpu::detail {

// Intrinsics are the point of this file: it is one SIMD variant behind run-time dispatch.
// NOLINTBEGIN(portability-simd-intrinsics)

inline constexpr size_t kAvx2Width = 8;

// Lane mask for the first `rem` (< 8) lanes, for _mm256_maskload_ps / _mm256_maskstore_ps, which
// never touch memory in masked-off lanes. That lets a tail run through the same vector code.
ULIE_TARGET_AVX2 inline __m256i avx2_tail_mask(size_t rem) noexcept {
    const __m256i lanes = _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7);
    return _mm256_cmpgt_epi32(_mm256_set1_epi32(static_cast<int32_t>(rem)), lanes);
}

ULIE_TARGET_AVX2 inline float avx2_hsum(__m256 v) noexcept {
    __m128 s = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
    s = _mm_add_ps(s, _mm_movehl_ps(s, s));
    s = _mm_add_ss(s, _mm_movehdup_ps(s));
    return _mm_cvtss_f32(s);
}

ULIE_TARGET_AVX2 inline float avx2_hmax(__m256 v) noexcept {
    __m128 s = _mm_max_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
    s = _mm_max_ps(s, _mm_movehl_ps(s, s));
    s = _mm_max_ss(s, _mm_movehdup_ps(s));
    return _mm_cvtss_f32(s);
}

// exp(x) per lane. Cephes expf method as in avx_mathfun (J. Pommier, zlib licence; credited in
// docs/design/modules/backend-cpu.md): x = n ln2 + r, exp(r) by a degree-5 polynomial, times 2^n
// built in the exponent bits. Measured on the laptop: largest relative error 8.2e-8 against a
// double exp over [-87, 88] in steps of 1e-4. Inputs above 88 are clamped to 88; inputs below
// ln(FLT_MIN) = -87.34 give 0 (std::exp gives a subnormal there); NaN stays NaN.
ULIE_TARGET_AVX2 inline __m256 avx2_exp(__m256 x) noexcept {
    const __m256 lo = _mm256_set1_ps(kExpLo);
    const __m256 underflow = _mm256_cmp_ps(x, lo, _CMP_LT_OQ);
    // max/min return the second operand when one is NaN, so this order keeps NaN.
    x = _mm256_min_ps(_mm256_set1_ps(kExpHi), _mm256_max_ps(lo, x));
    const __m256 fx = _mm256_floor_ps(
        _mm256_fmadd_ps(x, _mm256_set1_ps(std::numbers::log2e_v<float>), _mm256_set1_ps(0.5F)));
    x = _mm256_fnmadd_ps(fx, _mm256_set1_ps(kLn2Hi), x);
    x = _mm256_fnmadd_ps(fx, _mm256_set1_ps(kLn2Lo), x);
    __m256 y = _mm256_set1_ps(kExpP0);
    y = _mm256_fmadd_ps(y, x, _mm256_set1_ps(kExpP1));
    y = _mm256_fmadd_ps(y, x, _mm256_set1_ps(kExpP2));
    y = _mm256_fmadd_ps(y, x, _mm256_set1_ps(kExpP3));
    y = _mm256_fmadd_ps(y, x, _mm256_set1_ps(kExpP4));
    y = _mm256_fmadd_ps(y, x, _mm256_set1_ps(kExpP5));
    y = _mm256_fmadd_ps(y, _mm256_mul_ps(x, x), x);
    y = _mm256_add_ps(y, _mm256_set1_ps(1.0F));
    // fx is in [-126, 127] here, so the biased exponent is a normal one.
    const __m256i n =
        _mm256_slli_epi32(_mm256_add_epi32(_mm256_cvttps_epi32(fx), _mm256_set1_epi32(127)), 23);
    y = _mm256_mul_ps(y, _mm256_castsi256_ps(n));
    return _mm256_andnot_ps(underflow, y);
}

// NOLINTEND(portability-simd-intrinsics)

}  // namespace ulie::cpu::detail

#endif  // ULIE_CPU_X86_SIMD
