// SPDX-License-Identifier: Apache-2.0
// backends/cpu/simd/simd_math_avx512.h: AVX-512F helpers (exp, tail masks). Private.
#pragma once

#include "backends/cpu/simd/simd_exp_constants.h"
#include "backends/cpu/simd/simd_target.h"

#if ULIE_CPU_X86_SIMD
#include <cstddef>
#include <numbers>

#include <immintrin.h>

namespace ulie::cpu::detail {

// Intrinsics are the point of this file: it is one SIMD variant behind run-time dispatch.
// NOLINTBEGIN(portability-simd-intrinsics)

inline constexpr size_t kAvx512Width = 16;

// Mask of the first `rem` (< 16) lanes. Masked loads and stores never touch masked-off memory.
ULIE_TARGET_AVX512 inline __mmask16 avx512_tail_mask(size_t rem) noexcept {
    return static_cast<__mmask16>((1U << rem) - 1U);
}

// exp(x) per lane; same method, constants and limits as avx2_exp (simd_math_avx2.h).
ULIE_TARGET_AVX512 inline __m512 avx512_exp(__m512 x) noexcept {
    const __m512 lo = _mm512_set1_ps(kExpLo);
    const __mmask16 underflow = _mm512_cmp_ps_mask(x, lo, _CMP_LT_OQ);
    x = _mm512_min_ps(_mm512_set1_ps(kExpHi), _mm512_max_ps(lo, x));
    // _mm512_floor_ps, not _mm512_roundscale_ps: GCC's unoptimised roundscale macro trips
    // -Wsign-conversion inside its own (__mmask16)(-1).
    const __m512 fx = _mm512_floor_ps(
        _mm512_fmadd_ps(x, _mm512_set1_ps(std::numbers::log2e_v<float>), _mm512_set1_ps(0.5F)));
    x = _mm512_fnmadd_ps(fx, _mm512_set1_ps(kLn2Hi), x);
    x = _mm512_fnmadd_ps(fx, _mm512_set1_ps(kLn2Lo), x);
    __m512 y = _mm512_set1_ps(kExpP0);
    y = _mm512_fmadd_ps(y, x, _mm512_set1_ps(kExpP1));
    y = _mm512_fmadd_ps(y, x, _mm512_set1_ps(kExpP2));
    y = _mm512_fmadd_ps(y, x, _mm512_set1_ps(kExpP3));
    y = _mm512_fmadd_ps(y, x, _mm512_set1_ps(kExpP4));
    y = _mm512_fmadd_ps(y, x, _mm512_set1_ps(kExpP5));
    y = _mm512_fmadd_ps(y, _mm512_mul_ps(x, x), x);
    y = _mm512_add_ps(y, _mm512_set1_ps(1.0F));
    const __m512i n =
        _mm512_slli_epi32(_mm512_add_epi32(_mm512_cvttps_epi32(fx), _mm512_set1_epi32(127)), 23);
    y = _mm512_mul_ps(y, _mm512_castsi512_ps(n));
    return _mm512_maskz_mov_ps(static_cast<__mmask16>(~underflow), y);
}

// NOLINTEND(portability-simd-intrinsics)

}  // namespace ulie::cpu::detail

#endif  // ULIE_CPU_X86_SIMD
