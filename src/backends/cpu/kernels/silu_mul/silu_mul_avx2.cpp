// SPDX-License-Identifier: Apache-2.0
// silu_mul_avx2.cpp: SwiGLU, AVX2 + FMA: out = gate / (1 + exp(-gate)) * up with avx2_exp.

#include "backends/cpu/simd/simd_target.h"

#if ULIE_CPU_X86_SIMD
#include <cstddef>

#include <immintrin.h>

#include "backends/cpu/kernel_variants.h"
#include "backends/cpu/simd/simd_math_avx2.h"

namespace ulie::cpu::detail {

// Intrinsics are the point of this file: it is one SIMD variant behind run-time dispatch.
// NOLINTBEGIN(portability-simd-intrinsics)

namespace {

ULIE_TARGET_AVX2 inline __m256 silu_mul8(__m256 g, __m256 u) noexcept {
    const __m256 e = avx2_exp(_mm256_sub_ps(_mm256_setzero_ps(), g));
    return _mm256_mul_ps(_mm256_div_ps(g, _mm256_add_ps(_mm256_set1_ps(1.0F), e)), u);
}

}  // namespace

ULIE_TARGET_AVX2 void silu_mul_avx2(const float* gate, const float* up, float* out, size_t n) {
    size_t i = 0;
    for (; i + kAvx2Width <= n; i += kAvx2Width) {
        _mm256_storeu_ps(out + i, silu_mul8(_mm256_loadu_ps(gate + i), _mm256_loadu_ps(up + i)));
    }
    if (i < n) {
        const __m256i m = avx2_tail_mask(n - i);
        _mm256_maskstore_ps(
            out + i, m, silu_mul8(_mm256_maskload_ps(gate + i, m), _mm256_maskload_ps(up + i, m)));
    }
}

// NOLINTEND(portability-simd-intrinsics)

}  // namespace ulie::cpu::detail
#endif  // ULIE_CPU_X86_SIMD
