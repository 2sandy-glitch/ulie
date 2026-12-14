// SPDX-License-Identifier: Apache-2.0
// add_avx2.cpp: residual add, AVX2 (8 lanes; the tail uses masked loads and stores).

#include "backends/cpu/simd/simd_target.h"

#if ULIE_CPU_X86_SIMD
#include <cstddef>

#include <immintrin.h>

#include "backends/cpu/kernel_variants.h"
#include "backends/cpu/simd/simd_math_avx2.h"

namespace ulie::cpu::detail {

// Intrinsics are the point of this file: it is one SIMD variant behind run-time dispatch.
// NOLINTBEGIN(portability-simd-intrinsics)

ULIE_TARGET_AVX2 void add_avx2(const float* a, const float* b, float* out, size_t n) {
    size_t i = 0;
    for (; i + kAvx2Width <= n; i += kAvx2Width) {
        _mm256_storeu_ps(out + i, _mm256_add_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i)));
    }
    if (i < n) {
        const __m256i m = avx2_tail_mask(n - i);
        _mm256_maskstore_ps(
            out + i, m, _mm256_add_ps(_mm256_maskload_ps(a + i, m), _mm256_maskload_ps(b + i, m)));
    }
}

// NOLINTEND(portability-simd-intrinsics)

}  // namespace ulie::cpu::detail
#endif  // ULIE_CPU_X86_SIMD
