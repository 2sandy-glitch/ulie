// SPDX-License-Identifier: Apache-2.0
// rms_norm_avx2.cpp: RMSNorm, AVX2 + FMA. One pass for the sum of squares (two accumulators),
// one pass for (x * inv_rms) * w; the tail runs through masked loads and stores.

#include "backends/cpu/simd/simd_target.h"

#if ULIE_CPU_X86_SIMD
#include <cmath>
#include <cstddef>

#include <immintrin.h>

#include "backends/cpu/kernel_variants.h"
#include "backends/cpu/simd/simd_math_avx2.h"

namespace ulie::cpu::detail {

// Intrinsics are the point of this file: it is one SIMD variant behind run-time dispatch.
// NOLINTBEGIN(portability-simd-intrinsics)

ULIE_TARGET_AVX2 void rms_norm_avx2(const float* x, const float* w, float* y, size_t rows, size_t n,
                                    float eps) {
    for (size_t r = 0; r < rows; ++r) {
        const float* xr = x + (r * n);
        float* yr = y + (r * n);
        __m256 acc0 = _mm256_setzero_ps();
        __m256 acc1 = _mm256_setzero_ps();
        size_t i = 0;
        for (; i + (2 * kAvx2Width) <= n; i += 2 * kAvx2Width) {
            const __m256 v0 = _mm256_loadu_ps(xr + i);
            const __m256 v1 = _mm256_loadu_ps(xr + i + kAvx2Width);
            acc0 = _mm256_fmadd_ps(v0, v0, acc0);
            acc1 = _mm256_fmadd_ps(v1, v1, acc1);
        }
        for (; i + kAvx2Width <= n; i += kAvx2Width) {
            const __m256 v = _mm256_loadu_ps(xr + i);
            acc0 = _mm256_fmadd_ps(v, v, acc0);
        }
        if (i < n) {
            const __m256 v = _mm256_maskload_ps(xr + i, avx2_tail_mask(n - i));
            acc1 = _mm256_fmadd_ps(v, v, acc1);
        }
        const float mean = avx2_hsum(_mm256_add_ps(acc0, acc1)) / static_cast<float>(n);
        const __m256 inv_rms = _mm256_set1_ps(1.0F / std::sqrt(mean + eps));
        i = 0;
        for (; i + kAvx2Width <= n; i += kAvx2Width) {
            const __m256 v = _mm256_mul_ps(_mm256_loadu_ps(xr + i), inv_rms);
            _mm256_storeu_ps(yr + i, _mm256_mul_ps(v, _mm256_loadu_ps(w + i)));
        }
        if (i < n) {
            const __m256i m = avx2_tail_mask(n - i);
            const __m256 v = _mm256_mul_ps(_mm256_maskload_ps(xr + i, m), inv_rms);
            _mm256_maskstore_ps(yr + i, m, _mm256_mul_ps(v, _mm256_maskload_ps(w + i, m)));
        }
    }
}

// NOLINTEND(portability-simd-intrinsics)

}  // namespace ulie::cpu::detail
#endif  // ULIE_CPU_X86_SIMD
