// SPDX-License-Identifier: Apache-2.0
// rms_norm_avx512.cpp: RMSNorm, AVX-512F. Same passes as the AVX2 variant, 16 lanes, masked tail.

#include "backends/cpu/simd/simd_target.h"

#if ULIE_CPU_X86_SIMD
#include <cmath>
#include <cstddef>

#include <immintrin.h>

#include "backends/cpu/kernel_variants.h"
#include "backends/cpu/simd/simd_math_avx512.h"

namespace ulie::cpu::detail {

// Intrinsics are the point of this file: it is one SIMD variant behind run-time dispatch.
// NOLINTBEGIN(portability-simd-intrinsics)

ULIE_TARGET_AVX512 void rms_norm_avx512(const float* x, const float* w, float* y, size_t rows,
                                        size_t n, float eps) {
    for (size_t r = 0; r < rows; ++r) {
        const float* xr = x + (r * n);
        float* yr = y + (r * n);
        __m512 acc = _mm512_setzero_ps();
        size_t i = 0;
        for (; i + kAvx512Width <= n; i += kAvx512Width) {
            const __m512 v = _mm512_loadu_ps(xr + i);
            acc = _mm512_fmadd_ps(v, v, acc);
        }
        if (i < n) {
            const __m512 v = _mm512_maskz_loadu_ps(avx512_tail_mask(n - i), xr + i);
            acc = _mm512_fmadd_ps(v, v, acc);
        }
        const float mean = _mm512_reduce_add_ps(acc) / static_cast<float>(n);
        const __m512 inv_rms = _mm512_set1_ps(1.0F / std::sqrt(mean + eps));
        i = 0;
        for (; i + kAvx512Width <= n; i += kAvx512Width) {
            const __m512 v = _mm512_mul_ps(_mm512_loadu_ps(xr + i), inv_rms);
            _mm512_storeu_ps(yr + i, _mm512_mul_ps(v, _mm512_loadu_ps(w + i)));
        }
        if (i < n) {
            const __mmask16 m = avx512_tail_mask(n - i);
            const __m512 v = _mm512_mul_ps(_mm512_maskz_loadu_ps(m, xr + i), inv_rms);
            _mm512_mask_storeu_ps(yr + i, m, _mm512_mul_ps(v, _mm512_maskz_loadu_ps(m, w + i)));
        }
    }
}

// NOLINTEND(portability-simd-intrinsics)

}  // namespace ulie::cpu::detail
#endif  // ULIE_CPU_X86_SIMD
