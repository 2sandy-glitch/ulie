// SPDX-License-Identifier: Apache-2.0
// backends/cpu/kernel_variants.h: the SIMD variants of the hot ops (private). Callers reach them
// only through CpuKernels, after the CPU check; calling one on a CPU without its ISA is undefined.
#pragma once

#include <cstddef>

#include "backends/cpu/simd/simd_target.h"

namespace ulie::cpu::detail {

#if ULIE_CPU_X86_SIMD
void rms_norm_avx2(const float* x, const float* w, float* y, size_t rows, size_t n, float eps);
void rms_norm_avx512(const float* x, const float* w, float* y, size_t rows, size_t n, float eps);
void silu_mul_avx2(const float* gate, const float* up, float* out, size_t n);
void silu_mul_avx512(const float* gate, const float* up, float* out, size_t n);
void add_avx2(const float* a, const float* b, float* out, size_t n);
void add_avx512(const float* a, const float* b, float* out, size_t n);
void softmax_avx2(float* x, size_t n, size_t valid, const float* mask);
void softmax_avx512(float* x, size_t n, size_t valid, const float* mask);
float dot_avx2(const float* a, const float* b, size_t n);
float dot_avx512(const float* a, const float* b, size_t n);
void axpy_avx2(float alpha, const float* x, float* y, size_t n);
void axpy_avx512(float alpha, const float* x, float* y, size_t n);
#endif

#if ULIE_CPU_NEON
void rms_norm_neon(const float* x, const float* w, float* y, size_t rows, size_t n, float eps);
void silu_mul_neon(const float* gate, const float* up, float* out, size_t n);
void add_neon(const float* a, const float* b, float* out, size_t n);
void softmax_neon(float* x, size_t n, size_t valid, const float* mask);
float dot_neon(const float* a, const float* b, size_t n);
void axpy_neon(float alpha, const float* x, float* y, size_t n);
#endif

}  // namespace ulie::cpu::detail
