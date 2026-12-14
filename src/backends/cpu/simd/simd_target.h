// SPDX-License-Identifier: Apache-2.0
// backends/cpu/simd/simd_target.h: which SIMD kernels this build compiles, and the target
// attributes.
#pragma once

// One binary runs on any CPU of its architecture (D23): the whole build targets the base ISA,
// and each x86 SIMD kernel function asks the compiler for wider instructions with a
// target attribute. Those functions run only after detect_cpu_features() said the CPU has them.
//
// ULIE_CPU_X86_SIMD  AVX2 and AVX-512 kernels are built (x86 with GCC or Clang).
// ULIE_CPU_NEON      NEON kernels are built (arm64; NEON is part of its base ISA).
// MSVC: no x86 SIMD kernels yet, the scalar kernels run (TODO: separate translation units built
// with /arch:AVX2 and /arch:AVX512 once a Windows machine can test them).

// NOLINTBEGIN(cppcoreguidelines-macro-usage)
#if (defined(__x86_64__) || defined(__i386__)) && (defined(__GNUC__) || defined(__clang__))
#define ULIE_CPU_X86_SIMD 1
#define ULIE_TARGET_AVX2 __attribute__((target("avx,avx2,fma")))
#define ULIE_TARGET_AVX512 __attribute__((target("avx,avx2,fma,avx512f")))
#else
#define ULIE_CPU_X86_SIMD 0
#endif

#if defined(__aarch64__) || defined(_M_ARM64)
#define ULIE_CPU_NEON 1
#else
#define ULIE_CPU_NEON 0
#endif
// NOLINTEND(cppcoreguidelines-macro-usage)
