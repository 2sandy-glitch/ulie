// SPDX-License-Identifier: Apache-2.0
// backends/cpu/cpu_features.h: run-time CPU feature detection (CPUID + XGETBV on x86, NEON on
// arm64).
#pragma once

#include <string>
#include <string_view>

#include "ops/simd_level.h"

namespace ulie::cpu {

// What this CPU and OS can run. Each x86 flag is true only when the CPU reports the instruction
// set AND the OS saves the register state it needs (XCR0 via XGETBV; sysctl on macOS, which turns
// AVX-512 state on lazily), so a true flag is always safe to use.
struct CpuFeatures {
    std::string_view arch = "other";  // "x86-64", "x86", "arm64" or "other"
    bool avx = false;
    bool avx2 = false;
    bool fma = false;
    bool f16c = false;
    bool avx512f = false;
    bool neon = false;  // Advanced SIMD; part of the arm64 base ISA

    // The SIMD levels a kernel may use on this CPU: kAvx2 needs avx + avx2 + fma, kAvx512 needs
    // that plus avx512f, kNeon needs neon. kScalar is always in the set.
    [[nodiscard]] ops::SimdSet simd_set() const noexcept;

    // The flags that are true, comma separated ("avx,avx2,fma,f16c"); "none" when none is.
    [[nodiscard]] std::string to_string() const;
};

// Reads the features of the CPU this process runs on. Never fails: anything it cannot read is
// reported as absent, so the scalar kernels are used.
CpuFeatures detect_cpu_features() noexcept;

// The SIMD levels this binary has kernels for (depends on the compiler and target, not the CPU).
ops::SimdSet compiled_simd_levels() noexcept;

}  // namespace ulie::cpu
