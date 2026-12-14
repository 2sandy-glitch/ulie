// SPDX-License-Identifier: Apache-2.0
// cpu_features.cpp: CPUID and XGETBV on x86 (GCC, Clang, MSVC), sysctl on macOS, NEON on arm64.

#include "cpu_features.h"

#include <cstdint>
#include <string>

#include "backends/cpu/simd/simd_target.h"
#include "ops/simd_level.h"

#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__) || defined(_M_IX86)
#define ULIE_X86 1  // NOLINT(cppcoreguidelines-macro-usage): used in #if
#if defined(_MSC_VER) && !defined(__clang__)
#include <intrin.h>
#else
#include <cpuid.h>
#endif
#ifdef __APPLE__
#include <sys/sysctl.h>
#endif
#else
#define ULIE_X86 0
#endif

namespace ulie::cpu {

namespace {

#if ULIE_X86
struct CpuidRegs {
    uint32_t eax = 0;
    uint32_t ebx = 0;
    uint32_t ecx = 0;
    uint32_t edx = 0;
};

CpuidRegs cpuid(uint32_t leaf, uint32_t subleaf) noexcept {
    CpuidRegs r;
#if defined(_MSC_VER) && !defined(__clang__)
    int regs[4] = {};
    __cpuidex(regs, static_cast<int>(leaf), static_cast<int>(subleaf));
    r.eax = static_cast<uint32_t>(regs[0]);
    r.ebx = static_cast<uint32_t>(regs[1]);
    r.ecx = static_cast<uint32_t>(regs[2]);
    r.edx = static_cast<uint32_t>(regs[3]);
#else
    // Written by the asm in __cpuid_count, which clang-tidy does not see.
    unsigned a = 0;  // NOLINT(misc-const-correctness)
    unsigned b = 0;  // NOLINT(misc-const-correctness)
    unsigned c = 0;  // NOLINT(misc-const-correctness)
    unsigned d = 0;  // NOLINT(misc-const-correctness)
    __cpuid_count(leaf, subleaf, a, b, c, d);
    r.eax = a;
    r.ebx = b;
    r.ecx = c;
    r.edx = d;
#endif
    return r;
}

// XCR0: which register states the OS saves on a context switch. Only valid when OSXSAVE is set.
uint64_t read_xcr0() noexcept {
#if defined(_MSC_VER) && !defined(__clang__)
    return _xgetbv(0);
#else
    // Inline asm instead of _xgetbv(), which GCC only offers inside an "xsave" target function.
    uint32_t lo = 0;  // NOLINT(misc-const-correctness): written by the asm below
    uint32_t hi = 0;  // NOLINT(misc-const-correctness): written by the asm below
    __asm__ volatile("xgetbv" : "=a"(lo), "=d"(hi) : "c"(0));
    return (static_cast<uint64_t>(hi) << 32) | lo;
#endif
}

constexpr bool bit(uint32_t value, unsigned n) noexcept {
    return ((value >> n) & 1U) != 0;
}

#ifdef __APPLE__
// macOS turns the AVX-512 state on at a thread's first AVX-512 instruction, so XCR0 does not show
// it yet; the kernel reports support through sysctl instead.
bool macos_sysctl_flag(const char* name) noexcept {
    int value = 0;
    size_t size = sizeof(value);
    return sysctlbyname(name, &value, &size, nullptr, 0) == 0 && value != 0;
}
#endif

void detect_x86(CpuFeatures& f) noexcept {
    f.arch = sizeof(void*) == 8 ? "x86-64" : "x86";
    const uint32_t max_leaf = cpuid(0, 0).eax;
    if (max_leaf < 1) {
        return;
    }
    const CpuidRegs leaf1 = cpuid(1, 0);
    const bool osxsave = bit(leaf1.ecx, 27);
    const uint64_t xcr0 = osxsave ? read_xcr0() : 0;
    // XCR0 bit 1 = SSE (XMM), bit 2 = AVX (upper YMM); bits 5-7 = opmask, ZMM 0-15 upper, ZMM
    // 16-31.
    const bool os_avx = (xcr0 & 0x6U) == 0x6U;
#ifdef __APPLE__
    const bool os_avx512 = os_avx && macos_sysctl_flag("hw.optional.avx512f");
#else
    const bool os_avx512 = os_avx && (xcr0 & 0xE0U) == 0xE0U;
#endif
    f.avx = os_avx && bit(leaf1.ecx, 28);
    f.fma = f.avx && bit(leaf1.ecx, 12);
    f.f16c = f.avx && bit(leaf1.ecx, 29);
    if (max_leaf >= 7) {
        const CpuidRegs leaf7 = cpuid(7, 0);
        f.avx2 = f.avx && bit(leaf7.ebx, 5);
        f.avx512f = os_avx512 && bit(leaf7.ebx, 16);
    }
}
#endif  // ULIE_X86

}  // namespace

ops::SimdSet CpuFeatures::simd_set() const noexcept {
    ops::SimdSet set;
    const bool avx2_level = avx && avx2 && fma;
    if (avx2_level) {
        set.add(ops::SimdLevel::kAvx2);
    }
    if (avx2_level && avx512f) {
        set.add(ops::SimdLevel::kAvx512);
    }
    if (neon) {
        set.add(ops::SimdLevel::kNeon);
    }
    return set;
}

std::string CpuFeatures::to_string() const {
    std::string out;
    const auto append = [&out](bool on, const char* name) {
        if (on) {
            if (!out.empty()) {
                out += ',';
            }
            out += name;
        }
    };
    append(avx, "avx");
    append(avx2, "avx2");
    append(fma, "fma");
    append(f16c, "f16c");
    append(avx512f, "avx512f");
    append(neon, "neon");
    return out.empty() ? std::string("none") : out;
}

CpuFeatures detect_cpu_features() noexcept {
    CpuFeatures f;
#if ULIE_X86
    detect_x86(f);
#elif defined(__aarch64__) || defined(_M_ARM64)
    f.arch = "arm64";
    f.neon = true;
#endif
    return f;
}

ops::SimdSet compiled_simd_levels() noexcept {
    ops::SimdSet set;
#if ULIE_CPU_X86_SIMD
    set.add(ops::SimdLevel::kAvx2);
    set.add(ops::SimdLevel::kAvx512);
#endif
#if ULIE_CPU_NEON
    set.add(ops::SimdLevel::kNeon);
#endif
    return set;
}

}  // namespace ulie::cpu

#undef ULIE_X86
