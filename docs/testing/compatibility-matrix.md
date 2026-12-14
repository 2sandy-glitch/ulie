# Compatibility matrix

**Owner:** Santhosh · **Status:** draft · **Last updated:** 2026-12-13 · **Applies to:** v0.1.0-v0.6.0 (December 2026)

What has really been tested, per hardware target and OS. Decision: D33 / ADR-0024. Every cell
starts as **untested**. A cell changes only with a results JSON from the test kit
([test-kit](../developer-guide/test-kit.md)) committed under `results/`. Plan for filling it:
[test-plan-dec-20-24.md](test-plan-dec-20-24.md).

## 1. Status values

| Value | Meaning |
|---|---|
| untested | No results file yet |
| pass | Command ran and every check passed (results file linked in Notes) |
| pass (fallbacks) | Passed, but one or more ops used a slower fallback kernel; listed in the results file |
| fail | Ran and at least one check failed; issue linked in Notes |
| build-only | Compiles (for example in CI) but not run on the device |
| n/a | Combination not possible |

Columns: **Build** = the release build (or source build) installs and `ulie doctor` sees the
device. **Selftest** = `ulie selftest --suite full`. **Bench** = `ulie bench` ran all scenarios
with correctness gates passing.

## 2. Matrix

Combinations that are not possible are left out: NVIDIA and AMD GPUs on macOS, and AMD Instinct
(datacenter) on Windows and WSL2.

| Target | Class | Example devices | OS | Build | Selftest | Bench | Notes |
|---|---|---|---|---|---|---|---|
| NVIDIA Turing (sm_75) | consumer | GeForce RTX 20 series, GTX 16 series | Linux | untested | untested | untested |  |
| NVIDIA Turing (sm_75) | consumer | GeForce RTX 20 series, GTX 16 series | Windows | untested | untested | untested |  |
| NVIDIA Turing (sm_75) | consumer | GeForce RTX 20 series, GTX 16 series | WSL2 | untested | untested | untested |  |
| NVIDIA Turing (sm_75) | datacenter | T4 (Kaggle 2x T4, multi-GPU testing) | Linux | untested | untested | untested |  |
| NVIDIA Turing (sm_75) | datacenter | T4 (Kaggle 2x T4, multi-GPU testing) | Windows | untested | untested | untested |  |
| NVIDIA Turing (sm_75) | datacenter | T4 (Kaggle 2x T4, multi-GPU testing) | WSL2 | untested | untested | untested |  |
| NVIDIA Ampere (sm_86) | consumer | GeForce RTX 30 series | Linux | untested | untested | untested |  |
| NVIDIA Ampere (sm_86) | consumer | GeForce RTX 30 series | Windows | untested | untested | untested |  |
| NVIDIA Ampere (sm_86) | consumer | GeForce RTX 30 series | WSL2 | untested | untested | untested |  |
| NVIDIA Ampere (sm_80/86) | datacenter | A100 (sm_80), A10, A40, RTX A4000, RTX A6000 (sm_86) | Linux | untested | untested | untested |  |
| NVIDIA Ampere (sm_80/86) | datacenter | A100 (sm_80), A10, A40, RTX A4000, RTX A6000 (sm_86) | Windows | untested | untested | untested |  |
| NVIDIA Ampere (sm_80/86) | datacenter | A100 (sm_80), A10, A40, RTX A4000, RTX A6000 (sm_86) | WSL2 | pass | pass | pass | RTX A4000, v0.1.0, [pc-1](../../results/v0.1.0/pc-1/results.json) |
| NVIDIA Ada (sm_89) | consumer | GeForce RTX 40 series | Linux | untested | untested | untested |  |
| NVIDIA Ada (sm_89) | consumer | GeForce RTX 40 series | Windows | untested | untested | untested |  |
| NVIDIA Ada (sm_89) | consumer | GeForce RTX 40 series | WSL2 | untested | untested | untested |  |
| NVIDIA Ada (sm_89) | datacenter | L4, L40S, RTX 6000 Ada | Linux | untested | untested | untested |  |
| NVIDIA Ada (sm_89) | datacenter | L4, L40S, RTX 6000 Ada | Windows | untested | untested | untested |  |
| NVIDIA Ada (sm_89) | datacenter | L4, L40S, RTX 6000 Ada | WSL2 | untested | untested | untested |  |
| NVIDIA Hopper (sm_90) | datacenter | H100, H200 | Linux | untested | untested | untested |  |
| NVIDIA Hopper (sm_90) | datacenter | H100, H200 | Windows | untested | untested | untested |  |
| NVIDIA Hopper (sm_90) | datacenter | H100, H200 | WSL2 | untested | untested | untested |  |
| NVIDIA Blackwell (sm_120) | consumer | GeForce RTX 50 series | Linux | untested | untested | untested |  |
| NVIDIA Blackwell (sm_120) | consumer | GeForce RTX 50 series | Windows | untested | untested | untested |  |
| NVIDIA Blackwell (sm_120) | consumer | GeForce RTX 50 series | WSL2 | untested | untested | untested |  |
| NVIDIA Blackwell (sm_100) | datacenter | B200 | Linux | untested | untested | untested |  |
| NVIDIA Blackwell (sm_100) | datacenter | B200 | Windows | untested | untested | untested |  |
| NVIDIA Blackwell (sm_100) | datacenter | B200 | WSL2 | untested | untested | untested |  |
| AMD CDNA2 (gfx90a) | datacenter | Instinct MI210, MI250 | Linux | untested | untested | untested |  |
| AMD CDNA2 (gfx90a) | datacenter | Instinct MI210, MI250 | WSL2 | untested | untested | untested | ROCm on WSL2 support to be checked |
| AMD CDNA3 (gfx942) | datacenter | Instinct MI300X | Linux | untested | untested | untested |  |
| AMD CDNA3 (gfx942) | datacenter | Instinct MI300X | WSL2 | untested | untested | untested | ROCm on WSL2 support to be checked |
| AMD RDNA2 (gfx1030) | consumer | Radeon RX 6800 / 6900 | Linux | untested | untested | untested |  |
| AMD RDNA2 (gfx1030) | consumer | Radeon RX 6800 / 6900 | Windows | untested | untested | untested | HIP SDK on Windows to be checked |
| AMD RDNA2 (gfx1030) | consumer | Radeon RX 6800 / 6900 | WSL2 | untested | untested | untested | ROCm on WSL2 support to be checked |
| AMD RDNA3 (gfx1100) | consumer | Radeon RX 7900 XTX / XT | Linux | untested | untested | untested |  |
| AMD RDNA3 (gfx1100) | consumer | Radeon RX 7900 XTX / XT | Windows | untested | untested | untested | HIP SDK on Windows to be checked |
| AMD RDNA3 (gfx1100) | consumer | Radeon RX 7900 XTX / XT | WSL2 | untested | untested | untested | ROCm on WSL2 support to be checked |
| AMD RDNA3.5 APU (gfx1151) | APU | Ryzen AI Max series | Linux | untested | untested | untested |  |
| AMD RDNA3.5 APU (gfx1151) | APU | Ryzen AI Max series | Windows | untested | untested | untested | HIP SDK on Windows to be checked |
| AMD RDNA3.5 APU (gfx1151) | APU | Ryzen AI Max series | WSL2 | untested | untested | untested | ROCm on WSL2 support to be checked |
| CPU x86-64 AVX2 | any | Most x86-64 desktop and laptop CPUs since about 2013 | Linux | untested | untested | untested |  |
| CPU x86-64 AVX2 | any | Most x86-64 desktop and laptop CPUs since about 2013 | Windows | untested | untested | untested |  |
| CPU x86-64 AVX2 | any | Most x86-64 desktop and laptop CPUs since about 2013 | macOS | untested | untested | untested |  |
| CPU x86-64 AVX2 | any | Most x86-64 desktop and laptop CPUs since about 2013 | WSL2 | untested | untested | untested |  |
| CPU x86-64 AVX-512 | any | Recent server CPUs, some desktop CPUs | Linux | untested | untested | untested |  |
| CPU x86-64 AVX-512 | any | Recent server CPUs, some desktop CPUs | Windows | untested | untested | untested |  |
| CPU x86-64 AVX-512 | any | Recent server CPUs, some desktop CPUs | macOS | untested | untested | untested |  |
| CPU x86-64 AVX-512 | any | Recent server CPUs, some desktop CPUs | WSL2 | pass | pass | untested | Ryzen 9 7900X, v0.1.0, [pc-1](../../results/v0.1.0/pc-1/results.json); bench ran on the GPU only |
| CPU ARM64 NEON | any | Apple silicon, Graviton, Ampere Altra, Snapdragon X | Linux | untested | untested | untested |  |
| CPU ARM64 NEON | any | Apple silicon, Graviton, Ampere Altra, Snapdragon X | Windows | untested | untested | untested |  |
| CPU ARM64 NEON | any | Apple silicon, Graviton, Ampere Altra, Snapdragon X | macOS | untested | untested | untested |  |
| CPU ARM64 NEON | any | Apple silicon, Graviton, Ampere Altra, Snapdragon X | WSL2 | untested | untested | untested |  |

CI coverage (separate from this matrix): CPU build and tests on Linux, Windows and macOS (x64 and
arm64) on every push; CUDA and HIP compile-only. A CI pass is "build-only" for GPU rows.

## 3. Santhosh's machines

Filled in by Santhosh before 2026-12-20. One row per machine; the label is the `--label` value used
in results files. No host names or addresses.

| Label | OS and version | CPU (SIMD) | RAM | GPU(s) and arch | Driver / runtime | Matrix rows covered | Results file |
|---|---|---|---|---|---|---|---|
| pc-1 | Ubuntu 24.04 on WSL2 | AMD Ryzen 9 7900X (AVX-512) | 23.5 GiB in WSL2 | NVIDIA RTX A4000 16 GB, Ampere sm_86 (main development GPU) | 13.5 / 13.5 | Ampere sm_86 datacenter/workstation, WSL2; CPU AVX-512, WSL2 | [v0.1.0](../../results/v0.1.0/pc-1/results.json) |
| pc-2 | (to fill) | (to fill) | (to fill) | NVIDIA RTX 3050 6 GB, Ampere sm_86 (small memory, fallback) | (to fill) | Ampere sm_86 consumer row for its OS; CPU row for its CPU and OS | untested |
| laptop | Linux (version to fill) | 6-core (architecture and SIMD level to fill) | ~14 GB | None | n/a | CPU row for its SIMD level, Linux | untested |
| kaggle-2xt4 | Linux (cloud notebook) | (to fill) | (to fill) | 2x NVIDIA T4, Turing sm_75 | (to fill) | Turing datacenter, Linux; multi-GPU (layer split, TP=2) | untested |

No AMD GPU is owned. AMD rows stay "build-only" from CI unless a short rented run is done.

## 4. Rows that need borrowed or rented hardware

Targets not covered by the machines above stay "untested" in the release notes. They are
candidates for short rented runs after the release.
