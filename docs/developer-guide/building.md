# Building ULIE

**Owner:** Santhosh · **Status:** planned · **Last updated:** 2026-11-30 · **Applies to:** v0.1.0 (December 2026)

> **Planned. To be verified as code lands.** CMake and the presets are task T01 on day 1
> ([plan/tasks.md](../plan/tasks.md)). Versions below are the planned minimums; each one is
> confirmed (or changed) by a CI run and recorded here with the date.

## 1. Overview

| Item | Choice | Source |
|---|---|---|
| Language | C++20 (host), CUDA C++ for kernels, compiled for AMD with HIP | ADR-0003, ADR-0007 |
| Build system | CMake 4.x with `CMakePresets.json` | ADR-0018 |
| C++ dependencies | FetchContent, pinned by release archive hash | ADR-0018, [third_party/README.md](../../third_party/README.md) |
| Tokenizer | Hugging Face `tokenizers` through a small Rust C shim (needs a Rust toolchain) | ADR-0006 |
| GEMM | cuBLAS (CUDA), hipBLAS/hipBLASLt (HIP), BLAS on CPU | ADR-0004 |

## 2. Presets (planned)

| Preset | Backend | What it builds | CI |
|---|---|---|---|
| `cpu` | CPU | Release build, all CPU SIMD paths with run-time dispatch | Build + tests on every push |
| `cpu-debug` | CPU | Debug build with assertions | Build + tests |
| `cpu-asan` | CPU | AddressSanitizer + UndefinedBehaviorSanitizer (Linux/macOS clang) | Tests |
| `cpu-tsan` | CPU | ThreadSanitizer | Scheduler and server tests |
| `cuda` | CPU + CUDA | sm_75;80;86;89;90;100;120 + PTX | Compile only (no GPU in CI) |
| `hip` | CPU + HIP | gfx90a;gfx942;gfx1030;gfx1100;gfx1151 | Compile only |

Each build preset has matching `cmake --build --preset X` and `ctest --preset X` entries.
Override GPU targets for faster local builds:

```sh
cmake --preset cuda -DCMAKE_CUDA_ARCHITECTURES=86
cmake --preset hip  -DCMAKE_HIP_ARCHITECTURES=gfx1100
```

## 3. Per OS

### Linux (x86-64, ARM64)

| Need | Planned minimum |
|---|---|
| Compiler | GCC 13 or Clang 17 |
| CMake | 4.0 |
| Rust | stable (for the tokenizer shim) |
| BLAS | OpenBLAS (or any CBLAS) |
| Ninja | recommended |

```sh
cmake --preset cpu && cmake --build --preset cpu && ctest --preset cpu
```

### Windows (x64, ARM64)

| Need | Planned minimum |
|---|---|
| Compiler | MSVC from Visual Studio 2022 (17.10 or newer), C++20 |
| CMake | 4.0 (the one bundled with Visual Studio may be older; check `cmake --version`) |
| Rust | stable, MSVC target (`x86_64-pc-windows-msvc` / `aarch64-pc-windows-msvc`) |
| BLAS | OpenBLAS binary or a vendor BLAS |

Run from a "Developer PowerShell for VS". Same preset commands as Linux. Path lengths: clone to a
short path (for example `C:\src\ulie`) to avoid long-path build errors.

### macOS (Apple silicon, x86-64)

| Need | Planned minimum |
|---|---|
| Compiler | Apple Clang from Xcode 15 or newer |
| CMake | 4.0 (Homebrew) |
| Rust | stable |
| BLAS | Apple Accelerate (built in) |

macOS has the CPU backend only in v0.1.0.

## 4. Per GPU backend

### CUDA (NVIDIA)

| Need | Planned |
|---|---|
| CUDA toolkit | 12.8 or newer (needed for sm_120); a CUDA 13.x build is also planned |
| Driver | At least the version the toolkit requires (CUDA 13 needs 580 or newer) |
| OS | Linux, Windows |

A CUDA 12.x build and a CUDA 13.x build may both be published, so older drivers still work. The
decision is made after the testing window and recorded in [releasing](releasing.md).

### HIP (AMD ROCm)

| Need | Planned |
|---|---|
| ROCm | A version that lists all five gfx targets (gfx1151 needs a recent ROCm); to be pinned on day 1 |
| Compiler | `hipcc` / ROCm Clang |
| OS | Linux; Windows (HIP SDK) to be checked |

The HIP build compiles the same kernel sources as CUDA. Rules for writing portable kernels are in
[coding-standards](coding-standards.md) (D31).

## 5. Build options (planned)

| Option | Default | Meaning |
|---|---|---|
| `ULIE_ENABLE_CUDA` | OFF (ON in `cuda`) | Build the CUDA backend |
| `ULIE_ENABLE_HIP` | OFF (ON in `hip`) | Build the HIP backend |
| `ULIE_BLAS` | auto | `openblas`, `accelerate`, `mkl`, `none` (reference GEMM only) |
| `ULIE_BUILD_TESTS` | ON | Build unit, kernel and golden tests |
| `ULIE_WERROR` | ON in CI | Treat warnings as errors |
| `ULIE_GPU_RESOURCE_REPORT` | ON in CI | Print register and spill reports for GPU kernels |

## 6. Offline and reproducible builds

FetchContent downloads pinned archives on first configure. To build offline, pre-fill the
dependency cache with `FETCHCONTENT_BASE_DIR` (details when T01 lands).

## 7. Verification log

| Date | OS | Preset | Toolchain | Result |
|---|---|---|---|---|
| (filled as code lands) | | | | |
