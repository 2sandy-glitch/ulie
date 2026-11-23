# Platform support

> **23 Nov 2026: draft, under review.** Phase 0 research ([research/](research/README.md)) will produce the
> end-to-end PRD ([prd/](prd/README.md)); this file is rewritten from it. Open conflicts with the
> owner's research brief are listed in research/README.md ("Decisions to re-examine").

"Support everything" is the goal, but one person cannot test everything to the same depth. So
platforms are in **tiers**, and the README is honest about which tier each one is in. C++ makes
this much easier than a Python engine: the same code compiles natively everywhere, with CUDA on
NVIDIA and HIP on AMD.

| Tier | Meaning |
|---|---|
| **Tier 1** | Full engine with own kernels. Built in CI on every push, GPU-tested at every release, benchmark numbers published |
| **Tier 2** | Full engine. Built in CI (where possible), GPU-tested at some releases; results marked with the date tested |
| **Tier 3** | CPU path only (plain C++). Correct, slow. Built and tested in CI |

## The matrix
| OS | CPU | GPU | Tier | Toolchain |
|---|---|---|---|---|
| Linux | x86-64 | NVIDIA | **1** | GCC/Clang + CUDA 12.x (nvcc) |
| Linux | x86-64 | AMD | **1** | ROCm 6.2+ (hipcc / amdclang) |
| Windows 10/11 | x86-64 | NVIDIA | **1 build / 2 GPU tests** | MSVC 2022 + CUDA 12.x |
| Windows 10/11 | x86-64 | AMD | 2 | MSVC + AMD HIP SDK for Windows (supports a subset of Radeon cards; check AMD's list) |
| Linux | ARM64 | NVIDIA (Grace Hopper GH200, Jetson Orin) | 2 | GCC + CUDA for ARM64 (Jetson: JetPack) |
| Linux | x86-64 / ARM64 | none | 3 | CPU path |
| Windows | x86-64 / ARM64 | none | 3 | CPU path |
| macOS | ARM64 (Apple Silicon) / x86-64 | none (Metal later, FR-E6) | 3 | CPU path |

Windows with NVIDIA through WSL2 is the same as Linux NVIDIA (Tier 1).

## GPU features that change what runs
| Feature | Needs | Engine behaviour without it |
|---|---|---|
| bf16 | NVIDIA Ampere (CC 8.0) or newer; AMD MI200/MI300, RDNA3 | Use fp16 |
| Tensor cores / matrix cores in own kernels | NVIDIA Turing+ (WMMA), Ampere+ (`mma`); AMD MFMA (CDNA) / WMMA (RDNA3) | Plain-FMA kernel version |
| FP8 KV cache | NVIDIA Ada/Hopper (CC 8.9 / 9.0) or newer; AMD MI300 | Use int8 KV |
| GPU graphs | CUDA graphs; HIP graphs (ROCm) | Launch kernels one by one |
| Very old NVIDIA (Pascal, e.g. Kaggle's P100, CC 6.0) | Would compile, but has no tensor cores or bf16 | Not a target; **pick the T4 on Kaggle** |

## How one codebase covers NVIDIA and AMD
- **One kernel source.** Kernels are written in CUDA C++. `gpu_compat.h` maps the CUDA runtime names to HIP when building for AMD (`cudaMalloc` → `hipMalloc`, streams, events, graphs). It also covers the differences:
  - warp size: 32 on NVIDIA, 64 on most AMD (CDNA)
  - shuffle intrinsics
  - shared-memory limits

  llama.cpp handles NVIDIA and AMD the same way.
- **Per-vendor tuning** (tile sizes, threads per block) lives in small config tables, picked per GPU arch.
- **Vendor libraries behind one interface:** a `Gemm` interface with cuBLAS(Lt) and hipBLAS(Lt) implementations.
- **The rest is vendor-free:** scheduler, block manager, models, tokenizer and server never include CUDA/HIP headers. CI enforces this with a header check (NFR-X6).
- **Build-time choice:** CMake `-DTS_CUDA=ON` or `-DTS_HIP=ON`; the CPU path is always built. Start-up picks the device, logs it, and `/health` reports it.

## Where each tier gets tested
| Platform | Test machine |
|---|---|
| Linux + NVIDIA | Rented GPU with SSH (L4, A10, RTX 4090; A100/H100 for final numbers); Kaggle/Colab T4 for quick checks |
| Linux + AMD | Rented MI300X or Radeon RX 7900 by the hour (AMD Developer Cloud or a GPU cloud; check current prices first) |
| Windows + NVIDIA | CI compile on every push (CUDA Toolkit on a Windows runner, no GPU); GPU run on a rented Windows GPU VM at releases |
| Windows + AMD | CI compile with the HIP SDK when feasible; GPU run when a machine is available, otherwise marked untested |
| ARM64 + NVIDIA | Rented GH200 at a release when available; otherwise marked "not tested this release" |
| CPU (all) | GitHub Actions: Linux x86-64 and ARM64, Windows, macOS runners |

All version numbers and platform claims here are re-checked against the current CUDA, ROCm and
HIP SDK docs when the first code lands (v0.1), and updated if anything has changed.
