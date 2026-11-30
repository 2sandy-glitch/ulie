# Installation

**Owner:** Santhosh · **Status:** planned · **Last updated:** 2026-11-30 · **Applies to:** v0.1.0 (December 2026)

> **Available from v0.1.0.** No engine code exists yet. This page fixes the shape of the install
> story so code and docs land together. Every command below is a plan, not a tested instruction.

## 1. Ways to install

| Way | Who it is for | Status |
|---|---|---|
| Build from source with CMake presets | Developers, anyone on an unusual machine | Planned for v0.1.0 (main path) |
| Pre-built archive per OS and backend | Users who want one binary | Planned for v0.1.0 if the release checklist passes ([releasing](../developer-guide/releasing.md)) |
| Docker images (CPU, CUDA, ROCm) | Servers and clusters | Stretch for v0.1.0, otherwise v0.2 |
| Package managers (Homebrew tap, others) | Desktop users | After v1.0 |

## 2. Supported targets (planned)

ULIE detects the hardware at run time. One build covers many devices of the same backend.

| Backend | Targets in the v0.1.0 build | Notes |
|---|---|---|
| CPU | x86-64 (AVX2, AVX-512 chosen at run time), ARM64 (NEON) | Linux, Windows, macOS |
| NVIDIA (CUDA) | sm_75 to sm_120, plus PTX for newer GPUs | Linux, Windows |
| AMD (HIP/ROCm) | gfx90a, gfx942, gfx1030, gfx1100, gfx1151 | Linux first; Windows to be checked |

What has really been tested is in the [compatibility matrix](../testing/compatibility-matrix.md).
Until the matrix says otherwise, every cell is "untested".

## 3. Requirements (planned, to be verified as code lands)

| Item | Requirement |
|---|---|
| OS | Linux (glibc), Windows 10/11 x64 or ARM64, macOS 14 or newer |
| Memory | Enough RAM or VRAM for the weights plus the KV cache. ULIE prints an estimate before loading. |
| NVIDIA driver | Must match the CUDA version the binary was built with (see [building](../developer-guide/building.md)) |
| AMD | ROCm runtime that matches the build |
| Disk | Space for the model files (safetensors) |

## 4. Build from source (summary)

The full guide is [developer-guide/building.md](../developer-guide/building.md). The planned short form:

```sh
# CPU build, any OS
cmake --preset cpu
cmake --build --preset cpu
```

```sh
# NVIDIA or AMD
cmake --preset cuda   # or: cmake --preset hip
cmake --build --preset cuda
```

## 5. Check the install

Run the portable test kit ([test kit](../developer-guide/test-kit.md)):

```sh
ulie doctor      # what hardware and kernels ULIE found
ulie selftest    # correctness checks against locked golden outputs
```

`ulie doctor` exits with 0 when at least one device is usable.

## 6. Uninstall

ULIE is one binary plus its model files. Delete the binary and the model folder. It writes no
system files and keeps no database.

## Next

- [Quickstart](quickstart.md)
- [User guide](../user-guide/README.md)
