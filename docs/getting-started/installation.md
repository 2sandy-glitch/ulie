# Installation

**Owner:** Santhosh · **Status:** accepted · **Last updated:** 2026-12-14 · **Applies to:** v0.1.0 (December 2026)

> v0.1.0 is installed by building from source. The commands below were run for the v0.1.0 gate on
> Linux (CPU and CUDA builds) and in CI on Linux and Windows (CPU build).

## 1. Ways to install

| Way | Who it is for | Status |
|---|---|---|
| Build from source with CMake presets | Developers, anyone on an unusual machine | v0.1.0 (main path) |
| Pre-built archive per OS and backend | Users who want one binary | Planned with the release candidates (T36, [releasing](../developer-guide/releasing.md)) |
| Docker images (CPU, CUDA, ROCm) | Servers and clusters | v0.2 (December); built from source with `make images`, see [docker/README.md](../../docker/README.md) |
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

The full guide is [developer-guide/building.md](../developer-guide/building.md). Install OpenBLAS
first (`libopenblas-dev` on Debian and Ubuntu): without a BLAS, CPU matrix products use a
single-threaded built-in kernel that is about 20 times slower (#127). Configure prints which one it
found. The short form:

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
