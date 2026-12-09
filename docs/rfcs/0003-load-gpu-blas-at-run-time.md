# RFC-0003: Load cuBLAS and hipBLAS at run time

| Field | Value |
|---|---|
| State | Accepted |
| Author | Santhosh (drafted with an AI coding agent during T21) |
| Created | 2026-12-09 |
| Last updated | 2026-12-09 |
| Target release | v0.1.0 |
| Affects | backends/cuda (and HIP), ops registry entries for GEMM, `ulie doctor` |
| Changes decisions | none; adds how the planned cuBLAS/hipBLAS dependency (design, backend-cuda-hip "GEMM") is linked |
| Pull request / tracking issue | Issue #29; T21 branch `feat/T21-vendor-gemm` |

## Summary

The GPU build does not link cuBLAS or hipBLAS. At start-up of the GPU backend it opens the
library with `dlopen` (`LoadLibrary` on Windows), looks up the five functions GEMM needs, and
registers the vendor GEMM only when that worked. When the library is missing, one log line says
so and GEMM uses ULIE's own generic GPU kernel. The `ulie` binary keeps no GPU library in its
load-time dependencies, so it starts on any machine.

## Motivation

| Option | Result |
|---|---|
| Static link | `libcublas_static.a` is 128 MB and `libcublasLt_static.a` 878 MB (CUDA 13.5): the binary grows by hundreds of MB for every user |
| Normal shared link | The loader refuses to start `ulie` when `libcublas.so.13` is absent: a CPU-only laptop, or an NVIDIA machine with only the driver (cuBLAS comes with the toolkit or a pip wheel, not the driver), cannot run even on the CPU. Breaks T20's "CPU-only machines still start" and D23 |
| **Load at run time** | Small binary, always starts, fast GEMM wherever the library exists |

### Goals
- `readelf -d ulie` lists no CUDA, HIP or BLAS library.
- cuBLAS on NVIDIA and hipBLAS on AMD from the same source, through `vendor.h`-style names.
- A bundled copy next to the binary (`<exe dir>/lib/`) is found first, so release archives can
  ship the library as Ollama and llama.cpp releases do; the system search path comes next.

### Non-goals
- cuBLASLt, FP16/BF16 GEMM (`GemmEx`) and batched GEMM: added with the kernels that need them.
- Packaging the library (ST5 Docker images, release archives).

## Design details

- `blas_loader.{h,cu}` in `src/backends/cuda/`: `const BlasApi* blas_api()` loads once
  (`std::call_once`) and returns the function table or nullptr; `blas_note()` says what was
  tried. Candidates: `libcublas.so.<runtime major>` then `libcublas.so` (HIP:
  `libhipblas.so.3`, `libhipblas.so`; Windows: `cublas64_<major>.dll`), each first in
  `<exe dir>/lib/`, then by plain name.
- Functions: create, destroy, set stream, SGEMM; declared by ULIE with the C signatures of the
  vendor headers (stable v2 API), so no BLAS header is needed at build time.
- Row-major GEMM on column-major BLAS: C = op(A)op(B) is computed as Cᵀ = op(B)ᵀop(A)ᵀ, i.e.
  SGEMM with A and B swapped and m and n swapped. TF32 is not enabled (default math mode).
- One BLAS handle per device, created on first use and kept for the process lifetime.
- Registry: `gemm` on the GPU gets `cublas` / `hipblas` at rank 1 only when loaded, and
  `generic` (a tiled FP32 kernel) at rank 3 always.

### Portability (D23, D31)
| Question | Answer |
|---|---|
| Backends and devices | CUDA and HIP, any GPU the build runs on |
| Fallback | `generic` GEMM kernel; the chain log names why `cublas` is absent |
| Vendor calls only in `src/backends/`? | Yes |
| Warp or lane-mask assumptions | None |
| Windows, macOS | Windows uses `LoadLibraryA`; macOS has no CUDA/HIP |

## Test plan

| Test | Level | Oracle | Runs in |
|---|---|---|---|
| Loader with a missing name returns nullptr and a note naming what was tried | unit | spec | any machine |
| Loader finds cuBLAS on the A4000 machine | unit | spec | A4000 (skips elsewhere) |
| GEMM grid, `cublas` and `generic`, against the CPU twin `gemm_ref` with poison-filled buffers | kernel | CPU twin | A4000 |
| `readelf -d ulie` has no GPU library | manual check, recorded in the module page | spec | A4000 build |

Golden fixtures or tolerance changes: none.

## Rollout and compatibility

No config key, API or file change. Revert = revert the commits.

## Drawbacks and risks
| Risk | Effect | Mitigation |
|---|---|---|
| Wrong hand-written signature | Crash or wrong results | Signatures copied from the v2 headers; the GEMM grid test catches wrong argument order |
| Only an older major version installed | Vendor GEMM not used | Log line and `ulie doctor` show it; the generic kernel runs |
| Library found but broken | GEMM errors | Errors go through the T20 error classes; the device reports them |

## Alternatives considered

The three link options in Motivation. A CMake option to pick static linking for a special build
stays possible later without changing callers.

## Prior art

Ollama bundles the CUDA libraries next to its binary and loads them at run time; llama.cpp's
Windows releases ship the cuBLAS DLLs beside the executable; ONNX Runtime loads its CUDA and
TensorRT providers as shared libraries at run time; the CUDA runtime itself opens the driver
with `dlopen`.

## Decision

| Field | Value |
|---|---|
| Outcome | Accepted |
| Date | 2026-12-09 |
| Reason | Keeps one small binary that starts everywhere, with the vendor GEMM wherever it is installed |
| Recorded as | Issue #29 |

## History
| Date | Change |
|---|---|
| 2026-12-09 | Drafted and accepted by Santhosh ("go") |
