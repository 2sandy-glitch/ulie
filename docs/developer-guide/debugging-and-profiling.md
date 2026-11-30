# Debugging and profiling

**Owner:** Santhosh · **Status:** planned · **Last updated:** 2026-11-30 · **Applies to:** v0.1.0 (December 2026)

> **Planned.** Tools and flags below are the plan; exact commands are confirmed when the code lands.

## 1. First steps for any problem

| Symptom | First step |
|---|---|
| Wrong output | Run the golden test on CPU FP32. If CPU passes and GPU fails, run the kernel twin grid for that device. Use per-layer diffs to find the first layer that differs |
| Crash or hang | Re-run with the sanitizer preset (CPU) or compute-sanitizer (GPU) |
| Slow | `ulie doctor` (did a kernel fall back?), then `ulie bench`, then a profiler |
| Start-up refused | Read the one-line message; `ulie doctor` for device details |

## 2. CPU sanitizers

| Preset | Finds | Notes |
|---|---|---|
| `cpu-asan` | Out-of-bounds, use-after-free, leaks (ASan), undefined behaviour (UBSan) | Linux, macOS clang; MSVC has ASan only |
| `cpu-tsan` | Data races | Run the scheduler and server tests under it |

All CPU tests also run under `cpu-asan` in CI on Linux.

## 3. GPU correctness tools

| Tool | Vendor | Use |
|---|---|---|
| `compute-sanitizer --tool memcheck` | NVIDIA | Out-of-bounds and misaligned device memory access; per kernel PR |
| `compute-sanitizer --tool racecheck` | NVIDIA | Shared-memory races |
| `compute-sanitizer --tool synccheck` | NVIDIA | Wrong `__syncthreads` use |
| `compute-sanitizer --tool initcheck` | NVIDIA | Reads of uninitialised device memory; occasional |
| AMD address sanitizer (ROCm ASan build) | AMD | Device memory errors; where the ROCm version supports it |
| `ULIE_SYNC_DEBUG=1` (planned) | Both | Synchronise after every kernel so errors point at the right kernel. Debug only |

## 4. Profilers

| Tool | Vendor | Use |
|---|---|---|
| Nsight Systems (`nsys`) | NVIDIA | Timeline: host overhead, gaps between kernels, copies |
| Nsight Compute (`ncu`) | NVIDIA | One kernel in depth: bandwidth, occupancy, stalls. May not be available on cloud notebooks |
| `rocprofv3` / rocprof | AMD | Kernel times and counters |
| Omniperf / ROCm Compute Profiler | AMD | Kernel in depth |
| `perf`, VTune, Instruments | CPU | Host hot spots |

## 5. Markers

ULIE adds NVTX ranges on CUDA and ROCTx ranges on HIP around: schedule, input prep, forward, each
layer (optional), sample, output. They are compiled in but cost nothing unless a profiler is
attached. Names are the same on both vendors so timelines compare directly.

## 6. Logs for debugging

| Setting | Effect |
|---|---|
| `--log-level debug` | Per-step scheduler decisions, kernel choices, fallbacks |
| `--log-level trace` | Per-request token events; very verbose |

Prompts and outputs are never logged unless a debug flag that says so is set.

## 7. Per-layer diff tool (planned)

A `tools/` script dumps Hugging Face activations per layer; `ulie generate --dump-layers DIR`
writes ULIE's. A compare script prints the first layer and tensor that exceed the tolerance.
