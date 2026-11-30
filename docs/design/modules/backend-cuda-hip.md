# Module: CUDA and HIP backend

**Owner:** Santhosh · **Status:** planned · **Last updated:** 2026-11-30 · **Applies to:** v0.1.0 (December 2026)

Folders: `src/backends/cuda/`, `src/backends/hip/` (vendor headers allowed). Part of
[architecture v2](../README.md).

## Purpose

Run ULIE on NVIDIA and AMD GPUs from one source. The CUDA backend is written first; the same files
build with HIP through `vendor.h`. Nothing assumes one GPU model.

## Responsibilities

| Area | What it does |
|---|---|
| `GpuDevice` | Device memory arenas, one compute stream, a copy stream, events, pinned host buffers |
| Detection | Fill `DeviceCaps` from device properties: arch name, warp size, memory, shared memory, SM/CU count, dtype and matrix-unit support, driver and runtime versions |
| Checks before load | The compiled code includes this arch (or PTX can JIT); driver is new enough; `ULIE_WARP` equals the device warp size; the model fits |
| GEMM | cuBLAS / hipBLAS behind the `Gemm` op (rank 1) |
| KV layout | `kv_layout()` returns the byte strides inside a block for this device (D30) |
| Errors | Sticky errors (illegal address, ECC) are reported by `last_error()`; the process exits non-zero |

## Build targets

| Vendor | Targets |
|---|---|
| NVIDIA | `sm_75, sm_80, sm_86, sm_89, sm_90, sm_100, sm_120` + PTX |
| AMD | `gfx90a, gfx942, gfx1030, gfx1100, gfx1151` |

CI compiles both with `-Werror` and records registers and spills per kernel and arch. No GPU runs
in CI; GPU runs are on Santhosh's machines and the Kaggle T4 (D31, D33).

## Interface sketch

```cpp
class GpuDevice final : public Device {          // one class, two builds (CUDA, HIP)
 public:
  static Result<std::unique_ptr<GpuDevice>> create(int ordinal, const GpuOptions&);
  const DeviceCaps& caps() const override;
  Stream& compute_stream() override;
  KvLayout kv_layout(const KvShape&) const override;
  // alloc, record, copy_async, memory_stats, last_error
};

void register_gpu_ops(OpsRegistry&, const DeviceCaps&);
```

## Depends on

[core](core.md), [ops-registry](ops-registry.md), [kernels](kernels.md), CUDA toolkit or ROCm at
build time. Used by the [engine loop](engine-loop.md) through `Device`.

## Build days

| Day | Date | Work |
|---|---|---|
| 10 | 2026-12-09 | `GpuDevice`, detection, arenas, cuBLAS GEMM |
| 11-12 | 2026-12-10 to 2026-12-11 | Kernels wired in; Qwen3-0.6B greedy on the development GPU (Kaggle T4) |
| 13-14 | 2026-12-12 to 2026-12-13 | HIP build green in CI; fallback-chain tests with fake caps |

## Tests

- Golden: GPU greedy matches Hugging Face 100% except recorded near-ties (D27).
- Engine output on GPU equals CPU output for the golden corpus (same near-tie rule).
- Detection: `ulie doctor` output parsed in a test on any machine with a GPU.

## Not in v0.1.0

CUDA/HIP graphs (stretch), FlashInfer, multi-GPU, Windows HIP, NVML/amd-smi telemetry.

## Decisions

D12, D23, D31, [ADR-0007](../../adr/0007-gpu-backend-order-cuda-first-hip-portable.md) (amended),
[ADR-0005](../../adr/0005-backend-abstraction.md). Spike: [S2](../../spikes/s2-cuda-hip-one-source.md).
How to add a backend: [developer-guide/adding-a-backend.md](../../developer-guide/adding-a-backend.md).
