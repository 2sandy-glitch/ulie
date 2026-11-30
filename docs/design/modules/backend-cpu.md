# Module: CPU backend

**Owner:** Santhosh · **Status:** planned · **Last updated:** 2026-11-30 · **Applies to:** v0.1.0 (December 2026)

Folder: `src/backends/cpu/` (vendor headers allowed). Part of [architecture v2](../README.md).

## Purpose

Run every op on any x86-64 or arm64 CPU, on Linux, Windows and macOS. It is the reference for
correctness and a real serving path for small models.

## Responsibilities

| Area | What it does |
|---|---|
| `CpuDevice` | Host memory buffers, a stream that runs work in order, events that are already done |
| Detection | CPUID (x86), HWCAP (Linux arm64), `sysctl` (macOS): SIMD level, cores, cache sizes |
| SIMD dispatch | One binary; scalar, AVX2 and AVX-512 builds of the hot kernels on x86, NEON on arm64; chosen at start-up from caps |
| GEMM | BLAS (OpenBLAS or the platform BLAS, e.g. Accelerate on macOS) behind the `Gemm` op; a plain C++ GEMM as the CPU twin |
| Threads | A small worker pool for ops; size from `--threads` or cores |
| Reference role | The scalar kernels are the CPU twins for every GPU kernel test |

## Interface sketch

```cpp
class CpuDevice final : public Device {
 public:
  static Result<std::unique_ptr<CpuDevice>> create(const CpuOptions&);
  const DeviceCaps& caps() const override;   // kind=Cpu, warp_size=1, simd=...
  // alloc, compute_stream, record, copy_async, kv_layout, memory_stats, last_error
};

void register_cpu_ops(OpsRegistry&, const DeviceCaps&);  // adds entries per SIMD level
```

## Fallback on CPU

AVX-512 entry if caps allow, else AVX2, else scalar. NEON on arm64, else scalar. Each step down
is logged by the [ops registry](ops-registry.md).

## Depends on

[core](core.md), [ops-registry](ops-registry.md), [kernels](kernels.md) (CPU kernels), a BLAS
library. Used by everything that runs a model on CPU and by all kernel tests.

## Build days

| Day | Date | Work |
|---|---|---|
| 2-3 | 2026-12-01 to 2026-12-02 | `CpuDevice`, detection, scalar reference ops, BLAS GEMM |
| 4-5 | 2026-12-03 to 2026-12-04 | Qwen3-0.6B greedy exactly matches Hugging Face; AVX2/NEON variants of the hot ops |

## Tests

- Each SIMD variant equals the scalar twin within tolerance on a shape grid.
- Forced scalar (`ULIE_FORCE_IMPL`) still passes the golden test.
- CI runs on Linux, Windows, macOS, x64 and arm64.

## Not in v0.1.0

AMX, SME, KleidiAI, oneDNN, NUMA pinning, CPU KV offload tier.

## Decisions

D13, D23, [ADR-0008](../../adr/0008-platform-support-tiers.md), ADR-0008 amendment (2026-11-30).
