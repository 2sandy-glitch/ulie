# src/backends/cuda/

**Owner:** Santhosh · **Status:** planned · **Last updated:** 2026-11-30 · **Applies to:** v0.1.0 (December 2026)

The NVIDIA device layer.

| Item | Plan |
|---|---|
| Goes here | Lazy driver load (CPU-only machines still start), capability detection into `DeviceCaps`, allocator, streams, events, pinned staging ring (D29), cuBLAS GEMM, error-check macros |
| Never here | Kernel bodies (`src/kernels/`), scheduler or model logic, device numbers hard-coded for one GPU |
| Key interfaces | `CudaDevice`, `DeviceCaps`, `gpu_compat.h` / `vendor.h` (from spike S2) |
| Depends on | core, ops, kernels; CUDA runtime, cuBLAS |
| Planned build day | Day 10, 2026-12-09 (T20, T21) |

Portability rules ([D31](../../../docs/decisions.md)):
- `src/backends/` and `src/kernels/` are the only places where vendor headers and calls (CUDA, HIP,
  cuBLAS, hipBLAS) may appear. CI fails on a vendor include anywhere else.
- Warp size is a compile-time constant per target (`ULIE_WARP` = 32 or 64); never read
  `warpSize` at run time in kernel logic.
- Lane masks are 64-bit on HIP (`lane_mask_t`); never assume 32 lanes.

Design: [backend-cuda-hip](../../../docs/design/modules/backend-cuda-hip.md) ·
Layout: [repository-layout.md](../../../docs/developer-guide/repository-layout.md)
