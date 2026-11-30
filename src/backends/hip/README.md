# src/backends/hip/

**Owner:** Santhosh · **Status:** planned · **Last updated:** 2026-11-30 · **Applies to:** v0.1.0 (December 2026)

The AMD device layer, built with HIP from the same sources as the CUDA backend wherever possible.

| Item | Plan |
|---|---|
| Goes here | HIP-only differences (wave64, hipBLAS handles, ROCm error mapping); shared code stays in the CUDA folder and is compiled with `hipcc` |
| Never here | A second copy of CUDA code; kernel bodies (`src/kernels/`) |
| Key interfaces | `HipDevice` (same interface as `CudaDevice`), hipBLAS GEMM |
| Depends on | core, ops, kernels; HIP runtime, hipBLAS |
| Planned build day | Day 10, 2026-12-09 (T20, T21); compile checks for gfx90a, gfx942, gfx1030, gfx1100, gfx1151 on Day 13 (T26) |

Portability rules ([D31](../../../docs/decisions.md)):
- `src/backends/` and `src/kernels/` are the only places where vendor headers and calls (CUDA, HIP,
  cuBLAS, hipBLAS) may appear. CI fails on a vendor include anywhere else.
- Warp size is a compile-time constant per target (`ULIE_WARP` = 32 or 64); never read
  `warpSize` at run time in kernel logic.
- Lane masks are 64-bit on HIP (`lane_mask_t`); never assume 32 lanes.

Design: [backend-cuda-hip](../../../docs/design/modules/backend-cuda-hip.md) ·
Layout: [repository-layout.md](../../../docs/developer-guide/repository-layout.md)
