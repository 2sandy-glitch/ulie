# src/backends/cuda/kernels/

**Owner:** Santhosh · **Status:** planned · **Last updated:** 2026-11-30 · **Applies to:** v0.1.0 (December 2026)

ULIE's own GPU kernels, written once in CUDA C++ and compiled for AMD with HIP.

| Item | Plan |
|---|---|
| Goes here | Embedding, RMSNorm, RoPE, SiLU-mul, residual add, paged KV write, paged decode attention, simple paged prefill, sampler. Each `<op>.cu` has a `<op>_ref.cpp` CPU twin |
| Never here | GEMM (vendor BLAS does it), host-side scheduling, allocations inside a kernel launch path |
| Key interfaces | Kernel launchers (the backends register them as `OpImpl`s); one `vendor.h` include |
| Depends on | core |
| Planned build day | Days 11-12, 2026-12-10 to 2026-12-11 (T22, T23, T24); all targets compile Day 13 (T26) |

Portability rules ([D31](../../../../docs/decisions.md)):
- `src/backends/` is the only place where vendor headers and calls (CUDA, HIP,
  cuBLAS, hipBLAS) may appear. CI fails on a vendor include anywhere else.
- Warp size is a compile-time constant per target (`ULIE_WARP` = 32 or 64); never read
  `warpSize` at run time in kernel logic.
- Lane masks are 64-bit on HIP (`lane_mask_t`); never assume 32 lanes.

Graph-safe rules (D29): fixed-address inputs, no host sync, no allocation inside a launch.

Design: [kernels](../../../../docs/design/modules/kernels.md) ·
Layout: [repository-layout.md](../../../../docs/developer-guide/repository-layout.md)
