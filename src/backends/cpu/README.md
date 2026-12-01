# src/backends/cpu/

**Owner:** Santhosh · **Status:** in progress (T10) · **Last updated:** 2026-12-01 · **Applies to:** v0.1.0 (December 2026)

The CPU device: runs every op on any x86-64 or Arm machine.

| Item | Plan |
|---|---|
| Goes here | Scalar reference kernels (the CPU twins GPU kernels are tested against), AVX2 / AVX-512 / NEON variants chosen at run time, BLAS GEMM, paged attention on CPU |
| Never here | CUDA or HIP code; compile-time-only SIMD choice (dispatch is at run time and logged) |
| Key interfaces | `CpuDevice`, CPU `OpImpl`s registered in `ops/`, `DeviceCaps` for the host |
| Depends on | core, ops; BLAS |
| Planned build day | Day 5, 2026-12-04 (T10); paged attention Day 7 (T14) |

The scalar path is always present and is the last link of every fallback chain (D23).

Built so far (T10): feature detection, scalar references, AVX2/AVX-512/NEON variants, the dispatch
table, BLAS/blocked GEMM, dense causal attention. File list: [backend-cpu, As
built](../../../docs/design/modules/backend-cpu.md#as-built-t10-branch-feat-t10-cpu-kernels).

Design: [backend-cpu](../../../docs/design/modules/backend-cpu.md) ·
Layout: [repository-layout.md](../../../docs/developer-guide/repository-layout.md)
