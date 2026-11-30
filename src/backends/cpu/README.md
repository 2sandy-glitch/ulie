# src/backends/cpu/

**Owner:** Santhosh · **Status:** planned · **Last updated:** 2026-11-30 · **Applies to:** v0.1.0 (December 2026)

The CPU device: runs every op on any x86-64 or Arm machine.

| Item | Plan |
|---|---|
| Goes here | Scalar reference kernels (the CPU twins GPU kernels are tested against), AVX2 / AVX-512 / NEON variants chosen at run time, BLAS GEMM, paged attention on CPU |
| Never here | CUDA or HIP code; compile-time-only SIMD choice (dispatch is at run time and logged) |
| Key interfaces | `CpuDevice`, CPU `OpImpl`s registered in `ops/`, `DeviceCaps` for the host |
| Depends on | core, ops; BLAS |
| Planned build day | Day 5, 2026-12-04 (T10); paged attention Day 7 (T14) |

The scalar path is always present and is the last link of every fallback chain (D23).

Design: [backend-cpu](../../../docs/design/modules/backend-cpu.md) ·
Layout: [repository-layout.md](../../../docs/developer-guide/repository-layout.md)
