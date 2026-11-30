# Adding a kernel

**Owner:** Santhosh · **Status:** planned · **Last updated:** 2026-11-30 · **Applies to:** v0.1.0 (December 2026)

> **Planned.** The op registry and the first kernels land in December. This page is updated with
> real file names when they exist. Designs: [kernels](../design/modules/kernels.md),
> [ops-registry](../design/modules/ops-registry.md).

## 1. Principles

- One CUDA C++ source, compiled for NVIDIA with nvcc and for AMD with HIP (ADR-0007, D31).
- Every kernel has a CPU twin and a test grid **before** the kernel is written (D27).
- Every kernel declares which devices it supports. Unsupported devices fall back to the next
  implementation; ULIE never crashes for lack of a fast kernel (D23).
- Inputs live at fixed device addresses and sizes are read from device memory, so the step can be
  captured as a CUDA/HIP graph later (D29).

## 2. Steps

1. **Write the CPU twin** in `src/backends/cpu/` (plain, obviously correct C++).
2. **Write the kernel test** in `tests/kernels/`: shape grid (include odd sizes and the edge of
   tiles), dtypes, NaN poison, canaries, shuffled KV pages for paged kernels, error limit per dtype.
   Commit it on its own.
3. **Write the kernel** in `src/backends/cuda/kernels/<op>.cu`, using only `vendor.h` names.
   - Warp size from `ULIE_WARP`; lane masks as `lane_mask_t` (64-bit on HIP).
   - No hard-coded shared-memory size or SM count; take limits from the capability struct.
   - Comment the memory access pattern and any source the design follows (with licence).
4. **Register it** in the op registry with:
   - a `supports(DeviceCaps, shape, dtype)` check,
   - a priority (fast paths first),
   - a name that appears in logs and `ulie doctor`.
5. **Build both ways:** `cuda` and `hip` presets. Check the register/spill report. New spills are
   explained in the PR.
6. **Run:** kernel test on any GPU you have; `ulie selftest --mutants` must catch a broken copy.
7. **Measure:** bytes moved and FLOPs per call, so `ulie bench` can report roofline %.
8. If the code is ported or adapted from another project, record it in `src/backends/cuda/kernels/PROVENANCE.md`
   with source, commit and licence.

## 3. v0.1.0 kernel list

| Op | CPU twin | Own GPU kernel | Vendor | Fallback order |
|---|---|---|---|---|
| Embedding lookup | yes | yes | | GPU kernel, CPU |
| RMSNorm (+ residual add) | yes | yes | | fused, unfused |
| RoPE | yes | yes | | |
| SiLU-mul | yes | yes | | |
| Residual add | yes | yes | | |
| Paged KV write | yes | yes | | |
| Paged decode attention | yes | yes | | split-KV, simple |
| Paged prefill attention (simple) | yes | yes | | |
| Sampler (greedy, temperature, top-k/top-p) | yes | yes | | |
| GEMM | BLAS | no | cuBLAS / hipBLAS | vendor, reference |

## 4. Done-checks

| Check | Pass rule |
|---|---|
| Twin grid | All shapes within the locked error limit; no NaN/Inf; canaries intact |
| Both compilers | `cuda` and `hip` presets build with no warnings |
| Fallback | Forcing the kernel off gives the same results via the next implementation |
| Mutants | A deliberately broken version fails the grid |
