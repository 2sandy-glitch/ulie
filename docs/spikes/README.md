# Risk spikes

**Owner:** Santhosh · **Status:** accepted · **Last updated:** 2026-11-30 · **Applies to:** v0.1.0 (December 2026)

Short, time-boxed experiments that answered one question before the work they protected.
Code lives in `spikes/<id>/` at the repo root; each folder has a README.

> **2026-11-30 (D25, D26):** Phase 0 is closed. Spike gates are replaced by plan checks: the open
> pass checks below become done-checks of the matching tasks in [plan/tasks.md](../plan/tasks.md).
> S3's scheduler is ported into the engine during development. The old gate definitions stay in
> [design-history/milestones.md §4](../design-history/milestones.md#4-spike-gates) as history.

| ID | Question | Status (2026-11-27) | Hardware | Now checked by | Risks |
|---|---|---|---|---|---|
| [S1](s1-flashinfer-t4.md) (with S0) | Can FlashInfer's paged decode and prefill be called from plain C++ on a T4 (sm_75)? What driver do the free T4s have? | P1 (local sm_75 compile and link) passed. P2-P6 and the loop time not run | Laptop CPU (compile only); Kaggle T4 | FlashInfer is after December ([plan/roadmap.md](../plan/roadmap.md)); the driver check runs with T20 | RK-13, RK-25, RK-27 |
| [S2](s2-cuda-hip-one-source.md) | Does one kernel source (RMSNorm, paged decode) build and pass on CUDA and compile with HIP? | P1 (lint) and P2 (CPU check) passed. P3 (nvcc) and P4 (hipcc) not run | Laptop CPU; CI ROCm container; Kaggle T4 | CUDA/HIP compile-only CI (T01, T26); `gpu_compat.h` reused in T20; kernels T22-T23 | RK-16, RK-14, RK-36 |
| [S3](s3-paged-scheduler.md) | Do a paged KV block manager and a token-budget scheduler keep greedy output identical to HF and raise throughput? | **PASS** on CPU. Copy-on-write not tested | Laptop CPU only | T13 (scheduler port, trace replay against the S3 oracle); copy-on-write is stretch ST3 | RK-01, RK-17, RK-33 |

P1-P6 are each spike's pass checks (section 5 of its doc). RK-numbers are rows in
[risks.md](../risks.md). S0 is the T4 driver check, run with S1. Stretch tasks are named ST1-ST6
so they do not clash with spike IDs.
