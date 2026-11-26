# Risk spikes

Short, time-boxed experiments that answer one question before the work they protect.
The gates are defined in [plan/milestones.md §4](../plan/milestones.md#4-spike-gates); the
risks are in [risks.md](../risks.md). Code lives in `spikes/<id>/` at the repo root; each folder has a README.

| ID | Question | Status (2026-11-27) | Hardware | Gates | Risks |
|---|---|---|---|---|---|
| [S1](s1-flashinfer-t4.md) (with S0) | Can FlashInfer's paged decode and prefill be called from plain C++ on a T4 (sm_75)? What driver do the free T4s have? | P1 (local sm_75 compile and link) passed. P2-P6 and the loop time not run | Laptop CPU (compile only); Kaggle T4; Colab T4 for the driver check | M1 start (PRD 17.2); FlashInfer path in E3.3; S0 gates E2.1 | RK-13, RK-25, RK-27; informs RK-22 |
| [S2](s2-cuda-hip-one-source.md) | Does one kernel source (RMSNorm, paged decode) build and pass on CUDA and compile with HIP? | P1 (lint) and P2 (CPU check) passed. P3 (nvcc) and P4 (hipcc) not run. P5-P6 need a GPU | Laptop CPU; GitHub Actions ROCm container; Kaggle T4; MI300X optional | E2.2, E2.3 (M2 kernels) | RK-16, RK-14; informs RK-22; side note RK-27 |
| [S3](s3-paged-scheduler.md) | Do a paged KV block manager and a token-budget scheduler keep greedy output identical to HF and raise throughput? | **PASS** on CPU. Owner code review pending. Copy-on-write not tested | Laptop CPU only | M3 start (E3.1, E3.2) | RK-01, RK-17, RK-33 |

P1-P6 are each spike's pass checks (section 5 of its doc). E-numbers are epics in
[plan/milestones.md](../plan/milestones.md). RK-numbers are rows in [risks.md](../risks.md). S0 is
the T4 driver check, run with S1.

A spike closes its gate when it passes, or when it fails with the failure written down and
the fallback chosen.
