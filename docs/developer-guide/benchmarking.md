# Benchmarking

**Owner:** Santhosh · **Status:** accepted · **Last updated:** 2026-11-30 · **Applies to:** v0.1.0 (December 2026)

Replaces the earlier protocol, now in [design-history/benchmarking.md](../design-history/benchmarking.md).
Engines compared and the load client are still as in [ADR-0021](../adr/0021-testing-and-benchmarking-approach.md).
If a run breaks a rule below, it is thrown away, not adjusted.

## 1. Principles

| Principle | Rule |
|---|---|
| Correct before fast | A scenario reports speed only if its correctness gate passed in the same run |
| General, not one GPU | Headline numbers are **% of the device's measured roofline**, so results on different hardware can be compared. Absolute tokens/s is reported next to it |
| Ratios over absolutes | Comparisons with other engines are ratios from the same session on the same machine |
| Honest | Misses, regressions and failed optimisations are published, with the results file |
| Reproducible | Every number comes from a results JSON in the repo; charts and tables are generated from those files only |

## 2. Roofline %

For each scenario, `ulie bench` computes:

- **Decode** (memory bound): bytes per step = weights read + KV read + activations.
  Limit tokens/s = measured bandwidth / bytes per token. Roofline % = measured / limit.
- **Prefill** (compute bound): FLOPs per token from the model shape.
  Limit = measured FLOP/s for the dtype. Roofline % = measured / limit.

Device limits are measured on the same machine in the same session with a copy probe (bandwidth)
and a vendor GEMM probe (FLOP/s). Spec-sheet values are recorded for reference only.

v0.1.0 targets are set as roofline % in [plan/scope.md](../plan/scope.md). No measured numbers exist
yet.

## 3. Interleaved A/B

Rented and shared machines vary run to run. To compare A and B (two commits, or ULIE vs another
engine):

1. Same machine, same session, same model files, same dtype, same prompts.
2. Run A, B, A, B, ... at least 3 pairs. Never all A then all B.
3. Report the median and min-max of each, and the median of the per-pair ratios.
4. Measure the noise band first: A vs A. A difference inside the noise band is "no change".

## 4. Environment capture

Recorded automatically in the results JSON ([test kit](test-kit.md)):

| Item | Why |
|---|---|
| ULIE version, commit, build type, compiler, GPU targets | What was measured |
| OS, driver, CUDA/ROCm runtime | Software stack |
| CPU model, SIMD level chosen, RAM | Host |
| GPU name, arch, memory, clocks, temperature, power limit, throttle reasons (before and after) | Hardware state |
| Other GPU processes present | Interference |
| All settings (max-num-seqs, token budget, block size, caches on/off) | Configuration |
| Other engine's version and settings (when comparing) | Fair comparison |

## 5. Workloads

Standard scenarios are the `ulie bench` set: batch-1 decode, 8 and 32 concurrent users, prefill 512
and 4,096, prefix hit ([test kit](test-kit.md)). Online comparisons with other engines use one
pinned load client for all engines (ADR-0021). Warm-up (graph capture, autotuning) is excluded and
reported on its own.

## 6. Reporting

| Do | Do not |
|---|---|
| State machine, model, dtype, settings, date, commit | Quote a number without its results file |
| Show median and min-max | Show the best run only |
| Show roofline % and absolute | Compare runs from different sessions as an A/B |
| List what was not tested and what got slower | Tune other engines badly or leave them on defaults without saying so |
| Keep failed optimisations in the optimisation log | Delete results that look bad |

Results files go to `results/<version>/<machine_label>/`. Santhosh reviews them before they are
committed.
