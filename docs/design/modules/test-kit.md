# Module: test kit

**Owner:** Santhosh · **Status:** planned · **Last updated:** 2026-11-30 · **Applies to:** v0.1.0 (December 2026)

Folder: `src/testkit/`. Part of [architecture v2](../README.md). Full spec and results JSON
schema: [developer-guide/test-kit.md](../../developer-guide/test-kit.md).

## Purpose

Let Santhosh prove ULIE works on any machine he has, with one binary and no Python: detect the
hardware, check correctness, measure speed against that machine's own limits, and write one
results file per machine for the [compatibility matrix](../../testing/compatibility-matrix.md)
(D33, ADR-0024).

## Commands

| Command | What it does | Needs a model |
|---|---|---|
| `ulie doctor` | Prints detected caps per device, driver and runtime versions, compiled targets, and the chosen implementation per op (with fallbacks) | No |
| `ulie selftest` | Runs every kernel against its CPU twin on a shape grid, the KV and scheduler invariants, and a tiny built-in golden model; `--mutants` also checks that broken kernels fail | No (tiny model built in) |
| `ulie selftest --model DIR` | Adds the golden test for a real model when reference outputs are present | Yes |
| `ulie bench` | Measures memory bandwidth and GEMM peak (the roofline), each kernel as % of it, and end-to-end tokens per second at 1, 8 and 32 users | Optional |

Each command writes one results JSON to the path given by `--output`, tagged with the machine
label from `--label` (no host name by default).

## Results JSON (outline)

```json
{
  "schema_version": 1,
  "machine_label": "example-machine",
  "ulie": { "version": "0.1.0", "git_commit": "...", "build": { "backends": ["cuda"] } },
  "os": { "name": "..." }, "cpu": { "simd_chosen": "avx2" },
  "devices": [ { "id": "cuda:0", "arch": "sm_75", "verdict": "usable",
                 "kernels": [ { "op": "rms_norm", "chosen": "generic", "fallbacks": [] } ] } ],
  "selftest": { "suite": "quick", "passed": 0, "failed": 0, "skipped": 0, "checks": [] },
  "bench": { "device_limits": { "measured_bandwidth_gbps": null, "measured_tflops": null } }
}
```

Numbers are measured on the machine; nothing is filled from spec sheets.

## Interface sketch

```cpp
int run_doctor(const DoctorOptions&, ResultsWriter&);
int run_selftest(const SelftestOptions&, ResultsWriter&);   // non-zero exit on any failure
int run_bench(const BenchOptions&, ResultsWriter&);
```

## Depends on

[core](core.md), [ops-registry](ops-registry.md), both backends, [kernels](kernels.md),
[kv-cache](kv-cache.md), [scheduler](scheduler.md), [observability](observability.md).

## Build days

| Day | Date | Work |
|---|---|---|
| 13 | 2026-12-12 | `doctor` and the results JSON writer |
| 14 | 2026-12-13 | `selftest` with the kernel grid and built-in tiny model |
| 15 | 2026-12-14 | `bench`: roofline probes, kernel %, end-to-end runs |

## Tests

- Results JSON validates against the schema in CI on Linux, Windows and macOS.
- `selftest --mutants` fails on every planted mutant.
- `doctor` runs on a machine with no GPU and says so.

## Use in testing week

From 2026-12-20 to 2026-12-24 Santhosh runs the kit on each of his machines; each results file
fills one row of the matrix ([test plan](../../testing/test-plan-dec-20-24.md)).

## Decisions

D27, D33, ADR-0024, [ADR-0021](../../adr/0021-testing-and-benchmarking-approach.md) (amended).
