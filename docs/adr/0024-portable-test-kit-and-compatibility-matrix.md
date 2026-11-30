# ADR-0024: Portable test kit and compatibility matrix

**Owner:** Santhosh · **Status:** accepted · **Last updated:** 2026-11-30 · **Applies to:** v0.1.0 (December 2026)

| Field | Value |
|---|---|
| Status | Accepted (owner direction) |
| Date | 2026-11-30 |
| Decision record | D33 in [../decisions.md](../decisions.md) |
| Supersedes / Amends | Amends ADR-0008 (tiers become validation status) and ADR-0021 (adds the kit) |

## Context
- D23 makes ULIE general. A general claim needs proof per machine.
- CI can build and test CPU on Linux, Windows and macOS, and can compile CUDA and HIP. It cannot
  run GPU kernels for free ([testing-and-benchmarking](../research/domains/testing-and-benchmarking.md) F7).
- Santhosh will run ULIE on his own GPUs, CPUs and operating systems from 2026-12-20 to
  2026-12-24 (D26). He needs one command set that works the same everywhere.
- llama.cpp keeps `test-backend-ops` and `llama-bench` as portable tools; vLLM ships `collect_env`
  for bug reports ([llama-cpp](../research/engines/llama-cpp.md), [vllm](../research/engines/vllm.md)).

## Decision drivers
- One binary, no Python, no network needed on the test machine (models are given by path).
- Results that are comparable across machines and can be committed.
- Honest status: say what was run, not what should work.

## Options considered
| Option | Pros | Cons |
|---|---|---|
| Separate test binaries and scripts per platform | Familiar | Drifts per OS; needs Python or shells that differ |
| Rented GPU CI for every target | Automated | Paid; cannot cover the owner's own hardware |
| **Subcommands in the `ulie` binary plus one results JSON; a hand-filled matrix** | Same on every OS; works offline; easy to file in a bug report | The matrix is filled by hand until a generator exists |

## Decision
- **`ulie doctor`:** no model needed. Reports OS, CPU and SIMD level, each GPU and its capability
  record (ADR-0023), driver and runtime versions, the chosen implementation for every op and
  every fallback taken. Exit code 0 if a usable device exists.
- **`ulie selftest`:** runs the kernel-vs-CPU-twin grid on each detected device, with poison and
  canary checks (ADR-0021 amendment). With `--model <path>` it also runs the golden check. With
  `--disable-fast-paths` it repeats the run on the generic chain.
- **`ulie bench`:** measures the device roofline first (memory bandwidth with a copy kernel,
  compute peak with vendor GEMM), then op and end-to-end prefill and decode. Every result is given
  as a raw number and as a % of the measured roofline. Interleaved repeats, as in the benchmarking
  guide.
- **Results JSON:** each command writes a results JSON (path from `--output`, machine label from
  `--label`) with a `schema_version`,
  the ULIE version and commit, build preset, machine and device records, and per-test pass/fail
  with measured values. The schema lives in the developer guide
  ([test-kit](../developer-guide/test-kit.md)).
- **Compatibility matrix:** one table in [testing/compatibility-matrix.md](../testing/compatibility-matrix.md),
  rows = target x OS, plus rows for each of Santhosh's machines. Each cell is one of:

| Status | Meaning |
|---|---|
| Validated by owner | Santhosh ran doctor, selftest and the golden check on this machine; results JSON linked |
| Built only | CI compiles it; nobody has run it |
| Untested | Not built or not run |

- All cells start as "untested". Only Santhosh moves a cell to "validated by owner".

## Consequences
- **Good:** one procedure for every machine; bug reports carry the same JSON.
- **Good:** support claims point to a file, not to a promise.
- **Bad:** the matrix is manual in v0.1.0; a generator from the JSON files is later work.
- **Risk:** the roofline probe is wrong on some device. Mitigation: raw numbers are always kept
  next to the %.

## How we check it
| Check | Method | First milestone |
|---|---|---|
| doctor, selftest and bench run on Linux, Windows and macOS CPU | CI smoke job | v0.1.0 |
| Results JSON validates against the schema | CI schema test | v0.1.0 |
| Every "validated by owner" cell links a results JSON | Review at go/no-go | 2026-12-24 |
| selftest fails when a kernel bug is injected | Mutation self-test (ADR-0021) | v0.1.0 |

## Links
- [ADR-0023](0023-generality-first.md), [ADR-0008](0008-platform-support-tiers.md), [ADR-0021](0021-testing-and-benchmarking-approach.md)
- [testing-and-benchmarking](../research/domains/testing-and-benchmarking.md)
- [improvements](../research/improvements.md) §5.2 (op-support CSV, tolerances)
- [testing/test-plan-dec-20-24.md](../testing/test-plan-dec-20-24.md)
