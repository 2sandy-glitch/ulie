# Timeline: 2026-11-30 to 2026-12-24

**Owner:** Santhosh · **Status:** accepted · **Last updated:** 2026-11-30 · **Applies to:** v0.1.0 (December 2026)

The dated plan for v0.1.0, fixed by decision [D26](../decisions.md). What is in the release: [scope.md](scope.md). The tasks behind each day: [tasks.md](tasks.md). Progress: [status.md](status.md).

![ULIE v0.1.0 timeline: 18 development days, 2 buffer days, 5 testing days, go/no-go on 2026-12-24](../images/ulie-timeline.svg)

## 1. Phases

| Phase | Dates | Days | Rule |
|---|---|---|---|
| Development | 2026-11-30 (Mon) to 2026-12-17 (Thu) | 18 | Build the Must list, tests first |
| Buffer | 2026-12-18 (Fri) to 2026-12-19 (Sat) | 2 | Fixes and docs only. No new features |
| Testing | 2026-12-20 (Sun) to 2026-12-24 (Thu) | 5 | Run the test kit on Santhosh's own hardware and OS matrix |
| Go/no-go | 2026-12-24 (Thu) | - | Santhosh decides; he tags the release on the site |

## 2. Checkpoints

| Checkpoint | Due | What is true when it passes |
|---|---|---|
| **CP0** Base, build system, CI | 2026-12-01 | Project base and docs in place; CMake presets configure on Linux, Windows and macOS; CPU CI green; CUDA and HIP compile-only jobs green; guard checks active |
| **CP1** First CPU token | 2026-12-04 | Qwen3-0.6B greedy output on CPU (FP32) exactly matches Hugging Face |
| **CP2** Serving core on CPU | 2026-12-07 | Paged KV, S3 scheduler port, continuous batching and the OpenAI API with SSE all work on CPU |
| **CP3** CUDA and HIP backends | 2026-12-12 | Own kernels and vendor GEMM pass CPU-twin tests on the dev GPU; all NVIDIA and AMD targets compile; fallback chain tested |
| **CP4** Test kit and hardening | 2026-12-15 | `ulie doctor`, `selftest` and `bench` write results JSON; prefix cache and chunked prefill pass invariance tests; fuzz and mutation tests in CI |
| **CP5** Feature freeze | 2026-12-17 | Every Must done-check passes; `v0.1.0-rc.1` built by CI |

## 3. Day by day

| Day | Date | Weekday | Phase | Goal | Checkpoint | Done-check |
|---|---|---|---|---|---|---|
| 1 | 2026-11-30 | Mon | Development | Project base; CMake presets and CI skeleton; pinned dependencies (T01, T02) | CP0 | Presets configure on 3 OS in CI; CPU jobs build and run `ctest` |
| 2 | 2026-12-01 | Tue | Development | Core types, logger, CLI and config; guard checks (T03-T05) | **CP0 due** | Core unit tests green on all CPU jobs; planted vendor include fails CI |
| 3 | 2026-12-02 | Wed | Development | HF golden tools and locked goldens; safetensors reader (T06, T07) | CP1 | Goldens locked by Santhosh; Qwen3-0.6B loads; malformed files refused |
| 4 | 2026-12-03 | Thu | Development | Config normaliser and registry; tokenizer shim and chat template (T08, T09) | CP1 | Token ids and chat template output equal HF |
| 5 | 2026-12-04 | Fri | Development | CPU kernels with SIMD dispatch and BLAS; CPU forward and `ulie generate` (T10, T11) | **CP1 due** | Greedy output equals HF exactly; per-layer diffs in tolerance |
| 6 | 2026-12-05 | Sat | Development | Paged KV block pool; S3 scheduler port (T12, T13) | CP2 | C++ trace replay equals the S3 oracle step by step |
| 7 | 2026-12-06 | Sun | Development | Paged attention on CPU; engine loop (T14, T15) | CP2 | Batched equals unbatched exactly; ThreadSanitizer clean |
| 8 | 2026-12-07 | Mon | Development | Sampler; OpenAI API with SSE (T16, T17) | **CP2 due** | `openai` SDK test passes on the CPU server |
| 9 | 2026-12-08 | Tue | Development | `/metrics`; device layer, capability detection and fallback chain (T18, T19) | CP3 | Caps reported; forced fallback logs and does not crash |
| 10 | 2026-12-09 | Wed | Development | CUDA/HIP backend base; vendor GEMM and CPU-twin harness (T20, T21) | CP3 | Same source builds with `nvcc` and `hipcc`; GEMM passes its grid |
| 11 | 2026-12-10 | Thu | Development | Elementwise, norm and RoPE kernels; paged KV write and decode attention (T22, T23) | CP3 | All these kernels pass CPU-twin grids on the dev GPU |
| 12 | 2026-12-11 | Fri | Development | Paged prefill and GPU sampler; GPU forward behind `ulie serve` (T24, T25) | CP3 | GPU greedy equals HF except recorded near-ties |
| 13 | 2026-12-12 | Sat | Development | All GPU targets compile with resource reports; fallback chain tests on GPU (T26, T27) | **CP3 due** | sm_75 to sm_120 + PTX and five gfx targets compile in CI |
| 14 | 2026-12-13 | Sun | Development | `ulie doctor`, `selftest`, `bench` and results JSON (T28, T29) | CP4 | Results JSON validates on CPU and on the dev GPU |
| 15 | 2026-12-14 | Mon | Development | Chunked prefill; hash prefix cache (T30, T31) | CP4 | Output equal with each feature on and off |
| 16 | 2026-12-15 | Tue | Development | Fuzz and invariance suite; mutation self-test and failure paths (T32, T33) | **CP4 due** | Fuzzers in CI; every planted bug caught |
| 17 | 2026-12-16 | Wed | Development | Catch-up or one stretch item; user docs with real commands (T34, T35) | CP5 | Earlier done-checks all pass; docs commands run in CI |
| 18 | 2026-12-17 | Thu | Development | Feature freeze and release candidate (T36) | **CP5 due** | All Must done-checks green; `v0.1.0-rc.1` built |
| 19 | 2026-12-18 | Fri | Buffer | Fixes and docs only (B1) | - | Each fix has a test; CI green |
| 20 | 2026-12-19 | Sat | Buffer | Fixes and docs only; `rc.2` if needed (B1) | - | Testing kit packaged for each OS |
| 21 | 2026-12-20 | Sun | Testing | Run the kit on the first machines (X1) | - | Results JSON per machine; matrix rows filled |
| 22 | 2026-12-21 | Mon | Testing | Continue the machine matrix (X1) | - | Failures filed with results JSON attached |
| 23 | 2026-12-22 | Tue | Testing | Continue the machine matrix; fix only release blockers (X1) | - | Blocker fixes re-tested on the failing machine |
| 24 | 2026-12-23 | Wed | Testing | Finish the matrix; draft release notes (X1) | - | Every owned machine has a row; known issues written |
| 25 | 2026-12-24 | Thu | Testing | Last runs; release go/no-go (X1, R1) | Go/no-go | Santhosh decides by the [release criteria](../developer-guide/releasing.md) |

Testing follows [test-plan-dec-20-24.md](../testing/test-plan-dec-20-24.md) and fills [compatibility-matrix.md](../testing/compatibility-matrix.md). A device that fails in testing is marked "failed" or "fallback only" in the matrix. It does not block the release unless the CPU path or the dev GPU path fails.

## 4. Risks to the timeline

| # | Risk | Effect | Mitigation |
|---|---|---|---|
| 1 | 18 days for work the old backlog sized at about 64 weeks | Checkpoints slip | AI agents write code against locked goldens; two review lanes; slip rule below applied the same day a checkpoint is missed |
| 2 | AMD kernels only compile in CI; nothing runs on AMD before 2026-12-20 | HIP bugs found late | One source with `gpu_compat.h` (spike S2 rules); warp size from caps; CPU-twin grids ready to run on Santhosh's AMD machines; fallback chain keeps the server up |
| 3 | Dev GPU access (Kaggle quota, driver version, CUDA 12 vs 13) | GPU days 10-13 blocked | CUDA 12.x preset kept; GPU-free work (test kit, chunked prefill, docs) can move forward into a blocked day |
| 4 | Toolchains on Windows, macOS and arm64 (MSVC, Rust shim, BLAS choice) | CI red on one OS for days | T01 and T09 build on every CPU runner from the start; an OS that stays red for more than a day is marked known-issue, not hidden |
| 5 | Owner review time | Core code merges unread or waits | Core-lane tasks are small; plumbing merges on green CI; review happens the same day |

## 5. Slip rule

1. Cut stretch items first.
2. Then move chunked prefill and the prefix cache to v0.2.
3. Never cut correctness tests.

A checkpoint more than one day late triggers the next cut. Each cut is written in [status.md](status.md) with the date and the reason. The go/no-go date does not move; scope does.
