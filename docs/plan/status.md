# Status

**Owner:** Santhosh · **Status:** accepted · **Last updated:** 2026-12-21 · **Applies to:** v0.1.0-v0.6.0 (December 2026)

Where each module stands. Updated at the end of every development day (2026-11-30 to 2026-12-17), then daily during buffer and testing. Tasks: [tasks.md](tasks.md). Dates and tracks: [timeline.md](timeline.md). Scope and gates: [scope.md](scope.md).

**Status values:** not started · in progress · done (done-check passes in CI) · blocked (reason in notes) · moved (to a later release, reason in the cut log)

## 1. Modules

| Module | Design | Tasks | Status | Updated | Notes |
|---|---|---|---|---|---|
| Build and CI | [developer-guide/building.md](../developer-guide/building.md) | T01, T02, T05, T26, ST5 | in progress (branches feat/T01-cmake-ci, feat/T02-deps-format, feat/T05-guards) | 2026-12-01 | T01: presets, Makefile, developer image, on-demand CI (D36); awaiting review and merge. T02 in progress (branch feat/T02-deps-format, stacked on T01): pinned GoogleTest, CLI11, nlohmann/json, cpp-httplib; local checks pass, CI not yet run. T05 in progress (branch feat/T05-guards, stacked on T04): vendor-isolation and golden-lock scripts, CI `guards` job, `golden-approved` label, pre-commit hook (`make hooks`), `ctest -L guards`, sanitizers halt on first report; local checks pass on the laptop (GCC WERROR, ASan, TSan); CI not yet run; not committed T26 (`feat/T26-gpu-targets`): the CI GPU jobs build all default targets (sm_75 to sm_120 plus PTX; gfx90a, gfx942, gfx1030, gfx1100, gfx1151) and run `scripts/gpu_resource_report.py`: registers, spills, shared memory and theoretical occupancy per kernel and target, saved as an artifact; a spill over `cmake/gpu_resource_limits.json` fails the job. Checked on the GPU server: CUDA 13.5 84 records and ROCm 7.2.4 container 60 records, 0 spills; parser tests 9/9; CI not yet run |
| core | [modules/core.md](../design/modules/core.md) | T03, T04 | in progress (T03, T04 built; merged into dev/dec-2026) | 2026-12-09 | T03: `Status`/`Result<T>`, `DType` with FP16/BF16 conversions, `TensorView`, checked maths; unit tests pass on the laptop (GCC, Clang, ASan, TSan); CI not yet run; not merged. T04 in progress (branch feat/T04-logger-cli-config, stacked on T03): JSON Lines logger, `ULIE_CHECK`, config key table, TOML/env/flag config loader, CLI11 `ulie` with `--print-config` and placeholder sub-commands; done-check passes on the laptop (GCC, Clang, ASan, TSan); CI not yet run; not committed |
| loader | [modules/loader.md](../design/modules/loader.md) | T07, T41-T44, T46 | in progress (T07, T41 merged into dev/dec-2026; T42-T44 built on their branches, not merged; T44 blocked on #42) | 2026-12-21 | T07: strict safetensors reader (mmap with read fallback, sharded index, 100 MB header cap, checked arithmetic, no holes or overlaps, dtype allow-list), pickle refusal, own SHA-256 and a pinned manifest for Qwen3-0.6B, libFuzzer target. Local checks pass on the laptop (GCC WERROR, ASan, TSan, real Qwen3-0.6B load and hash check, 60 s fuzz run); CI not yet run; not committed T41: strict GGUF v2/v3 reader (`GgufFile`): caps, checked arithmetic, alignment, packed data section, 20 ggml block layouts; 11 malformed-file tests including every truncation; opens Qwen3-0.6B Q8_0 and Q4_K_M (pinned manifests, mapped and read); `gguf_fuzz` with seeds and dictionary, 1.5M runs clean in 60 s, a planted missing bounds check found in seconds |
| models | [modules/models.md](../design/modules/models.md) | T08, T11, ST6, T39, T49, T61, T63 | in progress (T08, T11 built on CPU; merged into dev/dec-2026) | 2026-12-09 | T08: `ModelConfig` normaliser, architecture registry (Qwen3, Qwen2/2.5, Llama; Mistral planned v0.2), weight-name map and `validate_weights`. Done-check passes on the laptop (GCC WERROR, ASan, clang-tidy clean); real Qwen3-0.6B and tiny random Qwen3, Qwen2.5, Llama 3.2 normalise and their weights validate; CI not yet run; not committed. T11 in progress: FP32 CPU forward (`ulie::models_cpu`), greedy generation (`ulie::engine`), `ulie generate`. Done-check passes on the laptop: Qwen3-0.6B and tiny Qwen3, Qwen2.5, Llama 3.2 greedy ids exactly equal HF on all 8 golden prompts; logits and every layer within the proposed tolerances (worst 0.43 of the limit with OpenBLAS, 0.51 with the blocked GEMM); tolerances still a proposal and goldens uncommitted (T06); CI not yet run; not committed |
| tokenizer | [modules/tokenizer.md](../design/modules/tokenizer.md) | T09, T66 | in progress (T09 built; merged into dev/dec-2026) | 2026-12-09 | T09: Rust shim over HF tokenizers 0.23.2 + C++ `Tokenizer`, `StreamingDecoder`, `ChatTemplate` with step/output/time limits. On the laptop (GCC 15 and Clang 21 with `-DULIE_WERROR=ON`, ASan+UBSan, TSan): golden ids, decode, streaming and chat template equal HF for all 4 registry models (8 prompts each); 179/179 ctest. Chat template engine (minijinja) pending Santhosh's decision on RFC-0001. Done-check item "shim builds on all CPU jobs" needs a CI run (Linux, Windows, sanitizers, CUDA, HIP jobs install pinned Rust; not yet run); goldens still uncommitted (T06); not committed |
| ops-registry | [modules/ops-registry.md](../design/modules/ops-registry.md) | T10, T19, T27, T48, T53 | in progress (T10, T19 built on CPU; merged into dev/dec-2026) | 2026-12-11 | T10 part: `OpKind`, `SimdLevel`, fallback chain walk `select_impl` with skip/choice log lines. T19 in progress: device layer 1 (`Device`, `DeviceCaps`, `Buffer`, `Stream`, `Event`, `DeviceRegistry`), GPU arch tables, `OpsRegistry` with caps needs, ranks, dtypes, `ULIE_FORCE_IMPL` (`force-impl`), dtype check at load, `ulie doctor` (text and `--json`). Local checks on the laptop listed in the T19 report; CUDA preset compiles with pip-wheel nvcc 13.5 and reports 0 devices cleanly; HIP not built here; CI not yet run; not committed. T27 (`feat/T27-gpu-fallback`): the GPU model selects its kernels through the registry with `force-impl`; with the vendor GEMM off, the decode kernel off, both, or an unknown forced GEMM, GPU ids equal the HF goldens on the A4000 (4 models, alone and through the engine, 32/32) and each choice is logged. RTX 3050 run left for the testing days |
| backend-cpu | [modules/backend-cpu.md](../design/modules/backend-cpu.md) | T10, T14, T37, T42, T43, T47 | in progress (T10, T14 built; merged into dev/dec-2026) | 2026-12-09 | T10: CPU feature detection, scalar references for embedding, RMSNorm, RoPE (+ Llama 3 inv_freq), SiLU-mul, add, softmax, dot/axpy, argmax, BF16/FP16 convert; AVX2, AVX-512, NEON variants picked at run time and logged; `ULIE_CPU_SIMD` override; OpenBLAS or blocked GEMM; dense causal GQA attention. Done-check passes on the laptop (i5-9500, AVX2: GCC and Clang WERROR, ASan, TSan, BLAS and no-BLAS builds); AVX-512 and NEON compile but have not run on hardware; CI not yet run; not committed. T14 in progress: CPU paged KV storage (per-layer NHD blocks, D30), paged KV write, paged attention bit-identical to the dense attention (now per-token dot/softmax/axpy), flattened-batch `forward_paged`, paged greedy by default (`--kv-cache`). Done-check passes on the laptop: all 4 golden models x 8 prompts give exact ids and bit-identical logits and activations paged vs contiguous; the 8 prompts batched (3 schedules) are bit-identical to each alone with the blocked GEMM; OpenBLAS is not row-invariant, so batched != alone in the last bits with BLAS. CI not yet run; not committed |
| backend-cuda-hip | [modules/backend-cuda-hip.md](../design/modules/backend-cuda-hip.md) | T19, T20, T21, T25, T53, T58, T59 | in progress (T20 on `feat/T20-cuda-hip-base`, T21 on `feat/T21-vendor-gemm`) | 2026-12-11 | T19: `GpuDevice` (probe, caps, checks, buffers, streams, events, sticky errors). T20: `gpu_compat.h` warp/block helpers and ballot, `gpu_errors.h` error classes, Device API v2 (RFC-0002, issue #28: copies, pinned host memory, stream waits); checked on the RTX A4000 (sm_86): 747/747 tests with the cuda preset and `-Werror`; the binary needs no GPU library at load; HIP compiles and links for gfx90a and gfx1100 in the ROCm 7.2.4 container (same as the CI job).. T21: cuBLAS/hipBLAS loaded at run time (RFC-0003, issue #29), GPU GEMM (`cublas` rank 1, `generic` rank 3), CPU-twin harness with poison buffers; both GEMMs 1730/1730 grid cases on the A4000, 756/756 tests. No AMD GPU run. T25 (`feat/T25-gpu-forward`): `GpuLlamaModel` (FP32 weights uploaded once, paged KV, fixed-address step inputs) and `GpuModelRunner` behind `ulie serve --device cuda:N`; on the A4000 the GPU ids equal the HF goldens (4 models, alone and through the engine, 0 near-ties) and a one-time Qwen2.5-3B-Instruct reference (8/8 prompts); `openai` SDK test passes on the GPU server; cuda preset 762/762, cpu preset 716/716 |
| kernels | [modules/kernels.md](../design/modules/kernels.md) | T22, T23, T24, T38, T47, T48, T54, T60, T62 | in progress (T22 merged; T23 in PR #36; T24 on `feat/T24-prefill-sampler`) | 2026-12-09 | T22: embedding, RMSNorm, add, SiLU-mul, RoPE (FP32, CUDA and HIP from one source) pass their CPU-twin grids on the A4000 (add, embedding, RoPE bit for bit); warp-rules guard in ctest and pre-commit. T23: paged KV write (bit for bit) and paged attention (within a derived FP32 bound) pass the shuffled-page grid on the A4000; HIP compiles for wave64 and wave32. T24: simple paged prefill attention (tiles of 8 tokens share key reads) passes the same grid |
| kv-cache | [modules/kv-cache.md](../design/modules/kv-cache.md) | T12, T31, ST2, ST3, T51, T56 | in progress (T12, T14, T31 built; merged into dev/dec-2026) | 2026-12-09 | T12: `ulie::kv_cache` with the block pool (ref counts, free and evictable LRU lists), block tables with copy-on-write fork, SipHash-2-4 block hash version 1 with locked vectors, staged block-table diffs (D28), CSR int32 export and the FR-S11 `KvManager` interface. Done-check passes on the laptop: invariant after every step of the seeded property test and of a 60 s libFuzzer run, GCC WERROR, ASan, TSan, clang-tidy. CI not yet run. T14: the CSR page table drives the CPU backend's paged storage; see backend-cpu. T31: prefix cache (attach cached blocks on admission, incremental registration, LRU reuse of freed blocks, hit counters in `/metrics`); on equals off bit for bit on the tiny Qwen3 incl. evictions and preemptions; Qwen3-0.6B same text on and off |
| scheduler | [modules/scheduler.md](../design/modules/scheduler.md) | T13, T30, T40, T55 | in progress (T13, T30, T31 built; merged into dev/dec-2026) | 2026-12-09 | T13: `ulie::scheduler`, a port of the spike S3 token-budget scheduler: request state, `StepPlan` with a JSON form, running-first then FCFS admission, chunked prefill from the budget, optional long-prefill cap, recompute preemption of the latest admitted request through `KvManager`, no-evict admission mode, `Executor` seam with a `FakeExecutor`. Done-check passes on the laptop: the C++ trace replay equals the S3 oracle at 748 of 748 steps across 5 traces, including 75 recompute preemptions, with invariants after every step; seeded random-workload property test in both admission modes. CI not yet run. T30: `enable_chunked_prefill` switch and `chunked-prefill` key; chunking off refuses what cannot run whole (400); output with chunking on equals off, bit for bit, on the tiny Qwen3 (3 configurations) and through `ulie serve` on Qwen3-0.6B |
| engine-loop | [modules/engine-loop.md](../design/modules/engine-loop.md) | T15, ST1, T55 | in progress (T15 built on CPU; merged into dev/dec-2026) | 2026-12-11 | T11/T14 reference paths; T15: `Engine` with one engine thread at depth 1, continuous batching over the T13 scheduler, T14 paged forward and T16 sampler, state rows, diff-built page table (D28), cancel/drain/shutdown; `BatchEngine` behind `ulie serve`. Done-check on the laptop: batched == alone exactly (blocked GEMM) incl. recompute preemption; random cancels return every block and row; ThreadSanitizer run listed in the commit. Staging ring (D29) waits for the GPU loop (T25). CI not yet run; not pushed. T25: `ModelRunner` interface, shared `StepBatch`, `Engine::RunnerFactory`; the GPU runner samples on the host for now |
| sampler | [modules/sampler.md](../design/modules/sampler.md) | T16, T24, ST4, T65 | in progress (T16 built on CPU, merged; T24 GPU sampler on `feat/T24-prefill-sampler`) | 2026-12-09 | T16: `ulie::sampler` with own Philox4x32-10 (Random123 known-answer vectors pass), `DrawKey{seed, stream, position}` (D29), `SamplingParams` with range checks, the FR-D03 chain (mask/bias, temperature, top-k, top-p, min-p, draw; temperature 0 = arg-max), NaN/Inf fails the request, `StopChecker` (EOS and stop ids, `max_tokens`, stop strings with hold-back); `engine::sample_generate`; `ulie generate --temperature --top-k --top-p --min-p --seed --stop`. Done-check passes on the laptop: chi-square p > 0.01 on 10k seeded draws, same seed gives the same text on tiny Qwen3 and Qwen3-0.6B, temperature 0 equals greedy. CPU only; GPU sampler is T24; the engine loop (T15) wiring is left to T15. CI not yet run. Not committed T24: GPU sampler picks the CPU's token on every row of the grid (vocab up to 151936, ties, masks, bias) on the A4000 |
| server-api | [modules/server-api.md](../design/modules/server-api.md) | T17, T33, ST3, ST4, T40, T65-T68 | in progress (T17 built; merged into dev/dec-2026) | 2026-12-09 | T17: `ulie::server` (EngineChannel with a one-thread `SerialEngine` over the T11 CPU path and a fake engine for tests; strict request parsing and limits; OpenAI JSON and SSE; error envelope; bearer keys with constant-time compare; bounded queue 503 + Retry-After; disconnect cancel; drain) and `ulie serve`. Done-check on the laptop: pinned `openai` 3.61.0 SDK test passes 15/15 against the fake engine and against the tiny random Qwen3 on CPU; GCC WERROR, ASan, TSan, format, clang-tidy. Greedy only until T16, one request at a time until T15; `/metrics` has two gauges until T18. CI not yet run. Not committed |
| observability | [modules/observability.md](../design/modules/observability.md) | T18 | built (T18; merged into dev/dec-2026) | 2026-12-09 | T18: own metrics registry and Prometheus writer; vLLM-style serving metrics on `/metrics`; engine queued/scheduled/first-token times; one finish line per request with queue, prefill, TTFT, inter-token and end-to-end times. Strict text-format checker in tests; TSan clean (56/56); full suite 720/720. Laptop load check: TTFT = queue + prefill within 5 ms. Also fixes T15 burst admission (free running slots count before the queue bound) |
| test-kit | [modules/test-kit.md](../design/modules/test-kit.md) | T28, T29, T50 | in progress (T28 on `feat/T28-selftest`, T29 on `feat/T29-bench`) | 2026-12-11 | T28: `ulie::testkit` (results file with merge and atomic write, schema 1 and its checker, machine facts, CPU and GPU kernel checks, golden checks with the locked tolerance rules and the logit error at the golden top-k ids), `ulie doctor --output` and `ulie selftest` (`--suite quick|full`, `--golden`, `--output`, `--label`, `--json`). On the RTX A4000 (sm_86, CUDA 13.5): `selftest --suite full` with tiny-qwen3 and qwen3-0.6b gives 46 passed, 0 failed, 3 skipped (CPU ops whose only kernel is the reference); ids equal HF on every prompt on the CPU and the GPU with 0 near-ties, largest logit error 2.9e-5 (qwen3-0.6b); cuda preset 787/787, cpu preset 733/733, sdk 3/3. Not built: `--mutants`, attention kernel checks (#47), `bench` (T29). HIP not compiled; CI not yet run. T29: `ulie bench` with measured device limits, kernel bandwidth and decode-b1, prefill-512, serve-8 through the engine as % of the roofline, each behind a correctness gate; on the A4000 Qwen3-0.6B decodes at 80.5 tokens/s (62.8% of roofline) and Qwen2.5-3B at 22.9 tokens/s (91.3%), all gates pass; serve-32, prefill-4096, prefix-hit and GPU clock capture not built |
| Tests (golden, twin, fuzz, invariance) | [developer-guide/testing.md](../developer-guide/testing.md) | T06, T32, T33 | in progress (T06 goldens locked (#102); T32 on `feat/T32-fuzz-invariance`; T33 on `feat/T33-mutation-failure-paths`) | 2026-12-10 | T06: `tools/golden/` script, pinned requirements, model list (Qwen3-0.6B, tiny Qwen3, Qwen2.5, Llama 3.2 at pinned shas), prompt corpus, hash check, `make goldens`; goldens generated on the laptop (14 MB, two runs byte-identical) and left uncommitted for Santhosh to review and lock; tolerance table is a proposal; not committed T32: five libFuzzer targets (safetensors, KV ops, model config, request JSON, chat templates) with seeds and dictionaries, `scripts/run_fuzzers.sh` and a CI `fuzz` job (60 s each); a planted off-by-one in the token-id check is found in under a minute; `make invariance` (batch, chunking, prefix cache, preemption) 8/8 on the laptop including Qwen3-0.6B T33: mutation self-test, planted bugs in `rms_norm`, `rope`, `silu_mul`, `softmax` and `gemm` each fail the golden check on all four golden models while the correct kernels pass; out of memory at model load, paged KV creation and an engine step gives `kResourceExhausted`, not a crash (RLIMIT_AS child tests on Linux, a throwing `gemm` in the engine test); disconnect cancel was already tested in T17. GPU kernels are not yet mutated (needs the GPU, #38) |
| User docs | [docs/README.md](../README.md) | T35 | not started | 2026-11-30 | Project base docs written 2026-11-30 |
| Multi-GPU (layer split, TP=2) | [ADR-0025](../adr/0025-multi-device-process-model.md) | T57-T60 | not started | 2026-11-30 | Runs on Kaggle 2x T4 |
| RFCs for new third-party code | [rfcs/README.md](../rfcs/README.md) | T45, T52, T57, T64 | not started | 2026-11-30 | Marlin-style INT4, FlashInfer, communicator, grammar engine |

## 2. Checkpoints

| Checkpoint | Due | Status | Passed on | Notes |
|---|---|---|---|---|
| CP0 Base, build system, CI | 2026-12-01 | passed | by 2026-12-13 | Covered by the v0.1.0 gate (T34) |
| CP1 First CPU token | 2026-12-04 | passed | by 2026-12-13 | Covered by the v0.1.0 gate (T34) |
| CP2 Serving core on CPU | 2026-12-07 | passed | by 2026-12-13 | Covered by the v0.1.0 gate (T34) |
| CP3 CUDA and HIP backends | 2026-12-12 | passed | by 2026-12-13 | Covered by the v0.1.0 gate (T34) |
| CP4 Test kit and hardening | 2026-12-12 | passed | by 2026-12-13 | Moved from 2026-12-15 by D37; covered by the v0.1.0 gate (T34) |
| CP5 Feature freeze | 2026-12-17 | missed | | v0.2-v0.6 gates did not pass by 2026-12-17; D46 (2026-12-22): no cut; gates pass on their done-checks, no fixed dates |
| Go/no-go | 2026-12-24 | not started | | |

## 3. Versions

Gates: [scope.md §4](scope.md#4-versions). Santhosh tags each version in order once its gate passes.

| Version | Theme | Tracks | Gate task | Target | Status | Tagged on | Notes |
|---|---|---|---|---|---|---|---|
| v0.1.0 | First release | A | T34 | 2026-12-11..12 | released | 2026-12-15 | [results/v0.1.0](../../results/v0.1.0/README.md); tag `v0.1.0` on `main`, GitHub Release; repo public the same day |
| v0.2.0 | Serving basics | A, B, C | T69 | when T69 passes (D46) | in progress | | T37 built on its branch; next: BF16 weights (#59), serve speed (#130) |
| v0.3.0 | Big models on small cards | B, A | T70 | when T70 passes (D46) | in progress | | T41 merged; T42-T44 on branches; FP8 KV experimental on Ampere |
| v0.4.0 | Speed | A | T71 | 2026-12-16 | not started | | |
| v0.5.0 | More models and GPUs | B, D | T72 | 2026-12-16 | not started | | Multi-GPU on Kaggle 2x T4 |
| v0.6.0 | API breadth | C | T73 | 2026-12-14 | not started | | |

## 4. Tasks for v0.2.0 to v0.6.0

T01-T36 are tracked through the module table above. Details of every task: [tasks.md](tasks.md).

| Task | Title | Version | Track | Target day | Status | Notes |
|---|---|---|---|---|---|---|
| T37 | Sliding-window attention on CPU | v0.2 | B | 8 | built, PR pending | `feat/T37-sliding-window`: window mask in dense and paged CPU attention, blocks outside the window freed, Qwen2/Qwen3 window config; tiny-qwen2.5-swa golden (window 3 on layer 1) equals HF, ids exact on 8 prompts; golden files locked 2026-12-24. The GPU model refuses windowed models until T38 |
| ST6 | Mistral through the Llama-layout builder | v0.2 | B | 9 | not started | Was stretch |
| ST8 | 16-bit weights on the GPU | v0.2 | A | - | in progress | #59; branch `feat/ST8-bf16-weights`: built and measured. Qwen3-0.6B BF16/FP16 ids equal HF on 8/8 prompts; Qwen2.5-3B decode 19.5 -> 28.7 tok/s ([results](../../results/models/2026-12-22-pc-1-bf16-weights/README.md)). Waits for the 16-bit tolerance rule (D27) |
| T38 | Sliding window in GPU kernels | v0.2 | B | 12 | not started | |
| T39 | Mistral-7B on the A4000 | v0.2 | B | 13 | not started | |
| ST1 | CUDA and HIP graphs for decode | v0.2 | A | 14 | not started | Was stretch |
| ST7 | Split-KV decode attention | v0.2 | A | - | in progress | #65; branch `feat/ST7-split-kv`: built and measured; Qwen3-0.6B decode at ~3,410 tokens 2.2x ([results](../../results/models/2026-12-22-pc-1-split-kv/README.md)); goldens equal HF with split forced on and off |
| ST2 | int8 KV cache | v0.2 | A | 14 | not started | Was stretch |
| ST3 | `n` > 1 with copy-on-write | v0.2 | A | 14 | not started | Was stretch |
| ST4 | logprobs | v0.2 | A | 14 | not started | Was stretch |
| T40 | Admission control | v0.2 | A | 15 | not started | Design in #155; step-time model #156 |
| ST5 | Docker images (CPU, CUDA, ROCm) | v0.2 | C | 16 | not started | Was stretch |
| T41 | GGUF reader | v0.3 | B | 4 | done | Merged 2026-12-15; safe-Rust parser behind `ULIE_GGUF_RUST` (D41, off by default; follow-ups #151) |
| T42 | GGUF dequant F32, F16, BF16, Q8_0 | v0.3 | B | 5 | in progress | Built on `feat/T42-gguf-dequant`, not merged |
| T43 | GGUF K-quants Q4_K, Q5_K, Q6_K | v0.3 | B | 6 | in progress | Built on `feat/T43-gguf-kquants`, not merged |
| T44 | GGUF model load and Q4_K_M vs llama.cpp | v0.3 | B | 7 | blocked | Built on `feat/T44-gguf-model`; needs a locked llama.cpp reference (#42, procedure in the issue) |
| T45 | RFC: Marlin-style INT4 GEMM | v0.3 | B | 10 | not started | |
| T46 | INT4 loader: GPTQ and AWQ | v0.3 | B | 11 | not started | |
| T47 | INT4 dequant GEMV | v0.3 | B | 12 | not started | |
| T48 | Marlin-style INT4 GEMM | v0.3 | B | 14 | not started | |
| T49 | INT4 end to end on the A4000 and the 3050 | v0.3 | B | 14 | not started | |
| T50 | Quality report vs FP16 | v0.3 | B | 15 | not started | |
| T51 | FP8 KV cache (experimental) | v0.3 | A | 15 | not started | |
| T52 | RFC: FlashInfer fast path | v0.4 | A | 13 | not started | |
| T53 | FlashInfer fast path | v0.4 | A | 15 | not started | |
| T54 | Own FlashAttention-style prefill | v0.4 | A | 16 | not started | |
| T55 | Overlap scheduling at depth 2 | v0.4 | A | 16 | not started | |
| T56 | Radix prefix index | v0.4 | A | 17 | not started | |
| T57 | RFC: multi-GPU communicator | v0.5 | D | 12 | not started | |
| T58 | Layer split across GPUs | v0.5 | D | 14 | not started | |
| T59 | TP=2 communicator | v0.5 | D | 14 | not started | |
| T60 | TP=2 sharded attention and MLP | v0.5 | D | 16 | not started | |
| T61 | MoE naive expert path | v0.5 | B | 15 | not started | |
| T62 | MoE grouped GEMM | v0.5 | B | 16 | not started | |
| T63 | MoE real-weight proof | v0.5 | B | 17 | not started | |
| T64 | RFC: grammar engine | v0.6 | C | 9 | not started | |
| T65 | Structured outputs (JSON schema) | v0.6 | C | 11 | not started | |
| T66 | Tool calls, Qwen/Hermes style | v0.6 | C | 12 | not started | |
| T67 | Anthropic Messages API | v0.6 | C | 13 | not started | |
| T68 | Responses API subset | v0.6 | C | 14 | not started | |
| T69 | v0.2.0 gate | v0.2 | A | 15-16 | not started | |
| T70 | v0.3.0 gate | v0.3 | B | 15 | not started | |
| T71 | v0.4.0 gate | v0.4 | A | 17 | not started | |
| T72 | v0.5.0 gate | v0.5 | D | 17 | not started | |
| T73 | v0.6.0 gate | v0.6 | C | 15 | not started | |

## 5. Cut log

Every scope cut under the [slip rule](timeline.md#7-slip-rule): date, item, moved to (experimental or v0.7+), reason.

| Date | Item | Moved to | Reason |
|---|---|---|---|
| - | none yet | - | - |

## 6. Daily log

One line per day: what passed, what did not, what is next.

| Date | Done | Not done | Next |
|---|---|---|---|
| 2026-11-30 | Project base docs, plan and decisions D23-D37 (D37: v0.1-v0.6 in December, four tracks) | Engine code not started | T01 CMake presets and CI skeleton |
| 2026-11-30 | T01 on branch feat/T01-cmake-ci: CMake presets, Makefile, developer build image, CI workflow (on demand, labels, tags), `ulie --version` stub, CUDA/HIP compile stub | CI not yet run; not merged | Santhosh reviews T01; then T02 pinned libraries and format checks |
| 2026-11-30 | T02 on branch feat/T02-deps-format: GoogleTest 1.18.0, CLI11 2.7.2, nlohmann/json 3.12.0, cpp-httplib 0.69.0 pinned by SHA-256; tests on GoogleTest; GCC, Clang, ASan and TSan builds pass on the laptop | CI not yet run; not merged | Santhosh reviews T01 and T02 |
| 2026-12-01 | T03 on branch feat/T03-core-types (stacked on T02): `Status`/`Result<T>`, `DType` and FP16/BF16 conversions (all 65536 patterns round-trip), `TensorView` with checked sizes, checked add/mul; 63 tests pass with GCC 15 and Clang 21 (`-Werror`), ASan+UBSan and TSan; clang-format and clang-tidy clean | CI not yet run; not merged | Santhosh reviews T03; then T04 logger, CLI and config |
| 2026-12-15 | v0.1.0 tagged and released; repo public; T41 GGUF reader, safe-Rust parser (D41), folder layout (#49) and Qwen2.5-3B results merged into dev | T37, T42-T44 not merged | v0.2 |
| 2026-12-18 | Development moved to a new CPU-only dev server; CPU build 806/806 pass, 59 skipped (no goldens, no GPU, NEON on x86) | No GPU run (GPU server busy) | status update, #59 |
| 2026-12-20 | Serving study filed as #155-#158 (admission, step-time model, `cached_tokens` bug, API conformance); MoE plan #160; D42-D44 recorded on `docs/D42-hosted-beta` (draft PR #159, kept aside) | | |
| 2026-12-21 | CPU-engine study filed as #161, #162 and comments (T44 reference procedure on #42); this status update | CP5 missed; cut decision pending | #59 BF16 weights, T44 reference |
