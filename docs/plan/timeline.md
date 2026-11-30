# Timeline: 2026-11-30 to 2026-12-24

**Owner:** Santhosh · **Status:** accepted · **Last updated:** 2026-11-30 · **Applies to:** v0.1.0-v0.6.0 (December 2026)

The dated plan for the December cycle. The dates are fixed by [D26](../decisions.md); the larger scope and the parallel tracks come from [D37](../decisions.md). What is in each version: [scope.md](scope.md). The tasks behind each day: [tasks.md](tasks.md). Progress: [status.md](status.md).

![ULIE December 2026 timeline: four parallel tracks over 18 development days, version tags v0.1.0 to v0.6.0, 2 buffer days, 5 testing days, go/no-go on 2026-12-24](../images/ulie-timeline.svg)

## 1. Phases

| Phase | Dates | Days | Rule |
|---|---|---|---|
| Development | 2026-11-30 (Mon) to 2026-12-17 (Thu) | 18 | Four parallel tracks, one branch per task, tests first |
| Buffer | 2026-12-18 (Fri) to 2026-12-19 (Sat) | 2 | Fixes and docs only. No new features |
| Testing | 2026-12-20 (Sun) to 2026-12-24 (Thu) | 5 | Run the test kit on Santhosh's own hardware and OS matrix |
| Go/no-go | 2026-12-24 (Thu) | - | Santhosh decides; he tags on the site |

## 2. Checkpoints and version gates

CP0-CP5 track v0.1.0 and the freeze. Version gates track v0.2.0 to v0.6.0. Gates are defined in [scope.md §4](scope.md#4-versions).

| Checkpoint or gate | Due | Machine | What is true when it passes |
|---|---|---|---|
| **CP0** Base, build system, CI | 2026-12-01 (day 2) | CI | Project base and docs in place; CMake presets configure on Linux, Windows and macOS; CPU CI green; CUDA and HIP compile-only jobs green; guard checks active |
| **CP1** First CPU token | 2026-12-04 (day 5) | Laptop | Qwen3-0.6B greedy output on CPU (FP32) exactly matches Hugging Face |
| **CP2** Serving core on CPU | 2026-12-07 (day 8) | Laptop | Paged KV, S3 scheduler port, continuous batching and the OpenAI API with SSE all work on CPU |
| **CP3** CUDA and HIP backends | 2026-12-12 (day 13) | A4000, CI | Own kernels and vendor GEMM pass CPU-twin tests on the A4000; all NVIDIA and AMD targets compile; fallback chain tested |
| **CP4** Test kit and hardening | 2026-12-12 (day 13, was day 16) | Laptop, A4000 | `ulie doctor`, `selftest` and `bench` write results JSON; chunked prefill and prefix cache pass invariance tests; fuzz and mutation tests in CI |
| **v0.1.0 gate** (T34) | 2026-12-11..12 (day 12-13) | Laptop, CI, A4000 | All v0.1 Must done-checks pass. Santhosh tags `v0.1.0` |
| **v0.3.0 gate** (T70) | 2026-12-14 (day 15) | A4000, 3050 | Qwen3-14B INT4 on the A4000; 4B-8B INT4 on the 3050 with stated context; quality report; GGUF Q4_K_M matches llama.cpp |
| **v0.6.0 gate** (T73) | 2026-12-14 (day 15) | Laptop, A4000 | Structured outputs, tool calls, Anthropic Messages and Responses subset pass their official SDK tests on CPU and GPU servers |
| **v0.2.0 gate** (T69) | 2026-12-14..15 (day 15-16) | Laptop, A4000 | Invariance on/off for each v0.2 feature; Mistral-7B matches HF on the A4000 |
| **v0.4.0 gate** (T71) | 2026-12-16 (day 17) | A4000 | Before/after A/B tables in the results JSON |
| **v0.5.0 gate** (T72) | 2026-12-16 (day 17) | A4000, Kaggle 2x T4 | MoE golden; TP=2 and layer-split goldens on Kaggle 2x T4 |
| **CP5** Feature freeze | 2026-12-17 (day 18) | CI | Every gate passed or its item marked experimental or moved ([scope.md §5](scope.md#5-experimental-rule)); release candidates built by CI |

## 3. Version tags

Santhosh tags versions in order. A later version is not tagged before an earlier one, even if its gate passes first (v0.3 and v0.6 wait for v0.2).

| Tag | Target | Condition |
|---|---|---|
| `v0.1.0` | Day 12-13 (2026-12-11..12) | v0.1.0 gate on CPU and the A4000 |
| `v0.2.0` | Day 15-16 (2026-12-14..15) | v0.2.0 gate |
| `v0.3.0` | Right after `v0.2.0` | v0.3.0 gate |
| `v0.4.0` | Day 17 (2026-12-16) | v0.4.0 gate |
| `v0.5.0` | Day 17-18 (2026-12-16..17) | v0.5.0 gate |
| `v0.6.0` | Day 18 (2026-12-17) at the latest | v0.6.0 gate |
| Final tags | After testing, by 2026-12-24 | Fixes found in buffer and testing ship as patch tags (for example `v0.6.1`); Santhosh confirms the final set at go/no-go |

## 4. Tracks view

Each cell lists the tasks that track targets that day. Track A is the critical path. A track may run more than one AI-agent session on a day; GPU runs are limited to two at once (A4000 and 3050), plus Kaggle for multi-GPU.

| Day | Date | Track A: core engine | Track B: models and formats | Track C: API | Track D: multi-GPU |
|---|---|---|---|---|---|
| 1 | 2026-11-30 Mon | T01, T02 base, CMake, CI | - | - | - |
| 2 | 2026-12-01 Tue | T03-T05 core, CLI, guards (CP0) | - | - | - |
| 3 | 2026-12-02 Wed | T06, T07 goldens, safetensors | - | - | - |
| 4 | 2026-12-03 Thu | T08, T09 registry, tokenizer | T41 GGUF reader | - | - |
| 5 | 2026-12-04 Fri | T10, T11 CPU kernels and forward (CP1) | T42 GGUF F32/F16/BF16/Q8_0 | - | - |
| 6 | 2026-12-05 Sat | T12, T13 block pool, scheduler | T43 GGUF K-quants | - | - |
| 7 | 2026-12-06 Sun | T14, T15 paged attention, engine loop | T44 GGUF load, Q4_K_M vs llama.cpp | - | - |
| 8 | 2026-12-07 Mon | T16, T17 sampler, OpenAI API (CP2) | T37 sliding window on CPU | - | - |
| 9 | 2026-12-08 Tue | T18, T19, T30 metrics, device layer, chunked prefill | ST6 Mistral (tiny) | T64 RFC grammar engine | - |
| 10 | 2026-12-09 Wed | T20, T21, T31 GPU base, GEMM, prefix cache | T45 RFC Marlin-style INT4 | T65 structured outputs (start) | - |
| 11 | 2026-12-10 Thu | T22, T23, T32 kernels, fuzz and invariance | T46 INT4 loader | T65 structured outputs | - |
| 12 | 2026-12-11 Fri | T24, T25, T28 prefill, GPU forward, doctor | T47 INT4 GEMV; T38 sliding window on GPU | T66 tool calls | T57 RFC communicator |
| 13 | 2026-12-12 Sat | T26, T27, T29, T33, **T34 v0.1.0 gate** (CP3, CP4); T52 RFC FlashInfer | T39 Mistral-7B; T48 Marlin-style GEMM (start) | T67 Anthropic Messages | T58 layer split (start) |
| 14 | 2026-12-13 Sun | ST1 graphs, ST2 int8 KV, ST3 `n` > 1, ST4 logprobs | T48 Marlin-style GEMM; T49 INT4 on A4000 and 3050 | T68 Responses subset | T58 layer split; T59 NCCL communicator |
| 15 | 2026-12-14 Mon | T40 admission; T51 FP8 KV; T53 FlashInfer; **T69 v0.2.0 gate** | T50 quality report; **T70 v0.3.0 gate**; T61 MoE naive path | **T73 v0.6.0 gate**; ST5 Docker (start) | Kaggle 2x T4 runs for T58, T59 |
| 16 | 2026-12-15 Tue | T54 own FA prefill; T55 overlap depth 2; T35 docs | T62 MoE grouped GEMM | ST5 Docker images | T60 TP=2 sharding |
| 17 | 2026-12-16 Wed | T56 radix index; **T71 v0.4.0 gate**; T35 docs | T63 MoE real weights | Fixes for its gates | **T72 v0.5.0 gate** on Kaggle 2x T4 |
| 18 | 2026-12-17 Thu | **T36 feature freeze** (CP5) | Freeze | Freeze | Freeze |

## 5. Day by day

| Day | Date | Weekday | Phase | Goal (all tracks) | Checkpoint or gate | Done-check |
|---|---|---|---|---|---|---|
| 1 | 2026-11-30 | Mon | Development | Project base; CMake presets and CI skeleton; pinned dependencies (T01, T02) | CP0 | Presets configure on 3 OS in CI; CPU jobs build and run `ctest` |
| 2 | 2026-12-01 | Tue | Development | Core types, logger, CLI and config; guard checks (T03-T05) | **CP0 due** | Core unit tests green on all CPU jobs; planted vendor include fails CI |
| 3 | 2026-12-02 | Wed | Development | HF golden tools and locked goldens; safetensors reader (T06, T07) | CP1 | Goldens locked by Santhosh; Qwen3-0.6B loads; malformed files refused |
| 4 | 2026-12-03 | Thu | Development | Registry; tokenizer (T08, T09). Track B starts: GGUF reader (T41) | CP1 | Token ids and chat template equal HF; malformed GGUF refused |
| 5 | 2026-12-04 | Fri | Development | CPU kernels and forward (T10, T11); GGUF basic dequant (T42) | **CP1 due** | Greedy output equals HF exactly; dequant equals llama.cpp |
| 6 | 2026-12-05 | Sat | Development | Block pool; S3 scheduler port (T12, T13); K-quants (T43) | CP2 | Trace replay equals the S3 oracle; K-quant dequant equals llama.cpp |
| 7 | 2026-12-06 | Sun | Development | Paged attention on CPU; engine loop (T14, T15); GGUF model load (T44) | CP2 | Batched equals unbatched; TSan clean; Q4_K_M equals llama.cpp |
| 8 | 2026-12-07 | Mon | Development | Sampler; OpenAI API (T16, T17); sliding window on CPU (T37) | **CP2 due** | `openai` SDK test passes on the CPU server |
| 9 | 2026-12-08 | Tue | Development | Metrics, device layer, chunked prefill (T18, T19, T30); Mistral tiny (ST6). Track C starts: grammar RFC (T64) | CP3 | Caps reported; chunking invariance on CPU; tiny Mistral equals HF |
| 10 | 2026-12-09 | Wed | Development | GPU base, vendor GEMM, prefix cache (T20, T21, T31); Marlin RFC (T45); structured outputs (T65) | CP3 | Same source builds with `nvcc` and `hipcc`; GEMM grid passes |
| 11 | 2026-12-10 | Thu | Development | Kernels; fuzz and invariance (T22, T23, T32); INT4 loader (T46); structured outputs (T65) | CP3 | Kernels pass CPU-twin grids on the A4000 |
| 12 | 2026-12-11 | Fri | Development | Prefill, GPU forward, doctor (T24, T25, T28); INT4 GEMV, GPU window (T47, T38); tool calls (T66). Track D starts: communicator RFC (T57) | v0.1.0 gate may start | GPU greedy equals HF except recorded near-ties |
| 13 | 2026-12-12 | Sat | Development | GPU targets, fallback, bench, mutation (T26, T27, T29, T33); **v0.1.0 gate (T34)**; FlashInfer RFC (T52); Mistral-7B (T39); Anthropic Messages (T67); layer split (T58) | **CP3, CP4 due; tag `v0.1.0`** | All v0.1 Must done-checks pass on CPU and the A4000 |
| 14 | 2026-12-13 | Sun | Development | Graphs, int8 KV, `n` > 1, logprobs (ST1-ST4); Marlin GEMM, INT4 end to end (T48, T49); Responses (T68); NCCL (T59) | - | Each v0.2 feature on equals off; Qwen3-14B INT4 runs on the A4000 |
| 15 | 2026-12-14 | Mon | Development | Admission, FP8 KV, FlashInfer (T40, T51, T53); quality report, MoE naive (T50, T61); Docker (ST5); Kaggle runs | **v0.2.0, v0.3.0, v0.6.0 gates** | Gate checks in [tasks.md §8](tasks.md#8-version-gates) |
| 16 | 2026-12-15 | Tue | Development | Own FA prefill, overlap (T54, T55); grouped GEMM (T62); Docker (ST5); TP=2 (T60); user docs (T35) | v0.2.0 gate (late slot) | Each speed item has an A/B row |
| 17 | 2026-12-16 | Wed | Development | Radix (T56); MoE real weights (T63); user docs (T35) | **v0.4.0, v0.5.0 gates** | A/B tables saved; TP=2 and layer split pass on Kaggle 2x T4 |
| 18 | 2026-12-17 | Thu | Development | Feature freeze and release candidates (T36) | **CP5 due** | Every gate passed, or its item experimental or moved |
| 19 | 2026-12-18 | Fri | Buffer | Fixes and docs only (B1) | - | Each fix has a test; CI green |
| 20 | 2026-12-19 | Sat | Buffer | Fixes and docs only; release candidates if needed (B1) | - | Testing kit packaged for each OS |
| 21 | 2026-12-20 | Sun | Testing | Run the kit on the first machines (X1) | - | Results JSON per machine; matrix rows filled |
| 22 | 2026-12-21 | Mon | Testing | Continue the machine matrix (X1) | - | Failures filed with results JSON attached |
| 23 | 2026-12-22 | Tue | Testing | Continue the matrix; fix only release blockers (X1) | - | Blocker fixes re-tested on the failing machine |
| 24 | 2026-12-23 | Wed | Testing | Finish the matrix; draft release notes (X1) | - | Every owned machine has a row; known issues written |
| 25 | 2026-12-24 | Thu | Testing | Last runs; go/no-go and final tags (X1, R1) | Go/no-go | Santhosh decides by the [release criteria](../developer-guide/releasing.md) |

Testing follows [test-plan-dec-20-24.md](../testing/test-plan-dec-20-24.md) and fills [compatibility-matrix.md](../testing/compatibility-matrix.md). A device that fails in testing is marked "failed" or "fallback only" in the matrix. It does not block a release unless the CPU path or the A4000 path fails.

## 6. Risks to the timeline

| # | Risk | Effect | Mitigation |
|---|---|---|---|
| 1 | Scope is about three times the earlier December plan, in the same 18 days | Gates slip; v0.1 quality suffers | Track A (v0.1) comes first and is never cut; locked goldens before code ([D27](../decisions.md)); cut order in [scope.md §7](scope.md#7-honest-risk-cut-order-and-the-slip-rule) applied the same day a gate is missed; experimental rule for late items |
| 2 | Santhosh's review time with four tracks open | Branches wait or merge unread | Small tasks; core code reviewed line by line, plumbing merged on green CI plus a skim; RFCs written days before their code |
| 3 | GPU time: two GPUs in two PCs, two GPU runs at once; Kaggle quota for multi-GPU | GPU tasks queue; days 12-17 crowd | CPU twins first on the laptop; GPU runs booked per day; Track D only needs Kaggle; GPU-free work moves into a blocked slot |
| 4 | New third-party code (FlashInfer, Marlin-style kernels, grammar engine, NCCL) fails to build on some target or has a licence problem | Speed and API items stall | RFC first ([D35](../decisions.md)); optional ops-registry entries with fallback; off by default if the A/B does not win; HIP compile-only |
| 5 | Memory fit and missing hardware: Mistral-7B FP16 and Qwen3-14B INT4 on 16 GB, a 4B-8B model on 6 GB; no AMD card; no FP8 math on Ampere | Gate models do not fit or cannot be validated | Load-time fit check ([D32](../decisions.md)); INT4 fallback for Mistral-7B; 3050 model picked by measured fit; FP8 experimental; optional rentals only with Santhosh's approval |

## 7. Slip rule

1. Cut in the order in [scope.md §7](scope.md#7-honest-risk-cut-order-and-the-slip-rule): v0.6 extras (Responses, Anthropic) -> v0.5 TP -> v0.4 speed items (own FA prefill, radix, overlap) -> v0.3 FP8.
2. Never cut correctness tests or anything in v0.1.0.
3. A feature that misses its gate by 2026-12-17 ships experimental (off by default) or moves to v0.7+.

A checkpoint or gate more than one day late triggers the next cut. Each cut is written in [status.md](status.md) with the date and the reason. The go/no-go date does not move; scope does.
