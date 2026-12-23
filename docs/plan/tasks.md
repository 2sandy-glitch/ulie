# Tasks for v0.1.0 to v0.6.0

**Owner:** Santhosh · **Status:** accepted · **Last updated:** 2026-12-22 · **Applies to:** v0.1.0-v0.6.0 (December 2026)

Build tasks for the December plan. Dates, tracks and gates are in [timeline.md](timeline.md); scope is in [scope.md](scope.md); the decision is [D37](../decisions.md). T01-T36 are v0.1.0 (Track A). ST1-ST6 were stretch items; they are now v0.2.0 Must tasks and keep their IDs. T37-T73 cover v0.2.0 to v0.6.0 and the version gates. This list replaces the old ULIE-xxx backlog ([design-history/backlog.md](../design-history/backlog.md)). The "Replaces" column names the old tickets each task covers in part or in full.

## 1. How a task works

| Rule | Detail |
|---|---|
| One task = one AI-agent session | A task fits in one focused session and ends in one reviewed commit |
| One branch per task | `feat/T07-...` ([workflow.md](../developer-guide/workflow.md)). A task branches from `main` once its dependencies are merged; until then it branches from the branch of the dependency it builds on (stacked branches). Tracks run in parallel on separate branches |
| Tests first | The done-check tests are written and reviewed before the code ([D27](../decisions.md)) |
| Goldens are locked | Only Santhosh changes files under `tests/golden/` |
| Done means the done-check passes | Locally at the end of the session (or on the named machine, with the log saved). Agents never start CI; a task is closed once CI is green at the next checkpoint or on a `run-ci` PR |
| Review lanes | Core code (block pool, scheduler, kernels, sampler, engine loop) gets a line-by-line review. Plumbing merges on green CI plus a skim |
| Design changes | A task that changes an interface, adds a dependency or changes a decision needs an RFC first ([docs/rfcs/](../rfcs/README.md), [D35](../decisions.md)). RFC tasks below come before FlashInfer, Marlin-style INT4, the grammar engine and the multi-GPU communicator |
| Machines | "A4000" is PC-1 (main dev GPU). "3050" is PC-2. "Kaggle 2x T4" is for multi-GPU only ([scope.md §3](scope.md#3-hardware)) |
| Status | Updated at the end of each development day in [status.md](status.md) |

Module names match [docs/design/modules/](../design/README.md). Day 1 is 2026-11-30; day 18 is 2026-12-17. Target days are targets; a track may run more than one session on a day.

## 2. v0.1.0, Track A (days 1-13, then docs and freeze on days 16-18)

T01-T33 keep their content. T28-T33 moved earlier so the v0.1.0 gate can run on day 13; several sessions run in parallel on days 9-13.

### Day 1 · Mon 2026-11-30 · CP0

| ID | Title | Module | Done-check | Depends on | Replaces |
|---|---|---|---|---|---|
| T01 | CMake presets (`cpu`, `cuda`, `hip` for Linux, Windows, macOS) and CI skeleton | build, CI | `cmake --preset` configures on all three OS in CI; CPU jobs on Linux, Windows, macOS (x64 and arm64) build an empty target and run `ctest`; CUDA and HIP jobs compile one stub file | Project base (D34) | ULIE-101, 102, 201 (part) |
| T02 | Pinned third-party libraries and format checks | build, `third_party/` | GoogleTest, CLI11, nlohmann/json and cpp-httplib fetched by FetchContent at pinned versions; CI fails on a `.clang-format` diff; Actions pinned by SHA | T01 | ULIE-103a (part), 138 |

### Day 2 · Tue 2026-12-01 · CP0

| ID | Title | Module | Done-check | Depends on | Replaces |
|---|---|---|---|---|---|
| T03 | Core types: dtypes, tensor view, status and errors | core | Unit tests for dtype sizes, strides, views and error codes pass on all CPU jobs; no exceptions cross the C ABI | T01 | ULIE-105 |
| T04 | JSON Lines logger, CLI and config | core | `ulie --help` and `--print-config` work; config precedence test (default < file < env < flag) passes; every log line parses as JSON | T03 | ULIE-106, 126a, 126c (part) |
| T05 | Guard checks: sanitizers, vendor isolation, golden lock | CI | ASan and UBSan job green; a planted CUDA include outside `src/backends/` fails CI ([D31](../decisions.md)); an edit under `tests/golden/` without the owner label fails CI | T01 | ULIE-104 |

### Day 3 · Wed 2026-12-02

| ID | Title | Module | Done-check | Depends on | Replaces |
|---|---|---|---|---|---|
| T06 | HF golden tools and locked goldens | tools, tests | Script dumps token ids, logits and per-layer activations for Qwen3-0.6B and tiny-random Qwen3, Qwen2.5 and Llama 3 models; Santhosh reviews and locks the files | T05 | ULIE-108, 120 (part) |
| T07 | Safetensors reader: mmap, sharded, strict | loader | Loads Qwen3-0.6B; malformed-file corpus is refused with clear errors; pickle files refused; header cap and checked arithmetic ([ADR-0020](../adr/0020-security-model.md)); SHA-256 checked against the pinned revision; sharded index test passes; fuzz target builds | T03 | ULIE-114a, 114b, 115, 116b (part) |

### Day 4 · Thu 2026-12-03

| ID | Title | Module | Done-check | Depends on | Replaces |
|---|---|---|---|---|---|
| T08 | Config normaliser and architecture registry | models | Qwen3, Qwen2.5 (QKV bias) and Llama 3 (rope scaling) configs normalise to one struct; unknown architectures are refused | T07 | ULIE-118a, 118b, 402b (part), 224 (part) |
| T09 | Tokenizer shim and chat template | tokenizer | Rust C shim builds on all CPU jobs; token ids equal HF on the golden corpus; chat template output equals HF for each registry model; streaming decode keeps UTF-8 whole; template render has step, output and time limits ([ADR-0020](../adr/0020-security-model.md)) | T06 | ULIE-119a, 119b, 235, 238 (part) |

### Day 5 · Fri 2026-12-04 · CP1

| ID | Title | Module | Done-check | Depends on | Replaces |
|---|---|---|---|---|---|
| T10 | CPU reference kernels and BLAS GEMM, with SIMD dispatch | backend-cpu, ops | Each op matches a scalar reference; AVX2, AVX-512 or NEON variant picked at run time and logged; scalar fallback always works | T03 | ULIE-111a, 111b, 112, 140 |
| T11 | CPU forward pass and `ulie generate` | models, engine | Qwen3-0.6B CPU FP32 greedy output exactly equals HF on the golden corpus; per-layer diffs within tolerance; tiny-random Qwen2.5 and Llama 3 pass | T08, T09, T10 | ULIE-121a, 121b, 122, 123, 129 |

### Day 6 · Sat 2026-12-05

| ID | Title | Module | Done-check | Depends on | Replaces |
|---|---|---|---|---|---|
| T12 | Paged KV block pool, block tables and block hash | kv-cache | Pool keeps ref counts; accounting invariant holds after every fuzzed step; block hash is deterministic and versioned ([D30](../decisions.md)) | T03 | ULIE-301, 302 |
| T13 | Port the S3 token-budget scheduler | scheduler | C++ trace replay with a fake runner equals the S3 oracle step by step, including recompute preemption | T12 | ULIE-304, 305, 306, 308, 308b |

### Day 7 · Sun 2026-12-06

| ID | Title | Module | Done-check | Depends on | Replaces |
|---|---|---|---|---|---|
| T14 | Paged attention and paged KV write on CPU | backend-cpu, kv-cache | Real model with paged KV equals T11 output; batched equals unbatched exactly on CPU | T11, T12 | ULIE-311, 312 |
| T15 | Engine loop | engine-loop | One engine thread; depth knob = 1; output placeholders; state rows separate from batch slots; staged block-table diffs ([D28](../decisions.md)); cancel works; ThreadSanitizer clean; the tests listed in [engine-loop](../design/modules/engine-loop.md) pass. Integrates the T13, T14, T16 and T17 branches: one `FinishReason`, one `SamplingParams` and one stop-string matcher remain, and T17's stand-in `SerialEngine` and greedy-only `CpuGreedyRunner` are replaced. Base branch, merge order and the surviving types are written in engine-loop.md before code | T13, T14, T16 | ULIE-230, 231, 309, 311b |

### Day 8 · Mon 2026-12-07 · CP2

| ID | Title | Module | Done-check | Depends on | Replaces |
|---|---|---|---|---|---|
| T16 | Sampler and stop rules | sampler | Greedy, temperature, top-k, top-p with a per-request seed (Philox, [D29](../decisions.md)); stop tokens and stop strings tested; same seed gives the same text | T11 | ULIE-124, 125 |
| T17 | OpenAI API with SSE | server-api | `/v1/chat/completions` and `/v1/completions` (plain and SSE), `/v1/models`, `/health`, `/ready` pass the official `openai` SDK test on CPU; bad requests get OpenAI-style errors; binds 127.0.0.1 by default; bearer API key with constant-time compare on every route except `/health` and `/ready`; key from env or file, never logged; input limits (body size, prompt tokens, `max_tokens`, `n`, stop strings, token id < vocab) return 400; bounded queue returns 503 ([ADR-0020](../adr/0020-security-model.md)) | T15, T16 (first built on a stand-in engine; the done-check is re-run after T15, when sampling settings take effect) | ULIE-229, 232, 233, 237, 239, 246 |

### Day 9 · Tue 2026-12-08

| ID | Title | Module | Done-check | Depends on | Replaces |
|---|---|---|---|---|---|
| T18 | `/metrics` and request logs | observability | Prometheus text parses; queue, running, KV-use and token counters move under load; separate histograms for queue time, prefill time, TTFT, inter-token latency and end-to-end latency (vLLM-style names); on a load test TTFT is about queue time plus prefill time; one finish line per request carrying those timings | T15, T17 | ULIE-245, 247 |
| T19 | Device layer, capability detection and fallback chain | ops-registry, backends | `DeviceCaps` reports warp size, memory, tensor cores, BF16/FP8/INT8 and SIMD level; ops registry picks the best kernel per op and logs every fallback; forcing a fast kernel off falls back without a crash | T10 | ULIE-109, 110, 203, 226 |
| T30 | Chunked prefill (moved up from day 15; CPU first) | scheduler | Output with chunking on equals output with chunking off on CPU. The GPU re-run is part of T34 | T15 | ULIE-307 |

### Day 10 · Wed 2026-12-09

| ID | Title | Module | Done-check | Depends on | Replaces |
|---|---|---|---|---|---|
| T20 | CUDA and HIP backend base | backend-cuda-hip | `gpu_compat.h` from spike S2; lazy driver load (CPU-only machines still start); allocator, streams, events and error classes; the same source builds with `nvcc` and `hipcc` | T19 | ULIE-202, 204, 205, 206 |
| T21 | Vendor GEMM and the CPU-twin grid harness | backend-cuda-hip, tests | cuBLAS and hipBLAS behind the GEMM op; grid harness compares any GPU op to its CPU twin with poison-filled buffers | T20 | ULIE-208, 209 |
| T31 | Hash prefix cache (moved up from day 15; CPU first) | kv-cache, scheduler | Hash chain with LRU eviction; output with the cache on equals output with it off on CPU; hit counter in `/metrics`. The GPU re-run is part of T34 | T30, T18 | ULIE-320, 321 |

### Day 11 · Thu 2026-12-10

| ID | Title | Module | Done-check | Depends on | Replaces |
|---|---|---|---|---|---|
| T22 | Kernels: embedding, RMSNorm, residual add, SiLU-mul, RoPE | kernels | Each kernel passes its CPU-twin grid on the A4000; no literal warp size ([D31](../decisions.md)) | T21 | ULIE-210, 211, 212 |
| T23 | Kernels: paged KV write and paged decode attention | kernels | CPU-twin grid with shuffled pages passes on the A4000; 64-bit lane masks on HIP | T21, T12, T14 | ULIE-314, 315, 316 |
| T32 | Fuzz and invariance suite (moved up from day 16) | tests | Fuzz targets for safetensors, config, request JSON and templates run in CI; invariance tests (batch size, chunking, prefix cache, preemption) pass on CPU | T31 | ULIE-116b, 244, 310 (part) |

### Day 12 · Fri 2026-12-11

| ID | Title | Module | Done-check | Depends on | Replaces |
|---|---|---|---|---|---|
| T24 | Simple paged prefill attention and GPU sampler | kernels, sampler | Prefill and sampler pass their CPU-twin grids on the A4000; seeded sampling matches the CPU sampler | T22, T23, T14, T16 | ULIE-213, 216, 217, 317 |
| T25 | GPU forward behind `ulie serve` | engine, backend-cuda-hip | On the A4000, greedy output equals HF 100% except recorded near-ties; `openai` SDK test passes against the GPU server | T24, T17 | ULIE-252, 318b |
| T28 | `ulie doctor` and `ulie selftest` (moved up from day 14) | test-kit | `doctor` prints OS, CPU, SIMD, GPUs, drivers and caps; `selftest` runs CPU-twin grids and a golden subset on every present device; both write the results JSON ([developer-guide/test-kit.md](../developer-guide/test-kit.md)) | T19, T21 | ULIE-130 (part), 133a |

### Day 13 · Sat 2026-12-12 · CP3, CP4, v0.1.0 gate

| ID | Title | Module | Done-check | Depends on | Replaces |
|---|---|---|---|---|---|
| T26 | All GPU targets compile, with resource reports | CI, kernels | CI compiles sm_75 to sm_120 plus PTX and gfx90a, gfx942, gfx1030, gfx1100, gfx1151; register, spill, shared-memory and theoretical-occupancy report saved per kernel; spills over the set limit fail CI | T25 | ULIE-512, 202 (part) |
| T27 | Fallback chain tests on GPU | ops-registry | With each fast kernel disabled in turn, output still equals the golden and the fallback is logged, on the A4000 and the 3050 | T25, T19 | ULIE-226 (part) |
| T29 | `ulie bench` with roofline % (moved up from day 14) | test-kit | Measures memory bandwidth and GEMM peak, then decode and prefill speed and per-kernel bandwidth as % of that roofline; results JSON validates against the schema | T28 | ULIE-133b, 134a |
| T33 | Mutation self-test and failure paths (moved up from day 16) | tests, server-api | Planted bugs in five ops are each caught by a test; client disconnect cancels the request; out-of-memory gives a typed error, not a crash | T32, T25 | ULIE-205 (part), 243 (part) |
| T34 | v0.1.0 gate (was: catch-up slot) | release, tests | Every v0.1 Must done-check passes on the laptop, in CI and on the A4000, including chunked prefill and prefix cache invariance on the GPU; results JSON saved; Santhosh tags `v0.1.0` | T26, T27, T29, T33 | - |

### Days 14-18 · Sun 2026-12-13 to Thu 2026-12-17 · CP5 feature freeze

| ID | Title | Module | Done-check | Depends on | Target day | Replaces |
|---|---|---|---|---|---|---|
| T35 | User docs with real commands | docs | Quickstart, installation, running, configuration and API pages show commands that were run on CI; each shipped version's features have a page; compatibility matrix rows filled from results | T29 | 16-17 | ULIE-142 (part) |
| T36 | Feature freeze and release candidates | release | All gates that can pass have passed; items that missed are marked experimental or moved ([scope.md §5](scope.md#5-experimental-rule)); CI builds release-candidate artefacts for the latest version; CHANGELOG lists every change by version; [status.md](status.md) final; no feature work after this | All gate tasks | 18 | ULIE-332e (part) |

## 3. v0.2.0 serving basics

Rows are in the order of work ([D49](../decisions.md)): one branch per task, merged in this order, then the gate T69.

| ID | Title | Ver | Track | Module | Done-check | Depends on | Day | Replaces |
|---|---|---|---|---|---|---|---|---|
| ST8 | 16-bit weights on the GPU (#59) | v0.2 | A | models, kernels, ops-registry | Projection, embedding and LM-head weights load in BF16 or FP16 by capability detection (`gpu-weight-dtype`, default `auto`, `f32` stays the reference); 16-bit GEMM (vendor GemmEx and generic) and embedding pass their CPU-twin grids on the A4000 and build with `hipcc`; greedy ids equal the goldens except at recorded near-ties under the 16-bit rule Santhosh sets (D27); `ulie bench` before/after for Qwen3-0.6B and Qwen2.5-3B in results/ | T25, T29 | - | - |
| ST7 | Split-KV decode attention (#65, D48) | v0.2 | A | kernels | Decode attention splits each sequence's context into chunks with an exact merge; CPU-twin grid with the split on passes on the A4000 (contexts up to 8k, uneven last chunk, shuffled pages) within the derived FP32 bound; greedy ids equal the unsplit kernel on the goldens; one-user decode at ~3.4k context measured before and after with serve-bench in results/; builds with `hipcc`; split off falls back to the current kernel with a log line | T23, T25 | - | - |
| T37 | Sliding-window attention on CPU | v0.2 | B | backend-cpu, kv-cache | Window mask in CPU paged attention; blocks wholly outside the window are freed; window = full context gives output equal to full attention; tiny-random sliding-window golden passes | T14 | 8 | ULIE-425a, 425b |
| ST6 | Mistral through the Llama-layout builder | v0.2 | B | models | Config normaliser maps `sliding_window`; tiny-random Mistral golden equals HF on CPU | T37, T08 | 9 | ULIE-403 |
| T38 | Sliding window in GPU decode and prefill kernels | v0.2 | B | kernels | CPU-twin grids with the window on pass on the A4000; builds with `hipcc` | T37, T24 | 12 | ULIE-426 |
| ST9 | Load 16-bit GPU weights without an FP32 host copy (#169) | v0.2 | B | loader, models | With `gpu-weight-dtype` `bf16` or `f16` the GPU model holds no FP32 copy of the large weights; peak host RSS for Qwen2.5-3B measured, target under 1.5 GB above the baseline; the BF16/FP16 golden report and the FP32 goldens unchanged; `ulie bench` drops the host copy after the upload; Mistral-7B loads in FP16 on the GPU server | ST8 | - | - |
| T39 | Mistral-7B on the A4000 | v0.2 | B | models, engine | Mistral-7B greedy output equals HF except recorded near-ties, FP16 if it fits with a stated context, else INT8 weight-only (#50, D47); memory fit written in results JSON | ST6, T38, T25, ST8 (#59), ST9 | 13 | ULIE-434b (part) |
| ST1 | CUDA and HIP graphs for decode | v0.2 | A | engine-loop, backends | Graph replay output equals eager output; step-time report before and after on the A4000; graphs off falls back to eager with a log line | T25 | 14 | ULIE-414a, 414b |
| ST3 | `n` > 1 with copy-on-write | v0.2 | A | kv-cache, scheduler, server-api | Prompt prefilled once; `n` answers equal `n` single runs with the same seeds; pool ref counts stay balanced under fuzz | T34 | 14 | ULIE-322a-d |
| ST2 | int8 KV cache | v0.2 | A | kv-cache, kernels | CPU twin and GPU kernels pass on the A4000; quality check on the golden corpus written down; off by default until Santhosh sets the quality bar | T34 | 14 | ULIE-410, 411a-c, 412 |
| ST4 | logprobs | v0.2 | A | sampler, server-api | Values match HF within tolerance in chat and completions formats, plain and SSE | T34 | 14 | ULIE-241, 329 |
| T40 | Admission control | v0.2 | A | scheduler, server-api | New requests are admitted against the KV and queue budget; over budget returns 503 with `Retry-After`; a load test at more than capacity gives 503s, not out-of-memory; admitted requests finish; rejections counted in `/metrics` | T34 | 15 | ULIE-323 |
| ST5 | Docker images (CPU, CUDA, ROCm) | v0.2 | C | release, `docker/` | Images build in CI; run as non-root; hold no weights; CPU image passes the SDK smoke test in CI; CUDA image passes it on the A4000; ROCm image builds (no AMD card to run it) | T34 | 16 | ULIE-331, 331b, 516 (part) |

## 4. v0.3.0 big models on small cards

| ID | Title | Ver | Track | Module | Done-check | Depends on | Day | Replaces |
|---|---|---|---|---|---|---|---|---|
| T41 | GGUF reader: header, metadata, tensor index, strict checks | v0.3 | B | loader | Reads GGUF files made by llama.cpp for Qwen3-0.6B; malformed corpus refused with clear errors (bad magic, unknown version, overflowing counts and offsets, misaligned tensors, unknown types); header caps and checked arithmetic ([ADR-0020](../adr/0020-security-model.md)); fuzz target builds and runs in CI | T07 | 4 | ULIE-417a, 417b, 418 |
| T42 | GGUF dequant on CPU: F32, F16, BF16, Q8_0 | v0.3 | B | loader, backend-cpu | Each type dequantises to the same values as llama.cpp on sample blocks (reference values captured once and locked by Santhosh) | T41, T03 | 5 | ULIE-419 |
| T43 | GGUF K-quants on CPU: Q4_K, Q5_K, Q6_K | v0.3 | B | loader, backend-cpu | Super-block scales and mins parsed; dequant equals llama.cpp on sample blocks; unknown or truncated blocks refused | T42 | 6 | ULIE-420a, 420b |
| T44 | GGUF model load and Q4_K_M forward on CPU | v0.3 | B | loader, models | GGUF metadata maps to the same normalised config as the safetensors model; tokenizer comes from the matching HF `tokenizer.json`; Qwen3-0.6B Q4_K_M greedy token ids equal llama.cpp on the golden prompts (llama.cpp output locked as a golden) | T43, T11 | 7 | ULIE-421a-c, 422a, 422b, 424 (part) |
| T45 | RFC: Marlin-style INT4 GEMM | v0.3 | B | rfcs | RFC in [docs/rfcs/](../rfcs/README.md) covers own code vs adapted code, licence, weight layout and fallback; Santhosh accepts or rejects it | - | 10 | - |
| T46 | INT4 weight-only loader: GPTQ and AWQ | v0.3 | B | loader, models | Loads Qwen3 GPTQ and AWQ checkpoints (group size, zero points, act-order where present); unpacked weights equal the reference dequant on sampled layers; bad packing refused | T07, T08 | 11 | ULIE-429 |
| T47 | INT4 dequant GEMV for decode | v0.3 | B | backend-cpu, kernels | CPU twin equals dequant-then-GEMM; GPU kernel passes the CPU-twin grid on the A4000; builds with `hipcc` | T46, T21, T45 | 12 | ULIE-430a |
| T48 | Marlin-style INT4 GEMM for prefill | v0.3 | B | kernels, ops-registry | CPU-twin grid passes on the A4000; compiles for all targets; on devices it does not support, falls back to dequant plus vendor GEMM with a log line | T47, T45 | 14 | ULIE-430b |
| T49 | INT4 end to end on the A4000 and the 3050 | v0.3 | B | engine, models | Qwen3-14B INT4 serves on the A4000 16 GB; a 4B-8B INT4 model runs on the 3050 6 GB; the model and context limit are chosen by measured fit and written in the results JSON; a model that does not fit is refused with a clear message ([D32](../decisions.md)) | T48, T25 | 14 | - |
| T50 | Quality report: KL divergence and perplexity vs FP16 | v0.3 | B | tools, test-kit | For each INT4 model and the GGUF Q4_K_M model: KL divergence and perplexity against the FP16 model on a fixed public text set, measured and saved in the results JSON; pass bar set by Santhosh | T49, T44 | 15 | ULIE-409, 430c, 424 (part) |
| T51 | FP8 KV cache (experimental on Ampere) | v0.3 | A | kv-cache, kernels | FP8 storage path behind capability detection; CPU twin passes; compiles for every target; off by default and marked experimental; on devices without FP8 support it falls back to int8 or FP16 KV with a log line; validated only on a rented Ada or Hopper card | ST2 | 15 | ULIE-413a, 413b |

## 5. v0.4.0 speed

Each item ships on by default only if an interleaved A/B on the A4000 shows it wins ([benchmarking](../developer-guide/benchmarking.md)).

| ID | Title | Ver | Track | Module | Done-check | Depends on | Day | Replaces |
|---|---|---|---|---|---|---|---|---|
| T52 | RFC: FlashInfer fast path | v0.4 | A | rfcs | RFC covers which kernels, build and licence, how it sits in the ops registry, and the fallback; Santhosh accepts or rejects it | - | 13 | - |
| T53 | FlashInfer fast path where it builds | v0.4 | A | backends, ops-registry | Optional ops-registry entry builds for sm_86; CPU-twin grid passes on the A4000; when not built or unsupported, own kernels run with a log line; A/B on the A4000 in results JSON | T52, T27 | 15 | ULIE-318 |
| T54 | Own FlashAttention-style paged prefill | v0.4 | A | kernels | CPU-twin grid passes on the A4000; compiles with `hipcc` for all gfx targets; A/B against the T24 prefill in results JSON | T24 | 16 | ULIE-431a-c |
| T55 | Overlap scheduling at depth 2 | v0.4 | A | engine-loop, scheduler | Depth 2 output equals depth 1 exactly; ThreadSanitizer clean; A/B on the A4000 in results JSON | T15, ST1 | 16 | ULIE-436a-c |
| T56 | Radix prefix index | v0.4 | A | kv-cache | Output with the radix index equals output with the hash index and with no cache; hit rate and speed A/B against the hash index in results JSON | T31 | 17 | ULIE-437a-c |

## 6. v0.5.0 more models and GPUs

| ID | Title | Ver | Track | Module | Done-check | Depends on | Day | Replaces |
|---|---|---|---|---|---|---|---|---|
| T57 | RFC: multi-GPU communicator and split plan | v0.5 | D | rfcs | RFC covers NCCL (RCCL compile-only), lazy load so single-GPU machines are unaffected, layer split and TP=2 within the seams of [ADR-0025](../adr/0025-multi-device-process-model.md); Santhosh accepts or rejects it | - | 12 | - |
| T58 | Layer split across GPUs | v0.5 | D | engine, backends | Two simulated devices on CPU give output equal to one device; layer-split golden passes on Kaggle 2x T4 (FP16) | T57, T25 | 14 | - |
| T59 | TP=2 communicator | v0.5 | D | backends | NCCL all-reduce test passes on Kaggle 2x T4; RCCL build compiles in CI; machines with one GPU start without the library | T57, T20 | 14 | ULIE-433a (part) |
| T60 | TP=2 sharded attention and MLP | v0.5 | D | models, kernels, engine | TP=2 output equals the TP=1 golden on Kaggle 2x T4 (FP16) | T59 | 16 | ULIE-433b (part) |
| T61 | MoE: router, top-k and naive expert path | v0.5 | B | models, ops, kernels | Tiny-random MoE golden (OLMoE or Qwen-MoE layout) equals HF on CPU and on the A4000 | T25, T08 | 15 | ULIE-427a, 427b, 428a |
| T62 | MoE grouped GEMM | v0.5 | B | kernels | CPU-twin grid passes on the A4000; output equals the naive path; A/B against the naive path in results JSON | T61 | 16 | - |
| T63 | MoE real-weight proof | v0.5 | B | models, engine | A small MoE that fits 16 GB in INT4 (OLMoE-1B-7B or Qwen1.5-MoE-A2.7B) gives greedy output equal to HF except recorded near-ties on the A4000; Qwen3-30B-A3B noted as needing CPU-expert offload or a rental | T62, T49 | 17 | ULIE-428b |

## 7. v0.6.0 API breadth

| ID | Title | Ver | Track | Module | Done-check | Depends on | Day | Replaces |
|---|---|---|---|---|---|---|---|---|
| T64 | RFC: grammar engine for structured outputs | v0.6 | C | rfcs | RFC compares XGrammar with an equivalent (or own code), licence, build on all three OS, and how the token mask reaches the sampler; Santhosh accepts or rejects it | - | 9 | - |
| T65 | Structured outputs (JSON schema) | v0.6 | C | sampler, server-api | `response_format` with a JSON schema masks tokens in the sampler on CPU and GPU; every output on the test set parses and validates; an all-allowed mask gives output equal to no mask; official `openai` SDK test passes on the CPU server | T64, T16, T17, T24 | 11 | - |
| T66 | Tool calls, Qwen/Hermes style | v0.6 | C | server-api, tokenizer | Tools rendered through the chat template; `<tool_call>` output parsed into OpenAI `tool_calls`, plain and streamed; `openai` SDK tool-call test passes on the CPU server | T65 | 12 | - |
| T67 | Anthropic Messages API | v0.6 | C | server-api | `/v1/messages`, plain and streamed events, same auth and input limits as T17; official `anthropic` SDK test passes on the CPU server | T17 | 13 | - |
| T68 | Responses API subset | v0.6 | C | server-api | `/v1/responses` subset (text in and out, instructions, streaming; the exact subset listed on the API page); `openai` SDK Responses test passes on the CPU server | T17 | 14 | - |

## 8. Version gates

Santhosh tags each version in order after its gate passes. A gate that misses applies the [experimental rule](scope.md#5-experimental-rule).

| ID | Title | Ver | Track | Done-check | Depends on | Day |
|---|---|---|---|---|---|---|
| T34 | v0.1.0 gate | v0.1 | A | See day 13 above | T26, T27, T29, T33 | 13 |
| T69 | v0.2.0 gate | v0.2 | A | Invariance tests pass with graphs, split-KV, int8 KV, `n` > 1, logprobs and admission control each on and off; T39 Mistral-7B match passes; Docker smoke tests pass | ST1-ST9, T39, T40 | 15-16 |
| T70 | v0.3.0 gate | v0.3 | B | T49 (Qwen3-14B INT4 on the A4000, 4B-8B INT4 on the 3050 with stated context), T50 quality report and T44 GGUF Q4_K_M match all pass; FP8 KV recorded as experimental unless validated | T44, T49, T50, T51 | 15 |
| T71 | v0.4.0 gate | v0.4 | A | Before/after tables for T53-T56 in the results JSON, misses included; default on or off for each written down | T53-T56 | 17 |
| T72 | v0.5.0 gate | v0.5 | D | MoE golden (T61) and real-weight proof (T63) pass; TP=2 (T60) and layer-split (T58) goldens pass on Kaggle 2x T4; results JSON saved | T58, T60, T61, T63 | 17 |
| T73 | v0.6.0 gate | v0.6 | C | T65-T68 each pass their official SDK test against the CPU server and the A4000 server | T65-T68, T25 | 15 |

## 9. Buffer and testing (2026-12-18 to 2026-12-24)

| ID | Dates | Title | Done-check |
|---|---|---|---|
| B1 | 2026-12-18 to 2026-12-19 | Fixes and docs only | No new features; every fix has a test; patch tags or release candidates if needed |
| X1 | 2026-12-20 to 2026-12-24 | Run the test kit on Santhosh's machines | Each machine has a results JSON and a row in [compatibility-matrix.md](../testing/compatibility-matrix.md). Plan: [test-plan-dec-20-24.md](../testing/test-plan-dec-20-24.md) |
| R1 | 2026-12-24 | Release go/no-go | Santhosh decides by the criteria in [releasing.md](../developer-guide/releasing.md); he tags on the site |
