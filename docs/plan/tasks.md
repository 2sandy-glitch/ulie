# Tasks for v0.1.0

**Owner:** Santhosh · **Status:** accepted · **Last updated:** 2026-11-30 · **Applies to:** v0.1.0 (December 2026)

Day-by-day build tasks for the December plan. Dates and checkpoints are in [timeline.md](timeline.md); scope is in [scope.md](scope.md). This list replaces the old ULIE-xxx backlog ([design-history/backlog.md](../design-history/backlog.md)). The "Replaces" column names the old tickets each task covers in part or in full. Old tickets not named here are in [roadmap.md](roadmap.md) or dropped.

## 1. How a task works

| Rule | Detail |
|---|---|
| One task = one AI-agent session | A task fits in one focused session and ends in one reviewed commit |
| Tests first | The done-check tests are written and reviewed before the code ([D27](../decisions.md)) |
| Goldens are locked | Only Santhosh changes files under `tests/golden/` |
| Done means the done-check passes | In CI where CI can run it; otherwise on the named machine, with the log saved |
| Review lanes | Core code (block pool, scheduler, kernels, sampler, engine loop) gets a line-by-line review. Plumbing merges on green CI plus a skim |
| Design changes | A task that changes an interface, adds a dependency or changes a decision needs an RFC first ([docs/rfcs/](../rfcs/README.md), [D35](../decisions.md)) |
| Status | Updated at the end of each development day in [status.md](status.md) |

Module names match [docs/design/modules/](../design/README.md). IDs starting with "ST" are stretch tasks ([scope.md §4](scope.md#4-stretch-only-if-the-must-list-is-done-early)).

## 2. Development (2026-11-30 to 2026-12-17)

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
| T05 | Guard checks: sanitizers, vendor isolation, golden lock | CI | ASan and UBSan job green; a planted CUDA include outside `src/backends` and `src/kernels` fails CI ([D31](../decisions.md)); an edit under `tests/golden/` without the owner label fails CI | T01 | ULIE-104 |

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
| T15 | Engine loop | engine-loop | One engine thread; depth knob = 1; output placeholders; state rows separate from batch slots; staged block-table diffs ([D28](../decisions.md)); cancel works; ThreadSanitizer clean | T13, T14 | ULIE-230, 231, 309, 311b |

### Day 8 · Mon 2026-12-07 · CP2

| ID | Title | Module | Done-check | Depends on | Replaces |
|---|---|---|---|---|---|
| T16 | Sampler and stop rules | sampler | Greedy, temperature, top-k, top-p with a per-request seed (Philox, [D29](../decisions.md)); stop tokens and stop strings tested; same seed gives the same text | T15 | ULIE-124, 125 |
| T17 | OpenAI API with SSE | server-api | `/v1/chat/completions` and `/v1/completions` (plain and SSE), `/v1/models`, `/health`, `/ready` pass the official `openai` SDK test on CPU; bad requests get OpenAI-style errors; binds 127.0.0.1 by default; bearer API key with constant-time compare on every route except `/health` and `/ready`; key from env or file, never logged; input limits (body size, prompt tokens, `max_tokens`, `n`, stop strings, token id < vocab) return 400; bounded queue returns 503 ([ADR-0020](../adr/0020-security-model.md)) | T15, T16 | ULIE-229, 232, 233, 237, 239, 246 |

### Day 9 · Tue 2026-12-08

| ID | Title | Module | Done-check | Depends on | Replaces |
|---|---|---|---|---|---|
| T18 | `/metrics` and request logs | observability | Prometheus text parses; queue, running, KV-use and token counters move under load; one finish line per request | T17 | ULIE-245, 247 |
| T19 | Device layer, capability detection and fallback chain | ops-registry, backends | `DeviceCaps` reports warp size, memory, tensor cores, BF16/FP8/INT8 and SIMD level; ops registry picks the best kernel per op and logs every fallback; forcing a fast kernel off falls back without a crash | T10 | ULIE-109, 110, 203, 226 |

### Day 10 · Wed 2026-12-09

| ID | Title | Module | Done-check | Depends on | Replaces |
|---|---|---|---|---|---|
| T20 | CUDA and HIP backend base | backend-cuda-hip | `gpu_compat.h` from spike S2; lazy driver load (CPU-only machines still start); allocator, streams, events and error classes; the same source builds with `nvcc` and `hipcc` | T19 | ULIE-202, 204, 205, 206 |
| T21 | Vendor GEMM and the CPU-twin grid harness | backend-cuda-hip, tests | cuBLAS and hipBLAS behind the GEMM op; grid harness compares any GPU op to its CPU twin with poison-filled buffers | T20 | ULIE-208, 209 |

### Day 11 · Thu 2026-12-10

| ID | Title | Module | Done-check | Depends on | Replaces |
|---|---|---|---|---|---|
| T22 | Kernels: embedding, RMSNorm, residual add, SiLU-mul, RoPE | kernels | Each kernel passes its CPU-twin grid on the dev GPU; no literal warp size ([D31](../decisions.md)) | T21 | ULIE-210, 211, 212 |
| T23 | Kernels: paged KV write and paged decode attention | kernels | CPU-twin grid with shuffled pages passes; 64-bit lane masks on HIP | T21, T12 | ULIE-314, 315, 316 |

### Day 12 · Fri 2026-12-11

| ID | Title | Module | Done-check | Depends on | Replaces |
|---|---|---|---|---|---|
| T24 | Simple paged prefill attention and GPU sampler | kernels, sampler | Prefill and sampler pass their CPU-twin grids; seeded sampling matches the CPU sampler | T22, T23 | ULIE-213, 216, 217, 317 |
| T25 | GPU forward behind `ulie serve` | engine, backend-cuda-hip | On the dev GPU, greedy output equals HF 100% except recorded near-ties; `openai` SDK test passes against the GPU server | T24, T17 | ULIE-252, 318b |

### Day 13 · Sat 2026-12-12 · CP3

| ID | Title | Module | Done-check | Depends on | Replaces |
|---|---|---|---|---|---|
| T26 | All GPU targets compile, with resource reports | CI, kernels | CI compiles sm_75 to sm_120 plus PTX and gfx90a, gfx942, gfx1030, gfx1100, gfx1151; register and spill report saved per kernel; spills over the set limit fail CI | T25 | ULIE-512, 202 (part) |
| T27 | Fallback chain tests on GPU | ops-registry | With each fast kernel disabled in turn, output still equals the golden and the fallback is logged | T25, T19 | ULIE-226 (part) |

### Day 14 · Sun 2026-12-13

| ID | Title | Module | Done-check | Depends on | Replaces |
|---|---|---|---|---|---|
| T28 | `ulie doctor` and `ulie selftest` | test-kit | `doctor` prints OS, CPU, SIMD, GPUs, drivers and caps; `selftest` runs CPU-twin grids and a golden subset on every present device; both write the results JSON ([developer-guide/test-kit.md](../developer-guide/test-kit.md)) | T27 | ULIE-130 (part), 133a |
| T29 | `ulie bench` with roofline % | test-kit | Measures memory bandwidth and GEMM peak, then decode and prefill speed as % of that roofline; results JSON validates against the schema | T28 | ULIE-133b, 134a |

### Day 15 · Mon 2026-12-14

| ID | Title | Module | Done-check | Depends on | Replaces |
|---|---|---|---|---|---|
| T30 | Chunked prefill | scheduler | Output with chunking on equals output with chunking off, on CPU and GPU | T25 | ULIE-307 |
| T31 | Hash prefix cache | kv-cache, scheduler | Hash chain with LRU eviction; output with the cache on equals output with it off; hit counter in `/metrics` | T30 | ULIE-320, 321 |

### Day 16 · Tue 2026-12-15 · CP4

| ID | Title | Module | Done-check | Depends on | Replaces |
|---|---|---|---|---|---|
| T32 | Fuzz and invariance suite | tests | Fuzz targets for safetensors, config, request JSON and templates run in CI; invariance tests (batch size, chunking, prefix cache, preemption) pass | T31 | ULIE-116b, 244, 310 (part) |
| T33 | Mutation self-test and failure paths | tests, server-api | Planted bugs in five ops are each caught by a test; client disconnect cancels the request; out-of-memory gives a typed error, not a crash | T32 | ULIE-205 (part), 243 (part) |

### Day 17 · Wed 2026-12-16

| ID | Title | Module | Done-check | Depends on | Replaces |
|---|---|---|---|---|---|
| T34 | Catch-up slot, or one stretch item | any | Either all earlier done-checks pass, or one stretch item (ST1-ST6 below) passes its own done-check | T33 | - |
| T35 | User docs with real commands | docs | Quickstart, installation, running, configuration and API pages show commands that were run on CI; compatibility matrix rows filled from CI results | T29 | ULIE-142 (part) |

### Day 18 · Thu 2026-12-17 · CP5 feature freeze

| ID | Title | Module | Done-check | Depends on | Replaces |
|---|---|---|---|---|---|
| T36 | Feature freeze and release candidate | release | All Must done-checks pass in CI; CI builds `v0.1.0-rc.1` artefacts; CHANGELOG "Unreleased" lists every change; [status.md](status.md) final; no feature work after this | T34, T35 | ULIE-332e (part) |

## 3. Stretch tasks (only when ahead of the timeline)

| ID | Title | Module | Done-check | Replaces |
|---|---|---|---|---|
| ST1 | CUDA and HIP graphs for decode | engine-loop, backends | Graph replay output equals eager output; step-time report before and after | ULIE-414a, 414b |
| ST2 | int8 KV cache | kv-cache, kernels | CPU twin and GPU kernels pass; quality check on the golden corpus written down | ULIE-410, 411a, 411b |
| ST3 | `n` > 1 with copy-on-write | kv-cache, scheduler, server-api | Prompt prefilled once; `n` answers equal `n` single runs with the same seeds | ULIE-322a-d |
| ST4 | logprobs | sampler, server-api | Values match HF within tolerance in both API formats | ULIE-241 |
| ST5 | Docker images (CPU, CUDA, ROCm) | release | Images run as non-root, hold no weights and pass the SDK smoke test | ULIE-331, 331b |
| ST6 | Mistral | models | Golden test passes through the Llama-layout builder | ULIE-403 |

## 4. Buffer and testing (2026-12-18 to 2026-12-24)

| ID | Dates | Title | Done-check |
|---|---|---|---|
| B1 | 2026-12-18 to 2026-12-19 | Fixes and docs only | No new features; every fix has a test; `v0.1.0-rc.2` if needed |
| X1 | 2026-12-20 to 2026-12-24 | Run the test kit on Santhosh's machines | Each machine has a results JSON and a row in [compatibility-matrix.md](../testing/compatibility-matrix.md). Plan: [test-plan-dec-20-24.md](../testing/test-plan-dec-20-24.md) |
| R1 | 2026-12-24 | Release go/no-go | Santhosh decides by the criteria in [releasing.md](../developer-guide/releasing.md); he tags on the site |
