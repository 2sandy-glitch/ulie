# 4. Scope and phases

**Status:** 🟢 v1.0 draft, 2026-11-24, updated 2026-11-26 (v1.1, D22), accepted pending owner review · **Built from:**
[recommended-stack](../research/recommended-stack.md) (backend plan by phase, how the six goals are met),
[feasibility](../research/feasibility.md) §1-3, §5-7, [decisions D8-D21](../decisions.md),
[ADR-0007](../adr/0007-gpu-backend-order-cuda-first-hip-portable.md),
[ADR-0008](../adr/0008-platform-support-tiers.md),
[ADR-0009](../adr/0009-model-architecture-registry-and-scope.md),
[ADR-0010](../adr/0010-model-formats-safetensors-then-gguf.md),
[ADR-0012](../adr/0012-staged-process-model.md),
[ADR-0014](../adr/0014-deployment-and-hosting.md),
[ADR-0016](../adr/0016-paged-kv-cache-and-prefix-index.md),
[ADR-0017](../adr/0017-token-budget-step-scheduler.md),
[ADR-0021](../adr/0021-testing-and-benchmarking-approach.md), [NFRs](../nfr.md),
[architecture v1.0](../design-history/architecture.md), [owner's brief](../research/brief.md) §6

> **Amendment 2026-11-30 (Santhosh; D23-D35).** This PRD is now a detailed requirements reference under the doc freeze ([D25](../decisions.md)). Where it disagrees with the December plan, the plan wins: v0.1.0 scope and dates are in [plan/scope.md](../plan/scope.md) and [plan/timeline.md](../plan/timeline.md) ([D26](../decisions.md)); M1-M5 are now the long-term [roadmap](../plan/roadmap.md). Phases and milestone contents here describe the long-term path only. INT4 weight-only moves from Should to v1.0 Must ([D32](../decisions.md)).

This section says **what is in v1.0, in which order it is built, and what is left out**. It
defines the five milestones M1-M5, picks the MVP, and shows where each of the brief's six phases
lands. Detailed tasks and dates belong to the milestone plan, not here.

**In short**
- v1.0 is the end of M5; the MVP (the first real serving engine) is the end of M3.
- Order follows cost: laptop CPU first, then the free Kaggle T4, then rented GPUs only for what a T4 cannot show.
- Each milestone ends in a demo; done-checks live in [section 17](milestones.md).
- Should items can slip to v1.x with a written reason; Must items cannot.
- Scope changes only through a new decision (D22 onwards).

## 4.1 Summary
- **v1.0 = end of M5.** It runs Llama-layout dense models on CPU and NVIDIA GPUs, serves an
  OpenAI-compatible API with continuous batching, a paged KV cache and prefix caching, reads
  safetensors (and GGUF as a Should), and passes its test suite on a rented AMD MI300X
  ([feasibility §1](../research/feasibility.md)).
- **MVP = end of M3.** This is the first build that is a real serving engine, not just a model
  runner: many users at once, paged memory, an OpenAI API, Docker images and published
  numbers against vLLM and llama.cpp (section 4.3).
- **Milestones are steps with done-checks, not dates.** Each one ends in a demo that works on its
  own, so the project still has value if it stops early ([feasibility risk 1](../research/feasibility.md)).
- **The order is set by cost.** CPU first (free, on the laptop). Then the free Kaggle T4. Rented
  GPUs only for what a T4 cannot show: BF16, FlashInfer fast paths, FP8, AMD
  ([feasibility §5](../research/feasibility.md)).
- **Total estimate for M1-M5:** about 30-50 person-weeks of focused work and about $100-170 of
  GPU rental. Both are **estimates, not measurements** ([feasibility §5, §7](../research/feasibility.md)).

## 4.2 Milestones at a glance
M1-M5 are defined in the [README](README.md#milestones). Effort and GPU cost per milestone are in
[section 17.11](milestones.md#1711-effort-and-gpu-budget-per-milestone) (estimates, not measurements).

| Milestone | Goal in one line | Main content | Hardware | Demo at the end |
|---|---|---|---|---|
| **Phase 0b** | Close the research gaps | T4 driver check, FlashInfer-from-C++ spike (S1), vLLM and llama.cpp baselines, PRD agreed | Laptop, Kaggle T4, 2-4 h RTX 4090 | Baseline results committed |
| **M1** | Foundations on CPU | Build and CI, safetensors reader, config normaliser, model registry, tokenizer shim, CPU forward pass, sampling, `ulie generate`, ops registry, benchmark plumbing | Laptop (AVX2); free GitHub runners | `ulie generate` gives the same text as Hugging Face for Qwen3-0.6B on CPU |
| **M2** | GPU and API | CUDA backend on the T4, own kernels + cuBLAS, HIP compile-only CI, OpenAI-compatible server with SSE, API keys, limits, fail-fast, first metrics, first baselines | Kaggle T4 (free); optional short rental | The official `openai` SDK streams a chat reply from `ulie serve` on a T4 |
| **M3 (MVP)** | Serving core | Paged KV, token-budget scheduler, continuous batching, chunked prefill, preemption, parallel sampling (`n` > 1) with copy-on-write blocks, own paged decode attention, FlashInfer path, prefix cache, admission and drain, watchdog, CPU and CUDA Docker images, dashboards, benchmark report | Kaggle T4; rented RTX 3090/4090 and L4 | 32+ concurrent users on one GPU, with a published report against vLLM and llama.cpp |
| **M4** | Models and optimisation | Llama 3.x, Mistral, SmolLM3; GGUF; sliding window; MoE; int8/FP8 KV; INT4 weights; CUDA graphs and fusions; AVX-512 variant; radix-tree prefix index, overlap scheduling, beam search (Should) | Kaggle T4; rented 4090/L4 | Same Q4_K_M GGUF served by ULIE and llama.cpp side by side; KV capacity before/after int8 KV |
| **M5 (v1.0)** | Production and breadth | AMD MI300X run, worker-process mode, ROCm image, Windows CUDA build, compatibility matrix, headline numbers, release hardening | Rented MI300X ($2.39/h), RTX 4090, a few H100 hours; free CI runners | v1.0 release: same test suite green on NVIDIA and AMD, numbers and matrix published |
| **after v1.0** | Advanced, pick by interest | Tensor parallelism, hybrid linear attention, speculative decoding, structured outputs, tool calling and more (section 4.7) | Kaggle 2x T4; optional rentals | Each item gets its own done-check when planned |

## 4.3 The MVP
### What the MVP is
The MVP is the **end of M3**. At that point ULIE:

| Area | MVP has |
|---|---|
| Models | Qwen3-0.6B and Qwen2.5-1.5B-Instruct from safetensors ([D14](../decisions.md), [nfr.md reference configs](../nfr.md)) |
| Hardware | Linux x86-64 CPU and Linux + NVIDIA sm_75 and newer (Tier 1, [D13](../decisions.md)); CPU builds green on Windows, macOS and Linux arm64 CI (Tier 2) |
| API | `/v1/chat/completions`, `/v1/completions` with logprobs and `n` > 1, `/v1/models`, `/health`, `/ready`, `/metrics`; SSE streaming; API keys ([D16](../decisions.md), [ADR-0011](../adr/0011-openai-compatible-http-api.md)) |
| Engine | Paged KV cache, continuous batching with one token budget, chunked prefill, recompute preemption, hash-chain prefix cache, parallel sampling (`n` > 1) with copy-on-write blocks (FR-K19, FR-S19, FR-A26) ([ADR-0016](../adr/0016-paged-kv-cache-and-prefix-index.md), [ADR-0017](../adr/0017-token-budget-step-scheduler.md)) |
| Reliability | Bounded queue with 503 + `Retry-After`, cancellation, deadlines, drain on SIGTERM, watchdog, fail fast on sticky GPU errors with an outside restart ([D17](../decisions.md), [nfr.md §5](../nfr.md)) |
| Deployment | tar/zip release; CPU and CUDA Docker images, non-root, with probes ([D19](../decisions.md), [ADR-0014](../adr/0014-deployment-and-hosting.md)) |
| Evidence | Benchmark report against vLLM and llama.cpp, with raw files, following the [benchmark protocol](../design-history/benchmarking.md) ([D20](../decisions.md)) |

### Why M3 and not M2
- At M2, ULIE answers API requests, but it does not batch users and has no paged memory. That is
  a model runner. The skills the project must prove are memory, batching and latency under load
  ([D1](../decisions.md)).
- The portfolio story is concurrency and memory efficiency, measured honestly. ULIE is not
  expected to beat vLLM or llama.cpp on raw speed everywhere
  ([recommended-stack, "How the six goals are met"](../research/recommended-stack.md),
  [feasibility risk 7](../research/feasibility.md)). That story needs M3.
- M2 is still a useful checkpoint. It is the "first usable demo" and the first point where every
  later feature can be measured through the real API.

### What the MVP leaves out on purpose
GGUF, sliding window, MoE, quantized KV, INT4 weights, CUDA graphs, AMD runs, worker-process mode,
the ROCm image, the Windows CUDA build, and the M4 Shoulds radix-tree prefix index, overlap scheduling and beam search. Each of these is planned for M4 or M5 and none of them
changes the MVP's interfaces ([feasibility risk 1](../research/feasibility.md)).

## 4.4 Phase 0b: before M1
Phase 0b is a short gate between research and M1. M1 can start in parallel on CPU work, but
the GPU parts of M2 and the attention plan of M3 depend on its results
([feasibility §7](../research/feasibility.md)).

| Step | Done when | Why it matters | Source |
|---|---|---|---|
| Record `nvidia-smi` and CUDA version on Kaggle and Colab T4 | Driver version written down; CUDA 12 vs 13 build decided | CUDA 13 needs driver ≥ 580; one dated Kaggle output shows 535 | [feasibility risk 2](../research/feasibility.md) |
| Spike S1: FlashInfer from plain C++ on a T4 | Decode and prefill headers compile from CMake/nvcc and pass a numeric check on sm_75, or the failure is written down | Decides whether M3 has a library fast path or only own kernels | [D10](../decisions.md), [feasibility risk 3](../research/feasibility.md) |
| Baseline runs: vLLM and llama.cpp, T4 and local CPU, Qwen3-0.6B and Qwen2.5-1.5B | Results JSON committed with pinned versions | Targets in [nfr.md](../nfr.md) are re-checked against real numbers | [D20](../decisions.md), [benchmarking](../design-history/benchmarking.md) |
| PRD v1.0 agreed | Owner signs off this PRD | Scope is fixed before code | [decisions, status of D8-D21](../decisions.md) |

## 4.5 Exit checks per milestone
The done-checks for each milestone are owned by [section 17](milestones.md) (17.4 to 17.8). A
milestone is done when every **Must** check passes. A **Should** check may slip to a later
milestone or to v1.x with a written reason in the milestone write-up ([section 17.10](milestones.md)).

## 4.6 Scope by area
Each row names the milestone where the item first lands. "Later" means designed for now (the
interface or seam exists) but built after v1.0. "Won't" means not in v1.0 and not planned.

| Area | v1.0 (priority, milestone) | Later | Won't | Source |
|---|---|---|---|---|
| Models | Qwen3 (Must, M1), Qwen2.5 (Must, M2), Llama 3.x and Mistral (Must, M4), SmolLM3 (Should, M4); reasoning `<think>` parsing (Must, M2); sliding window and MoE (Should, M4) | Hybrid linear attention first after v1, then Mamba-2 hybrids; MLA, gpt-oss, multimodal | T5/BART, pure Mamba-1, RWKV, diffusion LMs | [D14](../decisions.md), [feasibility §1-3](../research/feasibility.md) |
| Formats | Safetensors, strict and fuzzed (Must, M1); GGUF v3 with 7 types (Should, M4) | GGUF i-quants | Pickle, ONNX, TensorRT plans, MLX | [D15](../decisions.md) |
| Tokenizer | HF `tokenizers` through a C shim (Must, M1); own GPT-2 BPE as a learning option (Could) | - | Own default tokenizer | [D11](../decisions.md) |
| Precision | FP32 CPU reference (M1); FP16 (M2); BF16 on Ampere and newer (M3); int8 KV (Must, M4); FP8 KV, INT4 weight-only (Should, M4). BF16 on a T4 runs as FP16 only with a flag, and is logged | FP8 W8A8, SmoothQuant, FP4, 2-bit KV | Own quantizer | [recommended-stack](../research/recommended-stack.md), [quantization-and-optimization](../research/domains/quantization-and-optimization.md) |
| CPU | x86-64 AVX2 (Tier 1, M1); AVX-512 variant (Should, M4); Linux arm64, Windows, macOS CPU in CI (Tier 2, M1) | AMX, ZenDNN | Performance claims for Tier 2 CPUs | [D13](../decisions.md), NFR-SC28 |
| GPU | NVIDIA sm_75 to sm_90 (Tier 1, M2); AMD ROCm: compile-only CI (M2), MI300X run (M5) | Intel SYCL, Apple Metal, Vulkan, NPUs (designed for, as new in-tree backends; plugin loading is Later, BC-26) | Pre-Turing NVIDIA (incl. Kaggle P100); OpenVINO, QNN, TensorRT as backends; consumer Radeon validation | [D12](../decisions.md), [D13](../decisions.md), [feasibility §3](../research/feasibility.md) |
| Kernels | Vendor GEMM; own memory-bound kernels and paged decode attention (M2-M3); FlashInfer fast path if S1 passes (M3); own prefill attention as a learning option (Should, M4) | Own GEMM as a learning step; CK/aiter on AMD | - | [D10](../decisions.md) |
| Runtime | Paged KV, continuous batching, chunked prefill, recompute preemption, hash prefix cache, parallel sampling (`n` > 1) with copy-on-write blocks (Must, M3); CUDA graphs, radix-tree prefix index, overlap scheduling, beam search (Should, M4) | Priorities, CPU KV offload, speculative decoding | Swap-to-CPU preemption, lossy KV eviction | [ADR-0016](../adr/0016-paged-kv-cache-and-prefix-index.md), [ADR-0017](../adr/0017-token-budget-step-scheduler.md) |
| API | OpenAI chat and completions, logprobs, models, health, ready, metrics, SSE (Must, M2) | Structured outputs (XGrammar), tool calling, Responses API subset | WebSocket, own Python SDK, web UI | [D16](../decisions.md), [ADR-0011](../adr/0011-openai-compatible-http-api.md) |
| Reliability | Fail fast + outside restart (Must, M2-M3); admission, cancellation, drain, watchdog (Must, M3); worker-process mode (Should, M5) | - | Idempotency keys, cross-machine HA, server-side retry of generations | [D17](../decisions.md), [nfr.md §5](../nfr.md) |
| Security | Strict parsers, no pickle, hash checks, API keys, input limits, tenant salt (Must, M1-M3); TLS by a reverse proxy (Must, M3); built-in TLS (Could, M5) | Per-key rate limits (Could, after v1.0, NFR-S18), model signing | Running code from model repos | [ADR-0020](../adr/0020-security-model.md), [nfr.md §2](../nfr.md) |
| Observability | Prometheus `/metrics` with vLLM-compatible definitions (M2); NVTX/ROCTx markers (M2); Grafana compose (Should, M3) | OpenTelemetry tracing as an optional build flag (owner to confirm, [D21](../decisions.md)) | - | [ADR-0019](../adr/0019-observability-metrics-and-profiling-markers.md) |
| Parallelism | One model on one device; seams for TP with world size 1 (Must, M3) | TP=2 on Kaggle 2x T4, then TP=4 rented | Multi-node, pipeline/expert/context parallelism, disaggregated prefill/decode, built-in router | NFR-SC01, NFR-SC03, NFR-SC05, NFR-SC06, NFR-SC23 |
| Deployment | tar/zip without admin (M3); CPU and CUDA Docker images (Must, M3; CUDA image publication per DP-61); ROCm image (Should, M5); Kubernetes example manifest on kind with the CPU image (Should, M5) | Dynamic backend loading; Python bindings | Helm chart, operator, database | [D19](../decisions.md), [D21](../decisions.md), [ADR-0014](../adr/0014-deployment-and-hosting.md), [ADR-0015](../adr/0015-no-database-in-v1.md) |
| Benchmarks | vLLM and llama.cpp (Must, M2-M3); SGLang (Should, M3); TensorRT-LLM ceiling (Could, M5) | 70B TP=4 demo on rented H100s | Own load generator | [D20](../decisions.md) |

## 4.7 Mapping the brief's six phases
The brief proposes six phases ([brief §6](../research/brief.md)). ULIE keeps their intent but
regroups the work into M1-M5. The main reasons:
- **The API comes early (M2), not in phase 3.** Every later feature is then measured through the
  real API, with the same client as vLLM.
- **The brief's phase 2 is split over M3 and M4.** The serving core (paged KV, batching, prefix
  cache) is the MVP. Quantization and graphs come after, because they need a working core to
  measure against.
- **Cross-platform work is narrowed to what can be tested on this budget** ([D13](../decisions.md)).

### Brief phase to milestone
| Brief phase | Brief deliverable | Where it lands in ULIE | Difference from the brief |
|---|---|---|---|
| 0. Research and feasibility | Research document, ADRs, architecture diagram, feasibility report | Phase 0 (done) + Phase 0b spikes | Same. Phase 0b adds the T4 driver check, spike S1 and baselines |
| 1. Basic inference runtime | Working inference runtime | M1 (CPU) + M2 (CUDA on T4) | Split in two so the CPU path is finished and tested before any GPU time is used |
| 2. Performance engine | High-performance inference engine | M3 (KV manager, batching, memory pool, paged attention) + M4 (quantization, graphs, fusions) | Prefix caching moves here from the brief's phase 5, because it builds on the paged cache |
| 3. Production serving | Production-ready inference server | M2 (API, streaming, auth, health, fail-fast) + M3 (admission, drain, watchdog, Docker) + M5 (worker mode) | API first, so all later work is measured through it. Per-key rate limiting is later; v1 has a global bounded queue with 503 |
| 4. Cross-platform support | Multiple validated hardware and deployment targets | M1 (ARM, Windows, macOS CPU in CI) + M2 (ROCm compile-only) + M3 (Docker) + M5 (MI300X, ROCm image, Windows CUDA build) | Narrower: OpenVINO is Won't; Intel GPU, Apple Metal and NPUs are designed for, not built; Kubernetes is one tested example at M5 (Should) |
| 5. Advanced inference | Advanced inference platform | After v1.0, except prefix caching (M3) | Multi-node and disaggregation are Won't for v1; TP, speculative decoding and multimodal are Later with seams in v1 |

### Each brief work item
| Brief phase | Work item | Milestone | Priority | Source |
|---|---|---|---|---|
| 1 | Load a small LLM | M1 (Qwen3-0.6B) | Must | [D14](../decisions.md) |
| 1 | Tokenizer integration | M1 | Must | [D11](../decisions.md) |
| 1 | Prefill and decode | M1 (CPU), M2 (GPU) | Must | [inference-fundamentals](../research/domains/inference-fundamentals.md) |
| 1 | CPU inference | M1 | Must | [D13](../decisions.md) |
| 1 | NVIDIA CUDA | M2 | Must | [D12](../decisions.md) |
| 1 | Basic generation | M1 (`ulie generate`) | Must | [feasibility §7](../research/feasibility.md) |
| 2 | KV cache manager | M3 | Must | [ADR-0016](../adr/0016-paged-kv-cache-and-prefix-index.md) |
| 2 | Continuous batching | M3 | Must | [ADR-0017](../adr/0017-token-budget-step-scheduler.md) |
| 2 | Memory pooling | M3 (no device allocation per token, NFR-SC08) | Must | [ADR-0016](../adr/0016-paged-kv-cache-and-prefix-index.md) |
| 2 | Quantization | M4 (int8/FP8 KV, INT4 weights, GGUF types) | Should | [quantization-and-optimization](../research/domains/quantization-and-optimization.md) |
| 2 | Attention optimization | M3 (own paged decode, FlashInfer), M4 (own prefill kernel) | Must / Should | [D10](../decisions.md) |
| 2 | GPU memory management | M2 (memory accounting, NFR-M08), M3 (KV budget and admission) | Must | [memory-and-kv-cache](../research/domains/memory-and-kv-cache.md) |
| 3 | OpenAI-compatible API | M2 | Must | [D16](../decisions.md) |
| 3 | Streaming | M2 (SSE) | Must | [ADR-0011](../adr/0011-openai-compatible-http-api.md) |
| 3 | Concurrent requests | M3 (batched); M2 accepts them but may run one at a time | Must | [ADR-0017](../adr/0017-token-budget-step-scheduler.md) |
| 3 | Authentication | M2 (API keys) | Must | [ADR-0020](../adr/0020-security-model.md) |
| 3 | Rate limiting | M3 (global bounded queue, 503); per-key limits after v1.0 | Must / Could (after v1.0, NFR-S18) | NFR-R10, NFR-S18 |
| 3 | Health checks | M2 (`/health`, `/ready`) | Must | NFR-M09, NFR-M10 |
| 3 | Failure recovery | M2-M3 (fail fast + outside restart), M5 (worker mode) | Must / Should | [D17](../decisions.md) |
| 4 | AMD ROCm | M2 (compile-only), M5 (MI300X run, image) | Must | [D12](../decisions.md) |
| 4 | Intel OpenVINO | - | Won't | [D13](../decisions.md) |
| 4 | Apple Metal | After v1.0 (designed for) | Later | [D13](../decisions.md) |
| 4 | ARM | M1 (Linux arm64 and macOS arm64 CPU in CI) | Must | NFR-SC28 |
| 4 | Windows | M1 (CPU in CI), M5 (CUDA build, not GPU-tested) | Must / Should | NFR-SC28, NFR-SC29 |
| 4 | Docker | M3 (CPU, CUDA), M5 (ROCm) | Must / Should | [D19](../decisions.md) |
| 4 | Kubernetes | M5 (tested example on kind) | Should | [D19](../decisions.md), [ADR-0014](../adr/0014-deployment-and-hosting.md) |
| 5 | Multi-GPU | After v1.0 (TP=2 on Kaggle 2x T4 first); seams at M3 | Later | NFR-SC03, NFR-SC05 |
| 5 | Multi-node | - | Won't | NFR-SC06 |
| 5 | Speculative decoding | After v1.0 (n-gram first) | Later | [feasibility §2](../research/feasibility.md) |
| 5 | Prefix caching | M3 | Must | NFR-P18, [ADR-0016](../adr/0016-paged-kv-cache-and-prefix-index.md) |
| 5 | Disaggregated prefill/decode | - | Won't | NFR-SC06 |
| 5 | Multimodal | After v1.0 (`inputs_embeds` hook in v1) | Later | [feasibility §2](../research/feasibility.md) |

### ADR and architecture phase labels
The ADRs and [architecture.md](../design-history/architecture.md) use the research "Phase" labels
([feasibility §7](../research/feasibility.md)). They map to milestones like this. Where an NFR
gives an exact milestone, the NFR wins.

| Label in ADRs / architecture | Milestones |
|---|---|
| Phase 0b | Phase 0b (before M1) |
| Phase 1 (basic runtime) | M1, plus the CUDA part of M2 |
| Phase 2 (performance engine) | M3, plus graphs, fusions, quantized KV and more model families in M4 |
| Phase 3 (production serving) | M2 (API, auth, metrics) and M3 (admission, drain, Docker, report) |
| Phase 4 (breadth, v1.0) | M4 (GGUF, sliding window, MoE, INT4) and M5 (AMD, worker mode, matrix) |
| Phase 5 (advanced) | after v1.0 |

[D19](../decisions.md)'s "first serving milestone" means M3 (serving core); ADR-0014 places Docker in Phase 3.

## 4.8 What slips first
The slip list (what may move to v1.x, and what may not) is owned by
[section 17.10](milestones.md#1710-what-may-slip-and-what-may-not). Must items do not slip. If a
Must item cannot be met, the owner records a new decision first (section 4.9).

## 4.9 Scope-change rule
- Scope changes only through a new entry in [decisions.md](../decisions.md) (D22 onwards). It says
  what moves, why, and what it costs.
- If the change touches the design, an ADR is written or superseded first
  ([adr/README.md](../adr/README.md)).
- This section, the milestone plan and any affected requirement rows are then updated in the same
  commit.
- A missed performance target is **not** a scope change. It is published as missed, with the
  reason (NFR-P01).

## 4.10 Open points for owner review
| # | Point | Proposal in this section |
|---|---|---|
| 1 | MVP at the end of M3 rather than M2 | M3, because batching and paged memory are what the project must show (section 4.3) |
| 2 | Effort and cost per milestone ([section 17.11](milestones.md)) | Our own split of the feasibility per-phase estimates; replace with real numbers after M1 |
| 3 | Kubernetes example | Should at M5, following [D19](../decisions.md) and ADR-0014 ("later, Phase 4-5"); may slip to v1.x |
| 4 | OpenTelemetry | Later, as an optional build flag; this differs from the brief and is still open in [D21](../decisions.md) |
