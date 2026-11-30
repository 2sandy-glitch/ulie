> **Superseded on 2026-11-30 by [docs/plan/](../plan/README.md) (decisions D25, D26).** Kept as history; do not update. Scope: [plan/scope.md](../plan/scope.md). Long-term roadmap: [plan/roadmap.md](../plan/roadmap.md).

# MVP: the smallest useful ULIE

**Status:** v1.0 draft, 2026-11-24, updated 2026-11-26 (parallel sampling added; tickets in [backlog.md](backlog.md)), pending owner review · **Built from:**
[PRD 4. Scope and phases](../prd/scope-and-phases.md) (4.3 "The MVP"), [PRD 17. Milestones](../prd/milestones.md),
[nfr.md](../nfr.md), [feasibility](../research/feasibility.md), [recommended stack](../research/recommended-stack.md),
[decisions D8-D21](../decisions.md)

This page says **what the MVP is, why it is that size, and how we know it is done**. It adds no
requirements. Every ID below is owned by a PRD section or by [nfr.md](../nfr.md). If this page and
the PRD disagree, the PRD wins.

## 1. In one paragraph
The MVP is **ULIE at the end of M3** (version v0.10, see [milestones.md](milestones.md)). It is a real
serving engine, not only a model runner: many users share one GPU through a paged KV cache and
continuous batching, clients talk to it through the official `openai` SDK, it ships as CPU and
CUDA Docker images, and its numbers are published next to vLLM and llama.cpp
([PRD 4.3](../prd/scope-and-phases.md)). Since 2026-11-26 it also does **parallel sampling**
(`n` > 1): one prompt is prefilled once and its KV blocks are shared by all `n` answers through
copy-on-write, the sharing feature of the PagedAttention paper (FR-K19, FR-S19, FR-D15, FR-A26). It runs two small Apache-2.0 models (Qwen3-0.6B and
Qwen2.5-1.5B-Instruct) from safetensors, on Linux x86-64 CPU and NVIDIA sm_75 and newer.

## 2. Why this size

### 2.1 Why not smaller
| Smaller cut | What it would prove | Why it is not enough | Source |
|---|---|---|---|
| End of M1 (`ulie generate` on CPU) | Loader, tokenizer and forward pass are correct | No GPU, no server. A model runner, like many tutorials | [PRD 4.3](../prd/scope-and-phases.md), [D1](../decisions.md) |
| End of M2 (OpenAI API on a T4) | GPU kernels and the API work | Requests run one at a time and memory is not paged. The skills the project must show (memory, batching, latency under load) are missing | [PRD 4.3 "Why M3 and not M2"](../prd/scope-and-phases.md) |
| M3 without prefix cache | Batching and paging | Prefix caching is cheap once blocks exist, and it is a Must in the PRD (FR-K06, NFR-P18) | [ADR-0016](../adr/0016-paged-kv-cache-and-prefix-index.md), [memory-and-kv-cache](../research/domains/memory-and-kv-cache.md) |
| M3 without copy-on-write sharing | Paging for one sequence per request | Copy-on-write is a block-manager rule; adding it after the pool, invariants and kernels exist means reworking all three. It is what PagedAttention is for (`n` > 1, beam search). Must since 2026-11-26 (FR-K19) | [ADR-0016 amendment](../adr/0016-paged-kv-cache-and-prefix-index.md), [paged-attention §3.5](../research/landscape/techniques/paged-attention.md) |
| M3 without Docker | A binary that serves | The brief puts Docker first; D19 makes the CPU and CUDA images a Must at the first serving milestone | [D19](../decisions.md), [deployment-and-environments](../research/domains/deployment-and-environments.md) |

### 2.2 Why not bigger
| Bigger cut | Why it waits | Source |
|---|---|---|
| More model families, GGUF, MoE, sliding window | None of them changes an MVP interface. `WeightSource`, the registry and the per-layer cache spec already exist at M1 | [feasibility risk 1](../research/feasibility.md), [PRD 4.8](../prd/scope-and-phases.md) |
| Quantized KV, INT4 weights, CUDA graphs, fusions | They need a working core to measure against. Gains, not correctness | [PRD 4.7](../prd/scope-and-phases.md), [quantization-and-optimization](../research/domains/quantization-and-optimization.md) |
| AMD MI300X run, ROCm image | Paid GPU ($2.39/h). HIP compile-only CI from M2 keeps the code portable meanwhile | [D12](../decisions.md), [feasibility risk 5](../research/feasibility.md) |
| Worker-process mode | One process with fail-fast and an outside restart is safe for the MVP | [D17](../decisions.md), [ADR-0012](../adr/0012-staged-process-model.md) |
| RadixAttention, overlap scheduling, beam search (the "mini SGLang" items) | Each sits behind an MVP interface (`PrefixIndex`, the persistent batch, copy-on-write blocks) and is a speed or breadth gain, not a new interface. Should at M4 (FR-K20, FR-S21, FR-S20) | [ADR-0016 and ADR-0017 amendments](../adr/0017-token-budget-step-scheduler.md), [sglang](../research/landscape/engines/sglang.md) |
| Tensor parallelism, speculative decoding, structured outputs | After v1.0. Only seams in the MVP (world size 1, k-token steps) | [feasibility §2](../research/feasibility.md) |

### 2.3 How the MVP meets the owner's six goals
The brief's goals are listed in [brief.md](../research/brief.md); the PRD goal IDs are in
[section 2](../prd/goals-and-non-goals.md).

| Goal | At the MVP | Still to come (v1.0) |
|---|---|---|
| Hardware agnostic (G-01) | CPU and NVIDIA run; one backend interface and ops registry; HIP compiles in CI | MI300X run (M5) |
| Model agnostic (G-02) | Registry, config normaliser, per-layer cache spec; Qwen3 and Qwen2.5 | Llama 3.x, Mistral, SmolLM3, GGUF, MoE (M4) |
| Environment agnostic (G-03) | One binary, no Python at run time; tar/zip; CPU and CUDA images; CPU CI on Linux, Windows, macOS, arm64 | ROCm image, Windows + CUDA build (M5) |
| Performance (G-04) | Paged KV, continuous batching, chunked prefill, prefix cache, parallel sampling on shared blocks, own paged decode attention (+ FlashInfer if S1 passed); first published report | Graphs, fusions, quantized KV, radix prefix index, overlap scheduling (M4); headline targets (M5) |
| Production reliable (G-05) | Bounded queue with 503, cancellation, deadlines, drain, watchdog, fail-fast + restart, 1-hour soak | Worker-process mode (M5) |
| Extensible (G-06) | Interfaces in place: `Device`, ops registry, `WeightSource`, `PrefixIndex`, `Policy`, `EngineChannel`, `Communicator` | More plug-ins behind the same interfaces |

## 3. In and out

| Area | In the MVP | Out of the MVP (where it lands) | Source |
|---|---|---|---|
| Models | Qwen3-0.6B (REF-C, REF-T0), Qwen2.5-1.5B-Instruct (REF-T, REF-L, REF-D); reasoning `<think>` split | Llama 3.x, Mistral, SmolLM3 (M4); sliding window, MoE (M4, Should); hybrid linear attention (after v1.0) | [D14](../decisions.md), [nfr.md REF configs](../nfr.md) |
| Formats | Strict, fuzzed safetensors; pickle refused; `repo@commit` + SHA-256 | GGUF (M4, Should) | [D15](../decisions.md) |
| Tokenizer | HF `tokenizers` through the C shim; Jinja chat templates | Own BPE (Could) | [D11](../decisions.md) |
| Precision | FP32 CPU reference; FP16 on T4; BF16 on Ampere and newer; BF16-on-T4 refused unless flagged | int8 / FP8 KV, INT4 weights (M4) | [PRD 4.6](../prd/scope-and-phases.md) |
| Hardware | Linux x86-64 CPU (AVX2); NVIDIA sm_75-sm_90; Tier 2 CPU builds in CI | AVX-512 variant (M4); MI300X (M5); Windows + CUDA build (M5) | [D13](../decisions.md) |
| Kernels | Vendor GEMM; own memory-bound kernels, sampler, paged decode attention, simple paged prefill; FlashInfer if S1 passed | Own FlashAttention-style prefill (M4, Should); own GEMM (after v1.0) | [D10](../decisions.md) |
| Runtime | Paged KV pool with copy-on-write sharing, token-budget scheduler, continuous batching, chunked prefill, recompute preemption, parallel sampling (`n` > 1) as sequence groups, hash-chain prefix cache with tenant salt | CUDA graphs, radix-tree prefix index, overlap scheduling, beam search (M4, Should); priorities, CPU offload (after v1.0) | [ADR-0016](../adr/0016-paged-kv-cache-and-prefix-index.md), [ADR-0017](../adr/0017-token-budget-step-scheduler.md) |
| API | `/v1/chat/completions`, `/v1/completions` (logprobs, `n` > 1, prompt arrays), `/v1/models`, `/health`, `/ready`, `/metrics`; SSE; API keys; input limits | Structured outputs, tools, Responses API (after v1.0) | [D16](../decisions.md), [ADR-0011](../adr/0011-openai-compatible-http-api.md) |
| Reliability | Fail fast + outside restart; admission with 503 + `Retry-After`; cancellation; deadlines; drain; watchdog | Worker-process mode (M5, Should) | [D17](../decisions.md) |
| Observability | JSON logs; Prometheus `/metrics` with vLLM-compatible definitions; NVTX markers; Grafana compose (Should) | ROCTx on AMD (M5); OpenTelemetry (after v1.0, owner to confirm) | [ADR-0019](../adr/0019-observability-metrics-and-profiling-markers.md), [D21](../decisions.md) |
| Deployment | tar/zip that installs without admin; CPU and CUDA Docker images, non-root, no weights inside; release built by CI from a tag | ROCm image (M5); Kubernetes example on kind (M5, Should) | [D19](../decisions.md) |
| Parallelism | One model, one device; TP seams with world size 1 | TP=2 on Kaggle 2x T4 (after v1.0) | [distributed-inference](../research/domains/distributed-inference.md) |
| Evidence | Report vs vLLM and llama.cpp at 1/10/50/100 users; SGLang on shared prefixes (Should) | Headline roofline targets, AMD numbers, TensorRT-LLM ceiling (M5) | [D20](../decisions.md), [benchmarking.md](benchmarking.md) |

## 4. MVP done-check
The MVP is done when **every Must check of M1, M2 and M3 passes** ([PRD 17.4-17.6](../prd/milestones.md)).
The short list below is what the owner runs or reads to confirm it. Each line points to the PRD check
that owns the detail.

| # | Check | How verified | PRD check | Key IDs |
|---|---|---|---|---|
| 1 | Greedy output matches Hugging Face for Qwen3-0.6B on CPU and both models in FP16 on a T4; logprobs within tolerance | Correctness suite in CI and on Kaggle | M1-6, M2-1 | NFR-P03, FR-M40, FR-E07 |
| 2 | Turning batching, paging, chunked prefill, preemption and prefix cache on or off does not change greedy output | A/B tests and trace replay | M3-2, M3-4 | FR-E07, FR-S05, NFR-P18 |
| 2b | `n` = 4 prefills once and shares prompt blocks; a write into a shared block copies it once; each choice equals a separate seeded run | Unit tests and `openai` SDK test (ULIE-322a-d) | M3-1, M3-2 | FR-K19, FR-S19, FR-A26 |
| 3 | The official `openai` SDK test suite passes, streaming and not, against `ulie serve` on CPU and T4 | SDK suite in CI | M2-5 | FR-A02, FR-A20 |
| 4 | 32 concurrent users on one GPU give ≥ 3x the throughput of one-at-a-time | Pinned `vllm bench serve` on REF-T and REF-L | M3-5 | NFR-P17 |
| 5 | KV block accounting holds after every step; waste < 5%; capacity matches the formula within ±5% | Fuzzed trace replay; benchmark samples | M3-1 | NFR-M07, NFR-P22, NFR-P23 |
| 6 | Cached TTFT ≤ 20% of uncached on the shared-prefix workload; tenant id is in the block hash | Shared-prefix benchmark; unit test | M3-4 | NFR-P18, NFR-S23 |
| 7 | Overload gives 503 + `Retry-After` without hurting admitted requests; SIGTERM drains; a 1-hour soak shows no growth | Load and fault-injection tests | M3-7, M3-8 | NFR-R08, NFR-R10, NFR-R30, NFR-R37 |
| 8 | A fatal GPU error on the T4 ends the process; the Docker restart policy brings it back serving | Fault-injection run on Kaggle / RunPod | M2-8, M3-8 | NFR-R06, NFR-R24 |
| 9 | CPU and CUDA images serve a request on a RunPod pod as non-root with no weights inside | Release test, results committed | M3-10 | NFR-S30, NFR-P27 |
| 10 | Strict parsers and input limits: malformed files and bad requests give clear errors, never a crash; fuzzers run in CI | Fuzz targets; negative tests | M1-3, M2-6 | NFR-S01, NFR-S03, NFR-S12, AR-12 |
| 11 | Report against vLLM and llama.cpp at 1, 10, 50, 100 users is published with raw files, defaults and tuned settings, misses included | `results/` folder review | M3-6 | NFR-P01, NFR-P14, NFR-P15 |
| 12 | HIP compile-only CI is green on every push | CI | M2-2 | AR-07, NFR-SC30 (compile) |
| 13 | Write-ups for M1, M2 and M3 are committed; owner signs off | Review | M1-14, M2-11, M3-13 in [17.4-17.6](../prd/milestones.md) | G-11 |

## 5. Demo script at the MVP
1. `docker run` the CUDA image on a rented L4 (or Kaggle T4), with the model from a mounted volume.
2. Run the official `openai` Python SDK chat example with `stream=True`.
3. Start the pinned `vllm bench serve` client at 32 users; show TTFT, TPOT and KV use on the Grafana dashboard (Should).
4. Show the published comparison table against vLLM and llama.cpp, misses included.

## 6. What could move the MVP
| Risk | Effect on the MVP | Response | Source |
|---|---|---|---|
| Spike S1 fails (FlashInfer not usable from C++) | No library fast path on NVIDIA | Own paged decode and own simple prefill are already Must; report the gap | [feasibility risk 3](../research/feasibility.md) |
| Kaggle T4 driver < 580 | CUDA 13 build cannot run on the free GPU | CUDA 12.x build, or a cheap rented 3090 | [feasibility risk 2](../research/feasibility.md) |
| Spike S3 shows the scheduler design is wrong | M3 slips | Fix the design on CPU before any GPU rental | [ADR-0017](../adr/0017-token-budget-step-scheduler.md) |
| Effort runs over | MVP arrives later. The ticket backlog puts M3 at about 72 days (14 weeks), the top of the 8-14 week estimate, and M1-M3 at about 205 days | Nothing in M4/M5 is pulled forward; MVP scope stays fixed; the owner decides open point O-1 in [backlog.md](backlog.md) | [feasibility risk 1](../research/feasibility.md), [backlog.md §3](backlog.md) |

## 7. Tickets
The MVP is the tickets of M1, M2 and M3 in [backlog.md](backlog.md) (§4-§6): 179 tickets.
The parallel-sampling work is ULIE-322a to ULIE-322d. The M3 release and image rules (DP rows)
are ULIE-331d and ULIE-332d to ULIE-332f.
