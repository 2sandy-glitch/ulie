# 17. Milestones

**Status:** 🟢 v1.0 draft, 2026-11-24, updated 2026-11-26 (v1.1, D22), accepted pending owner review · **Built from:** [feasibility §5-§7](../research/feasibility.md), [recommended stack](../research/recommended-stack.md) (backend plan by phase), [decisions D8-D21](../decisions.md), [ADR-0004](../adr/0004-kernel-strategy-split-hybrid.md), [ADR-0007](../adr/0007-gpu-backend-order-cuda-first-hip-portable.md), [ADR-0012](../adr/0012-staged-process-model.md), [ADR-0014](../adr/0014-deployment-and-hosting.md), [ADR-0016](../adr/0016-paged-kv-cache-and-prefix-index.md), [ADR-0017](../adr/0017-token-budget-step-scheduler.md), [ADR-0021](../adr/0021-testing-and-benchmarking-approach.md), [architecture v1.0](../design-history/architecture.md), [NFRs](../nfr.md), [benchmark protocol](../design-history/benchmarking.md)

> **Amendment 2026-11-30 (Santhosh; D23-D35).** This PRD is now a detailed requirements reference under the doc freeze ([D25](../decisions.md)). Where it disagrees with the December plan, the plan wins: v0.1.0 scope and dates are in [plan/scope.md](../plan/scope.md) and [plan/timeline.md](../plan/timeline.md) ([D26](../decisions.md)); M1-M5 are now the long-term [roadmap](../plan/roadmap.md). Milestone gates and spike gates are replaced by checkpoints CP0-CP5 and task done-checks ([plan/tasks.md](../plan/tasks.md)).

This section says **what each milestone (M1-M5) must prove before it closes**. It owns no
requirement IDs. It points to requirements owned by other sections and by [nfr.md](../nfr.md).

The step-by-step build plan (versions, tasks, order inside each milestone, backlog) lives in
[../plan/milestones.md](../design-history/milestones.md). That file is written after this PRD is agreed.
If the two ever disagree, the PRD wins until the owner changes it.

## 17.1 How milestones work

| Rule | What it means | Source |
|---|---|---|
| Steps, not dates | A milestone closes when its done-checks pass, not on a calendar day. Effort figures below are estimates only | [feasibility §7](../research/feasibility.md) |
| Same five labels everywhere | M1-M5 mean the same thing in the PRD, [nfr.md](../nfr.md#milestones) and the plan. ADRs and the research use phase labels; the match is in 17.3 | [PRD README](README.md#milestones) |
| "First milestone" is the source of truth | Each requirement row in sections 2-9 and in nfr.md names its first milestone. A milestone's done-checks include **every Must row whose first milestone is that milestone**, even if this page does not list it by name | [PRD README](README.md#requirement-tables) |
| Each milestone ends in a demo | Something the owner can run and show, not only passing tests. This limits the effort risk | [feasibility §6 risk 1](../research/feasibility.md) |
| Learn, test, build, measure, write up | Each step inside a milestone follows this loop. The owner reviews and approves every step | Owner's working rules |
| Honest results | Misses are published with the reason, never tuned away | [NFR-P01](../nfr.md#1-performance), [benchmarking.md](../design-history/benchmarking.md) |
| Rent only for what a T4 cannot show | CPU and free Kaggle T4 first; paid GPUs only for BF16, FlashInfer fast paths, FP8, AMD and headline runs | [feasibility §5](../research/feasibility.md) |

## 17.2 Before M1: phase 0b gate

M1 CPU work may start in parallel with these checks. The GPU parts of M2 and the M3 attention
plan wait for their results ([section 4.4](scope-and-phases.md)). They close the gaps the
research could not close on paper.
The detailed spike plan is written after this PRD.

| # | Check | How verified | Done when | Source |
|---|---|---|---|---|
| 1 | Kaggle (and Colab) T4 driver and CUDA version recorded | `nvidia-smi` output committed | Driver version is in the hardware note and the CUDA 12 vs 13 build choice is made ([NFR-SC34](../nfr.md#6-scalability-limits-and-portability)) | [feasibility §6 risk 2](../research/feasibility.md), [ADR-0007](../adr/0007-gpu-backend-order-cuda-first-hip-portable.md) |
| 2 | Spike S1: FlashInfer called from plain C++ on a T4 | Small CMake/nvcc program, numeric check against a CPU reference | Decode and prefill headers compile and pass on sm_75, **or** the failure is documented and the own-kernel fallback becomes the NVIDIA default | [ADR-0004](../adr/0004-kernel-strategy-split-hybrid.md), [D10](../decisions.md), [recommended stack C1](../research/recommended-stack.md) |
| 3 | Baseline runs: vLLM and llama.cpp | Pinned `vllm bench serve` client; results JSON committed with versions | Qwen3-0.6B and Qwen2.5-1.5B baselines exist on the Kaggle T4 and the laptop CPU, per the benchmark protocol | [D20](../decisions.md), [testing-and-benchmarking](../research/domains/testing-and-benchmarking.md) |
| 4 | Owner review of D8-D21, ADR-0001 to ADR-0022, architecture, NFRs and this PRD | Sign-off tables filled in | Status lines change from "pending owner review" to signed off | [PRD README approval checklist](README.md#approval-checklist) |

## 17.3 Milestones at a glance

| Milestone | Goal | Research phases ([feasibility §7](../research/feasibility.md)) | Hardware | Demo at the end |
|---|---|---|---|---|
| **M1** | Foundations on CPU: loader, model, tokenizer, CLI, CI | Phase 1, CPU steps | Dev laptop (8-core/16-thread AVX2 (Ryzen 7 7735HS), ~14 GB RAM); free CI runners | `ulie generate` on the laptop gives the same greedy text as Hugging Face for Qwen3-0.6B |
| **M2** | GPU and API: CUDA backend on a T4, OpenAI-compatible server | Phase 1, CUDA steps; API part of phase 3 | Kaggle T4 (free) | The official `openai` Python SDK streams a chat answer from `ulie serve` on a Kaggle T4 |
| **M3** | Serving core: paged KV, continuous batching, prefix cache, CPU and CUDA Docker images | Phase 2 core; Docker and benchmark parts of phase 3 | Kaggle T4; rented RTX 3090/4090 and L4 | 32 concurrent users on an L4 from the CUDA Docker image, with a published report against vLLM and llama.cpp |
| **M4** | Models and optimisation: more architectures, GGUF, quantization, graphs and fusions | Phase 2 optimisation; phase 4 models and formats | Kaggle T4; rented RTX 4090/L4 at the milestone | Same Q4_K_M GGUF file served by ULIE and llama.cpp side by side; KV capacity before and after int8 KV |
| **M5** | Production and breadth (v1.0): worker mode, AMD MI300X run, release hardening | Rest of phase 3 and phase 4 | Rented L4, MI300X ($2.39/h), short H100 run; free CI runners for Windows, macOS, arm64 | v1.0 release: tar/zip and Docker images, published results on NVIDIA and AMD, dated compatibility matrix |
| after v1.0 | Phase 5 items (TP on GPUs, speculative decoding, hybrid linear attention, structured outputs and tools, and so on) | Phase 5 | Not planned | Each gets its own done-check when planned ([feasibility §2](../research/feasibility.md)) |

## 17.4 M1: Foundations on CPU

**Scope:** CMake skeleton and CI; strict safetensors reader; config normaliser and architecture
registry with Qwen3; Hugging Face tokenizer through the C shim; CPU forward pass, sampling and
stop handling; `ulie generate`; config by flags, env and YAML; JSON logs; the start of the
supply-chain checks. No GPU needed.

| # | Done-check | How verified | Requirements checked | Source |
|---|---|---|---|---|
| 1 | CI is green on Linux x86-64 (Tier 1) and on Linux arm64, Windows x64 and macOS arm64 CPU (Tier 2) | GitHub Actions on every push | [NFR-SC26](../nfr.md#6-scalability-limits-and-portability), NFR-SC28, NFR-SC33 | [D13](../decisions.md), [ADR-0008](../adr/0008-platform-support-tiers.md), [ADR-0018](../adr/0018-build-and-dependencies.md) |
| 2 | Every dependency and GitHub Action is pinned by hash; SBOM and OSV-Scanner run on the source dependencies | CI check; SBOM file in the build output | [NFR-S25](../nfr.md#2-security-and-auth), NFR-S26, NFR-S27, NFR-S28 | [D21](../decisions.md), [ADR-0022](../adr/0022-licence-and-dependency-licence-policy.md) |
| 3 | The safetensors reader is strict and fuzzed; pickle files are refused; no model code ever runs; models are pinned to `repo@commit` and SHA-256 checked | Fuzz target runs in CI; negative test files; unit tests | NFR-S01, NFR-S02, NFR-S03, NFR-S04, NFR-S09, NFR-S10 | [D15](../decisions.md), [security-and-supply-chain](../research/domains/security-and-supply-chain.md) |
| 4 | Qwen3-0.6B loads through the architecture registry and config normaliser; every malformed test file is rejected | Integration test | Must rows in [section 7](model-support.md) with first milestone M1 | [D14](../decisions.md), [ADR-0009](../adr/0009-model-architecture-registry-and-scope.md), [ADR-0010](../adr/0010-model-formats-safetensors-then-gguf.md) |
| 5 | Token ids are identical to Hugging Face on the test corpus | Corpus test against the HF reference output from `tools/` | Must rows in [section 7](model-support.md) for the tokenizer | [D11](../decisions.md), [ADR-0006](../adr/0006-tokenizer-hf-tokenizers-via-c-shim.md) |
| 6 | CPU greedy output matches Hugging Face; logprobs are within tolerance | Correctness suite (logprob closeness, ≥ 99% greedy match at batch 1) | [NFR-P03](../nfr.md#1-performance); Must rows in [section 8](functional-requirements.md) for decoding with first milestone M1 | [testing-and-benchmarking](../research/domains/testing-and-benchmarking.md), [ADR-0021](../adr/0021-testing-and-benchmarking-approach.md) |
| 7 | `ulie generate` works; config keys come from flags, env and a YAML file with the stated precedence; unknown keys fail | CLI integration tests | Must rows in [section 9](api.md) for the CLI; [NFR-LG20](../nfr.md#3-logging) | [D18](../decisions.md), [ADR-0013](../adr/0013-configuration-flags-env-yaml.md) |
| 8 | Logs are JSON Lines on stderr with the required fields; `startup`, `model_loaded` and `effective_config` lines appear; secrets never appear | Log schema test; grep test for secrets | NFR-LG01, NFR-LG02, NFR-LG03, NFR-LG16, NFR-LG17, NFR-LG18, NFR-LG20, NFR-S24 | [observability](../research/domains/observability.md) |
| 9 | The memory estimate is printed before load, and a model that cannot fit exits cleanly | Unit and integration test | [NFR-R01](../nfr.md#5-error-handling-and-reliability) | [memory-and-kv-cache](../research/domains/memory-and-kv-cache.md) |
| 10 | Host code is clean under ASan, LSan and UBSan | Sanitizer CI job | NFR-R35 | [reliability](../research/domains/reliability.md) |
| 11 | Metrics registry exists behind its interface; vendor headers stay under `src/backends/` and `src/kernels/` | Unit tests; CI include check | NFR-M02, NFR-M14 | [ADR-0019](../adr/0019-observability-metrics-and-profiling-markers.md) |
| 12 | Architecture rules that apply from the start hold: vendor headers isolated, no Python at run time, CPU reference for every op, op choice fixed at load, no silent fallback, only `WeightSource` parses files | CI include and grep checks; unit tests | AR-01 to AR-06, AR-12 to AR-14, AR-21 to AR-23 ([section 5](architecture.md)) | [ADR-0003](../adr/0003-language-cpp-core-and-server.md), [ADR-0005](../adr/0005-backend-abstraction.md) |
| 13 | Measurement is set up honestly: protocol in force, roofline probe on REF-C, first CPU decode number as % of measured STREAM bandwidth | `ulie bench` on the laptop; results committed under `results/` | NFR-P01, NFR-P02, NFR-P04; NFR-P20 and NFR-P30 (Should) | [inference-fundamentals](../research/domains/inference-fundamentals.md), [benchmarking.md](../design-history/benchmarking.md) |
| 14 | Milestone write-up committed (problems hit, trade-offs, what did not work); owner sign-off | Review | All rows above | Owner's working rules |

## 17.5 M2: GPU and API

**Scope:** CUDA backend on the Kaggle T4 (device report, allocator, cuBLAS GEMM, own memory-bound
kernels); HIP compile-only CI; the OpenAI-compatible HTTP server with SSE; auth and limits;
request logs and `/metrics`; fail-fast error handling; the benchmark harness and first
comparisons. Models: Qwen3-0.6B (REF-T0) and Qwen2.5-1.5B-Instruct (REF-T), FP16.

| # | Done-check | How verified | Requirements checked | Source |
|---|---|---|---|---|
| 1 | Every GPU kernel passes its CPU-twin test grid; Qwen3-0.6B and Qwen2.5-1.5B-Instruct in FP16 on the T4 pass the correctness suite (FR-M02); adding Qwen2.5 touched only `src/models/`, tests and docs | Kernel test grid; correctness suite on Kaggle; review of the Qwen2.5 change set | AR-03, AR-15; NFR-P03; Must rows in [section 8](functional-requirements.md) (FR-G, FR-E) with first milestone M2 | [D10](../decisions.md), [ADR-0004](../adr/0004-kernel-strategy-split-hybrid.md) |
| 2 | The same kernel sources compile with HIP in a compile-only ROCm CI job; no inline PTX, no literal warp size | CI job; grep check | AR-07; [NFR-SC30](../nfr.md#6-scalability-limits-and-portability) (compile part) | [D12](../decisions.md), [ADR-0007](../adr/0007-gpu-backend-order-cuda-first-hip-portable.md) |
| 3 | NVIDIA sm_75 and newer is a Tier 1 target; the CUDA 13 build is primary, with a CUDA 12.x build if the Kaggle driver needs it | CI build matrix; run on Kaggle | NFR-SC27, NFR-SC34; Must rows in [section 6](backends-and-compatibility.md) with first milestone M2 | [D13](../decisions.md), [hardware-and-accelerators](../research/domains/hardware-and-accelerators.md) |
| 4 | No silent fallback: a BF16 model on T4 capabilities is refused without the flag, and with it runs FP16 and says so in logs, `/v1/models` and metrics | Integration test | NFR-R13, NFR-R14, NFR-R15, NFR-R16; AR-05 | [ADR-0005](../adr/0005-backend-abstraction.md) |
| 5 | `/v1/chat/completions`, `/v1/completions` (with logprobs), `/v1/models`, `/health`, `/ready` and `/metrics` work; the official `openai` SDK test suite passes, streaming and non-streaming | SDK compatibility tests in CI (CPU) and on the T4 | Must rows in [section 9](api.md) with first milestone M2; NFR-M09, NFR-M10 | [D16](../decisions.md), [ADR-0011](../adr/0011-openai-compatible-http-api.md), [api-and-serving](../research/domains/api-and-serving.md) |
| 6 | The server is safe at the door: binds to localhost by default, API keys and admin key, request and connection limits, templates from the model only, invalid input gives 4xx and never a crash | Negative API tests, one per limit; fuzz targets on request JSON and templates | NFR-S07, NFR-S08, NFR-S12, NFR-S13, NFR-S14, NFR-S15, NFR-S19, NFR-S20, NFR-S21 | [ADR-0020](../adr/0020-security-model.md), [security-and-supply-chain](../research/domains/security-and-supply-chain.md) |
| 7 | Every request has an id and exactly one finish line with timestamps; no prompt text is logged by default; `/metrics` uses vLLM-compatible definitions; profiling markers appear in Nsight | Log and metric schema tests; Nsight capture | NFR-LG08 to NFR-LG12, NFR-LG14, NFR-LG21, NFR-LG23; NFR-M01, NFR-M03 to NFR-M06, NFR-M08, NFR-M13 | [observability](../research/domains/observability.md), [ADR-0019](../adr/0019-observability-metrics-and-profiling-markers.md) |
| 8 | Failures behave as specified: sticky device errors fail fast, NaN fails one request only, a disconnect frees KV within one step, errors use the OpenAI envelope, a failed stream ends with an SSE `error` event | Fault-injection flags; `compute-sanitizer` clean on the GPU suite | NFR-R02, NFR-R04 to NFR-R07, NFR-R09, NFR-R18 to NFR-R20, NFR-R23, NFR-R36, NFR-R38 (first flags) | [D17](../decisions.md), [ADR-0012](../adr/0012-staged-process-model.md), [reliability](../research/domains/reliability.md) |
| 9 | One model on one device per process; max context, body size and thread-pool limits are explicit; HTTP sits behind the `HttpServer` interface | Unit and integration tests; start-up log check | NFR-SC01, NFR-SC07, NFR-SC12, NFR-SC14, NFR-SC16, NFR-SC17; AR-11 | [api-and-serving](../research/domains/api-and-serving.md), [distributed-inference](../research/domains/distributed-inference.md) |
| 10 | Benchmark harness is trustworthy: `--fake-model` client sanity check passes; first fair comparisons with vLLM and llama.cpp on REF-T; single-stream decode reported as % of roofline; cold-start breakdown and the release regression baseline recorded | `ulie bench` and pinned `vllm bench serve`; results committed | NFR-P05, NFR-P06, NFR-P07 (reported), NFR-P09, NFR-P15, NFR-P27 (binary), NFR-P29; NFR-P10 and NFR-P26 (Should) | [D20](../decisions.md), [testing-and-benchmarking](../research/domains/testing-and-benchmarking.md), [benchmarking.md](../design-history/benchmarking.md) |
| 11 | Milestone write-up committed; owner sign-off | Review | All rows above | Owner's working rules |

## 17.6 M3: Serving core

**Scope:** paged KV block pool with the memory estimator and admission; token-budget scheduler
with continuous batching, chunked prefill and recompute preemption; own paged decode attention
behind the attention backend interface (FlashInfer path if S1 passed); hash-based prefix cache
with tenant salt; parallel sampling (`n` > 1) with copy-on-write blocks (FR-K19, FR-S19, FR-A26); overload, deadlines, drain and watchdog; CPU and CUDA Docker images; the first
published report against vLLM and llama.cpp. Headline numbers move to the rented L4 (REF-L) and
RTX 3090/4090 (REF-D).

| # | Done-check | How verified | Requirements checked | Source |
|---|---|---|---|---|
| 1 | KV block accounting holds at every step under fuzzed traces; KV waste < 5%; reported KV capacity matches the formula | Trace-fuzz tests on CPU; benchmark run on REF-L | NFR-M07, NFR-P22, NFR-P23, NFR-SC08 to NFR-SC11, NFR-SC13; Must rows for FR-K in [section 8](functional-requirements.md) | [ADR-0016](../adr/0016-paged-kv-cache-and-prefix-index.md), [memory-and-kv-cache](../research/domains/memory-and-kv-cache.md) |
| 2 | The scheduler passes trace-replay tests on CPU (fake runner first); outputs are identical under memory pressure with recompute preemption; one engine thread owns scheduler state; no device allocation per token | Trace-replay tests; debug-build thread-owner assert; allocator call counter | NFR-R03; AR-08, AR-09; Must rows for FR-S in [section 8](functional-requirements.md); NFR-P13 (Should) | [ADR-0017](../adr/0017-token-budget-step-scheduler.md), [scheduling-and-batching](../research/domains/scheduling-and-batching.md) |
| 3 | Own paged decode attention and the FlashInfer path (if S1 passed) pass one shared test grid; decode is reported as % of measured bandwidth | Kernel test grid; benchmark run | NFR-P08; Must rows for FR-G in [section 8](functional-requirements.md) with first milestone M3; NFR-P11 (Should) | [D10](../decisions.md), [ADR-0004](../adr/0004-kernel-strategy-split-hybrid.md) |
| 4 | The prefix cache gives identical outputs with the cache on and off; cached TTFT ≤ 20% of uncached; the tenant id is in the block hash; single-tenant use is documented | Cache on/off A/B test; benchmark run; docs review | NFR-P18, NFR-S22, NFR-S23 | [ADR-0016](../adr/0016-paged-kv-cache-and-prefix-index.md), [security-and-supply-chain](../research/domains/security-and-supply-chain.md) |
| 5 | Continuous batching gives ≥ 3× the throughput of one-at-a-time at 32 users; latency under load and capacity are reported | Benchmark run on REF-T and REF-L | NFR-P12, NFR-P17 | [scheduling-and-batching](../research/domains/scheduling-and-batching.md) |
| 6 | First full report against vLLM and llama.cpp at 1, 10, 50 and 100 concurrent users, with raw files, defaults and tuned settings; SGLang added for the shared-prefix workload (Should) | Pinned client; report under `results/` | NFR-P14 (first run), NFR-P16 (Should); NFR-P24 (Should) | [D20](../decisions.md), [testing-and-benchmarking](../research/domains/testing-and-benchmarking.md) |
| 7 | Overload and lifecycle work: bounded queue with 503 and `Retry-After`; admitted requests are not hurt; deadlines; drain on SIGTERM; watchdog soft and hard limits | Fault-injection and overload tests | NFR-R08, NFR-R10, NFR-R11, NFR-R22, NFR-R30, NFR-R33, NFR-R34 | [reliability](../research/domains/reliability.md), [api-and-serving](../research/domains/api-and-serving.md) |
| 8 | Crash and restart is proven on real hardware: an out-of-bounds kernel on the T4 leads to a non-zero exit, a Docker restart and serving again; every failure-table row has an automated test; 1-hour soak shows no growth | Fault-injection run on Kaggle; failure-table test map; soak run | NFR-R24, NFR-R37, NFR-R39, NFR-R40 | [ADR-0012](../adr/0012-staged-process-model.md), [reliability](../research/domains/reliability.md) |
| 9 | Load-test gates (1, 10, 50, 100 streams) pass on CPU and on the T4; `/health` and `/ready` stay fast at full load; metrics cost < 1% of step time | Load-test script | NFR-SC18, NFR-SC19, NFR-SC20, NFR-M11, NFR-M12 | [api-and-serving](../research/domains/api-and-serving.md) |
| 10 | CPU and CUDA Docker images run as non-root with no weights inside, pass probes, and run on a RunPod pod; image SBOM and OSV scan; TLS-by-proxy example documented | Image tests; run on RunPod; CI scan | NFR-S16, NFR-S27 (images), NFR-S28 (images), NFR-S30, NFR-P27 (Docker) | [D19](../decisions.md), [ADR-0014](../adr/0014-deployment-and-hosting.md), [deployment-and-environments](../research/domains/deployment-and-environments.md) |
| 11 | Parallel seams exist with world size 1 (`ParallelConfig`, `Communicator`, sharding rules, `StepPlan`/`Executor`) | Unit test with all-ones config | NFR-SC03; AR-10 | [distributed-inference](../research/domains/distributed-inference.md) |
| 12 | Monitoring compose (ULIE + Prometheus + Grafana) shows TTFT/TPOT/KV usage (Should) | Demo run | NFR-M17, NFR-M19, NFR-M20, NFR-M21 (Should) | [observability](../research/domains/observability.md) |
| 13 | Milestone write-up and published report committed; owner sign-off | Review | All rows above | Owner's working rules |

## 17.7 M4: Models and optimisation

**Scope:** the rest of the Llama-layout dense family; GGUF; quantized KV; CUDA graphs and fused
kernels; and the Should items for sliding window, MoE, INT4 weights, own prefill attention, and
the radix-tree prefix index, overlap scheduling and beam search (FR-K20, FR-S21, FR-S20; D22).
M4 holds few new Must NFRs. Most of its Musts are model-support rows in section 7.

| # | Done-check | How verified | Requirements checked | Source |
|---|---|---|---|---|
| 1 | Llama 3.x and Mistral (Must) and SmolLM3 (Should) each pass a tiny-random CI test and a real-model logits test; each change set touches only `src/models/` (AR-15 re-check) | Correctness suite per model | Must rows in [section 7](model-support.md) with first milestone M4 | [D14](../decisions.md), [ADR-0009](../adr/0009-model-architecture-registry-and-scope.md), [model-architectures](../research/domains/model-architectures.md) |
| 2 | GGUF v3 reader with F32/F16/BF16/Q8_0/Q4_K/Q5_K/Q6_K (CPU first, then CUDA); a real Q4_K_M file matches llama.cpp logits within tolerance; KL against FP16 reported; parser strict and fuzzed (Should) | Correctness test with ggml as oracle; fuzz target | NFR-S05; NFR-P15 (GGUF comparison) | [D15](../decisions.md), [ADR-0010](../adr/0010-model-formats-safetensors-then-gguf.md), [llama-cpp](../research/engines/llama-cpp.md) |
| 3 | Per-layer sliding window and MoE (naive first) match Hugging Face; MoE speed reported honestly (Should) | Correctness suite on OLMoE or Qwen3-MoE | Should rows in [section 7](model-support.md) | [D14](../decisions.md), [feasibility §7 phase 4](../research/feasibility.md) |
| 4 | int8 KV runs on the T4 within the quality limit (Must, FR-K11, FR-G14); FP8 KV runs on the L4 (Should, FR-K12); both give ≥ 1.9× token capacity, quality cost reported | Capacity test; quality run | FR-K11, FR-G14; NFR-P25, FR-K12, NFR-SC15 (Should) | [memory-and-kv-cache](../research/domains/memory-and-kv-cache.md), [quantization-and-optimization](../research/domains/quantization-and-optimization.md) |
| 5 | CUDA graphs for decode and fused small kernels are measured, misses included | Benchmark run with and without | NFR-P19 (Should) | [quantization-and-optimization](../research/domains/quantization-and-optimization.md) |
| 6 | INT4 weight-only (GPTQ/AWQ, Marlin-style) quality and speed against FP16 reported, at the priority set in section 7 | Correctness suite; benchmark run | Rows in [section 7](model-support.md) | [recommended stack](../research/recommended-stack.md), [feasibility §7 phase 4](../research/feasibility.md) |
| 7 | Own FlashAttention-style prefill kernel passes the shared attention grid and is benchmarked against the default path; it ships as an option, not the default (Should, learning milestone) | Kernel test grid; benchmark run | Rows in [section 8](functional-requirements.md) | [D10](../decisions.md), [ADR-0004](../adr/0004-kernel-strategy-split-hybrid.md) |
| 8 | CPU TP=2 with a thread communicator gives the same output as TP=1; the AVX-512 variant is chosen at start-up when present (Should) | CPU test; start-up log check | NFR-SC04, NFR-SC31 (Should) | [distributed-inference](../research/domains/distributed-inference.md), [deployment-and-environments](../research/domains/deployment-and-environments.md) |
| 9 | Radix-tree prefix index and overlap scheduling (Should): each passes the existing interface and equality tests and is measured against the M3 path (hit rate, TTFT, step time); beam search matches HF beams on CPU (Should) | Interface suite; A/B tests; benchmark run; Nsight trace | FR-K20, FR-S20, FR-S21 (Should) | [ADR-0016](../adr/0016-paged-kv-cache-and-prefix-index.md), [ADR-0017](../adr/0017-token-budget-step-scheduler.md) amendments 2026-11-26 |
| 10 | Load-test gates and the regression budget are re-run and still pass | Load-test script; benchmark comparison with M3 | NFR-SC20, NFR-P29 | [nfr.md §6](../nfr.md#6-scalability-limits-and-portability) |
| 11 | Milestone write-up committed; owner sign-off | Review | All rows above | Owner's working rules |

## 17.8 M5: Production and breadth (v1.0)

**Scope:** AMD MI300X validation; worker-process mode with a supervisor; headline targets met or
explained; release packaging; Windows and other Tier 2 rows; the compatibility matrix; security
and release hardening. M5 closes v1.0.

| # | Done-check | How verified | Requirements checked | Source |
|---|---|---|---|---|
| 1 | The full test suite passes on a rented MI300X (gfx942); AMD numbers are published with the REF-L tests; HIP sticky-error behaviour recorded; ROCm image built | Suite run on RunPod; results committed | NFR-SC30 (run); NFR-P21, NFR-R41, NFR-M15, NFR-M18 (Should); Must rows in [section 6](backends-and-compatibility.md) with first milestone M5 | [D12](../decisions.md), [D19](../decisions.md), [ADR-0007](../adr/0007-gpu-backend-order-cuda-first-hip-portable.md) |
| 2 | Worker mode (Should): `kill -9` of the worker leaves the front up, returns 503 and restarts the worker; no orphan holds device memory; crash-loop breaker works; IPC cost per token published | Fault-injection tests on Linux (and Windows CPU) | NFR-R25 to NFR-R29 (Should) | [D17](../decisions.md), [ADR-0012](../adr/0012-staged-process-model.md) |
| 3 | Headline targets are published as met or missed with the reason: single-stream decode ≥ 70% of roofline on REF-T and REF-L; throughput against vLLM at 64 users; TensorRT-LLM ceiling run on the L4 (Could) | Benchmark runs per the protocol | NFR-P07 (target), NFR-P14 (published), NFR-P16 (Could part), NFR-P01 | [D20](../decisions.md), [benchmarking.md](../design-history/benchmarking.md) |
| 4 | Release artefacts: tar/zip that installs without admin; CPU, CUDA and ROCm Docker images; SemVer and changelog; deprecation warnings; attestations if the repo is public | Release checklist; install test on clean runners | NFR-LG22, NFR-S29 (Should); Must rows in [section 9](api.md) and [section 6](backends-and-compatibility.md) with first milestone M5 | [ADR-0014](../adr/0014-deployment-and-hosting.md), [licensing-and-maintainability](../research/domains/licensing-and-maintainability.md) |
| 5 | Windows: CPU path tested in CI; Windows + CUDA built, not GPU-tested; graceful shutdown on Ctrl-C (Should) | CI jobs | NFR-SC29, NFR-R32 (Should) | [D13](../decisions.md), [ADR-0008](../adr/0008-platform-support-tiers.md) |
| 6 | The compatibility matrix is published and dated: every cell is tested, untested or out of scope | Review against CI and results files | Rows in [section 6](backends-and-compatibility.md) | [D13](../decisions.md), [ADR-0008](../adr/0008-platform-support-tiers.md) |
| 7 | Replicas share no state and the per-replica prefix cache is documented; a Kubernetes example on kind with the CPU image (Should) | Docs review; kind test | NFR-SC24, NFR-SC25, DP-38 to DP-43 (Should) | [D19](../decisions.md), [ADR-0015](../adr/0015-no-database-in-v1.md) |
| 8 | Release gates hold: sanitizers clean, soak passes, load-test gates pass, regression budget kept, no open high or critical vulnerability, toolchain facts re-checked | CI and release runs | NFR-R35, NFR-R36, NFR-R37, NFR-SC20, NFR-P29, NFR-S27; NFR-SC35 (Should) | [nfr.md](../nfr.md) |
| 9 | **Every Must requirement in the PRD and nfr.md passes its verification.** Every Should that slipped has a written reason | Traceability review: each Must row maps to a passing test or report | All Must rows | [PRD README](README.md#priorities) |
| 10 | v1.0 write-up committed; owner sign-off; release tagged | Review | All rows above | Owner's working rules |

## 17.9 Checks at every milestone close

These repeat at M1-M5. They are not extra requirements; they are the gate that makes the rows
above trustworthy.

| Check | Applies from | Requirements |
|---|---|---|
| CI green on every Tier 1 and Tier 2 CPU platform | M1 | NFR-SC26, NFR-SC28 |
| Sanitizers clean (host; GPU from M2) | M1 | NFR-R35, NFR-R36 |
| Every published number follows the protocol and passes the accuracy gate; misses published | M1 | NFR-P01, NFR-P02, NFR-P03 |
| Toolchain and upstream facts re-checked before closing (CUDA, ROCm, drivers, Kaggle image) | M2 | NFR-SC33, NFR-SC35 |
| No regression beyond the release budget on headline configs | M2 | NFR-P29 |
| Load-test gates re-run | M3 | NFR-SC20 |
| Results and environment files committed under `results/` so paid runs are not repeated | M1 | [ADR-0015](../adr/0015-no-database-in-v1.md), [feasibility §5](../research/feasibility.md) |
| Write-up: problems hit, decisions and trade-offs, what did not work | M1 | Owner's working rules |
| Owner reviews and approves; nothing is committed or pushed without the owner | M1 | Repo rules |

## 17.10 What may slip, and what may not

The research names total effort as the biggest risk ([feasibility §6 risk 1](../research/feasibility.md)).
These items are Should for v1.0 and are built so they can move to v1.x without breaking anything.
A slip needs a written reason in the milestone write-up.

| Item | Planned at | Can slip to | Why it is safe to slip | Source |
|---|---|---|---|---|
| GGUF reader and kernels | M4 | v1.x | `WeightSource` interface already exists; safetensors covers every model | [D15](../decisions.md) |
| Sliding window and MoE | M4 | v1.x | Per-layer cache spec and registry are in place | [D14](../decisions.md) |
| Worker-process mode | M5 | v1.x | Single-process mode with external restart is complete and tested at M3 | [D17](../decisions.md) |
| Own FlashAttention-style prefill | M4 | v1.x | A default prefill path exists (FlashInfer or own simple kernel) | [D10](../decisions.md) |
| INT4 weight-only (GPTQ/AWQ) | M4 | v1.x | Behind the ops registry; FP16 and BF16 paths are unaffected | [quantization-and-optimization](../research/domains/quantization-and-optimization.md) |
| Kubernetes example on kind | M5 | v1.x | Images, probes and drain already work without it | [D19](../decisions.md), [ADR-0014](../adr/0014-deployment-and-hosting.md) |
| FP8 KV, CUDA graphs, fusions | M4 | v1.x | Measured gains, not correctness | [quantization-and-optimization](../research/domains/quantization-and-optimization.md) |
| Radix-tree prefix index, overlap scheduling, beam search | M4 | v1.x | The hash-chain index, the plain step loop and `n` > 1 sampling stay; these slip last (E4.10) | [D22](../decisions.md) |
| SGLang comparison | M3 | M5 | vLLM and llama.cpp comparisons are the Musts | [D20](../decisions.md) |
| MI300X **numbers** (NFR-P21) | M5 | v1.x | The MI300X **test-suite run** (NFR-SC30) is Must and may not slip | [D12](../decisions.md) |

**May not slip:** correctness against Hugging Face, the accuracy gate, strict and fuzzed parsers,
no silent fallback, input limits, fail-fast error handling, paged KV, continuous batching, prefix
cache, the OpenAI API, int8 KV, the CPU image published and the CUDA image built and tested
(publication per DP-61 and [ADR-0022](../adr/0022-licence-and-dependency-licence-policy.md)), and
honest publication of misses.

## 17.11 Effort and GPU budget per milestone

The research estimates effort and cost **per phase**. The milestone figures below are our own
re-split of those phase figures, using the phase match in 17.3. They are estimates, not
commitments. Prices were checked 2026-11-24 ([feasibility §5](../research/feasibility.md)).

| Milestone | Effort (person-weeks, estimate) | GPU time (estimate) | GPU cost (estimate) |
|---|---|---|---|
| Phase 0b gate | 1-2 | ~6 h Kaggle T4; 2-4 h RTX 4090 | $0-5 |
| M1 | 4-6 | None | $0 |
| M2 | 6-9 | ~30-50 h Kaggle T4 (free) | $0 |
| M3 | 8-14 | ~60 h Kaggle; ~60-100 h RTX 3090/4090; ~5-15 h L4 | ~$35-60 |
| M4 | 6-10 | Kaggle; ~20-30 h RTX 4090/L4 | ~$10-20 |
| M5 | 6-11 | ~15-20 h MI300X; ~10-20 h RTX 4090/L4; ~5 h H100 | ~$50-85 |
| **Total M1-M5** | **~30-50** | | **~$100-170** |

The totals match the research: 30-50 person-weeks and about $100-170 for phases 1-4
([feasibility §5, §7](../research/feasibility.md)). Optional phase 5 runs (TP=4 demo, extra
TensorRT-LLM runs) add up to about $40 and are not in v1.0.

**Cost rules:** develop on the CPU and the free Kaggle T4 first; rent only what a T4 cannot show;
stop pods when idle; commit results so runs are not repeated ([feasibility §5](../research/feasibility.md)).

## 17.12 NFRs first checked at each milestone

Taken from the "First milestone" column of [nfr.md](../nfr.md). That file is the source of truth;
this table is a reading aid. "M2 (M5)"-style rows are listed at their first milestone.

| Milestone | Must | Should | Could |
|---|---|---|---|
| M1 | NFR-P01, P02, P03, P04; NFR-S01, S02, S03, S04, S09, S10, S24, S25, S26, S27, S28; NFR-LG01, LG02, LG03, LG16, LG17, LG18, LG20; NFR-M02, M14; NFR-R01, R35; NFR-SC26, SC28, SC33 | NFR-P20, P30; NFR-LG04 | None |
| M2 | NFR-P05, P06, P07, P09, P15, P27, P29; NFR-S07, S08, S12, S13, S14, S15, S19, S20, S21; NFR-LG08, LG09, LG10, LG11, LG12, LG14, LG21, LG23; NFR-M01, M03, M04, M05, M06, M08, M09, M10, M13; NFR-R02, R04, R05, R06, R07, R09, R13, R14, R15, R16, R18, R19, R20, R23, R36, R38; NFR-SC01, SC07, SC12, SC14, SC16, SC17, SC27, SC30, SC34 | NFR-P10, P26; NFR-LG13, LG15; NFR-M15; NFR-SC35 | None |
| M3 | NFR-P08, P12, P14, P17, P18, P22, P23; NFR-S16, S22, S23, S30; NFR-M07, M11, M12; NFR-R03, R08, R10, R11, R22, R24, R30, R33, R34, R37, R39, R40; NFR-SC03, SC08, SC09, SC10, SC11, SC13, SC18, SC19, SC20 | NFR-P11, P13, P16, P24, P28; NFR-S31; NFR-LG05, LG06, LG07, LG24, LG25; NFR-M17, M19, M20, M21; NFR-R17, R21, R31; NFR-SC02, SC21 | NFR-LG27, LG28 |
| M4 | None new | NFR-P19, P25; NFR-S05; NFR-LG19; NFR-SC04, SC15, SC31 | NFR-M16 |
| M5 | None new (NFR-P07 target, NFR-P14 publication and NFR-SC30 MI300X run are checked in full here) | NFR-P21; NFR-S29; NFR-LG22; NFR-M18; NFR-R25, R26, R27, R28, R29, R32, R41; NFR-SC24, SC25, SC29 | NFR-S06, S17 |
| after v1.0 | None | None | NFR-S18, NFR-R12 (Could, after v1.0); Later: NFR-S11, M22, M23, SC05, SC32 |

PRD Must rows of sections 14 and 15 (TB, DP), by first milestone:

| Milestone | TB (Must) | DP (Must) |
|---|---|---|
| M1 | TB-01 to TB-04, TB-07, TB-09, TB-10, TB-12, TB-14, TB-23, TB-24, TB-28 | DP-01 to DP-05, DP-07, DP-16, DP-19, DP-22, DP-45 to DP-50, DP-52, DP-53, DP-64 to DP-69 |
| M2 | TB-05, TB-06, TB-08, TB-11, TB-15, TB-16, TB-21, TB-22, TB-25, TB-26, TB-29, TB-30 | DP-02 (CUDA and ROCm presets) |
| M3 | TB-13, TB-17, TB-19, TB-20 | DP-06, DP-08 to DP-13, DP-15, DP-18, DP-21, DP-23, DP-25 to DP-34, DP-36, DP-37, DP-57, DP-58, DP-60 to DP-62 |
| M4 | TB-18 | None new |
| M5 | None new (TB-20 full matrix) | None new (DP-62 Kubernetes recipe is Should) |

Other FR-*, BC, AR, UC and G requirements are mapped by the "First milestone" column in their own
sections ([2](goals-and-non-goals.md), [3](users-and-use-cases.md), [5](architecture.md),
[6](backends-and-compatibility.md), [7](model-support.md), [8](functional-requirements.md),
[9](api.md)). The PRD approval checklist requires every Must row to name one of M1-M5.

## 17.13 Related documents

| Document | What it adds |
|---|---|
| [../plan/milestones.md](../design-history/milestones.md) | Versions, tasks and order inside each milestone; the backlog (written after this PRD) |
| [18. Risks and open questions](risks-and-open-questions.md) | Risks that could move a milestone and their mitigations |
| [14. Testing and benchmarking](testing-and-benchmarking.md) | The test layers and gates used in the done-checks |
| [nfr.md](../nfr.md) | Every NFR named above, with its full text and verification |
| [benchmarking.md](../design-history/benchmarking.md) | How every number in a milestone report is measured |
