# 1. Overview

**Status:** 🟢 v1.0 draft, 2026-11-24, accepted pending owner review · **Built from:** [owner's brief](../research/brief.md) §1; [recommended stack](../research/recommended-stack.md); [feasibility](../research/feasibility.md); [decisions D8-D21](../decisions.md); [architecture v1.0](../design-history/architecture.md); [ADR-0002](../adr/0002-project-name-ulie.md), [ADR-0003](../adr/0003-language-cpp-core-and-server.md), [ADR-0008](../adr/0008-platform-support-tiers.md), [ADR-0009](../adr/0009-model-architecture-registry-and-scope.md)

> **Amendment 2026-11-30 (Santhosh; D23-D35).** This PRD is now a detailed requirements reference under the doc freeze ([D25](../decisions.md)). Where it disagrees with the December plan, the plan wins: v0.1.0 scope and dates are in [plan/scope.md](../plan/scope.md) and [plan/timeline.md](../plan/timeline.md) ([D26](../decisions.md)); M1-M5 are now the long-term [roadmap](../plan/roadmap.md). Positioning and tagline: [D24](../decisions.md). Generality: [D23](../decisions.md).

This section is a summary. It sets no requirements of its own, so it has no requirement IDs.
Every claim here points to the section, note or ADR that owns the detail.

## 1.1 Summary

**ULIE (Universal LLM Inference Engine)** is an inference engine and server for large language
models. It loads open-weight models, runs them on CPU and GPU, and serves them to many users at
once through an OpenAI-compatible HTTP API ([brief](../research/brief.md) §1, [D8](../decisions.md)).

| Fact | Value | Source |
|---|---|---|
| Name | ULIE; binary `ulie`. The GitHub repo is still named `tinyserve` | [D8](../decisions.md), [ADR-0002](../adr/0002-project-name-ulie.md) |
| Language | C++20 core and C++ HTTP server in one binary. Python only in `tools/` and tests, never at run time | [D9](../decisions.md), [ADR-0003](../adr/0003-language-cpp-core-and-server.md) |
| API | OpenAI-compatible HTTP/1.1 + JSON + Server-Sent Events. The official `openai` SDK is the client | [D16](../decisions.md), [ADR-0011](../adr/0011-openai-compatible-http-api.md) |
| Hardware in v1.0 | x86-64 CPU and NVIDIA (T4 sm_75 to sm_90) validated; AMD MI300X validated in one run at M5 through the same HIP-compiled source (ROCm compile-only CI on every push before that) | [D12](../decisions.md), [D13](../decisions.md), [feasibility](../research/feasibility.md) §1 |
| Models in v1.0 | Llama-layout dense family: Qwen3 (first model Qwen3-0.6B), Qwen2.5, Llama 3.x and Mistral are Must; SmolLM3, sliding window and MoE are Should | [D14](../decisions.md), [ADR-0009](../adr/0009-model-architecture-registry-and-scope.md) |
| Formats | Safetensors first; GGUF as v1.0 Should. Pickle refused | [D15](../decisions.md), [ADR-0010](../adr/0010-model-formats-safetensors-then-gguf.md) |
| Licence | Apache-2.0 | [D5](../decisions.md), [ADR-0022](../adr/0022-licence-and-dependency-licence-policy.md) |

## 1.2 The problem

Serving an LLM well is a systems problem, not only a model problem
([inference fundamentals](../research/domains/inference-fundamentals.md)).

| Problem | Why it matters | Research note |
|---|---|---|
| Memory | The KV cache, not the weights, decides how many users fit on a GPU | [memory-and-kv-cache](../research/domains/memory-and-kv-cache.md) |
| Scheduling | Naive batching leaves the GPU idle or makes users wait | [scheduling-and-batching](../research/domains/scheduling-and-batching.md) |
| Kernels | Decode is limited by memory bandwidth, so every byte read per token counts | [inference-fundamentals](../research/domains/inference-fundamentals.md) |
| Portability | Most engines are tied to one vendor's stack or one model family | [hardware-and-accelerators](../research/domains/hardware-and-accelerators.md), [model-architectures](../research/domains/model-architectures.md) |
| Production | Hostile model files, missing input limits and unrecoverable GPU errors take servers down | [security-and-supply-chain](../research/domains/security-and-supply-chain.md), [reliability](../research/domains/reliability.md) |

vLLM, SGLang, TensorRT-LLM and llama.cpp solve these problems, but they are large and hard to
learn from by reading alone ([engine teardowns](../research/engines/)). ULIE is built by one
developer to prove end-to-end inference-engineering skill: build a smaller engine, measure it
honestly against those engines, and explain every trade-off.

## 1.3 What we are building

ULIE keeps the brief's key rule: **serving, runtime and hardware backend are separate**, and each
layer talks only to the one below it through a small interface
([brief](../research/brief.md) §1, [architecture](../design-history/architecture.md) §3).

| Layer | What it does | Reuse / abstract / build (main parts) |
|---|---|---|
| Client and API | OpenAI endpoints, SSE streaming, `<think>` reasoning output | Build on cpp-httplib and nlohmann::json; no own SDK |
| Serving | API keys, input limits, chat template, tokenizing, admission (503 + Retry-After), cancellation | Build; HF tokenizers via a C shim; C++ Jinja library for templates |
| Runtime and scheduler | One engine thread; token-budget step scheduler; continuous batching; chunked prefill; recompute preemption | Build ([ADR-0017](../adr/0017-token-budget-step-scheduler.md)) |
| KV cache and memory | Paged KV block pool; hash-chain prefix cache with tenant salt; memory estimate and admission | Build ([ADR-0016](../adr/0016-paged-kv-cache-and-prefix-index.md)) |
| Models | Architecture registry, config normaliser, per-layer cache spec, safetensors and GGUF readers | Build ([ADR-0009](../adr/0009-model-architecture-registry-and-scope.md), [ADR-0010](../adr/0010-model-formats-safetensors-then-gguf.md)) |
| Kernels and ops registry | Vendor GEMM; own memory-bound kernels and paged decode attention; FlashInfer if spike S1 passes; CPU reference for every op | Split hybrid ([D10](../decisions.md), [ADR-0004](../adr/0004-kernel-strategy-split-hybrid.md)) |
| Backends | CPU, CUDA, HIP behind `Device` / `Buffer` / `Stream` / `Event`; no silent fallback | Abstract ([ADR-0005](../adr/0005-backend-abstraction.md)) |
| Cross-cutting | Prometheus metrics, logs, profiling markers, security checks, config (flags + env + YAML) | Build on reused libraries ([ADR-0013](../adr/0013-configuration-flags-env-yaml.md), [ADR-0019](../adr/0019-observability-metrics-and-profiling-markers.md), [ADR-0020](../adr/0020-security-model.md)) |

Full component tables: [recommended stack](../research/recommended-stack.md) and
[architecture](../design-history/architecture.md) §4. PRD rules for the architecture: [section 5](architecture.md).

## 1.4 The six goals

The owner's brief asks for six goals. The measurable versions (G- IDs) are in
[section 2](goals-and-non-goals.md); the "how" is in [architecture](../design-history/architecture.md) §8.

| # | Goal | What v1.0 delivers | Honest limit |
|---|---|---|---|
| 1 | Hardware agnostic | Two-layer backend interface; ops registry with capability checks; HIP-portable CUDA; CPU reference for every op; support tiers | v1.0 validates CPU and NVIDIA, plus one AMD MI300X run at M5. Intel GPU, Apple Metal, NPUs are designed for, not built |
| 2 | Model agnostic | Architecture registry; config normaliser; per-layer cache spec; safetensors and GGUF | Llama-layout dense, sliding window, MoE only. Hybrids, MLA, vision come later |
| 3 | Environment agnostic | One native binary; tar/zip without admin; CPU and CUDA Docker images; Linux, Windows, macOS CPU in CI | Windows + CUDA is built, not GPU-tested; Kubernetes is one example manifest (Should, M5) |
| 4 | Performance | Paged KV; continuous batching; chunked prefill; prefix cache; CUDA graphs; int8 KV; INT4 weights; roofline reporting | Will not beat vLLM or llama.cpp everywhere; reported honestly |
| 5 | Production reliability | Bounded admission + 503; cancellation; input limits; fail fast on sticky GPU errors; watchdog; worker mode at M5 (Should); fault-injection tests | A sticky CUDA error cannot be recovered inside the process |
| 6 | Extensibility | Registries for models, ops, policies; versioned backend interface; seams for TP, speculative decoding, disaggregation | No frozen plugin ABI in v1.0; new backends added in-tree |

Source: [recommended stack](../research/recommended-stack.md), "How the six goals are met".

## 1.5 Who it is for

| User | What they want | Detail |
|---|---|---|
| Engine developer (the owner) | Learn inference engineering deeply; a portfolio centrepiece for inference-engineering roles | [section 3](users-and-use-cases.md) |
| Reviewer (hiring managers, peers) | Read the write-ups, clone the repo, reproduce one benchmark | [section 3](users-and-use-cases.md) |
| Application developer | Point an existing OpenAI client at a self-hosted model | [section 3](users-and-use-cases.md) |
| Self-hosting operator | Run a small, readable OpenAI-compatible server on one GPU or a CPU, in Docker or from an archive | [section 3](users-and-use-cases.md) |
| Evaluator | Score models through the API with standard tools (lm-eval) | [section 3](users-and-use-cases.md) |
| Contributor (future) | Add a model family or a backend through a small, documented seam | [section 3](users-and-use-cases.md) |

## 1.6 Scope at a glance

Full scope is in [section 4](scope-and-phases.md); non-goals (NG- IDs) are in
[section 2](goals-and-non-goals.md).

| In v1.0 | After v1.0 (designed for) | Out of scope |
|---|---|---|
| CPU (AVX2, AVX-512 variant), NVIDIA sm_75-sm_90, AMD MI300X (one run at M5) | Intel GPU (SYCL), Apple Metal, Vulkan, NPUs as new in-tree backends (plugin loading is Later, BC-26) | Pre-Turing NVIDIA, including Kaggle P100 |
| Llama-layout dense models; sliding window and MoE (Should) | Hybrid linear attention first, then Mamba-2 hybrids, MLA, vision | T5 and other encoder-decoders, pure Mamba-1, RWKV, diffusion LMs |
| Safetensors; GGUF (Should) | GGUF i-quants | Pickle, ONNX, TensorRT plans, MLX as input formats |
| FP32, FP16, BF16, INT4 weight-only, int8 KV; FP8 KV on L4+ (Should) | FP8 W8A8, FP4, 2-bit KV | Own quantizer |
| Chat and completions endpoints, logprobs, health, metrics, API keys | Structured outputs, tool calling, Responses API subset | WebSocket, own Python SDK |
| One node, one GPU per process | Tensor parallelism (TP=2, then TP=4); speculative decoding; CPU KV offload | Multi-node, disaggregated prefill/decode, expert and context parallelism |
| Docker images, tar/zip releases, Kubernetes example manifest on kind (Should, M5) | Dynamic backend loading; Python bindings | Helm chart, operator |

Sources: [feasibility](../research/feasibility.md) §1-§3; [D13](../decisions.md),
[D14](../decisions.md), [D15](../decisions.md), [D19](../decisions.md).

## 1.7 What success looks like

| Outcome | Checked by | Where defined |
|---|---|---|
| Correct | Output matches Hugging Face within stated tolerances for every supported model; every GPU kernel matches its CPU twin | [section 2](goals-and-non-goals.md), [section 14](testing-and-benchmarking.md), [ADR-0021](../adr/0021-testing-and-benchmarking-approach.md) |
| Measured | Same model, hardware, precision and workload against vLLM and llama.cpp (Must), SGLang (Should), TensorRT-LLM (Could); raw files published, including losses | [D20](../decisions.md), [benchmark protocol](../design-history/benchmarking.md), [nfr.md](../nfr.md) §1 |
| Usable | One binary, one command to serve a model; the official `openai` SDK test suite passes | [section 9](api.md), [ADR-0011](../adr/0011-openai-compatible-http-api.md) |
| Reliable | Fault-injection tests (OOM, kernel fault, hang, disconnect) behave as specified | [nfr.md](../nfr.md) §5 |
| Explained | Every milestone has a write-up: problems hit, trade-offs, what did not work | [section 17](milestones.md) |

## 1.8 Constraints

| Constraint | Effect | Source |
|---|---|---|
| One developer, learning while building | Strict Must/Should split; each milestone ends in a usable demo; concept, then tests, then code | [feasibility](../research/feasibility.md) §6 risk 1 |
| Effort | Roughly 30-50 person-weeks for v1.0 (estimate, unverified) | [feasibility](../research/feasibility.md) §7 |
| No local GPU (8-core/16-thread AVX2 (Ryzen 7 7735HS) CPU, ~14 GB RAM) | CPU path, loader and tokenizer are built locally first; GPU work runs on Kaggle T4 (free) and rented GPUs | [D6](../decisions.md), [hardware-and-accelerators](../research/domains/hardware-and-accelerators.md) |
| Small budget | About $100-170 of GPU rental for v1.0 (estimate); RTX 3090/4090/L4 at milestones; MI300X ($2.39/h) for AMD runs only | [feasibility](../research/feasibility.md) §5 |
| Public material only | Public models, datasets and papers; Apache/MIT models in CI and public benchmarks | [feasibility](../research/feasibility.md) §6 risk 10, [licensing-and-maintainability](../research/domains/licensing-and-maintainability.md) |

## 1.9 Milestones

M1-M5 are defined once in the [README](README.md#milestones). Done-checks per milestone are in
[section 17](milestones.md); the mapping to the brief's six phases is in
[section 4.7](scope-and-phases.md).

Before M1, Phase 0b closes three gaps: the Kaggle T4 driver version (CUDA 13 needs driver 580 or
newer), spike S1 (whether FlashInfer can be called from plain C++), and vLLM and llama.cpp
baselines ([feasibility](../research/feasibility.md) §6-§7; [section 17.2](milestones.md)).

## 1.10 Status of decisions

Phase 0 research settled the open questions R1-R13 as decisions D8-D21. They are **accepted,
pending owner review**. This PRD follows them and does not reopen them. To change one, write a
new ADR first ([ADR README](../adr/README.md)).

| Topic | Decision | ADR |
|---|---|---|
| Name (R12) | ULIE | [D8](../decisions.md), [0002](../adr/0002-project-name-ulie.md) |
| Language (R1) | C++20 core and server, one binary | [D9](../decisions.md), [0003](../adr/0003-language-cpp-core-and-server.md) |
| Kernels (R2) | Split hybrid behind one ops registry | [D10](../decisions.md), [0004](../adr/0004-kernel-strategy-split-hybrid.md) |
| Tokenizer (R3) | HF tokenizers via C shim | [D11](../decisions.md), [0006](../adr/0006-tokenizer-hf-tokenizers-via-c-shim.md) |
| GPU order (R4) | CUDA first, HIP-portable from day one | [D12](../decisions.md), [0007](../adr/0007-gpu-backend-order-cuda-first-hip-portable.md) |
| Platforms (R5) | Support tiers | [D13](../decisions.md), [0008](../adr/0008-platform-support-tiers.md) |
| Models (R6) | Registry now, Llama-layout first | [D14](../decisions.md), [0009](../adr/0009-model-architecture-registry-and-scope.md) |
| Formats (R7) | Safetensors, then GGUF; no pickle | [D15](../decisions.md), [0010](../adr/0010-model-formats-safetensors-then-gguf.md) |
| Transport (R8) | HTTP + JSON + SSE | [D16](../decisions.md), [0011](../adr/0011-openai-compatible-http-api.md) |
| Process model (R9) | One process, then front + engine worker | [D17](../decisions.md), [0012](../adr/0012-staged-process-model.md) |
| Config (R10) | Flags + env + YAML | [D18](../decisions.md), [0013](../adr/0013-configuration-flags-env-yaml.md) |
| Deployment (R11) | Docker first (M3); K8s example on kind at M5 (Should) | [D19](../decisions.md), [0014](../adr/0014-deployment-and-hosting.md) |
| Benchmarks (R13) | vLLM, llama.cpp Must; SGLang Should; TensorRT-LLM Could | [D20](../decisions.md), [0021](../adr/0021-testing-and-benchmarking-approach.md) |
| Left open by research | FetchContent pinned by hash; OpenTelemetry deferred (differs from the brief); no Python bindings in v1 | [D21](../decisions.md), [0018](../adr/0018-build-and-dependencies.md), [0019](../adr/0019-observability-metrics-and-profiling-markers.md) |

Owner review points that touch this overview:

| Item | Why it needs the owner |
|---|---|
| OpenTelemetry deferred | Differs from the brief's "Prometheus + OpenTelemetry" ([D21](../decisions.md)) |
| Name collision check for "ULIE"; repo rename | Not done yet; renaming the repo is the owner's action ([ADR-0002](../adr/0002-project-name-ulie.md)) |
| ADR-0015, 0016, 0017 have no D-number | Owner to add them to `decisions.md` ([ADR README](../adr/README.md)) |

## 1.11 Where the requirements live

| IDs | Area | Where |
|---|---|---|
| G-, NG- | Goals, non-goals | [section 2](goals-and-non-goals.md) |
| UC- | Users and use cases | [section 3](users-and-use-cases.md) |
| AR- | Architecture rules | [section 5](architecture.md) |
| BC- | Backends and compatibility | [section 6](backends-and-compatibility.md) |
| FR-M | Models, loading, tokenizer | [section 7](model-support.md) |
| FR-D, FR-S, FR-K, FR-G, FR-E | Decoding, scheduling, KV cache, kernels, execution | [section 8](functional-requirements.md) |
| FR-A | API and CLI | [section 9](api.md) |
| TB- | Test and benchmark infrastructure, gates | [section 14](testing-and-benchmarking.md) |
| DP- | Deployment, packaging, configuration, licence and release checks | [section 15](deployment.md) |
| NFR-P, NFR-S, NFR-LG, NFR-M, NFR-R, NFR-SC | Performance, security, logging, monitoring, reliability, scalability and portability | [nfr.md](../nfr.md) (the only place NFR IDs are defined) |

Requirement rows everywhere use the same columns: ID | Requirement | Priority | How verified |
First milestone | Source. Priorities are Must, Should, Could, Later, Won't, as defined in
[nfr.md](../nfr.md) "Priorities".

## 1.12 Where ULIE differs from the brief

The research changed some of the brief's proposals. Each change is settled by a decision and is
listed here so none is silent.

| Brief said | ULIE v1.0 | Decision |
|---|---|---|
| C++ / Python hybrid; Python API server initially | C++ only, core and server in one binary; Python only in `tools/` and tests | [D9](../decisions.md) |
| Python SDK, REST and gRPC | No own SDK (the `openai` SDK is the client); HTTP + JSON + SSE only | [D16](../decisions.md) |
| CPU kernels through an established runtime | Own CPU kernels plus vendor GEMM (oneDNN or OpenBLAS) | [D10](../decisions.md) |
| Intel OpenVINO, Apple Metal, Qualcomm, NPUs | Designed for, not built; OpenVINO and QNN Won't | [D13](../decisions.md) |
| Multimodal, encoder-decoder, Mamba | Multimodal and hybrids Later; encoder-decoder and pure Mamba Won't | [D14](../decisions.md) |
| CMake + Python packaging | CMake only; no Python packages | [D9](../decisions.md), [D21](../decisions.md) |
| Rate limiting | Global bounded queue with 503 now; per-key limits Could, after v1.0 | [D16](../decisions.md), NFR-S18 |
| Prometheus + OpenTelemetry | Prometheus now; OpenTelemetry as an optional build flag later (owner to confirm) | [D21](../decisions.md) |
| Docker first, Kubernetes later | Same order; Kubernetes is one tested example manifest at M5 (Should); no Helm or operator | [D19](../decisions.md) |
| Process isolation (Domain 11) | One process first, front + engine worker at M5 (Should) | [D17](../decisions.md) |

## 1.13 Older documents

These pre-research drafts are superseded and are not evidence for anything in this PRD:
[requirements.md](../design-history/requirements.md), [platform-support.md](../design-history/platform-support.md),
[roadmap.md](../design-history/roadmap.md), and the v0.1 PRD text. The pre-research architecture draft was
rewritten as [architecture v1.0](../design-history/architecture.md). The [benchmark protocol](../design-history/benchmarking.md)
is kept.
