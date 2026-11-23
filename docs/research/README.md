# Phase 0: research and feasibility

**Status:** set up 23 Nov 2026; no research done yet.

**Goal:** a deep analysis of the owner's [research brief](brief.md), ending in an **end-to-end
PRD** ([../prd/](../prd/README.md)) that development starts from. No engine code until the PRD is
agreed.

## How each research note is written
Every domain note and engine teardown has the same sections:
1. **Questions:** the questions to answer.
2. **Sources:** where to start reading.
3. **Findings:** facts with links, versions and dates; anything not verified is marked.
4. **Options:** each with its trade-offs (effort, performance, portability, learning value).
5. **Recommendation:** the choice and why.
6. **Impact on the PRD:** requirements to add, change or drop; risks; open questions.

Rules:
- Primary sources (official docs, papers, source code) over blog posts.
- Every claim about a version or support level carries the date it was checked.
- Hands-on runs of existing engines use the [benchmark protocol](../benchmarking.md).

## Tracker
| # | Domain | Priority | Status |
|---|---|---|---|
| 1 | [Hardware and accelerators](domains/hardware-and-accelerators.md) | Critical | ⬜ |
| 2 | [Model architectures](domains/model-architectures.md) | Critical | ⬜ |
| 3 | [Model formats and loading](domains/model-formats-and-loading.md) | High | ⬜ |
| 4 | [Inference fundamentals](domains/inference-fundamentals.md) | Critical | ⬜ |
| 5 | [Memory and KV cache](domains/memory-and-kv-cache.md) | Critical | ⬜ |
| 6 | [Scheduling and batching](domains/scheduling-and-batching.md) | Critical | ⬜ |
| 7 | [Quantization and optimization](domains/quantization-and-optimization.md) | High | ⬜ |
| 8 | [Distributed inference](domains/distributed-inference.md) | Medium | ⬜ |
| 9 | [API and serving](domains/api-and-serving.md) | High | ⬜ |
| 10 | [Deployment and environments](domains/deployment-and-environments.md) | High | ⬜ |
| 11 | [Reliability](domains/reliability.md) | Critical | ⬜ |
| 12 | [Observability](domains/observability.md) | High | ⬜ |
| 13 | [Security and supply chain](domains/security-and-supply-chain.md) | High | ⬜ |
| 14 | [Testing and benchmarking](domains/testing-and-benchmarking.md) | Critical | ⬜ |
| 15 | [Licensing and maintainability](domains/licensing-and-maintainability.md) | Medium | ⬜ |

| Engine teardown | Status |
|---|---|
| [vLLM](engines/vllm.md) | ⬜ |
| [SGLang](engines/sglang.md) | ⬜ |
| [TensorRT-LLM](engines/tensorrt-llm.md) | ⬜ |
| [llama.cpp](engines/llama-cpp.md) | ⬜ |
| [ONNX Runtime](engines/onnx-runtime.md) | ⬜ |

**Suggested order:**
1. Domain 4 (fundamentals).
2. The vLLM and llama.cpp teardowns.
3. Domains 5, 6, 1, 2 (the core design).
4. Domains 3, 7, 9, 11, 14.
5. Domains 10, 12, 13.
6. Domains 8, 15 and the remaining teardowns.

## Decisions to re-examine
The brief and the earlier decisions ([../decisions.md](../decisions.md)) disagree in places. Each
one is settled by the research and recorded as a new decision. Neither side wins by default.

| # | Topic | Earlier decision (23 Nov) | Brief recommends | Settled by |
|---|---|---|---|---|
| R1 | Core language | All C++, one binary, no Python at run time (D6) | C++ / Python hybrid; Python API server first | Domains 1, 9, 10 + teardowns |
| R2 | GPU kernels | Own kernels (CUDA C++ / HIP), the learning goal | Don't build kernels from scratch without a compelling reason; reuse | Domains 4, 5, 7 + teardowns; the project's learning goal |
| R3 | Tokenizer | Own BPE tokenizer | Reuse mature implementations | Domain 3 |
| R4 | GPU backends at start | NVIDIA and AMD from the start (one source via HIP) | CUDA first; AMD in phase 4 | Domains 1, 10 |
| R5 | Platform scope | NVIDIA, AMD, CPU; Metal later; no Intel GPU or NPU | Also Intel GPU/CPU (OpenVINO), Apple Metal/MLX, ARM libraries, Qualcomm NPU | Domains 1, 10 |
| R6 | Model scope | GPT-2, then Llama-family (Qwen2.5, Llama 3); MoE later | Also MoE, multimodal, encoder-decoder, Mamba, hybrids; an architecture registry | Domain 2 |
| R7 | Model formats | Safetensors only; GGUF out of scope for v1 | Safetensors and GGUF initially | Domains 3, 7 |
| R8 | API transports | HTTP + SSE | Also gRPC, Python SDK | Domain 9 |
| R9 | Process model | One process, one engine thread | Worker isolation and restart (reliability) | Domains 11, 9 |
| R10 | Configuration | Command-line flags | YAML | Domain 10 |
| R11 | Deployment | Docker images (Should) | Docker first, Kubernetes later | Domain 10 |
| R12 | Name | tinyserve | "Universal LLM Inference Engine (ULIE)" | Owner's choice |
| R13 | Benchmarks against | vLLM, llama.cpp | Also SGLang, TensorRT-LLM | Domain 14 |

## Constraints that every recommendation must respect
- One developer, learning as he builds. Claude writes code; he reviews every step.
- No local GPU: GPU work runs on rented or free cloud GPUs. Every hardware claim must be testable on hardware he can actually rent.
- Portfolio goal: a GenAI / AI engineer job (inference engineering). The project must show real engineering depth and honest numbers, and reach usable milestones early.
- Public models, datasets and papers only; no employer code or data.

## Outputs of phase 0
1. All 15 domain notes and 5 teardowns filled in.
2. Every R1–R13 settled and recorded in [../decisions.md](../decisions.md).
3. A feasibility summary (what is realistic for v1, later, never) in [feasibility.md](feasibility.md).
4. The end-to-end PRD in [../prd/](../prd/README.md), agreed by the owner.
5. `requirements.md`, `platform-support.md`, `architecture.md` and `roadmap.md` rewritten from the PRD.
