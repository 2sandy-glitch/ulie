# Phase 0: research and feasibility

**Status:** phase 0 done, awaiting owner review (2026-11-26). Research notes written 24 Nov 2026
(all 15 domains and 5 teardowns). Proposed stack in [recommended-stack.md](recommended-stack.md),
feasibility in [feasibility.md](feasibility.md). R1-R13 are settled by D8-D20; the PRD v1.0 is
written. Next: owner review, then phase 0b spikes (see [../spikes/README.md](../spikes/README.md)).

**Deeper (2026-11-26):** [landscape/README.md](landscape/README.md): 15 engines, 15 techniques, a
learning order (§4) and proposals (§5).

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
- Hands-on runs of existing engines use the [benchmark protocol](../design-history/benchmarking.md).

## Tracker
| # | Domain | Priority | Status |
|---|---|---|---|
| 1 | [Hardware and accelerators](domains/hardware-and-accelerators.md) | Critical | ✅ draft |
| 2 | [Model architectures](domains/model-architectures.md) | Critical | ✅ draft |
| 3 | [Model formats and loading](domains/model-formats-and-loading.md) | High | ✅ draft |
| 4 | [Inference fundamentals](domains/inference-fundamentals.md) | Critical | ✅ draft |
| 5 | [Memory and KV cache](domains/memory-and-kv-cache.md) | Critical | ✅ draft |
| 6 | [Scheduling and batching](domains/scheduling-and-batching.md) | Critical | ✅ draft |
| 7 | [Quantization and optimization](domains/quantization-and-optimization.md) | High | ✅ draft |
| 8 | [Distributed inference](domains/distributed-inference.md) | Medium | ✅ draft |
| 9 | [API and serving](domains/api-and-serving.md) | High | ✅ draft |
| 10 | [Deployment and environments](domains/deployment-and-environments.md) | High | ✅ draft |
| 11 | [Reliability](domains/reliability.md) | Critical | ✅ draft |
| 12 | [Observability](domains/observability.md) | High | ✅ draft |
| 13 | [Security and supply chain](domains/security-and-supply-chain.md) | High | ✅ draft |
| 14 | [Testing and benchmarking](domains/testing-and-benchmarking.md) | Critical | ✅ draft |
| 15 | [Licensing and maintainability](domains/licensing-and-maintainability.md) | Medium | ✅ draft |

| Engine teardown | Status |
|---|---|
| [vLLM](engines/vllm.md) | ✅ draft |
| [SGLang](engines/sglang.md) | ✅ draft |
| [TensorRT-LLM](engines/tensorrt-llm.md) | ✅ draft |
| [llama.cpp](engines/llama-cpp.md) | ✅ draft |
| [ONNX Runtime](engines/onnx-runtime.md) | ✅ draft |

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

All settled on 2026-11-24: R1→D9, R2→D10, R3→D11, R4→D12, R5→D13, R6→D14, R7→D15, R8→D16,
R9→D17, R10→D18, R11→D19, R12→D8, R13→D20 (pending owner review).

| # | Topic | Earlier decision (23 Nov) | Brief recommends | Settled by | Proposed resolution (awaiting owner) |
|---|---|---|---|---|---|
| R1 | Core language | All C++, one binary, no Python at run time (D6) | C++ / Python hybrid; Python API server first | Domains 1, 9, 10 + teardowns | C++ core with a C API **and** C++ HTTP server in the same binary; Python only for tools, tests and later optional bindings. If Python serving is chosen, run it as a separate process. Note: D6's "TensorRT-LLM is C++-core" premise is now false (1.3.0 removed its C++ runtime). **Medium.** [api](domains/api-and-serving.md), [deployment](domains/deployment-and-environments.md), [hardware](domains/hardware-and-accelerators.md), [tensorrt-llm](engines/tensorrt-llm.md), [llama-cpp](engines/llama-cpp.md) |
| R2 | GPU kernels | Own kernels (CUDA C++ / HIP), the learning goal | Don't build kernels from scratch without a compelling reason; reuse | Domains 4, 5, 7 + teardowns; the project's learning goal | Split hybrid: vendor GEMM; own memory-bound kernels + paged decode attention + KV/GGUF kernels; FlashInfer as NVIDIA fast path (pending a C++ spike on T4); own prefill as a Should learning milestone; all behind one ops registry. Amends D7. **Medium.** [fundamentals](domains/inference-fundamentals.md), [memory](domains/memory-and-kv-cache.md), [quantization](domains/quantization-and-optimization.md), [sglang](engines/sglang.md), [tensorrt-llm](engines/tensorrt-llm.md) |
| R3 | Tokenizer | Own BPE tokenizer | Reuse mature implementations | Domain 3 | Reuse HF tokenizers (pinned) via a small C shim behind our interface; own GPT-2 BPE only as an optional learning milestone. Adds Rust to the build. **High.** [formats](domains/model-formats-and-loading.md), [llama-cpp](engines/llama-cpp.md) |
| R4 | GPU backends at start | NVIDIA and AMD from the start (one source via HIP) | CUDA first; AMD in phase 4 | Domains 1, 10 | CUDA first, HIP-portable from the first kernel, compile-only ROCm CI early, MI300X runs at milestones ($2.39/h). **High.** [hardware](domains/hardware-and-accelerators.md), [deployment](domains/deployment-and-environments.md), [llama-cpp](engines/llama-cpp.md) |
| R5 | Platform scope | NVIDIA, AMD, CPU; Metal later; no Intel GPU or NPU | Also Intel GPU/CPU (OpenVINO), Apple Metal/MLX, ARM libraries, Qualcomm NPU | Domains 1, 10 | Tiers. T1: Linux x86 CPU + NVIDIA sm75+. T2: Linux arm64 / Windows / macOS CPU (free CI), Windows+CUDA built, AMD ROCm once validated. Later plugins: Metal, Vulkan, Intel SYCL. OpenVINO/QNN/TensorRT not in v1; pre-Turing never. **High.** [hardware](domains/hardware-and-accelerators.md), [deployment](domains/deployment-and-environments.md), [vllm](engines/vllm.md), [onnx-runtime](engines/onnx-runtime.md) |
| R6 | Model scope | GPT-2, then Llama-family (Qwen2.5, Llama 3); MoE later | Also MoE, multimodal, encoder-decoder, Mamba, hybrids; an architecture registry | Domain 2 | Middle path: registry + per-layer cache spec now; Llama-layout dense first (Qwen3-0.6B, GPT-2 optional) + reasoning; sliding window and MoE as v1 Should; hybrid linear attention first after v1; T5 and pure Mamba Won't. **Medium.** [architectures](domains/model-architectures.md) |
| R7 | Model formats | Safetensors only; GGUF out of scope for v1 | Safetensors and GGUF initially | Domains 3, 7 | Safetensors at v0.1; GGUF as Should for v1.0 with F32/F16/BF16/Q8_0/Q4_K/Q5_K/Q6_K, CPU first, fuzzed parser. **Medium.** [formats](domains/model-formats-and-loading.md), [quantization](domains/quantization-and-optimization.md), [llama-cpp](engines/llama-cpp.md) |
| R8 | API transports | HTTP + SSE | Also gRPC, Python SDK | Domain 9 | HTTP/1.1 + JSON + SSE only in v1; official `openai` SDK is the SDK; gRPC later as an internal protocol; no WebSocket. **High.** [api](domains/api-and-serving.md), [sglang](engines/sglang.md) |
| R9 | Process model | One process, one engine thread | Worker isolation and restart (reliability) | Domains 11, 9 | Staged: one process with a message-passing EngineChannel, fail fast, external restart; front + engine-worker mode with supervisor as a v1.0 Should (default on when it lands). **Medium.** [reliability](domains/reliability.md), [api](domains/api-and-serving.md), [scheduling](domains/scheduling-and-batching.md) |
| R10 | Configuration | Command-line flags | YAML | Domain 10 | Flags + env vars + optional config file with the same keys (CLI > env > file > defaults); file format TOML or YAML is the owner's call; `version:` key from day one; secrets never in flags. **Medium** (format: low). [deployment](domains/deployment-and-environments.md), [licensing](domains/licensing-and-maintainability.md), [security](domains/security-and-supply-chain.md) |
| R11 | Deployment | Docker images (Should) | Docker first, Kubernetes later | Domain 10 | Docker CPU + CUDA images as Must at the first serving milestone; K8s example manifest later (kind, CPU image); no Helm/operator. **High.** [deployment](domains/deployment-and-environments.md) |
| R12 | Name | tinyserve | "Universal LLM Inference Engine (ULIE)" | Owner's choice | Owner's choice; note "TinyServe" collides with an ICML 2025 / arXiv LLM-serving paper (discoverability, not legal). "ULIE" not checked. **Low.** [licensing](domains/licensing-and-maintainability.md) |
| R13 | Benchmarks against | vLLM, llama.cpp | Also SGLang, TensorRT-LLM | Domain 14 | vLLM + llama.cpp Must; SGLang Should (from prefix-cache milestone); TensorRT-LLM Could as a one-off "NVIDIA ceiling" on a rented L4 (no T4 support). **Medium.** [testing](domains/testing-and-benchmarking.md), [scheduling](domains/scheduling-and-batching.md), [tensorrt-llm](engines/tensorrt-llm.md) |

None of these is settled. The owner decides each one, and it is then recorded in
[../decisions.md](../decisions.md).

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
