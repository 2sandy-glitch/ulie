# 2. Goals and non-goals

**Status:** 🟢 v1.0 draft, 2026-11-24, updated 2026-11-26 (v1.1, D22), accepted pending owner review · **Built from:** [owner's brief](../research/brief.md), [recommended-stack](../research/recommended-stack.md) ("How the six goals are met", "What we build ourselves and why"), [feasibility](../research/feasibility.md) §1-3 and §6, [decisions D1-D21](../decisions.md), [ADR-0001 to ADR-0022](../adr/README.md), [architecture v1.0](../design-history/architecture.md) §8, [NFRs](../nfr.md)

> **Amendment 2026-11-30 (Santhosh; D23-D35).** This PRD is now a detailed requirements reference under the doc freeze ([D25](../decisions.md)). Where it disagrees with the December plan, the plan wins: v0.1.0 scope and dates are in [plan/scope.md](../plan/scope.md) and [plan/timeline.md](../plan/timeline.md) ([D26](../decisions.md)); M1-M5 are now the long-term [roadmap](../plan/roadmap.md). Goals now read with [D23](../decisions.md) (no target tied to one GPU) and [D32](../decisions.md) (any model size that fits; INT4 weight-only is a v1.0 Must).

This section says what ULIE is trying to achieve in v1.0 and, just as important, what it is not
trying to do. It owns the **G-** (goal) and **NG-** (non-goal) IDs. Goals point to the detailed
requirements that prove them. Those live in other sections and in [nfr.md](../nfr.md); they are
referenced here, never redefined.

## 2.1 The product in one paragraph

**ULIE (Universal LLM Inference Engine)** is one native C++ program, `ulie`, that loads an open
LLM, runs it on CPU or GPU, and serves it through an OpenAI-compatible HTTP API with continuous
batching, a paged KV cache and prefix caching ([brief](../research/brief.md) §1,
[D8](../decisions.md), [D9](../decisions.md)). Serving, runtime and hardware backends are separate
layers, so a new GPU vendor or model family is an addition, not a rewrite
([architecture](../design-history/architecture.md) §2). It is built by one developer as a learning project and
an inference-engineering portfolio ([D1](../decisions.md)). So depth, correctness and honest
measurement matter more than breadth.

## 2.2 How to read the tables

- **Priority:** Must / Should / Could / Later / Won't, as defined in the [PRD README](README.md).
- **First milestone:** when the goal is first checked. M1-M5: see [README](README.md#milestones).
  "M1 (M4)" means first checked at M1, full target checked at M4.
- **How verified:** a goal is met when the requirements it lists are met. Each goal names the
  few headline checks a reviewer looks at first.
- IDs are never reused. A dropped row stays, marked **Removed**, with the reason.

## 2.3 Goals

The owner's brief asks for six things: hardware agnostic, model agnostic, environment agnostic,
performance, production reliability and extensibility ([brief](../research/brief.md)). G-01 to
G-06 are those six. G-07 to G-12 make the brief's cross-cutting asks (OpenAI API, security,
observability) and the owner's constraints (correctness first, learning, small budget) explicit.

| ID | Requirement | Priority | How verified | First milestone | Source |
|---|---|---|---|---|---|
| G-01 | **Hardware agnostic.** All device code sits behind one backend interface (Device / Buffer / Stream / Event) and one ops registry with a CPU reference for every op. v1.0 *validates* Linux x86-64 CPU and NVIDIA sm_75+ (Tier 1), Linux arm64, Windows and macOS CPU (Tier 2), and AMD MI300X through the same HIP-compiled source. Other hardware is designed for, not built (NG-08) | Must | Full test suite passes on each Tier 1 platform (NFR-SC26, NFR-SC27) and in Tier 2 CI (NFR-SC28); ROCm compile-only CI from M2 and an MI300X run at M5 (NFR-SC30); vendor headers only in `src/backends/` and `src/kernels/` (AR-01) | M1 (CPU), M2 (NVIDIA), M5 (AMD) | [recommended-stack](../research/recommended-stack.md) §7; [D12](../decisions.md), [D13](../decisions.md); [ADR-0005](../adr/0005-backend-abstraction.md), [ADR-0007](../adr/0007-gpu-backend-order-cuda-first-hip-portable.md), [ADR-0008](../adr/0008-platform-support-tiers.md) |
| G-02 | **Model agnostic.** Models plug in through an architecture registry, a config normaliser, a per-layer cache spec and a `WeightSource` (safetensors, then GGUF). v1.0 serves the Llama-layout dense family with correct output: Qwen3, Qwen2.5, Llama 3 and Mistral are Must ([ADR-0009](../adr/0009-model-architecture-registry-and-scope.md)); SmolLM3, sliding window and MoE are Should | Must | Every supported model passes HF top-k logprob closeness and ≥ 99% greedy match at batch 1 (accuracy gate, NFR-P03); per-model rows owned by FR-M in [section 7](model-support.md) | M1 (M4) | [model-architectures](../research/domains/model-architectures.md); [D14](../decisions.md), [D15](../decisions.md); [ADR-0009](../adr/0009-model-architecture-registry-and-scope.md), [ADR-0010](../adr/0010-model-formats-safetensors-then-gguf.md) |
| G-03 | **Environment agnostic.** One native binary with no Python at run time; tar/zip releases that install without admin rights (except the GPU driver); CPU and CUDA Docker images; one config scheme (flags, env, YAML file). Unsupported setups fail at start with a clear message, never a crash | Must | No interpreter in release archives or images (AR-02); Linux, Windows and macOS CPU jobs green in CI (NFR-SC28); Docker images pass their probes at M3; unsupported-hardware start-up test (failure F-12 in [nfr.md](../nfr.md) §5) | M1 (M3) | [deployment-and-environments](../research/domains/deployment-and-environments.md); [D9](../decisions.md), [D18](../decisions.md), [D19](../decisions.md); [ADR-0003](../adr/0003-language-cpp-core-and-server.md), [ADR-0013](../adr/0013-configuration-flags-env-yaml.md), [ADR-0014](../adr/0014-deployment-and-hosting.md) |
| G-04 | **Competitive, honestly measured performance.** Paged KV, continuous batching with chunked prefill, prefix caching and fast attention make ULIE a real serving engine. Every number is measured against vLLM and llama.cpp under the [benchmark protocol](../design-history/benchmarking.md), explained from profiles and roofline, and published even when it misses | Must | Headline targets in [nfr.md](../nfr.md) "Summary of headline targets": single-stream decode ≥ 70% of measured roofline (NFR-P07), batching gain ≥ 3× (NFR-P17), prefix-cache TTFT ≤ 20% of uncached (NFR-P18), throughput ≥ 50% of tuned vLLM at 64 users (NFR-P14, Should target); misses published (NFR-P01) | M2 (M3 serving numbers), M5 (published) | [inference-fundamentals](../research/domains/inference-fundamentals.md), [scheduling-and-batching](../research/domains/scheduling-and-batching.md), [memory-and-kv-cache](../research/domains/memory-and-kv-cache.md); [D20](../decisions.md); [feasibility](../research/feasibility.md) risk 7 |
| G-05 | **Production reliable.** One bad request fails only that request. Overload is refused early (503 + `Retry-After`) without hurting admitted requests. Cancelled and disconnected requests free their memory within one step. An unrecoverable GPU error stops the process cleanly so it can be restarted. Every failure in the failure table F-1 to F-13 behaves as specified | Must | Fault-injection tests per failure row ([nfr.md](../nfr.md) §5); overload isolation (NFR-R11); sticky-error exit (NFR-R06); 1-hour soak with < 1% memory growth (NFR-R37); worker-process mode is a Should for M5 ([D17](../decisions.md)) | M2 (M3 soak), M5 (worker mode) | [reliability](../research/domains/reliability.md); [D17](../decisions.md); [ADR-0012](../adr/0012-staged-process-model.md) |
| G-06 | **Extensible.** New models, ops, backends, scheduling policies, quant methods, grammar backends and tool parsers are added through a registry or interface, without changing the scheduler or the server. Seams for tensor parallelism, speculative decoding and disaggregation exist from v1 with world size 1 | Must | Missing op or dtype fails at load with a clear message (AR-04); parallel seams tested with world size 1, and CPU TP=2 matches TP=1 (AR-10); adding the second model family touches only `src/models/` (AR-15, M2) and the HIP backend only its own folders (AR-14, M5) | M1 (M2 models), M5 (backend) | [recommended-stack](../research/recommended-stack.md) "How the six goals are met"; [distributed-inference](../research/domains/distributed-inference.md); [section 5](architecture.md), [architecture](../design-history/architecture.md) §8 |
| G-07 | **Correct output before speed.** ULIE's output matches the Hugging Face reference within stated tolerances, and every "should not change output" optimisation (prefix cache, chunked prefill, graphs, batching) is tested on and off. No speed number is published for a configuration that fails the correctness suite | Must | Accuracy gate (NFR-P03); kernel-vs-CPU-twin grids (AR-03); cache on/off output diff (NFR-P18); detail owned by [section 14](testing-and-benchmarking.md) | M1 | [testing-and-benchmarking](../research/domains/testing-and-benchmarking.md); [feasibility](../research/feasibility.md) risk 4; [ADR-0021](../adr/0021-testing-and-benchmarking-approach.md) |
| G-08 | **Drop-in OpenAI-compatible API.** Existing apps work by changing `base_url`. The official `openai` SDK (pinned) works for chat and text completions, streaming and non-streaming, with no ULIE SDK. Transport is HTTP/1.1 + JSON + SSE only | Must | Pinned `openai` SDK test suite in CI against `/v1/chat/completions`, `/v1/completions`, `/v1/models`; FR-A requirements in [section 9](api.md) | M2 | [api-and-serving](../research/domains/api-and-serving.md); [D16](../decisions.md); [ADR-0011](../adr/0011-openai-compatible-http-api.md) |
| G-09 | **Safe with hostile input.** Every model file and request body is treated as hostile. No pickle, no remote code, strict and fuzzed weight parsers, hash-checked weights, input limits that turn bad input into 4xx, and API keys on every route except health and readiness | Must | Security baseline in [nfr.md](../nfr.md) §2: NFR-S01, NFR-S03, NFR-S10, NFR-S13; invalid input gives 4xx (AR-12); fuzzers run in CI | M1 (M2 API auth) | [security-and-supply-chain](../research/domains/security-and-supply-chain.md); [ADR-0020](../adr/0020-security-model.md) |
| G-10 | **Visible.** An operator can see what ULIE is doing: Prometheus metrics with vLLM-compatible definitions (TTFT, TPOT, queue time, KV use), labelled by model, backend and device; the backend and precision actually in use; structured logs; profiler markers | Must | `/metrics` served (NFR-M01); metrics overhead < 1% (NFR-M12); effective backend and dtype visible in logs and metrics (NFR-R15, NFR-LG18) | M2 (M3 full metric list) | [observability](../research/domains/observability.md); [ADR-0019](../adr/0019-observability-metrics-and-profiling-markers.md) |
| G-11 | **Learning and portfolio.** Each milestone ends in a working demo, a short write-up (concept, design, tests, numbers, problems, trade-offs) and a reproducible `results/` folder. Own kernels are benchmarked against the libraries they sit beside, and the gap is published. The PRD says openly that some parts are built for learning | Must | Milestone review: write-up and `results/<version>/` with raw files and `environment.json` exist (NFR-P02); own-vs-library kernel table published from M3 | M1 | [D1](../decisions.md), [D10](../decisions.md); [recommended-stack](../research/recommended-stack.md) "What we build ourselves and why"; [ADR-0004](../adr/0004-kernel-strategy-split-hybrid.md) |
| G-12 | **Fits one developer and a small budget.** Development runs on the laptop CPU and free Kaggle T4 first; GPUs are rented only for what a T4 cannot show (BF16, FlashInfer fast path, FP8, AMD). Target: about $100-170 of rented GPU time across M1-M5, plus up to $40 optional after v1.0 ([feasibility](../research/feasibility.md) §5; [section 17.11](milestones.md)). Public benchmarks and CI use only Apache-2.0 or MIT licensed models | Should | Spend log per milestone in the milestone write-up; model licence recorded with every result (NFR-P02) | M1 | [feasibility](../research/feasibility.md) §5 cost rules, §6 risks 1 and 10, §7; [hardware-and-accelerators](../research/domains/hardware-and-accelerators.md) |

### What the goals do not promise
These limits come straight from the research. They are stated here so no goal is read as a
bigger claim than it is ([recommended-stack](../research/recommended-stack.md) "How the six goals
are met", "Honest limit" column).

| Goal | Honest limit |
|---|---|
| G-01 | v1.0 validates CPU and NVIDIA. AMD gets one MI300X validation run at M5, with a compile-only ROCm CI job on every push in between. Intel GPU, Apple GPU and NPUs are designed for, not built. Consumer AMD (RDNA, wave32) is untested |
| G-02 | v1.0 covers Llama-layout dense models (Qwen3, Qwen2.5, Llama 3, Mistral Must; SmolLM3 Should), plus sliding window and MoE as Should. Tested sizes are 0.1B to 7B; 14B and larger are out of the test budget. Hybrid linear attention, MLA and vision come after v1.0 |
| G-03 | Windows + CUDA is built but not GPU-tested. Kubernetes is one tested example manifest (Should, M5, DP-38), not a product. WSL2 is not a benchmark platform |
| G-04 | ULIE will not beat vLLM or llama.cpp everywhere. The story is concurrency, memory efficiency and honest roofline percentages |
| G-05 | A sticky CUDA error cannot be recovered inside the process: "the process must be terminated and relaunched" ([reliability](../research/domains/reliability.md)). Recovery means a restart |
| G-06 | There is no frozen plugin ABI in v1.0. New backends are added in-tree until dynamic loading lands (v1.x) |
| G-12 | The effort estimate is 30-50 person-weeks for phases 1-4 and is unverified ([feasibility](../research/feasibility.md) §7). MoE, GGUF and worker mode are Should so they can slip to v1.x |

### When goals conflict
A proposed order for trade-offs, derived from the brief and the research. The owner confirms it
at review.

| Order | Wins over what follows | Why |
|---|---|---|
| 1 | Correct output (G-07) | Fluent wrong output is the worst failure and the hardest to notice ([feasibility](../research/feasibility.md) risk 4) |
| 2 | Safety and reliability (G-09, G-05) | The brief: a production engine "cannot simply crash when one request fails" ([brief](../research/brief.md) Domain 11) |
| 3 | Honest measurement (G-04 method, NFR-P01) | A tuned or hidden number is worthless as evidence and as a portfolio piece |
| 4 | Performance (G-04 targets) | Targets can be missed and published; the first three cannot be traded away |
| 5 | Breadth (G-01, G-02, G-03 beyond Tier 1) | Depth over breadth for one developer ([feasibility](../research/feasibility.md) risk 1) |

### Rules every goal keeps
These are already requirements elsewhere. They are listed here because they shape every goal.
No new IDs.

| Rule | Owner ID |
|---|---|
| No silent change of device, backend or precision; any fallback needs `--allow-fallback` and is logged | NFR-R14, AR-05 |
| Benchmark misses are published with the reason, never tuned away | NFR-P01 |
| Support is claimed only for platforms that pass the test suite (tiers) | NFR-SC26 to NFR-SC30 |
| Reused code keeps its licence and credit (for example the vLLM scheduler design, Apache-2.0); no GPL or AGPL dependencies | [ADR-0022](../adr/0022-licence-and-dependency-licence-policy.md), [section 16](licensing-and-maintenance.md) |

## 2.4 Non-goals

Listed so they are not added by accident. "Won't" means out of scope for v1.0. "Later" means
the v1.0 design leaves a seam for it and it comes after v1.0 (or in v1.x). Any of these can be
reopened only with a new decision and ADR. **How verified** for a non-goal means: how we check
the scope stayed honest (docs say it, the seam exists, or the code refuses it). **First
milestone** is when that check is first made.

| ID | Requirement (not doing in v1.0) | Priority | How verified | First milestone | Source |
|---|---|---|---|---|---|
| NG-01 | Training or fine-tuning of any kind. ULIE is inference only | Won't | Scope review at each milestone | M1 | [D1](../decisions.md) |
| NG-02 | Multi-node serving, pipeline, expert and context parallelism, Ray. Interfaces are designed so they can come later | Won't | Serialisable `StepPlan` + `Executor` seam exists (AR-10); detail FR-E10 | M3 | [brief](../research/brief.md) Domain 8; [distributed-inference](../research/domains/distributed-inference.md); [feasibility](../research/feasibility.md) §3 |
| NG-03 | Multi-GPU tensor parallelism. First step after v1.0 is TP=2 on Kaggle 2× T4, then TP=4 rented | Later | Seams tested at world size 1, and CPU TP=2 with a thread communicator matches TP=1 (AR-10, NFR-SC04); detail FR-E09, NFR-SC05 | M3 (M4 CPU TP=2) | [distributed-inference](../research/domains/distributed-inference.md); [recommended-stack](../research/recommended-stack.md) §9 |
| NG-04 | Disaggregated prefill/decode and KV transfer between machines. Only a KV export/import hook exists | Won't | Hook present (FR-K14); docs say so; detail FR-S18 | M3 | [scheduling-and-batching](../research/domains/scheduling-and-batching.md); [recommended-stack](../research/recommended-stack.md) §3 |
| NG-05 | Multimodal models (vision, audio) and multimodal request schemas. An `inputs_embeds` hook is kept | Later | Hook present; image content parts in a request get a clear 4xx | M2 | [feasibility](../research/feasibility.md) §2; [D14](../decisions.md) |
| NG-06 | Encoder-decoder (T5, BART), pure Mamba-1, RWKV and diffusion LMs | Won't | Registry refuses these architectures at load with a clear message; detail FR-M15 | M1 | [D14](../decisions.md); [feasibility](../research/feasibility.md) §3; [model-architectures](../research/domains/model-architectures.md) |
| NG-07 | Hybrid linear attention (Qwen3.5 Gated DeltaNet), Mamba-2 hybrids and MLA (DeepSeek-style). The per-layer cache spec reserves the `State` and `Latent` kinds; hybrid linear attention is the first target after v1.0 | Later | Cache-spec enum has the reserved kinds (FR-K10); models that need them are refused at load; detail FR-M13, FR-M14 | M1 | [D14](../decisions.md); [ADR-0009](../adr/0009-model-architecture-registry-and-scope.md); [model-architectures](../research/domains/model-architectures.md) |
| NG-08 | Intel GPU (SYCL / oneDNN), Apple Metal / MLX, Vulkan and NPUs as backends. Designed for, not built | Later | Backend interface has no CUDA types in it (AR-01); docs list them as "designed for"; detail BC-28 | M1 | [D13](../decisions.md); [ADR-0008](../adr/0008-platform-support-tiers.md); [hardware-and-accelerators](../research/domains/hardware-and-accelerators.md) |
| NG-09 | OpenVINO, Qualcomm QNN and TensorRT as backends. They are graph-level runtimes that would bypass our KV manager and scheduler; a whole-model delegate kind may come after v1.0 | Won't | Docs and support matrix; detail BC-27 (delegate kind, Later), FR-E11 | M1 | [D13](../decisions.md); [onnx-runtime](../research/engines/onnx-runtime.md); [hardware-and-accelerators](../research/domains/hardware-and-accelerators.md) |
| NG-10 | Pre-Turing NVIDIA GPUs (Maxwell, Pascal, Volta, including Kaggle's P100). CUDA 13 cannot target them | Won't | Device check refuses them at start with a clear message (failure F-12); detail BC-30. Never supported, even after v1.0 | M2 | [D13](../decisions.md); [deployment-and-environments](../research/domains/deployment-and-environments.md) |
| NG-11 | Pickle checkpoints, `trust_remote_code`, and ONNX, TensorRT plans or MLX as input formats. Pickle is converted offline with a tool | Won't | Loader refuses pickle (NFR-S01); no code path runs model-repo code; detail FR-M34, FR-M38 | M1 | [D15](../decisions.md); [model-formats-and-loading](../research/domains/model-formats-and-loading.md); [security-and-supply-chain](../research/domains/security-and-supply-chain.md) |
| NG-12 | Quantizing models inside the engine. ULIE only reads quantized checkpoints made by existing tools | Won't | Scope review; detail FR-M78 | M4 | [recommended-stack](../research/recommended-stack.md) §8; [quantization-and-optimization](../research/domains/quantization-and-optimization.md) |
| NG-13 | Python at run time, a ULIE Python SDK, and Python bindings in v1.0. The official `openai` SDK is the client; bindings over the C API may come in v1.x | Won't (bindings Later) | No interpreter in releases or images (AR-02); detail FR-A45, DP-07 | M1 | [D9](../decisions.md), [D16](../decisions.md), [D21](../decisions.md); [ADR-0003](../adr/0003-language-cpp-core-and-server.md) |
| NG-14 | Public gRPC API, WebSocket and HTTP/2. gRPC may appear later only as an internal protocol between processes | Won't | Only the HTTP/1.1 routes listed in [section 9](api.md) exist | M2 | [D16](../decisions.md); [ADR-0011](../adr/0011-openai-compatible-http-api.md) |
| NG-15 | Responses API, structured outputs (grammars) and tool calling in v1.0. They come in v1.x behind the `GrammarBackend` and `ToolParser` interfaces; detail in [section 9](api.md) | Later | Requests that use them get a clear 4xx, not a silent ignore; detail FR-A13, FR-A27, FR-A28, FR-D13, FR-M63 | M2 | [api-and-serving](../research/domains/api-and-serving.md); [feasibility](../research/feasibility.md) §2 |
| NG-16 | Speculative decoding, priority scheduling with aging and a CPU KV offload tier. The k-token step and `Policy` interfaces keep them addable. (Overlap scheduling and the radix-tree prefix index moved into v1 as Should at M4 on 2026-11-26: FR-S21, FR-K20) | Later | Interfaces exist and are covered by unit tests; detail FR-D16, FR-S14, FR-K13 | M3 | [scheduling-and-batching](../research/domains/scheduling-and-batching.md); [memory-and-kv-cache](../research/domains/memory-and-kv-cache.md); [feasibility](../research/feasibility.md) §2 |
| NG-17 | Lossy KV eviction (H2O, StreamingLLM) and swap-to-CPU preemption. They change outputs or were removed by vLLM V1; preemption is recompute only | Won't | Scope review; cache on/off output tests stay exact (G-07); detail FR-S17, FR-K17 | M3 | [memory-and-kv-cache](../research/domains/memory-and-kv-cache.md); [feasibility](../research/feasibility.md) §3 |
| NG-18 | Several models in one process, hot model swap, and a built-in router, gateway or autoscaler. One model per server; scale out with replicas behind existing routers | Won't | Docs; [nfr.md](../nfr.md) §6 "Out of scope for v1" | M2 | [nfr.md](../nfr.md) §6; [api-and-serving](../research/domains/api-and-serving.md); [reliability](../research/domains/reliability.md) |
| NG-19 | Multi-tenant SaaS features: per-tenant isolation guarantees, billing, quotas inside the engine. v1.0 is documented as single-tenant; TLS and quotas belong to a reverse proxy | Won't | Single-tenant statement in docs (NFR-S22) | M3 | [security-and-supply-chain](../research/domains/security-and-supply-chain.md); [ADR-0020](../adr/0020-security-model.md) |
| NG-20 | A database of any kind. State lives in memory, files and the Hugging Face cache | Won't | Dependency list has no database; detail AR-22 | M1 | [ADR-0015](../adr/0015-no-database-in-v1.md) |
| NG-21 | Helm chart, Kubernetes operator or DRA. The tested Kubernetes example manifest is in v1.0 as DP-38 (Should, M5) | Won't (Helm, operator, DRA) | Scope review; detail DP-44 | M3 | [D19](../decisions.md); [ADR-0014](../adr/0014-deployment-and-hosting.md) |
| NG-22 | OpenTelemetry tracing in v1.0. v1.0 logs per-request timestamps; tracing is an optional build flag later. **This differs from the brief's "Prometheus + OpenTelemetry"; owner to confirm** | Later | Scope review at owner sign-off | M2 | [D21](../decisions.md); [observability](../research/domains/observability.md) |
| NG-23 | An own GEMM or an own tokenizer as the default. Vendor GEMM and HF tokenizers are used; an own GEMM is a learning step after v1.0, an own GPT-2 BPE an optional Could | Won't (as default) | Ops registry and tokenizer defaults in `ulie info`; detail FR-G23, FR-M56 | M1 | [D10](../decisions.md), [D11](../decisions.md); [ADR-0004](../adr/0004-kernel-strategy-split-hybrid.md), [ADR-0006](../adr/0006-tokenizer-hf-tokenizers-via-c-shim.md) |
| NG-24 | Beating vLLM, SGLang or TensorRT-LLM on every workload. The goal is understanding and an honest comparison (G-04) | Won't | Published results show wins and misses side by side (NFR-P01) | M2 | [feasibility](../research/feasibility.md) risk 7; [recommended-stack](../research/recommended-stack.md) "How the six goals are met" |
| NG-25 | A web UI or chat front-end. Existing OpenAI-compatible clients are used | Won't | Scope review | M2 | [api-and-serving](../research/domains/api-and-serving.md); [ADR-0011](../adr/0011-openai-compatible-http-api.md) |
| NG-26 | Static batching and timeout-based dynamic batching (brief Domain 6). Continuous batching with a token budget replaces both, so there is no batch-formation timeout | Won't | Scope review; FR-S01, FR-S02 | M3 | [scheduling-and-batching](../research/domains/scheduling-and-batching.md) F1-F3; [ADR-0017](../adr/0017-token-budget-step-scheduler.md) |
| NG-27 | Data parallelism inside one process, NVLink / PCIe topology tuning and a distributed KV cache (brief Domain 8). Data parallelism is done with replicas behind a router (NFR-SC23, UC-22); the prefix cache is per replica (NFR-SC25) | Won't | Scope review | M3 | [distributed-inference](../research/domains/distributed-inference.md); [ADR-0015](../adr/0015-no-database-in-v1.md) |
| NG-28 | Edge and low-memory devices (brief Domain 10), and test machines under 14 GB of RAM. The 14 GB laptop is the smallest tested host; 8 GB hosts are untested | Won't | Scope review; compatibility matrix lists 8 GB as untested ([section 6.2](backends-and-compatibility.md)) | M1 | [brief](../research/brief.md) §7, Domain 10; [feasibility](../research/feasibility.md) §3 |
| NG-29 | Live API key rotation (brief Domain 9). Keys are rotated by editing the key file and restarting (DP-56) | Won't | Scope review | M2 | [ADR-0013](../adr/0013-configuration-flags-env-yaml.md); [ADR-0020](../adr/0020-security-model.md) |

## 2.5 Goal traceability

Which section holds the detailed requirements for each goal. Use this to check that every goal
has requirements behind it.

| Goal | Detailed requirements | Where |
|---|---|---|
| G-01 Hardware agnostic | BC-, AR-, NFR-SC26 to NFR-SC35 | [section 6](backends-and-compatibility.md), [section 5](architecture.md), [nfr.md](../nfr.md) §6 |
| G-02 Model agnostic | FR-M | [section 7](model-support.md), [section 8](functional-requirements.md) |
| G-03 Environment agnostic | DP-01 to DP-70, NFR-SC | [section 15](deployment.md), [nfr.md](../nfr.md) §6 |
| G-04 Performance | NFR-P, FR-S, FR-K, FR-G, FR-E | [nfr.md](../nfr.md) §1, [section 8](functional-requirements.md), [section 10](performance.md) |
| G-05 Reliability | NFR-R | [nfr.md](../nfr.md) §5, [section 11](reliability.md) |
| G-06 Extensibility | AR- (mainly AR-14, AR-15), BC-02, FR-S08, FR-M74, FR-K07 | [section 5](architecture.md), [architecture](../design-history/architecture.md) §6 |
| G-07 Correctness | FR-D, NFR-P03 | [section 8](functional-requirements.md), [section 14](testing-and-benchmarking.md) |
| G-08 OpenAI API | FR-A | [section 9](api.md) |
| G-09 Security | NFR-S | [nfr.md](../nfr.md) §2, [section 13](security.md) |
| G-10 Observability | NFR-M, NFR-LG | [nfr.md](../nfr.md) §3-4, [section 12](observability.md) |
| G-11 Learning and portfolio | Milestone exit criteria | [section 17](milestones.md) |
| G-12 Budget | Milestone cost lines, risks | [section 17](milestones.md), [section 18](risks-and-open-questions.md) |

## 2.6 Open points for owner review

| Point | Default used here | Source |
|---|---|---|
| OpenTelemetry deferred (NG-22) | Deferred to an optional build flag | [D21](../decisions.md) |
| Order of goals when they conflict (§2.3) | Correctness, then safety and reliability, then honest measurement, then speed, then breadth | Derived from the [brief](../research/brief.md) and [feasibility](../research/feasibility.md) risks 1, 4, 7 |
| Budget figure in G-12 | About $100-170 of rented GPU time for M1-M5, plus up to $40 optional after v1.0 (estimate) | [feasibility](../research/feasibility.md) summary and §5 |
