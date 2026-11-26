# Decisions

Short records of real choices: what was decided, the options, why. Newest at the bottom. A
replaced decision stays here, marked as superseded, so the reasoning isn't lost.

## D1. Build an LLM inference engine for GPUs (23 Nov 2026)
- **Decision:** a from-scratch LLM serving engine with its own GPU kernels, for NVIDIA and AMD,
  measured against vLLM.
- **Why:** inference engineering (memory, batching, kernels, latency/throughput) is the skill
  this project should prove. A CPU-only engine was considered first; GPU was chosen because
  real serving and real kernels run on GPUs.
- **Not this:** a video-analytics or general model-serving platform; this is only for LLMs.

## D2. Triton as the main kernel language: **superseded by D6**
- Was: Triton kernels from Python, one source for NVIDIA and AMD.
- Replaced because official Triton is Linux-only, which conflicts with the Windows requirement,
  and because the engine moved to C++ (D6).

## D3. Platform tiers instead of "everything equally": **refined by D13**
- **Decision:** Tier 1 / 2 / 3 as in [ADR-0008](adr/0008-platform-support-tiers.md) (the old platform-support.md is superseded).
- **Why:** one person can't test every OS × CPU × GPU at every release. Tiers keep the claim
  honest and still let the engine run everywhere through the CPU path.

## D4. Python engine, one process: **superseded by D6**
- Was: Python engine loop with PyTorch.

## D5. Licence: Apache-2.0
- Standard for ML infrastructure projects (vLLM, SGLang and Triton use permissive licences).
  The repo is private for now; the licence matters when it is made public.

## D6. The whole engine in C++, kernels in CUDA C++ compiled for AMD with HIP (23 Nov 2026) (**amended by D9, D12**)
- **Options considered:**

| Option | Result |
|---|---|
| Python + Triton | Fastest to build. But two layers, official Triton is Linux-only, and Windows/ARM become second-class |
| Rust | Excellent for the server and engine (mistral.rs, candle). But GPU kernels still have to be CUDA C, and AMD support in Rust is weak: not one language in practice |
| Go | Fine for a router in front of engines. No serious GPU libraries, and garbage-collection pauses hurt the token loop. Rejected |
| **C++ + CUDA/HIP** | **Chosen.** The only option that is truly one language from the HTTP socket down to the kernels |

- **Why C++:**
  - The owner's requirement is Linux + Windows + ARM, NVIDIA + AMD. C++ compiles natively on all of them.
  - HIP lets one kernel source serve both vendors (llama.cpp does this).
  - The result is one binary with no Python at run time.
  - It's also how production engines' cores are built (TensorRT-LLM, llama.cpp), and it teaches the hardware in depth.
- **Cost, accepted:**
  - About 2–3× more work than Python + Triton.
  - The plumbing is built by hand or with small libraries: safetensors reader, tokenizer, HTTP server via cpp-httplib, GEMM via cuBLAS/hipBLAS.
  - Iterating on notebooks is clumsier, so a rented GPU with SSH is the main dev machine for GPU work.
  - Part 1 of the roadmap (loader, tokenizer, CPU forward pass) needs no GPU and starts first.
- **Python remains** only in `tools/`: reference outputs from Hugging Face and charts.

## D7. Vendor libraries for GEMM, own kernels for everything LLM-specific (**amended by D10**)
- **Decision:** cuBLAS(Lt) / hipBLAS(Lt) for matrix multiplies. Attention, norms, RoPE, sampling
  and KV handling are hand-written. An own GEMM comes later (FR-G7) as a learning step, compared
  against the libraries.
- **Why:** a competitive GEMM is a project of its own; the serving-specific kernels are where
  this engine's learning and differences are.

---

## Decisions from phase 0 research (24 Nov 2026)
**Status of D8–D22:** Accepted, **pending owner review** (D22 added 2026-11-26). The owner asked for the whole chain
(decisions → ADRs → architecture → NFRs → PRD → plan → risks → spikes) to be done in one pass and
reviewed at the end. Each decision follows the research proposal in
[research/README.md](research/README.md) and [research/recommended-stack.md](research/recommended-stack.md).
Where the research left a choice to the owner, the owner's brief or an existing repo rule was
followed, and that is said below. Any of these can be overturned at review; the ADRs in
[adr/](adr/README.md) hold the full reasoning.

## D8. Name: ULIE (settles R12)
- **Decision:** the project is **ULIE (Universal LLM Inference Engine)**; the binary is `ulie`.
- **Why:** the owner's brief defines it that way; "TinyServe" also collides with an existing LLM-serving paper.
- **Not changed yet:** the GitHub repo name (`tinyserve`); renaming it is the owner's action.

## D9. Language: C++ core and C++ server in one binary (settles R1; amends D6)
- **Decision:** C++20 core with a small C API; C++ HTTP server in the same binary; Python only in
  `tools/`, tests and (later, optional) bindings. Never needed at run time.
- **Why:** packaging, Windows and one-binary deployment favour native; Python front-end overhead
  matters, but the bigger reason is one artefact. D6's claim that TensorRT-LLM is C++-core is no
  longer true (1.3.0 removed its C++ runtime), so that argument is dropped.
- **Confidence:** medium. If a Python server is ever added, it runs as a separate process.

## D10. Kernels: split hybrid behind one ops registry (settles R2; amends D7)
- **Decision:** vendor GEMM (cuBLAS / hipBLAS / oneDNN); own memory-bound kernels, paged decode
  attention, KV-quant and GGUF kernels; FlashInfer as the NVIDIA fast path if spike S1 passes; own
  FlashAttention-style prefill as a Should learning milestone; every op has a CPU reference.
- **Why:** reuse what is compute-bound and heavily tuned; build what is memory-bound,
  serving-specific and small. Also the learning goal, stated openly.

## D11. Tokenizer: reuse Hugging Face tokenizers (settles R3)
- **Decision:** HF `tokenizers` (pinned) through a small C shim behind our `Tokenizer` interface;
  `tokenizers-cpp` as fallback; own GPT-2 BPE only as an optional learning milestone.
- **Why:** Unicode normalisation and regex pre-tokenizers are large and a wrong id is silent.
- **Cost:** a Rust toolchain in the build and CI.

## D12. GPU backends: CUDA first, HIP-portable from day one (settles R4)
- **Decision:** NVIDIA first (T4 sm75 and up); kernels written so HIP compiles them; compile-only
  ROCm CI early; AMD MI300X runs at milestones.

## D13. Platform scope: tiers (settles R5)
- **Tier 1:** Linux x86-64 CPU; Linux + NVIDIA sm75+.
- **Tier 2:** Linux arm64, Windows and macOS CPU (free CI runners); Windows + CUDA built, not
  GPU-tested; AMD ROCm once validated.
- **Designed for, not built in v1:** Intel GPU (SYCL), Apple Metal, Vulkan, NPUs.
  OpenVINO / QNN / TensorRT not in v1. Pre-Turing NVIDIA never.

## D14. Model scope: registry now, Llama-layout first (settles R6)
- **Decision:** architecture registry and per-layer cache spec from the start; Llama-layout dense
  models first (Qwen3-0.6B as first target; Qwen2.5, Llama 3, Mistral); reasoning output parsing;
  sliding window and MoE as v1 Should; hybrid linear attention first after v1; T5 and pure Mamba Won't.

## D15. Formats: safetensors first, GGUF as v1 Should (settles R7)
- **Decision:** safetensors from v0.1; GGUF reader with F32/F16/BF16/Q8_0/Q4_K/Q5_K/Q6_K (CPU first);
  both parsers strict and fuzzed; pickle refused.

## D16. API transports: HTTP + JSON + SSE (settles R8)
- **Decision:** OpenAI-compatible HTTP/1.1 + SSE only; the official `openai` SDK is the SDK; gRPC
  later only as an internal protocol; no WebSocket.

## D17. Process model: staged (settles R9)
- **Decision:** v0.x: one process, message-passing `EngineChannel`, fail fast on sticky GPU errors,
  external restart. v1.0 Should: front-end + engine-worker processes with a supervisor, default on.

## D18. Configuration: flags + env + YAML file (settles R10)
- **Decision:** same keys everywhere; precedence CLI > env > file > defaults; unknown keys are
  errors; `version:` key from day one; secrets only from env or files.
- **Format:** **YAML**, following the owner's brief (the research found no evidence either way
  between TOML and YAML).

## D19. Deployment: Docker first, Kubernetes example later (settles R11)
- **Decision:** CPU and CUDA Docker images as a Must at the first serving milestone; ROCm image when
  AMD lands; a tested K8s example manifest (kind, CPU image) later; no Helm or operator in v1.

## D20. Benchmarks against (settles R13)
- **Decision:** vLLM and llama.cpp Must; SGLang Should (from the prefix-cache milestone);
  TensorRT-LLM Could, as a one-off "NVIDIA ceiling" on a rented L4.

## D21. Choices the research left open
| Item | Choice | Reason |
|---|---|---|
| Dependency manager | CMake FetchContent, pinned by hash | Existing repo rule; SBOM from a hand-kept list + Syft. vcpkg stays an option if SBOM upkeep hurts |
| OpenTelemetry | Deferred to an optional build flag; v1 logs per-request timestamps | opentelemetry-cpp pulls protobuf + gRPC/curl. **Differs from the brief's "Prometheus + OpenTelemetry"**: owner to confirm |
| Python bindings | Not in v1 | No user need yet |

## D22. Parallel sampling with copy-on-write (Must, M3); radix index, overlap scheduling and beam search (Should, M4) (26 Nov 2026)
**Status:** Accepted by the owner on 2026-11-26, so that ULIE covers both a mini vLLM and a mini
SGLang. Recorded here on 2026-11-27 (the amendment first went into the PRD and ADRs without a
D-number).

| Item | Choice | Requirement | Milestone |
|---|---|---|---|
| Copy-on-write KV blocks | Forks share blocks; a write into a shared block copies it first | FR-K19 (Must) | M3 |
| Parallel sampling (`n` > 1) | One sequence group, prefilled once, forked `n` ways | FR-D15, FR-S19, FR-A26 (Must) | M3 |
| Radix-tree prefix index | Second `PrefixIndex` implementation; hash chain stays default until radix measures equal or better | FR-K20 (Should), replaces FR-K16 | M4 |
| Overlap scheduling | Plan step N+1 while the GPU runs step N; on by default only if measured faster; `--no-overlap` kept | FR-S21 (Should), replaces FR-S16 | M4 |
| Beam search | A sequence group re-ranked each step, built on forks | FR-S20 (Should) | M4 |

Full reasoning: the dated amendment sections of [ADR-0016](adr/0016-paged-kv-cache-and-prefix-index.md)
and [ADR-0017](adr/0017-token-budget-step-scheduler.md). Scope swap for the new M3 Musts (RK-07):
owner to confirm at review which Should of equal size moves to v1.x, or that none is needed.
