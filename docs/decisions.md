# Decisions

**Owner:** Santhosh · **Status:** accepted · **Last updated:** 2026-11-30 · **Applies to:** v0.1.0 (December 2026)

Short records of real choices: what was decided, the options, why. Newest at the bottom. A
replaced decision stays here, marked as superseded, so the reasoning isn't lost.

How a decision is made or changed: write an RFC ([rfcs/README.md](rfcs/README.md)); Santhosh
decides; the outcome is recorded here as a Dxx entry and, for architecture, in an ADR
([adr/README.md](adr/README.md)). See D35.

## Decisions at a glance

| D | Title | Status | ADR |
|---|---|---|---|
| D1 | Build an LLM inference engine for GPUs | Accepted | - |
| D2 | Triton as the main kernel language | Superseded by D6 | - |
| D3 | Platform tiers | Refined by D13; tiers replaced by validation status (D23, D33) | [0008](adr/0008-platform-support-tiers.md) |
| D4 | Python engine, one process | Superseded by D6 | - |
| D5 | Licence Apache-2.0 | Accepted | [0022](adr/0022-licence-and-dependency-licence-policy.md) |
| D6 | Whole engine in C++, kernels in CUDA C++ built for AMD with HIP | Accepted; amended by D9, D12 | - |
| D7 | Vendor GEMM, own LLM-specific kernels | Accepted; amended by D10 | - |
| D8 | Name ULIE | Accepted, pending owner review; confirmed by D24 | [0002](adr/0002-project-name-ulie.md) |
| D9 | C++ core and C++ server in one binary | Accepted, pending owner review | [0003](adr/0003-language-cpp-core-and-server.md) |
| D10 | Split hybrid kernels behind one ops registry | Accepted, pending owner review; amended by D23 | [0004](adr/0004-kernel-strategy-split-hybrid.md) |
| D11 | Hugging Face tokenizers via C shim | Accepted, pending owner review | [0006](adr/0006-tokenizer-hf-tokenizers-via-c-shim.md) |
| D12 | CUDA first, HIP-portable from day one | Accepted, pending owner review; amended by D23, D31 | [0007](adr/0007-gpu-backend-order-cuda-first-hip-portable.md) |
| D13 | Platform scope: tiers | Accepted, pending owner review; amended by D23, D33 | [0008](adr/0008-platform-support-tiers.md) |
| D14 | Architecture registry, Llama-layout first | Accepted, pending owner review; v0.1.0 scope set by D26 | [0009](adr/0009-model-architecture-registry-and-scope.md) |
| D15 | Safetensors first, GGUF later | Accepted, pending owner review; GGUF in v0.3.0, December (D37) | [0010](adr/0010-model-formats-safetensors-then-gguf.md) |
| D16 | HTTP + JSON + SSE, OpenAI-compatible | Accepted, pending owner review | [0011](adr/0011-openai-compatible-http-api.md) |
| D17 | Staged process model | Accepted, pending owner review; multi-device seams in ADR-0025 | [0012](adr/0012-staged-process-model.md) |
| D18 | Flags + env + YAML configuration | Accepted, pending owner review | [0013](adr/0013-configuration-flags-env-yaml.md) |
| D19 | Docker first, Kubernetes example later | Accepted, pending owner review; Docker in v0.2.0, December (D37) | [0014](adr/0014-deployment-and-hosting.md) |
| D20 | Benchmark against vLLM and llama.cpp | Accepted, pending owner review | [0021](adr/0021-testing-and-benchmarking-approach.md) |
| D21 | Choices the research left open | Accepted, pending owner review | [0018](adr/0018-build-and-dependencies.md), [0019](adr/0019-observability-metrics-and-profiling-markers.md) |
| D22 | Copy-on-write n>1, radix index, overlap, beam search | Accepted (2026-11-26); timing moved by D26 | [0016](adr/0016-paged-kv-cache-and-prefix-index.md), [0017](adr/0017-token-budget-step-scheduler.md) |
| D23 | Generality first | Accepted (owner direction) | [0023](adr/0023-generality-first.md) |
| D24 | Name and positioning | Accepted (owner direction) | [0002](adr/0002-project-name-ulie.md) |
| D25 | Phase 0 closed; doc freeze | Accepted (owner direction) | - |
| D26 | Schedule and scope for December 2026 (v0.1.0) | Accepted (owner direction); scope amended by D37 | - |
| D27 | Test oracles | Accepted (owner direction) | [0021](adr/0021-testing-and-benchmarking-approach.md) (amended) |
| D28 | Engine loop shape | Accepted (owner direction) | [0017](adr/0017-token-budget-step-scheduler.md) (amended) |
| D29 | Graph-safe forward | Accepted (owner direction) | - |
| D30 | KV layout and block hash | Accepted (owner direction) | [0016](adr/0016-paged-kv-cache-and-prefix-index.md) (amended) |
| D31 | Portability code rules | Accepted (owner direction) | [0007](adr/0007-gpu-backend-order-cuda-first-hip-portable.md) (amended) |
| D32 | Model size: any model that fits; INT4 v1.0 Must | Accepted (owner direction) | [0025](adr/0025-multi-device-process-model.md) (multi-device seams) |
| D33 | Portable test kit and compatibility matrix | Accepted (owner direction) | [0024](adr/0024-portable-test-kit-and-compatibility-matrix.md) |
| D34 | Project basics and governance from day one | Accepted (owner direction) | - |
| D35 | Design-change process: RFCs, then ADRs | Accepted (owner direction) | [0001](adr/0001-record-architecture-decisions.md) |
| D36 | Workflow: task branches kept, Santhosh merges, CI only when it matters | Accepted (owner direction) | [0021](adr/0021-testing-and-benchmarking-approach.md) |
| D37 | Scope: v0.1 to v0.6 by 2026-12-24 with parallel tracks | Accepted (owner direction); amends D26 | - |
| D38 | Integration branch `dev/dec-2026` for task pull requests | Accepted (owner direction); amends D36 | - |
| D39 | AI assistance disclosed with `Co-Authored-By:` after T19 | Accepted (owner direction); settles OPEN-1 | - |
| D40 | v0.1.0 interface sign-off: minijinja templates (RFC-0001), TOML config and exit codes, T17 server interfaces | Accepted (owner, 2026-12-15) | - |
| D41 | GGUF headers parsed in safe Rust behind the existing Rust static library (RFC-0004) | Accepted (owner, 2026-12-15) | - |
| D46 | Gates pass on their done-checks, not on dates (CP5 missed) | Accepted (owner, 2026-12-22) | - |
| D47 | Mistral-7B on the A4000: FP16 first, INT8 weights as the fallback | Accepted (owner, 2026-12-22) | - |
| D48 | Split-KV decode attention joins v0.2 as ST7 | Accepted (owner, 2026-12-22) | - |
| D49 | v0.2 work runs strictly in task order; ST9 added; ST1 after the Mistral chain | Accepted (owner, 2026-12-22); amends D48 | - |
| D50 | v0.2 choices: seeds for `n` > 1, int8 KV off by default, unknown token ids, pass rules for INT8 and BF16 | Accepted (owner, 2026-12-27) | - |
| OPEN-2 | When to make the repo public | Open; default applies | - |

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
- **Repo:** renamed from `tinyserve` to `ulie` by the owner on 2026-12-07.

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
- **Amendment 2026-12-01 (accepted by Santhosh 2026-12-15, D40):** v0.1.0 reads a **TOML** file through
  CLI11 (no new dependency); YAML may follow. Keys and precedence unchanged. See ADR-0013.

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

---

## Decisions for the build phase (30 Nov 2026)
**Status of D23-D37:** Accepted (owner direction), owner Santhosh, 2026-11-30, unless marked open.
Evidence: [research/improvements.md](research/improvements.md). That note used draft numbers
(its D23-D33); the final numbers here differ:

| improvements.md draft | Recorded as |
|---|---|
| D23 Positioning and name | D24 (the owner keeps "Universal" in the name) |
| D24 Phase 0 closed | D25 |
| D25 Working plan CP0-CP5 | D26 (the owner set a December timeline instead) |
| D26 Oracle rules | D27 |
| D27 Engine loop shape | D28 |
| D28 Graph-ready forward | D29 |
| D29 KV decisions | D30 |
| D30 Warp and lane-mask rules | D31 |
| ADR-0023 Multi-device execution model | ADR-0025 |
| D31 AI-assistance policy | D39 (was OPEN-1) |
| D32 Security at CP1 | Part of D34 (SECURITY.md) |
| D33 Readability budget | Not adopted now; may return as an RFC |

## D23. Generality first (30 Nov 2026)
- **Decision:** ULIE is a general engine. Nothing is tied to one GPU, CPU or OS. Every hardware
  feature (warp size, memory, tensor cores, BF16/FP8/INT8, SIMD level) is detected at run time.
- **Build targets:** NVIDIA sm_75 to sm_120 plus PTX; AMD gfx90a, gfx942, gfx1030, gfx1100,
  gfx1151; CPU AVX2, AVX-512 and NEON with run-time dispatch; Linux, Windows, macOS.
- **Fallback:** each op has an ordered chain of implementations. If a fast path does not support
  the device, ULIE uses the next one and logs it. It never fails for lack of a fast kernel.
- **Performance targets** are a % of each device's measured roofline, not one GPU's numbers. The
  old REF-* configurations become examples.
- **The Kaggle T4** is a cheap development GPU, not the target.
- **Why:** Santhosh will test on the GPUs, CPUs and operating systems he has. The engine must
  run on all of them without per-device code paths in the core.
- **Amends:** D12, D13; ADR-0004, ADR-0007, ADR-0008. Full record: [ADR-0023](adr/0023-generality-first.md).

## D24. Name and positioning (30 Nov 2026)
- **Decision:** keep **ULIE = Universal LLM Inference Engine**. Tagline: "One readable C++ engine
  for LLM serving on NVIDIA, AMD and CPU, with honest numbers."
- **Public naming:** do not use "tinyserve" in public text; it collides with the TinyServe paper
  (ICML 2025). The repo rename is a later owner action.
- **Differs from the research:** improvements.md proposed dropping "Universal" as the lead claim.
  The owner keeps it; D23 and D33 make the claim testable.
- **Confirms:** D8 ([ADR-0002](adr/0002-project-name-ulie.md)).

## D25. Phase 0 closed; doc freeze (30 Nov 2026)
- **Decision:** phase 0 (research, D1-D22, ADR-0001 to 0022, PRD, NFRs, plan, risks, spikes
  S1-S3) is closed.
- **Doc freeze:** docs are restructured by audience ([README.md](../README.md)). Superseded drafts
  move to `docs/design-history/` with a pointer line. Total doc lines go down, not up.
- **New rules** land as short decisions, RFCs or ADR amendments, never as PRD growth. The PRD and
  NFRs stay as detailed reference with small dated amendment notes only.
- **Why:** phase 0 produced far more text than code needs ([improvements §1](research/improvements.md)).

## D26. Schedule and scope for December 2026 (30 Nov 2026)
- **Timeline (fixed):**

| Period | Dates |
|---|---|
| Development | 2026-11-30 (Mon) to 2026-12-17 (Thu), 18 days |
| Buffer | 2026-12-18 to 2026-12-19 |
| Testing on Santhosh's hardware and OS matrix | 2026-12-20 to 2026-12-24, 5 days |
| Release go/no-go for v0.1.0 | 2026-12-24 |

- **v0.1.0 Must (by 2026-12-17):** CMake presets (cpu, cuda, hip; Linux/Windows/macOS) and CI
  (CPU builds and tests on Linux/Windows/macOS x64 and arm64; CUDA and HIP compile-only); core
  (dtypes, tensor view, errors, JSON logs, CLI/config); safetensors reader (mmap, sharded,
  strict); config normaliser and architecture registry for the Llama-layout family (Qwen3,
  Qwen2.5, Llama 3); tokenizer shim and chat template; CPU backend with reference kernels and BLAS
  GEMM, Qwen3-0.6B greedy output exactly matching Hugging Face; device layer with run-time
  capability detection; CUDA backend and the same source built with HIP: own kernels (embedding,
  RMSNorm, RoPE, SiLU-mul, residual add, paged KV write, paged decode attention, simple paged
  prefill, sampler) plus vendor GEMM, with a fallback chain; paged KV block pool, token-budget
  scheduler ported from spike S3, continuous batching, chunked prefill, recompute preemption,
  hash prefix cache; OpenAI `/v1/chat/completions` and `/v1/completions` with SSE, `/v1/models`,
  `/health`, `/ready`, `/metrics`; `ulie doctor` / `selftest` / `bench` with a results JSON;
  golden tests vs HF and kernel-vs-CPU-twin tests.
- **Stretch:** CUDA/HIP graphs for decode, int8 KV, n>1 with copy-on-write, logprobs, Docker
  images (CPU, CUDA, ROCm), Mistral.
- **After December (v0.2+ toward v1.0):** INT4 weight-only (v1.0 Must), GGUF, MoE, FlashInfer
  fast path, own FlashAttention-style prefill, overlap scheduling depth 2, FP8 KV, radix prefix
  index, tensor parallelism and layer split, structured outputs and tools, Anthropic Messages and
  Responses APIs, speculative decoding, Intel/Apple/Vulkan backends.
- **Honest note:** 18 days is very aggressive. The old backlog estimated about 64 weeks for full
  v1. It can work only because AI coding agents write most code against locked golden tests (D27).
- **Slip rule:** cut stretch first, then move chunked prefill and the prefix cache to v0.2.
  Never cut correctness tests.
- **Roadmap:** M1-M5 becomes the long-term roadmap after December. D22's M3/M4 items keep their
  content; their timing follows this entry. Plan: [plan/README.md](plan/README.md).
- **Amended by D37 (30 Nov 2026):** the dates stand, but the stretch list and v0.2 to v0.6 are
  now built in December, and the slip rule is replaced by D37's cut order.

## D27. Test oracles (30 Nov 2026)
- **Locked goldens:** golden fixtures and tolerance tables are changed only by Santhosh
  (CODEOWNERS plus a hook). An agent may propose a change; it never makes one.
- **Tests before code:** tests land in a separate commit before the code they check.
- **CPU gate:** FP32 greedy output exactly equal to HF, plus per-layer activation diffs within
  the tolerance table.
- **GPU gate:** 100% greedy match, except at near-tie steps recorded in the fixture.
- **Invariance tests:** same tokens with batching, request order, chunk size, prefix cache and
  preemption changed.
- **Mutation self-test:** known bugs are injected on purpose; the suite must catch each one.
  Kernel tests also poison buffers (NaN fill), use canaries and shuffle KV pages.
- **Replaces:** ADR-0021's "greedy match on at least 99% of prompts". Full record: the
  2026-11-30 amendment of [ADR-0021](adr/0021-testing-and-benchmarking-approach.md).

## D28. Engine loop shape (30 Nov 2026)
- **Decision:** the loop has a depth knob: 1 now, 2 later (only if an A/B run wins). Output
  placeholders (vLLM style), not SGLang's future map. Per-request state rows are separate from
  batch slots. Block-table updates are staged as diffs. Preemption = finish the request's
  current state and re-add it. One engine thread owns all scheduler and KV state.
- **Why:** retrofitting an async-shaped loop forced a runner rewrite in vLLM; the seam is cheap now.
- **Amends:** the 2026-11-26 amendment of ADR-0017 (D22). Full record: the 2026-11-30 amendment
  of [ADR-0017](adr/0017-token-budget-step-scheduler.md).

## D29. Graph-safe forward (30 Nov 2026)
- **Decision:**
  - Device inputs live at fixed addresses, allocated once at start-up.
  - One `forward(StepInputs&)` serves warm-up, graph capture and normal runs.
  - Host-to-device staging uses a pinned ring of K ≥ 2 slots. A slot is reused only after its
    event has completed.
  - Sampling uses a counter-based Philox RNG keyed by seed, sequence and position, so a token does
    not depend on batch make-up.
- **Why:** graph safety changes every kernel contract if added late. Pinned-buffer races give
  wrong tokens only under load ([improvements §3, item 6](research/improvements.md)).
- **Scope:** the rules apply from the first GPU kernel. CUDA/HIP graphs themselves are stretch (D26).

## D30. KV layout and block hash (30 Nov 2026)
- **Decision:** one engine-wide page table. The byte layout inside a block belongs to the backend.
  The prefix-cache block hash is deterministic and versioned, with a fixed field order.
- **Why:** changing either after kernels or external indexes exist is a rewrite.
- **Amends:** ADR-0016. Full record: its 2026-11-30 amendment
  ([ADR-0016](adr/0016-paged-kv-cache-and-prefix-index.md)).

## D31. Portability code rules (30 Nov 2026)
- **Decision:** warp size is a compile-time constant per target. Lane masks are 64-bit on HIP.
  Vendor calls appear only in `src/backends/`. CI compiles CUDA and HIP for
  every target and reports registers and spills.
- **Why:** ROCm 7 made `warpSize` non-constexpr, and 32-bit masks drop lanes 32-63 on wave64 GPUs.
- **Amends:** ADR-0007 (replaces "warp size read from the device at run time") and the spike S2
  plan. Full record: the 2026-11-30 amendment of
  [ADR-0007](adr/0007-gpu-backend-order-cuda-first-hip-portable.md).

## D32. Model size: any model that fits (30 Nov 2026)
- **Decision:** ULIE runs any supported-architecture model that fits the device's memory
  (weights, KV and workspace). It checks at load time and refuses with a clear message if not.
- **INT4 weight-only** is a v1.0 Must, so 32B and 70B models fit on 24 GB and 48 GB cards. Not in
  v0.1.0 (D26).
- **Multi-device:** seams only in December; nothing built
  ([ADR-0025](adr/0025-multi-device-process-model.md)).

## D33. Portable test kit and compatibility matrix (30 Nov 2026)
- **Decision:** `ulie doctor`, `ulie selftest` and `ulie bench` write one results JSON per
  machine. Santhosh runs them on his machines and fills one compatibility matrix. Each cell says
  "validated by owner", "built only" or "untested".
- **Why:** D23 claims generality; this is how the claim gets checked on real hardware.
- **Full record:** [ADR-0024](adr/0024-portable-test-kit-and-compatibility-matrix.md). Matrix:
  [testing/compatibility-matrix.md](testing/compatibility-matrix.md).

## D34. Project basics and governance from day one (30 Nov 2026)
- **Decision:** before engine code, the repo gets the base that large open-source projects keep:
  README, CONTRIBUTING, CODE_OF_CONDUCT, SECURITY, SUPPORT, GOVERNANCE, MAINTAINERS, CHANGELOG
  (Keep a Changelog), ROADMAP, NOTICE, CITATION, AGENTS.md, code-style config, issue and PR
  templates, a planned source tree and a dated plan.
- **Governance:** one maintainer, Santhosh, who decides ([../GOVERNANCE.md](../GOVERNANCE.md)).
- **Repo:** private for now (see OPEN-2).

## D35. Design-change process: RFCs, then ADRs (30 Nov 2026)
- **Decision:** an RFC in `docs/rfcs/` is needed for anything that changes an interface, adds a
  dependency or changes a recorded decision. Santhosh reviews and decides. The outcome is recorded
  as a Dxx here and, for architecture, as a new ADR or a dated ADR amendment.
- **Why:** proven by Rust RFCs, Kubernetes KEPs and PyTorch RFCs, reduced to one maintainer.
- **Process:** [rfcs/README.md](rfcs/README.md); template [rfcs/0000-template.md](rfcs/0000-template.md).

## D36. Workflow: task branches kept, Santhosh merges, CI only when it matters (30 Nov 2026)
- **Decision:**
  - One branch per task from `main` (`feat/T07-...`, `fix/...`); nobody pushes to `main`.
  - AI agents ask before every commit and push. Santhosh merges every pull request, creates
    every tag, and merged branches are kept, never deleted.
  - Every commit passes the local checks (format, build, tests).
  - CI runs only at checkpoints, on pull requests labelled `run-ci` (build, CI, backends,
    kernels), on release tags, or when Santhosh starts it. It does not run on every push.
  - Commit messages carry `Task:` and `Verified:` lines and `Signed-off-by`. They carry no
    `Introduced-by:` line and no AI attribution line. Where a person is named, it is Santhosh.
- **Why:** private-repo CI minutes are limited (Windows 2x, macOS 10x). Local checks cover the
  normal case. Kept branches record each task.
- **Supersedes:** "CI on every push" wherever it appears in the PRD, nfr.md or ADR-0021.
- **Process:** [developer-guide/workflow.md](developer-guide/workflow.md).

## D37. Scope: v0.1 to v0.6 by 2026-12-24 with parallel tracks (30 Nov 2026)
- **Status:** Accepted (owner direction), owner Santhosh, 2026-11-30.
- **Decision:** everything in v0.2, v0.3, v0.4, v0.5 and v0.6 of the roadmap is pulled into the
  December cycle. The dates do not change: development 2026-11-30 to 2026-12-17, buffer
  2026-12-18..19, testing 2026-12-20..24 on Santhosh's machines, go/no-go 2026-12-24.
- **Parallel tracks**, each task on its own branch ([workflow.md](developer-guide/workflow.md)):

| Track | Content | Starts |
|---|---|---|
| A, core engine (critical path) | v0.1 core, then v0.2 serving items, then v0.4 speed | Day 1 |
| B, models and formats | GGUF, sliding window and Mistral, INT4, MoE | ~Day 4, after the loader and registry |
| C, API | Structured outputs, tool calls, Anthropic Messages, Responses subset, Docker | ~Day 9, after the basic server (T17) |
| D, multi-GPU | Layer split, TP=2 communicator, Kaggle 2x T4 runs | ~Day 12, after the GPU backend |

- **Tags:** Santhosh tags each version in order (v0.1.0, v0.2.0 ... v0.6.0) as soon as its gate
  passes. Contents and gates: [plan/scope.md](plan/scope.md).
- **Hardware:** PC-1 RTX A4000 16 GB (sm_86) is the main development GPU; PC-2 RTX 3050 6 GB
  (sm_86) is the small-memory and fallback card; the laptop does CPU work. The two GPUs are in
  different PCs, so multi-GPU runs on the free Kaggle 2x T4; multi-node is Won't. No AMD card:
  HIP stays compile-only, plus an optional short rented run. Ampere has no FP8 math: FP8 KV is
  built behind capability detection and stays experimental unless a rented Ada or Hopper run
  validates it. Rentals only with Santhosh's approval.
- **RFCs first** ([D35](#d35-design-change-process-rfcs-then-adrs-30-nov-2026)) for FlashInfer,
  Marlin-style kernels, the grammar engine and the multi-GPU communicator.
- **Cut order if behind:** v0.6 extras (Responses, Anthropic) -> v0.5 TP -> v0.4 speed items (own
  FlashAttention-style prefill, radix, overlap) -> v0.3 FP8. Never cut correctness tests or v0.1.
  A feature that misses its gate by 2026-12-17 ships experimental (off by default) or moves to
  v0.7+.
- **Honest note:** this roughly triples December's scope; the risk is very high. Parallel AI
  agents and locked goldens ([D27](#d27-test-oracles-30-nov-2026)) make it possible. Santhosh's
  review time and GPU time (two GPUs, two GPU runs at once) are the bottlenecks.
- **Why:** the owner wants the roadmap through v0.6 inside the December cycle.
- **Amends:** D26 (scope, stretch list and slip rule; the dates stand). Also moves INT4 from "after
  December" to v0.3.0; it stays a v1.0 Must (D32). Plan: [plan/README.md](plan/README.md).

## D38. Integration branch `dev/dec-2026` (4 Dec 2026)
- **Decision:**
  - `dev/dec-2026` is the latest code for the December cycle. Task branches start from it and
    every task pull request targets it.
  - `main` is the stable branch. Santhosh merges `dev/dec-2026` into `main` when a version gate
    passes; release tags come from `main`.
  - Nobody pushes to either branch directly. Everything else in D36 stays.
  - When a branch is pushed, the AI writes a filled-in pull request description (task, what,
    why, real test output, hardware, ticked checklist) for Santhosh to paste.
- **Why:** `main` stays stable while many task branches land quickly during December.
- **Amends:** D36 ("one branch per task from `main`").
- **Process:** [developer-guide/workflow.md](developer-guide/workflow.md).

## D39. AI assistance is disclosed in commits (4 Dec 2026)
- **Decision:** commits after T19 (T20 on, plus T14, T15 and T18 when they are committed) end with
  a `Co-Authored-By:` line for the AI assistant, followed by Santhosh's `Signed-off-by:`. He stays
  the accountable author. Commits up to T19 keep their history unchanged.
- **Why:** 2026 norms in public projects expect AI help to be disclosed, with a human accountable
  for every change.
- **Settles:** OPEN-1. **Amends:** D36 ("no AI attribution line").

## D40. v0.1.0 interface sign-off (15 Dec 2026)
- **Decision:** Santhosh accepts, as shipped in v0.1.0:
  - RFC-0001: chat templates rendered by minijinja inside the Rust tokenizer shim (#5).
  - TOML config file through CLI11 (amends D18 / ADR-0013; YAML may follow), the `cpu-simd` and
    `force-impl` testing keys, exit code 4 for a model that fails to load, and exit code 3 when no
    device is usable (#6).
  - The T17 server interfaces: `EngineChannel`, the scheduler seam (`Executor`, `StepPlan`) and the
    server config keys as built, including the name `max-queue` (#7).
- **Why:** v0.1.0 ships with these; changing them later goes through D35 like any interface change.

## D41. GGUF reader in safe Rust (15 Dec 2026)
- **Decision:** the GGUF header parse (`parse_gguf`) moves to a safe-Rust crate
  (`src/loader/gguf/rust/`, `#![forbid(unsafe_code)]`, std only), linked through the existing Rust
  static library and its C ABI. mmap, `GgufFile`, dequant and kernels stay C++. `ULIE_GGUF_RUST`
  selects the parser until the default flips; the C++ parser goes one release later
  ([RFC-0004](rfcs/0004-gguf-reader-in-safe-rust.md), issue #92).
- **Why:** a GGUF file is hostile input; in safe Rust an unchecked count or length is an error, not
  memory corruption.
- **Amends:** ADR-0006 (Rust now also for file parsers, still one static library) and ADR-0020
  (hostile-file parsers move to safe Rust where a C++-free seam exists).

## D46. Gates pass on their done-checks, not on dates (22 Dec 2026)
`2026-12-22 · Decided by: Santhosh · Proposed by: the AI assistant`
- **Question:** CP5 (feature freeze, 2026-12-17) was missed: the v0.2-v0.6 gates had not passed.
  Scope.md §5 gave two ways out: ship unfinished features as experimental, or move them to v0.7.
- **Decision:** neither cut. The v0.2-v0.6 scope stays as written, and the fixed dates are dropped.
  Each version's gate passes when its done-checks pass, and the versions are still tagged in order
  (v0.2.0, then v0.3.0, ...). Work order: v0.2 first; v0.3 loader work may run beside it. The
  experimental rule (scope.md §5) now applies per feature at its own gate, not on a calendar day.
- **Why:** the dates were set before the first GPU numbers. The 2026-12-21 serving comparison showed
  that the gaps that matter (16-bit weights, attention on long contexts, per-step overhead) need
  real work and measurement; cutting scope to meet a passed date would ship less without saving time.
- **Plan pages changed:** scope.md (§2 dates, §5 experimental rule), status.md (CP5 row, version
  targets).
- **Note:** D42-D45 are recorded on the open docs branch of PR #159; this entry follows them in number.

## D47. Mistral-7B on the A4000: FP16 first, INT8 weights as the fallback (22 Dec 2026)
`2026-12-22 · Decided by: Santhosh · Proposed by: the AI assistant`
- **Question:** the v0.2 gate needs Mistral-7B greedy output equal to HF on the A4000 16 GB (T39).
  In FP32 the weights are about 29 GB. FP16 is about 14.5 GB on a card with 15.35 GB usable, which
  leaves almost no room for the KV cache. INT4 (T49) is a v0.3 item.
- **Decision:** T39 tries FP16 weights first (after #59), with the context limit that fits measured
  and stated in the results JSON, on an otherwise idle GPU. If FP16 does not load and run cleanly,
  T39 uses INT8 weight-only (#50, about 7.3 GB) instead, which brings #50 into v0.2. T39 no longer
  waits for INT4.
- **Why:** FP16 needs no new quantisation code; INT8 weight-only is a smaller step than the INT4
  path and keeps v0.2 independent of v0.3.
- **Plan pages changed:** scope.md (v0.2 gate), tasks.md (T39 done-check).

## D48. Split-KV decode attention joins v0.2 as ST7 (22 Dec 2026)
`2026-12-22 · Decided by: Santhosh · Proposed by: the AI assistant`
- **Question:** the 2026-12-21 serving comparison showed one-user decode on Qwen2.5-3B dropping from
  20.0 to 9.7 tokens/s as the context grows from ~103 to ~3,421 tokens, while the other engine stays
  near 24. At ~3,421 tokens a step reads only about 2% more bytes, so the decode attention kernel is
  short of parallel work (one block per KV head, few heads), not of bandwidth. Fix it now or later?
- **Decision:** add **ST7, split-KV decode attention** (#65) to v0.2: the context is cut into chunks,
  each chunk computes a partial softmax result in its own block, and a merge step combines them
  exactly. Order of work: #59 (16-bit weights), then ST7, then #130 and ST1, then the Mistral chain.
- **Why:** the v0.2 gate runs Mistral-7B at long contexts; 16-bit weights make attention a larger
  share of each step; T40 and ST2 are measured on step times, so the kernel should be fixed first.
  The change is one kernel and a merge step, checked against the existing CPU twin.
- **Plan pages changed:** scope.md (v0.2 Must list), tasks.md (ST7, T69 dependencies), status.md (ST7).

## D49. v0.2 work runs strictly in task order (22 Dec 2026)
`2026-12-22 · Decided by: Santhosh · Proposed by: the AI assistant`
- **Question:** ST8 (16-bit weights) and ST7 (split-KV) were merged on 2026-12-22. D48 set the next
  steps as #130 and ST1, then the Mistral chain. ST8 also left the loader widening every weight to
  FP32 on the host (#169), which Mistral-7B (T39) cannot afford. In what order does the rest of
  v0.2 run?
- **Decision:** v0.2 is worked in task order, one branch per task, merged in this order: ST8, ST7
  (done), T37, ST6, T38, ST9, T39, ST1, ST3, ST2, ST4, T40, ST5, then the gate T69. **ST9** is a new
  task: load 16-bit GPU weights without an FP32 host copy (#169). ST1 (decode graphs) moves after
  the Mistral chain. The device-selection fix of #130 is part of ST1 and ships with it.
- **Why:** a fixed order with one branch per task is easy to track. The Mistral chain (T37, ST6, T38,
  T39) is the part of the v0.2 gate that is furthest from done; ST9 comes just before T39 because a
  7B model needs 16-bit weights without the FP32 host copy.
- **Amends:** D48 (order of work).
- **Plan pages changed:** tasks.md (ST9 row, v0.2 table in this order, T39 and T69 dependencies),
  status.md (ST7, ST8 done; ST9 row; ST1 in progress; v0.2 version row; daily log).

## D50. Choices for the v0.2 gate (27 Dec 2026)
`2026-12-27 · Decided by: Santhosh · Proposed by: the AI assistant`
- **Question:** the v0.2 pull requests left five points open for the owner. What does v0.2.0 ship?
- **Decision:**
  1. With `n` > 1, answer `i` uses `seed + i`, so it equals a single request with that seed
     ([RFC-0005](rfcs/0005-choices-as-sequences.md)).
  2. The int8 KV cache ships switched off by default (#70).
  3. A sampled token id that the tokenizer does not have adds no text and does not fail the request (#178).
  4. T39 with INT8 weights passes only if every token that differs from Hugging Face was a close call.
     The numbers are published either way.
  5. The one BF16 near-tie in the feature on/off check (gap 0.0084 nats) is accepted in the gate.
- **Why:** each choice keeps the default output exact, or says in numbers where it is not. No sampled
  token changes because of points 1 to 3.
- **Also:** the final v0.2 code is tested and measured on both the RTX A4000 and the RTX 3050.
- **Plan pages changed:** status.md.

## OPEN-2. When to make the repo public (open; default applies)
- **Default:** private.
- **Recommendation:** make it public after the first working token, with the D34 files already in
  place. Public repos also get free CI minutes and security tooling.
