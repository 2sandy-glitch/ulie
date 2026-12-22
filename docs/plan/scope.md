# Scope of v0.1.0 to v0.6.0 (December 2026)

**Owner:** Santhosh · **Status:** accepted · **Last updated:** 2026-11-30 · **Applies to:** v0.1.0-v0.6.0 (December 2026)

This page is the only list of what the December releases contain. Decision [D26](../decisions.md) set the dates and v0.1.0; decision [D37](../decisions.md) pulled v0.2 to v0.6 into the same cycle. Other pages link here and do not repeat the lists.

**Mission:** a from-scratch LLM inference engine that brings server-grade serving (many users at
once, like vLLM and SGLang) to any machine (one binary on NVIDIA, AMD or CPU, like llama.cpp and
Ollama), and gets faster with each release.

## 1. The cycle in one paragraph

v0.1.0 is the first release of ULIE: one C++20 binary that loads a Llama-layout model from safetensors and serves it through an OpenAI-compatible API on CPU, NVIDIA (CUDA) and AMD (the same source built with HIP), with a paged KV cache, continuous batching, a hash prefix cache, run-time hardware detection with fallbacks, and a portable test kit. In the same 18 development days, v0.2 to v0.6 add serving basics, big models on small cards (INT4, GGUF), speed work, MoE and multi-GPU, and more APIs. The work runs as four parallel tracks ([timeline.md](timeline.md#4-tracks-view)). Santhosh tags each version in order as soon as its gate passes. Correctness is proven against Hugging Face (and llama.cpp for GGUF); speed is reported as a % of each device's measured roofline.

## 2. Dates

> **Since [D46](../decisions.md) (2026-12-22):** these dates are history. CP5 was missed; the gates now pass
> when their done-checks pass, versions are still tagged in order, and the scope below is unchanged.

| Phase | From | To | Days |
|---|---|---|---|
| Development | 2026-11-30 (Mon) | 2026-12-17 (Thu) | 18 |
| Buffer (fixes and docs only) | 2026-12-18 (Fri) | 2026-12-19 (Sat) | 2 |
| Testing on Santhosh's machines | 2026-12-20 (Sun) | 2026-12-24 (Thu) | 5 |
| Go/no-go | 2026-12-24 (Thu) | | |

Day by day and by track: [timeline.md](timeline.md).

## 3. Hardware

| Machine | Hardware | Role |
|---|---|---|
| PC-1 | NVIDIA RTX A4000 16 GB (Ampere, sm_86) | Main development GPU. All single-GPU gates run here |
| PC-2 | NVIDIA RTX 3050 6 GB (Ampere, sm_86) | Small-memory and fallback tests |
| Laptop | No GPU, 6-core CPU, ~14 GB RAM | CPU work |
| Kaggle 2x T4 (free) | Two NVIDIA T4 (Turing, sm_75) | Multi-GPU tests: layer split and TP=2. FP16 only (no BF16 on sm_75) |
| CI | CPU runners on Linux, Windows, macOS | CPU tests; CUDA and HIP compile-only |
| Optional rental (Santhosh approves first) | A 48 GB card for a few hours | 70B INT4 proof. If it is an Ada or Hopper card, the same session validates FP8 KV |
| Optional rental (Santhosh approves first) | One AMD card | One HIP validation run before release |

Rules that follow from this hardware:

| Rule | Detail |
|---|---|
| Two GPUs, two PCs | Multi-GPU runs on Kaggle 2x T4. Multi-node across the two PCs is **Won't** |
| No AMD card | HIP stays compile-only in CI, plus the optional rented run |
| Ampere has BF16 and INT8, no FP8 math | FP8 KV is built behind capability detection, compile-tested, and marked experimental unless a rented Ada or Hopper run validates it |
| GPU time is scarce | Two GPUs mean at most two GPU runs at once. CPU-twin tests run first on the laptop |
| Nothing tied to one GPU | The A4000 is the development GPU, not the target ([D23](../decisions.md)) |

Build targets (compile in CI; run on Santhosh's machines from 2026-12-20):

| Family | Targets |
|---|---|
| NVIDIA | sm_75 to sm_120, plus PTX for newer GPUs |
| AMD | gfx90a, gfx942, gfx1030, gfx1100, gfx1151 |
| CPU | x86-64 with AVX2 and AVX-512, Arm64 with NEON; picked at run time, scalar fallback |
| OS | Linux, Windows, macOS |

## 4. Versions

Each version has its Must list and a gate. A gate is a set of tests that must pass before Santhosh tags the version. Versions are tagged in order: v0.1.0, then v0.2.0, and so on. Tasks: [tasks.md](tasks.md).

### v0.1.0 first release (Track A)

| # | Area | Must have | Module |
|---|---|---|---|
| 1 | Build | CMake presets `cpu`, `cuda`, `hip` on Linux, Windows and macOS | `cmake/` |
| 2 | CI | CPU builds and tests on Linux, Windows and macOS, x64 and arm64. CUDA and HIP compile-only jobs | `.github/` |
| 3 | Core | dtypes, tensor view, errors, JSON logs, CLI and config | `src/core` |
| 4 | Loader | safetensors reader: mmap, sharded checkpoints, strict checks | `src/loader` |
| 5 | Models | config normaliser and architecture registry for the Llama-layout family: Qwen3, Qwen2.5, Llama 3 | `src/models` |
| 6 | Tokenizer | HF tokenizers through the Rust C shim; chat template | `src/tokenizer` |
| 7 | CPU backend | reference kernels and BLAS GEMM. Qwen3-0.6B greedy output exactly matches Hugging Face | `src/backends/cpu`, `src/ops` |
| 8 | Device layer | run-time capability detection (warp size, memory, tensor cores, BF16/FP8/INT8, SIMD level) | `src/backends`, `src/ops` |
| 9 | GPU backends | CUDA backend, and the same source built with HIP. Own kernels: embedding, RMSNorm, RoPE, SiLU-mul, residual add, paged KV write, paged decode attention, simple paged prefill, sampler. Vendor GEMM (cuBLAS, hipBLAS). Fallback chain | `src/backends/cuda`, `src/backends/hip`, `src/backends/cuda/kernels` |
| 10 | Serving core | paged KV block pool; token-budget scheduler ported from spike S3; continuous batching; chunked prefill; recompute preemption; hash prefix cache | `src/kv_cache`, `src/scheduler`, `src/engine` |
| 11 | API | `/v1/chat/completions` and `/v1/completions` with SSE, `/v1/models`, `/health`, `/ready`, `/metrics` | `src/server`, `src/observability` |
| 12 | Test kit | `ulie doctor`, `ulie selftest`, `ulie bench`, each writing a results JSON | `src/testkit` |
| 13 | Tests | golden tests against HF; kernel-vs-CPU-twin tests | `tests/` |

**Gate:** every v0.1 Must done-check passes on CPU (laptop and CI) and on the A4000. Tag target: day 12-13 (2026-12-11..12).

### v0.2.0 serving basics (Tracks A, B, C)

| Must have | Track |
|---|---|
| CUDA and HIP graphs for decode | A |
| Split-KV decode attention for long contexts ([D48](../decisions.md)) | A |
| int8 KV cache | A |
| `n` > 1 with copy-on-write | A |
| logprobs (chat and completions formats) | A |
| Admission control | A |
| Mistral, with sliding-window attention | B |
| Docker images: CPU, CUDA, ROCm | C |

**Gate:** invariance tests pass with each feature on and off; Mistral-7B greedy output matches HF on the A4000 (FP16 with a stated context, else INT8 weight-only, [D47](../decisions.md)).

### v0.3.0 big models on small cards (Tracks B, A)

| Must have | Track |
|---|---|
| INT4 weight-only: GPTQ and AWQ loader, own dequant GEMV, Marlin-style GEMM | B |
| GGUF reader: F32, F16, BF16, Q8_0, Q4_K, Q5_K, Q6_K; strict checks; fuzz target | B |
| FP8 KV cache (experimental on Ampere) | A |

**Gate:** Qwen3-14B INT4 runs on the A4000 16 GB; a 4B-8B INT4 model runs on the 3050 6 GB with a stated context limit (exact model chosen by measured fit); a quality report (KL divergence and perplexity) against FP16; GGUF Q4_K_M output matches llama.cpp.

### v0.4.0 speed (Track A)

| Must have | Track |
|---|---|
| FlashInfer fast path where it builds (sm_86 is supported) | A |
| Own FlashAttention-style prefill | A |
| Overlap scheduling at depth 2 | A |
| Radix prefix index | A |

Each item is on by default only if an interleaved A/B on the A4000 shows it wins. Otherwise it ships off and the result is documented.

**Gate:** before/after tables for each item in the results JSON, misses included.

### v0.5.0 more models and GPUs (Tracks B, D)

| Must have | Track |
|---|---|
| MoE: naive expert path and one grouped GEMM | B |
| MoE real-weight proof with a small MoE that fits 16 GB in INT4, for example OLMoE-1B-7B or Qwen1.5-MoE-A2.7B. Qwen3-30B-A3B only with CPU-expert offload or a rental | B |
| Layer split across GPUs | D |
| Tensor parallelism TP=2 (NCCL; RCCL compile-only) | D |

**Gate:** MoE golden test passes; TP=2 and layer-split golden tests pass on Kaggle 2x T4.

### v0.6.0 API breadth (Track C)

| Must have | Track |
|---|---|
| Structured outputs (JSON schema) | C |
| One tool-call family (Qwen/Hermes style) | C |
| Anthropic Messages API | C |
| Responses API subset | C |

**Gate:** each passes its official SDK test against the CPU server and the GPU server.

### New third-party code

FlashInfer, Marlin-style kernels and the grammar engine (XGrammar or an equivalent) each need a short RFC before any code ([D35](../decisions.md)). The NCCL/RCCL communicator for TP=2 is a new dependency and gets one too. Each RFC is its own task in [tasks.md](tasks.md).

## 5. Experimental rule

A feature that cannot pass its gate when the rest of its version is ready does one of two things ([D46](../decisions.md); the old trigger was 2026-12-17):

1. It ships marked **experimental**, off by default, with the reason in the release notes.
2. Or it moves to v0.7 or later ([roadmap.md](roadmap.md)).

FP8 KV is experimental from the start on Ampere. It stays experimental unless a rented Ada or Hopper run validates it.

## 6. Not a goal in December

- Published comparison numbers against other engines. Reports give roofline % per device; A/B tables compare ULIE with itself.
- Fixed speed targets for one GPU. The old REF-* configurations are examples, not gates.
- Multi-node runs across machines.
- Python at run time. Python is used only by developer tools that make the goldens.

## 7. Honest risk, cut order and the slip rule

This plan roughly triples December's scope. The risk is very high. The old backlog estimated about 64 weeks for the full v1.0 ([design-history/backlog.md](../design-history/backlog.md)). It can work only because parallel AI coding agents write most of the code against golden tests that are locked before the code is written ([D27](../decisions.md)). The bottlenecks are Santhosh's review time and GPU time: two GPUs allow two GPU runs at once.

**Cut order.** When the plan slips, cut in this order:

1. v0.6 extras: Responses API subset, then Anthropic Messages API.
2. v0.5 tensor parallelism (TP=2).
3. v0.4 speed items: own FlashAttention-style prefill, radix prefix index, overlap scheduling.
4. v0.3 FP8 KV.

**Never cut:** correctness tests (goldens, CPU-twin grids, invariance tests) or anything in v0.1.0.

A checkpoint or version gate more than one day late triggers the next cut. A cut item moves to v0.7 or later, or ships experimental under §5. Every cut is written in [status.md](status.md) with its date and reason. The go/no-go date does not move; scope does.
