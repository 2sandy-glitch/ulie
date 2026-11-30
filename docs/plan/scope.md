# Scope of v0.1.0

**Owner:** Santhosh · **Status:** accepted · **Last updated:** 2026-11-30 · **Applies to:** v0.1.0 (December 2026)

This page is the only list of what v0.1.0 contains. Decision [D26](../decisions.md) fixes it. Other pages link here and do not repeat the lists.

## 1. Release in one paragraph

v0.1.0 is the first release of ULIE. It is one C++20 binary that loads a Llama-layout model from safetensors and serves it through an OpenAI-compatible API, on CPU, on NVIDIA GPUs (CUDA) and on AMD GPUs (the same source built with HIP). It uses a paged KV cache, a token-budget scheduler with continuous batching, and a hash prefix cache. It detects every hardware feature at run time and falls back to a slower path, with a log line, when a fast path does not support the device. It ships a portable test kit so Santhosh can validate any machine. Correctness is proven against Hugging Face; speed is reported as a % of each device's measured roofline.

## 2. Dates

| Phase | From | To | Days |
|---|---|---|---|
| Development | 2026-11-30 (Mon) | 2026-12-17 (Thu) | 18 |
| Buffer (fixes and docs only) | 2026-12-18 (Fri) | 2026-12-19 (Sat) | 2 |
| Testing on Santhosh's machines | 2026-12-20 (Sun) | 2026-12-24 (Thu) | 5 |
| Release go/no-go | 2026-12-24 (Thu) | | |

Day by day: [timeline.md](timeline.md).

## 3. Must, by 2026-12-17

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

Build targets (compile in CI; run on Santhosh's machines from 2026-12-20):

| Family | Targets |
|---|---|
| NVIDIA | sm_75 to sm_120, plus PTX for newer GPUs |
| AMD | gfx90a, gfx942, gfx1030, gfx1100, gfx1151 |
| CPU | x86-64 with AVX2 and AVX-512, Arm64 with NEON; picked at run time, scalar fallback |
| OS | Linux, Windows, macOS |

The Kaggle T4 is only the cheap development GPU. Nothing is tied to it ([D23](../decisions.md)).

## 4. Stretch (only if the Must list is done early)

| Item | Note |
|---|---|
| CUDA graphs and HIP graphs for decode | Needs the graph-safe forward from [D29](../decisions.md) |
| int8 KV cache | Needs a quality gate before it is on by default |
| `n` > 1 with copy-on-write | Pool keeps ref counts from day one, so the seam exists |
| logprobs | Chat and completions formats |
| Docker images | CPU, CUDA, ROCm |
| Mistral | Through the Llama-layout builder |

## 5. After December (v0.2 and later, toward v1.0)

INT4 weight-only (a v1.0 Must: 32B and 70B INT4 on 24 GB and 48 GB cards), GGUF, MoE, FlashInfer fast path, own FlashAttention-style prefill, overlap scheduling at depth 2, FP8 KV, radix prefix index, tensor parallelism and layer split, structured outputs and tools, Anthropic Messages and Responses APIs, speculative decoding, Intel, Apple and Vulkan backends. Order and grouping: [roadmap.md](roadmap.md).

## 6. Not a goal of v0.1.0

- Published comparison numbers against other engines. v0.1.0 reports roofline % per device only.
- Fixed speed targets for one GPU. The old REF-* configurations are examples, not gates.
- Python at run time. Python is used only by developer tools that make the HF goldens.

## 7. Honest risk and the slip rule

18 days is very aggressive. The old backlog estimated about 64 weeks for the full v1.0 ([design-history/backlog.md](../design-history/backlog.md)). This plan works only because AI coding agents write most of the code against golden tests that are locked before the code is written ([D27](../decisions.md)).

**Slip rule.** When the plan slips:

1. Cut stretch items first.
2. Then move chunked prefill and the prefix cache to v0.2.
3. Never cut correctness tests (goldens, CPU-twin grids, invariance tests).

Every cut is written in [status.md](status.md) with its date and reason.
