# ULIE: Universal LLM Inference Engine

**One readable C++ engine for LLM serving on NVIDIA, AMD and CPU, with honest numbers.**

**Owner:** Santhosh · **Status:** accepted · **Last updated:** 2026-12-14 · **Applies to:** v0.1.0-v0.6.0 (December 2026)

![ULIE architecture v2](docs/images/ulie-architecture-v2.svg)

## Mission

**Mission:** a from-scratch LLM inference engine that brings server-grade serving (many users at
once, like vLLM and SGLang) to any machine (one binary on NVIDIA, AMD or CPU, like llama.cpp and
Ollama), and gets faster with each release.

## What it is

ULIE is an LLM inference engine written from scratch in C++20. It ships as one binary with no
Python at run time.

- Own GPU kernels, written once in CUDA C++ and compiled for AMD with HIP. A CPU path everywhere.
- Paged KV cache, continuous batching with a token-budget scheduler, and prefix caching.
- OpenAI-compatible HTTP API with streaming (SSE).
- Vendor GEMM (cuBLAS, hipBLAS, BLAS). Hugging Face tokenizers through a small Rust C shim.
- General by design: every hardware feature is detected at run time. If a fast path does not
  support a device, ULIE falls back to the next implementation and logs it. It never crashes for
  lack of a fast kernel ([D23](docs/decisions.md), [ADR-0023](docs/adr/0023-generality-first.md)).
- Correctness is checked against Hugging Face. Speed is reported as a % of each device's measured
  roofline, not as one GPU's numbers.

## Status

| Phase | Dates | State |
|---|---|---|
| Phase 0: research, decisions, PRD | From 2026-11-23 | Done; closed 2026-11-30 ([D25](docs/decisions.md)) |
| Project base: docs, governance, process, source tree plan | 2026-11-30 | Done |
| v0.1.0 | 2026-12-15 | Released ([notes](docs/releases/v0.1.0.md), [results](results/v0.1.0/README.md)) |
| v0.2.0 | When its gate passes | Features built; gate runs open ([#187](https://github.com/2sandy-glitch/ulie/issues/187), [draft notes](docs/releases/v0.2.0.md)) |
| v0.3.0 | When its gate passes | Started: GGUF and INT4 weights |
| v0.4.0 to v0.6.0 | In order, as their gates pass | Planned |

The first plan had fixed dates in December. Since 2026-12-22 a version is ready when its checks pass,
not on a date ([D46](docs/decisions.md)).

Daily progress: [docs/plan/status.md](docs/plan/status.md). Dated plan: [docs/plan/timeline.md](docs/plan/timeline.md).

## Hardware targets

| Family | Build targets |
|---|---|
| NVIDIA | sm_75 to sm_120, plus PTX |
| AMD | gfx90a, gfx942, gfx1030, gfx1100, gfx1151 |
| CPU | x86-64 AVX2 and AVX-512, Arm64 NEON, chosen at run time; scalar fallback |
| OS | Linux, Windows, macOS |

Every cell starts as "untested". The owner fills it from `ulie doctor`, `ulie selftest` and
`ulie bench` results: [compatibility matrix](docs/testing/compatibility-matrix.md). Development
GPUs are an RTX A4000 16 GB (main) and an RTX 3050 6 GB; multi-GPU tests run on Kaggle 2x T4. None
of them is the target.

## December releases in short

Full lists and gates: [docs/plan/scope.md](docs/plan/scope.md) ([D37](docs/decisions.md)).

| Version | Must | Gate |
|---|---|---|
| v0.1.0 | CMake and CI on three OSes; core; safetensors loader; Llama-layout models (Qwen3, Qwen2.5, Llama 3); tokenizer; CPU backend; run-time device detection; CUDA and HIP backends with own kernels and a fallback chain; paged KV, continuous batching, chunked prefill, preemption, prefix cache; OpenAI API with SSE; test kit | All Must done-checks on CPU and the A4000 |
| v0.2.0 | Decode graphs, int8 KV, `n` > 1, logprobs, admission control, Mistral, Docker images | Invariance on/off; Mistral-7B matches HF |
| v0.3.0 | INT4 weight-only, GGUF reader, FP8 KV (experimental) | Qwen3-14B INT4 on 16 GB; 4B-8B INT4 on 6 GB; quality report; GGUF matches llama.cpp |
| v0.4.0 | FlashInfer, own FlashAttention-style prefill, overlap scheduling, radix index | Before/after A/B tables |
| v0.5.0 | MoE, layer split, TP=2 | MoE golden; TP=2 and layer split on 2x T4 |
| v0.6.0 | Structured outputs, tool calls, Anthropic Messages, Responses subset | Official SDK tests on CPU and GPU |

This roughly triples the earlier December scope; the risk is very high. Cut order if behind: v0.6
extras, then v0.5 TP, then v0.4 speed items, then v0.3 FP8. v0.1.0 and correctness tests are never
cut; a late feature ships experimental (off by default) or moves to v0.7+. After December:
[docs/plan/roadmap.md](docs/plan/roadmap.md).

## Documentation

Start at the [documentation home](docs/README.md).

| Audience | Where |
|---|---|
| New readers | [Getting started](docs/getting-started/overview.md): how it works in plain words |
| Users | [User guide](docs/user-guide/README.md): running, configuration, API, models, hardware |
| Contributors | [Developer guide](docs/developer-guide/README.md): building, coding standards, testing, test kit |
| Design | [Architecture v2](docs/design/README.md) and one page per module |
| Plan | [docs/plan/](docs/plan/README.md): timeline, scope, tasks, status, roadmap |
| Decisions | [decisions.md](docs/decisions.md) (D1-D37), [ADRs](docs/adr/README.md), [RFCs](docs/rfcs/README.md) |
| Reference | [PRD](docs/prd/README.md), [NFRs](docs/nfr.md), [risks](docs/risks.md), [research](docs/research/README.md), [spikes](docs/spikes/README.md), [design history](docs/design-history/README.md) |

## Contributing and project policies

- [CONTRIBUTING.md](CONTRIBUTING.md): how to propose a change; tests first; one change per PR.
- [AGENTS.md](AGENTS.md): rules for AI coding agents.
- [GOVERNANCE.md](GOVERNANCE.md) and [MAINTAINERS.md](MAINTAINERS.md): who decides and how.
- [SECURITY.md](SECURITY.md): how to report a vulnerability.
- [CODE_OF_CONDUCT.md](CODE_OF_CONDUCT.md), [SUPPORT.md](SUPPORT.md), [CHANGELOG.md](CHANGELOG.md), [ROADMAP.md](ROADMAP.md).

Design changes go through an [RFC](docs/rfcs/README.md) first ([D35](docs/decisions.md)).

## Built with

C++20, CMake, CUDA, ROCm/HIP, cuBLAS/hipBLAS, BLAS, cpp-httplib, nlohmann/json, GoogleTest.
Python only in `tools/`, for reference outputs and charts. Third-party policy:
[third_party/README.md](third_party/README.md).

## Credits

Ideas from the vLLM (PagedAttention), Orca, FlashAttention, SGLang, Sarathi-Serve and KIVI papers;
llama.cpp's CUDA/HIP backend; Karpathy's llm.c; nano-vllm. Each write-up credits what it builds on.
See also [NOTICE](NOTICE).

## Maintainer and licence

Maintained by Santhosh. Licensed under Apache-2.0: [LICENSE](LICENSE).
