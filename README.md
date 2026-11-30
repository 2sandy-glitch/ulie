# ULIE: Universal LLM Inference Engine

**One readable C++ engine for LLM serving on NVIDIA, AMD and CPU, with honest numbers.**

**Owner:** Santhosh · **Status:** accepted · **Last updated:** 2026-11-30 · **Applies to:** v0.1.0 (December 2026)

![ULIE architecture v2](docs/images/ulie-architecture-v2.svg)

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
| Development | 2026-11-30 (Mon) to 2026-12-17 (Thu), 18 days | In progress; no engine code yet |
| Buffer | 2026-12-18 to 2026-12-19 | Planned |
| Testing on the owner's hardware and OS matrix | 2026-12-20 to 2026-12-24 | Planned |
| v0.1.0 go/no-go | 2026-12-24 | Planned |

Daily progress: [docs/plan/status.md](docs/plan/status.md). Dated plan: [docs/plan/timeline.md](docs/plan/timeline.md).

## Hardware targets

| Family | Build targets |
|---|---|
| NVIDIA | sm_75 to sm_120, plus PTX |
| AMD | gfx90a, gfx942, gfx1030, gfx1100, gfx1151 |
| CPU | x86-64 AVX2 and AVX-512, Arm64 NEON, chosen at run time; scalar fallback |
| OS | Linux, Windows, macOS |

Every cell starts as "untested". The owner fills it from `ulie doctor`, `ulie selftest` and
`ulie bench` results: [compatibility matrix](docs/testing/compatibility-matrix.md). The Kaggle T4
is only the cheap development GPU.

## v0.1.0 in short

Full list: [docs/plan/scope.md](docs/plan/scope.md).

- **Must (by 2026-12-17):** CMake presets and CI on three OSes; core; safetensors loader;
  Llama-layout models (Qwen3, Qwen2.5, Llama 3); tokenizer and chat template; CPU backend with
  Qwen3-0.6B greedy output exactly matching Hugging Face; run-time device detection; CUDA and HIP
  backends with own kernels and a fallback chain; paged KV, continuous batching, chunked prefill,
  preemption and prefix cache; OpenAI API with SSE plus health, ready and metrics; the test kit;
  golden and kernel-vs-CPU-twin tests.
- **Stretch:** CUDA/HIP graphs for decode, int8 KV, n>1 with copy-on-write, logprobs, Docker
  images, Mistral.
- **After December:** INT4 weight-only (a v1.0 Must), GGUF, MoE, faster attention, FP8 KV,
  multi-GPU and more: [docs/plan/roadmap.md](docs/plan/roadmap.md).

18 days is aggressive. Slip rule: cut stretch first, then move chunked prefill and prefix cache to
v0.2. Correctness tests are never cut.

## Documentation

Start at the [documentation home](docs/README.md).

| Audience | Where |
|---|---|
| New readers | [Getting started](docs/getting-started/overview.md): how it works in plain words |
| Users | [User guide](docs/user-guide/README.md): running, configuration, API, models, hardware |
| Contributors | [Developer guide](docs/developer-guide/README.md): building, coding standards, testing, test kit |
| Design | [Architecture v2](docs/design/README.md) and one page per module |
| Plan | [docs/plan/](docs/plan/README.md): timeline, scope, tasks, status, roadmap |
| Decisions | [decisions.md](docs/decisions.md) (D1-D35), [ADRs](docs/adr/README.md), [RFCs](docs/rfcs/README.md) |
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
