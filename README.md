# ULIE: Universal LLM Inference Engine

**An LLM inference engine written from scratch in C++20: one binary that serves models on NVIDIA,
AMD and CPU, with honest numbers.**

[![Release](https://img.shields.io/badge/release-v0.1.0-F5A524)](https://github.com/2sandy-glitch/ulie/releases/tag/v0.1.0)
[![Licence](https://img.shields.io/badge/licence-Apache--2.0-blue)](LICENSE)
![C++20](https://img.shields.io/badge/C%2B%2B-20-00599C)
![Backends](https://img.shields.io/badge/backends-CUDA%20%7C%20HIP%20%7C%20CPU-2DD4BF)

**Owner:** Santhosh · **Status:** accepted · **Last updated:** 2026-12-21 · **Applies to:** v0.1.0-v0.6.0 (December 2026)

![How a request flows through ULIE, layer by layer](docs/images/ulie-request-flow.gif)

## What it is

ULIE takes a Hugging Face model, serves it through an OpenAI-compatible API, and streams the answer
token by token. Point any OpenAI client at it and it works. There is no PyTorch and no Python at run
time: the server, scheduler, memory manager and GPU kernels are all ULIE's own C++.

**Mission:** server-grade serving (many users at once, like vLLM and SGLang) on any machine (one
binary on NVIDIA, AMD or CPU, like llama.cpp and Ollama), getting faster with each release.

## Highlights

| Area | What ULIE does |
|---|---|
| API | OpenAI-compatible `/v1/chat/completions` and `/v1/completions`, streaming over SSE; `/v1/models`, `/health`, `/ready`, Prometheus `/metrics`; API keys, input limits and a bounded queue that answers "busy, retry later" (503 + `Retry-After`) instead of falling over |
| Scheduling | Continuous batching: every step makes one token for each running request, and new requests join at the next step. Long prompts are split into chunks (chunked prefill); recompute preemption under memory pressure |
| Memory | Paged KV cache: each conversation lives in small blocks, nothing is reserved up front, and requests that share a prompt prefix share its blocks (prefix cache, copy-on-write) |
| Models | Qwen3, Qwen2.5 and Llama 3 from safetensors, with the Hugging Face tokenizer (through a small Rust C shim) and each model's chat template |
| Kernels | Own CUDA kernels (RMSNorm, RoPE, SiLU-mul, paged attention, prefill, sampler) plus cuBLAS. The same source compiles for AMD with HIP. CPU kernels for AVX2, AVX-512 and NEON with OpenBLAS |
| Portability | Every hardware feature is detected at run time. A missing fast kernel means a slower path and a log line, never a crash ([D23](docs/decisions.md)) |
| Test kit | `ulie doctor` (what this machine has), `ulie selftest` (is the output correct here?) and `ulie bench` (speed as % of this device's measured roofline), each writing a results file |

## Results (v0.1.0)

One NVIDIA RTX A4000 16 GB, FP32 weights, every number gated on correct output first.

| Measure | Result | Source |
|---|---|---|
| Qwen3-0.6B, 1 user | 77.6 tokens/s, first token in 27 ms | [v0.1.0 gate](results/v0.1.0/README.md) |
| Qwen3-0.6B, 8 users at once | 409.6 tokens/s in total | [v0.1.0 gate](results/v0.1.0/README.md) |
| Qwen2.5-3B, 1 user | 22.9 tokens/s, 91.3% of the GPU's memory roofline | [Qwen2.5-3B bench](https://github.com/2sandy-glitch/ulie/blob/dev/dec-2026/results/models/2026-12-11-pc-1-qwen2.5-3b/README.md) |
| Qwen2.5-3B, 8 users: first token vs vLLM (both FP32) | 157 ms vs 524 ms | [comparison](results/comparisons/2026-12-14-pc-1-vllm/README.md) |

vLLM still wins on total throughput, and in BF16 it is faster on every measure; the
[comparison](results/comparisons/2026-12-14-pc-1-vllm/README.md) shows all of it and where the gap
is. FP32 weights limit v0.1.0 to about 3B parameters on a 16 GB card: BF16 weights are next.

## How we know it is correct

- Every model is checked against Hugging Face: the same greedy tokens, and logits and per-layer
  activations within locked tolerances.
- Every GPU kernel is tested against its CPU reference, with poisoned buffers and shuffled KV pages.
- Batching, chunked prefill, prefix caching and preemption on or off give the same output.
- Planted bugs in five ops are each caught by the tests (mutation self-test).
- 1,554 tests at the v0.1.0 gate (750 CPU, 804 CUDA), fuzzing of every parser, ASan, UBSan and TSan,
  and CI on Linux, Windows, CUDA and AMD ROCm (compile).

## Quickstart

Build from source ([installation](docs/getting-started/installation.md)); install OpenBLAS first
for a usable CPU path.

```sh
git clone https://github.com/2sandy-glitch/ulie.git && cd ulie
cmake --preset cuda          # or: cmake --preset cpu, cmake --preset hip
cmake --build --preset cuda
```

Get a model, check the machine, and serve it:

```sh
huggingface-cli download Qwen/Qwen3-0.6B --local-dir ./models/qwen3-0.6b
ulie doctor
ulie serve --model ./models/qwen3-0.6b --port 8000
```

Then use any OpenAI client, or `curl`:

```sh
curl http://localhost:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model": "Qwen/Qwen3-0.6B",
       "messages": [{"role": "user", "content": "Hello"}],
       "stream": true}'
```

Full walkthrough: [quickstart](docs/getting-started/quickstart.md). How it works in plain words:
[overview](docs/getting-started/overview.md).

## Status and roadmap

**v0.1.0 was released on 2026-12-15** ([release notes](docs/releases/v0.1.0.md)). Work now goes on
the `dev/dec-2026` branch; `main` changes only when a version passes its gate.

| Version | Theme | Main items | State |
|---|---|---|---|
| v0.1.0 | First release | Everything above | Released |
| v0.2.0 | Serving basics | BF16 weights, CUDA graphs for decode, int8 KV, `n` > 1, logprobs, admission control, Mistral, Docker images | In progress |
| v0.3.0 | Big models on small cards | INT4 weights, GGUF (reader done, with an optional safe-Rust header parser), FP8 KV (experimental) | In progress |
| v0.4.0 | Speed | FlashAttention-style prefill, overlap scheduling, radix prefix index | Planned |
| v0.5.0 | More models and GPUs | MoE, layer split, tensor parallelism | Planned |
| v0.6.0 | API breadth | Structured outputs, tool calls, Anthropic Messages, Responses subset | Planned |

Scope and gates: [docs/plan/scope.md](docs/plan/scope.md). Progress: [docs/plan/status.md](docs/plan/status.md).

## Hardware

| Family | Build targets | Validated so far |
|---|---|---|
| NVIDIA | sm_75 to sm_120, plus PTX | RTX A4000 (sm_86) |
| AMD | gfx90a, gfx942, gfx1030, gfx1100, gfx1151 | Compile-tested in CI |
| CPU | x86-64 AVX2 and AVX-512, Arm64 NEON, chosen at run time; scalar fallback | x86-64 (AVX2, AVX-512) |
| OS | Linux, Windows, macOS | Linux; Windows builds in CI |

Each cell is filled from `ulie doctor`, `ulie selftest` and `ulie bench` results:
[compatibility matrix](docs/testing/compatibility-matrix.md).

## Documentation

Start at the [documentation home](docs/README.md).

| Audience | Where |
|---|---|
| New readers | [Getting started](docs/getting-started/overview.md): how it works in plain words |
| Users | [User guide](docs/user-guide/README.md): running, configuration, API, models, hardware |
| Contributors | [Developer guide](docs/developer-guide/README.md): building, coding standards, testing, test kit |
| Design | [Architecture](docs/design/README.md) and one page per module |
| Plan | [docs/plan/](docs/plan/README.md): timeline, scope, tasks, status, roadmap |
| Decisions | [decisions.md](docs/decisions.md), [ADRs](docs/adr/README.md), [RFCs](docs/rfcs/README.md) |
| Results | [results/](results/README.md): every measurement, with its setup and raw data |

## Contributing and project policies

- [CONTRIBUTING.md](CONTRIBUTING.md): how to propose a change; tests first; one change per PR.
- [AGENTS.md](AGENTS.md): rules for AI coding agents.
- [GOVERNANCE.md](GOVERNANCE.md) and [MAINTAINERS.md](MAINTAINERS.md): who decides and how.
- [SECURITY.md](SECURITY.md): how to report a vulnerability.
- [CODE_OF_CONDUCT.md](CODE_OF_CONDUCT.md), [SUPPORT.md](SUPPORT.md), [CHANGELOG.md](CHANGELOG.md), [ROADMAP.md](ROADMAP.md).

Design changes go through an [RFC](docs/rfcs/README.md) first ([D35](docs/decisions.md)).

## Built with

C++20, CMake, CUDA, ROCm/HIP, cuBLAS/hipBLAS, OpenBLAS, cpp-httplib, nlohmann/json, CLI11,
GoogleTest, and Rust for the tokenizer shim and the GGUF header parser. Python only in `tools/`,
for reference outputs and charts. Third-party policy: [third_party/README.md](third_party/README.md).

## Credits

Ideas from the vLLM (PagedAttention), FlashAttention, SGLang and KIVI papers; llama.cpp's CUDA/HIP
backend; Karpathy's llm.c; nano-vllm. See also [NOTICE](NOTICE).

## Maintainer and licence

Maintained by Santhosh. Licensed under Apache-2.0: [LICENSE](LICENSE).
