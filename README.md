# ULIE (Universal LLM Inference Engine)

> Working repo name: `tinyserve`. Renamed to ULIE on 24 Nov 2026 (see docs/decisions.md, D8).

A small, optimised **LLM inference engine in C++**, built from scratch:
- continuous batching
- a paged KV cache
- prefix caching
- GPU graphs
- **its own GPU kernels**, written once in CUDA C++ and compiled for AMD with HIP

It runs on **NVIDIA and AMD GPUs**, and on CPU anywhere (Linux, Windows, macOS; x86-64 and ARM64).
It ships as one binary with no Python at run time.

Every feature is tested against Hugging Face for correctness and measured against vLLM and
llama.cpp on the same GPU.

> **Status:** phase 0, research and feasibility. The owner's research brief covers 15 domains and 5
> engine teardowns, and ends in an end-to-end PRD. No engine code until the PRD is agreed.

## Why
To learn how LLM serving really works, from the HTTP socket down to the GPU kernels, by building
it, and to show it with honest numbers:
- how many users a GPU can serve
- what each optimisation buys
- where a from-scratch engine falls short of vLLM and llama.cpp, and why

## Read
| Document | What's in it |
|---|---|
| [docs/research/](docs/research/README.md) | **Phase 0:** the research brief, 15 domain notes, 5 engine teardowns, decisions to re-examine |
| [docs/prd/](docs/prd/README.md) | The end-to-end PRD (skeleton; written from the research) |
| [docs/requirements.md](docs/requirements.md) | What the engine must do, with IDs and priorities; toolchain and dependencies |
| [docs/platform-support.md](docs/platform-support.md) | OS × CPU × GPU matrix, tiers, how one source covers NVIDIA and AMD |
| [docs/architecture.md](docs/architecture.md) | Planned parts, threads, and how a request flows |
| [docs/roadmap.md](docs/roadmap.md) | Versions v0.1 → v1.0, each with a done-check |
| [docs/benchmarking.md](docs/benchmarking.md) | How every number is measured |
| [docs/decisions.md](docs/decisions.md) | Choices made and why (including why C++ over Python, Rust and Go) |

## Platform support (summary)
| | NVIDIA | AMD | CPU only |
|---|---|---|---|
| Linux x86-64 | Tier 1 | Tier 1 | Tier 3 |
| Linux ARM64 | Tier 2 | – | Tier 3 |
| Windows x86-64 | Tier 1 build, Tier 2 GPU tests | Tier 2 | Tier 3 |
| macOS | – | – | Tier 3 |

Tier 1 = own kernels, built every push, GPU-tested every release. Tier 2 = full engine, GPU-tested
at some releases. Tier 3 = CPU path, correct but slow. Details in [docs/platform-support.md](docs/platform-support.md).

## Built with
C++20, CMake, CUDA 12.x, ROCm/HIP 6.2+, cuBLAS/hipBLAS, cpp-httplib, nlohmann/json, GoogleTest.
Python only in `tools/`, for reference outputs and charts.

## Credits
Ideas from the vLLM (PagedAttention), Orca, FlashAttention, SGLang, Sarathi-Serve and KIVI papers;
llama.cpp's CUDA/HIP backend; Karpathy's llm.c; nano-vllm. Each write-up credits what it builds on.

## Licence
Apache-2.0.
