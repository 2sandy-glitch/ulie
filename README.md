# ULIE (Universal LLM Inference Engine)

> Working repo name: `tinyserve`. Renamed to ULIE on 24 Nov 2026 (see docs/decisions.md, D8).

![ULIE architecture v1.0](docs/images/ulie-architecture-v1.png)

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

> **Status:** phase 0. Research is done and architecture v1.0 is written (pending owner review).
> The PRD is being rewritten from the research. No engine code until the PRD is agreed.

## Why
To learn how LLM serving really works, from the HTTP socket down to the GPU kernels, by building
it, and to show it with honest numbers:
- how many users a GPU can serve
- what each optimisation buys
- where a from-scratch engine falls short of vLLM and llama.cpp, and why

## Read
| Document | What's in it |
|---|---|
| [docs/architecture.md](docs/architecture.md) | **Architecture v1.0:** the four layers, what we reuse or build, life of a request, threads, interfaces, glossary and quiz |
| [docs/adr/](docs/adr/README.md) | Architecture decision records ADR-0001 to ADR-0022, one page per decision |
| [docs/research/recommended-stack.md](docs/research/recommended-stack.md) | What we use for each component: reuse, abstract or build, and why |
| [docs/research/](docs/research/README.md) | **Phase 0:** the research brief, 15 domain notes, 5 engine teardowns, feasibility |
| [docs/prd/](docs/prd/README.md) | The end-to-end PRD (being rewritten from the research) |
| [docs/benchmarking.md](docs/benchmarking.md) | How every number is measured |
| [docs/decisions.md](docs/decisions.md) | Choices made and why (D1-D21, including why C++ over Python, Rust and Go) |
| [docs/requirements.md](docs/requirements.md) | Old draft: superseded by the PRD (being rewritten) |
| [docs/platform-support.md](docs/platform-support.md) | Old draft: superseded by the PRD (being rewritten) |
| [docs/roadmap.md](docs/roadmap.md) | Old draft: superseded by the PRD (being rewritten) |

## Platform support (summary)
| Tier | Platforms | What it means |
|---|---|---|
| Tier 1 | Linux x86-64 CPU; Linux + NVIDIA sm_75 (T4) and newer | Built and tested every release; benchmarks published |
| Tier 2 | Linux arm64, Windows x64 and macOS arm64 CPU | Built and tested in CI; no performance claims |
| Tier 2 | Windows + CUDA | Built in CI, not GPU-tested |
| Tier 2 | Linux AMD ROCm (MI300X) | Once a milestone run passes |
| Designed for | Intel GPU (SYCL), Apple Metal, Vulkan, NPUs | Interface allows them; no code in v1 |

Details in [ADR-0008](docs/adr/0008-platform-support-tiers.md) and
[docs/architecture.md](docs/architecture.md) section 9.

## Built with
C++20, CMake, CUDA 13.x (12.x if needed), ROCm/HIP, cuBLAS/hipBLAS, cpp-httplib, nlohmann/json, GoogleTest.
Python only in `tools/`, for reference outputs and charts.

## Credits
Ideas from the vLLM (PagedAttention), Orca, FlashAttention, SGLang, Sarathi-Serve and KIVI papers;
llama.cpp's CUDA/HIP backend; Karpathy's llm.c; nano-vllm. Each write-up credits what it builds on.

## Licence
Apache-2.0.
