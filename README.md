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

> **Status:** phase 0 done (2026-11-26), awaiting owner review. Research, decisions D8-D22, ADRs,
> architecture v1.0, NFRs, PRD v1.0, the plan and backlog, the risk register, spikes S1-S3 and the
> landscape study are written. Next: owner review, run spikes S1-S3 on the T4, then the M1 backlog
> ticket by ticket. No engine code before then.

## Why
To learn how LLM serving really works, from the HTTP socket down to the GPU kernels, by building
it, and to show it with honest numbers:
- how many users a GPU can serve
- what each optimisation buys
- where a from-scratch engine falls short of vLLM and llama.cpp, and why

## Read
Suggested order: 1 to 8, then the rest as reference.

| Order | Document | What's in it |
|---|---|---|
| 1 | [docs/research/feasibility.md](docs/research/feasibility.md) | Its "In one paragraph" is the 2-minute picture |
| 2 | [docs/architecture.md](docs/architecture.md) | **Architecture v1.0:** layers, reuse or build, life of a request, threads, interfaces, glossary and quiz. Sections 2, 3 and 5 first |
| 3 | [docs/decisions.md](docs/decisions.md) | Choices made and why (D1-D22, including why C++ over Python, Rust and Go) |
| 4 | [docs/prd/](docs/prd/README.md) | PRD v1.1 (accepted, pending owner review): start with overview.md, then scope-and-phases.md |
| 5 | [docs/plan/mvp.md](docs/plan/mvp.md), [docs/plan/milestones.md](docs/plan/milestones.md) | What gets built, in what order: the MVP (end of M3) and M1-M5 |
| 6 | [docs/risks.md](docs/risks.md) | Risk register; start with the top 3 project-killing risks |
| 7 | [docs/spikes/README.md](docs/spikes/README.md) | Risk spikes S1-S3: questions, pass checks, status |
| 8 | [docs/plan/backlog.md](docs/plan/backlog.md) | 1-2 day tickets for M1-M3, with requirements and "learn first" notes |
| Ref | [docs/nfr.md](docs/nfr.md) | Non-functional requirements and reference configs (REF-*) |
| Ref | [docs/adr/](docs/adr/README.md) | Architecture decision records ADR-0001 to ADR-0022, one page per decision |
| Ref | [docs/research/](docs/research/README.md) | **Phase 0:** the research brief, 15 domain notes, 5 engine teardowns, feasibility, recommended stack |
| Ref | [docs/research/landscape/](docs/research/landscape/README.md) | 15 engines, 15 techniques, a learning order and proposals |
| Ref | [docs/benchmarking.md](docs/benchmarking.md) | How every number is measured |
| Old | [docs/requirements.md](docs/requirements.md), [docs/platform-support.md](docs/platform-support.md), [docs/roadmap.md](docs/roadmap.md) | Old drafts, superseded by the PRD and the plan |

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
