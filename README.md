# tinyserve

A small, optimised **LLM inference engine** built from scratch:
- continuous batching
- a paged KV cache
- prefix caching
- GPU graphs
- **its own Triton GPU kernels**

It runs on **NVIDIA and AMD GPUs**, with a plain-PyTorch fallback on any other device. Every
feature is tested against Hugging Face for correctness and measured against vLLM on the same GPU.

> **Status:** v0.0, requirements and design. No engine code yet.

## Why
To learn how LLM serving really works, by building it, and to show it with honest numbers:
- how many users a GPU can serve
- what each optimisation buys
- where a from-scratch engine falls short of vLLM, and why

## Read
| Document | What's in it |
|---|---|
| [docs/requirements.md](docs/requirements.md) | What the engine must do, with IDs and priorities |
| [docs/platform-support.md](docs/platform-support.md) | OS × CPU × GPU matrix, tiers, GPU feature fallbacks |
| [docs/architecture.md](docs/architecture.md) | Planned parts and how a request flows |
| [docs/roadmap.md](docs/roadmap.md) | Versions v0.1 → v1.0, each with a done-check |
| [docs/benchmarking.md](docs/benchmarking.md) | How every number is measured |
| [docs/decisions.md](docs/decisions.md) | Choices made and why |

## Platform support (summary)
| | NVIDIA | AMD | Other (CPU, Apple, Intel) |
|---|---|---|---|
| Linux x86-64 | Tier 1 | Tier 1 | Tier 3 |
| Linux ARM64 | Tier 2 | – | Tier 3 |
| Windows | Tier 1 via WSL2, Tier 2 native | Tier 3 | Tier 3 |
| macOS | – | – | Tier 3 (MPS) |

Tier 1 = own kernels, tested every release. Tier 2 = expected to work, tested at some releases.
Tier 3 = reference path, correct but slow. Details in [docs/platform-support.md](docs/platform-support.md).

## Credits
Ideas from the vLLM (PagedAttention), Orca, FlashAttention, SGLang, Sarathi-Serve and KIVI papers, the
Triton tutorials, and small engines such as nano-vllm. Each write-up credits what it builds on.

## Licence
Apache-2.0.
