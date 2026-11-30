# Roadmap

**Owner:** Santhosh · **Status:** accepted · **Last updated:** 2026-11-30 · **Applies to:** v0.1.0 (December 2026)

The full plan is in [docs/plan/](docs/plan/README.md). This page is the short version.

## v0.1.0 (December 2026)

| Phase | Dates |
|---|---|
| Development | 2026-11-30 to 2026-12-17 (18 days) |
| Buffer: fixes and docs only | 2026-12-18 to 2026-12-19 |
| Testing on the owner's hardware and OS matrix | 2026-12-20 to 2026-12-24 |
| Release go/no-go | 2026-12-24 |

v0.1.0 is one C++20 binary that serves Llama-layout models (Qwen3, Qwen2.5, Llama 3) through an OpenAI-compatible API on CPU, NVIDIA (CUDA) and AMD (HIP), with a paged KV cache, continuous batching, a prefix cache, run-time hardware detection with fallbacks, and a portable test kit. Exact lists: [scope](docs/plan/scope.md). Dates: [timeline](docs/plan/timeline.md). Progress: [status](docs/plan/status.md).

## After December

| Release | Theme |
|---|---|
| v0.2 | Finish serving basics (graphs, int8 KV, `n` > 1, logprobs, Docker) |
| v0.3 | Big models on small cards (INT4, GGUF, FP8 KV) |
| v0.4 | Attention and scheduling speed |
| v0.5 | MoE, layer split, tensor parallelism |
| v0.6 | Structured outputs, tools, more APIs |
| v1.0 | Production release |

Details: [docs/plan/roadmap.md](docs/plan/roadmap.md). Design changes go through [RFCs](docs/rfcs/README.md).
