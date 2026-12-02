# Roadmap

**Owner:** Santhosh · **Status:** accepted · **Last updated:** 2026-11-30 · **Applies to:** v0.1.0-v0.6.0 (December 2026)

The full plan is in [docs/plan/](docs/plan/README.md). This page is the short version.

## December 2026: v0.1.0 to v0.6.0

| Phase | Dates |
|---|---|
| Development, in four parallel tracks | 2026-11-30 to 2026-12-17 (18 days) |
| Buffer: fixes and docs only | 2026-12-18 to 2026-12-19 |
| Testing on the owner's hardware and OS matrix | 2026-12-20 to 2026-12-24 |
| Go/no-go | 2026-12-24 |

| Release | Theme | Tag |
|---|---|---|
| v0.1.0 | Llama-layout models on CPU, NVIDIA (CUDA) and AMD (HIP); paged KV; continuous batching; prefix cache; OpenAI API; test kit | When its gate passes, target 2026-12-11..12 |
| v0.2.0 | Serving basics: decode graphs, int8 KV, `n` > 1, logprobs, admission control, Mistral, Docker | In order, as each gate passes, all by 2026-12-17 |
| v0.3.0 | Big models on small cards: INT4, GGUF, FP8 KV (experimental) | |
| v0.4.0 | Speed: FlashInfer, own FlashAttention-style prefill, overlap, radix index | |
| v0.5.0 | MoE, layer split, TP=2 | |
| v0.6.0 | Structured outputs, tool calls, Anthropic Messages, Responses subset | |

Scope roughly triples the earlier December plan; the risk is very high ([D37](docs/decisions.md)). Cut order if behind: v0.6 extras -> v0.5 TP -> v0.4 speed items -> v0.3 FP8. v0.1.0 and correctness tests are never cut. Exact lists and gates: [scope](docs/plan/scope.md). Dates and tracks: [timeline](docs/plan/timeline.md). Progress: [status](docs/plan/status.md).

## After December

| Release | Theme |
|---|---|
| v0.7+ | Anything cut or still experimental in December; optional rented-card proofs |
| v1.0 | Production hardening |
| v1.x | Speculative decoding, more backends, memory tiers, LoRA, a Rust router in front of several engines |

Details: [docs/plan/roadmap.md](docs/plan/roadmap.md). Design changes go through [RFCs](docs/rfcs/README.md).
