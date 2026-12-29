# Roadmap

**Owner:** Santhosh · **Status:** accepted · **Last updated:** 2026-12-29 · **Applies to:** v0.1.0-v0.6.0 (December 2026)

The full plan is in [docs/plan/](docs/plan/README.md). This page is the short version.

## v0.1.0 to v0.6.0

The first plan had fixed dates in December 2026. Since 2026-12-22 a version is ready when its checks
pass, not on a date ([D46](docs/decisions.md)). Versions are tagged in order.

| Release | Theme | Tag |
|---|---|---|
| v0.1.0 | Llama-layout models on CPU, NVIDIA (CUDA) and AMD (HIP); paged KV; continuous batching; prefix cache; OpenAI API; test kit | Released 2026-12-15 |
| v0.2.0 | Serving basics: decode graphs, int8 KV, `n` > 1, logprobs, admission control, Mistral, Docker | When its gate passes ([#187](https://github.com/2sandy-glitch/ulie/issues/187)) |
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
