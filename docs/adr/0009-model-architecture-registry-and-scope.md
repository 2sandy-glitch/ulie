# ADR-0009: Model architecture registry and model scope

| Field | Value |
|---|---|
| Status | Accepted, pending owner review |
| Date | 2026-11-24 |
| Decision record | D14 in [../decisions.md](../decisions.md) (settles R6) |
| Supersedes / Amends | Replaces the pre-research plan "GPT-2, then Llama family, MoE later" |

## Context
- The brief asks for a model-agnostic engine with an architecture registry, covering dense, MoE, multimodal, reasoning, encoder-decoder, Mamba and hybrid models.
- The "Llama layout" (RMSNorm, RoPE, GQA, SwiGLU) still covers roughly half of all downloads of top text models. Llama 3, Qwen2.5, Qwen3 and Mistral differ only in small switches ([model-architectures](../research/domains/model-architectures.md)).
- The newest models (Qwen3.5+, Nemotron 3, Granite 4) are hybrids: most layers keep a fixed-size state, not a growing KV cache. Adding new cache types later would mean a rewrite ([model-architectures](../research/domains/model-architectures.md)).
- Reasoning models are not a new architecture. They need a `<think>` output parser and chat-template support.
- vLLM and llama.cpp both map an architecture string to a builder; many strings share one builder.

## Decision drivers
- Cover the most-used models per unit of work.
- Do not lock the cache manager into one cache type.
- One developer cannot build every family in v1.

## Options considered
| Option | Pros | Cons |
|---|---|---|
| Old plan: GPT-2, then Llama family, MoE later; no registry | Simple start | GPT-2 transfers little; no room for hybrids; rewrite later |
| Brief in full: all families in v1 | Widest coverage | Not realistic for one developer; even vLLM moved encoder-decoder to plugins |
| **Middle path: registry + per-layer cache spec now; families in order of usage** | Design ready for hybrids; work stays small | Hybrids, MLA and vision wait until after v1 |

## Decision
- **Registry from the start:** architecture string -> {config normaliser, weight-name map, layer builder, RoPE layout, options}.
- **Per-layer cache spec from the start:** each layer declares PagedKV, SlidingKV, Latent (MLA) or State (linear attention / Mamba). v1 implements PagedKV and SlidingKV.
- Scope and priority:

| Family / feature | Priority | First milestone |
|---|---|---|
| Llama-layout dense: Qwen3-0.6B first, then Qwen2.5, Llama 3, Mistral | Must | v0.1 (Qwen3-0.6B) |
| Reasoning output parsing (`<think>`) | Must | v1.0 |
| GPT-2 | Could (warm-up only) | v0.1 |
| Per-layer sliding window | Should | v1.0 |
| MoE (Qwen3-MoE style) | Should | v1.0 |
| Hybrid linear attention (Qwen3.5) | Later (first after v1) | post-v1 |
| Mamba-2 hybrids, MLA, vision, gpt-oss | Later | post-v1 |
| Encoder-decoder (T5), pure Mamba | Won't | - |

## Consequences
**Good**
- One configurable implementation covers the biggest model family.
- A new Llama-layout model is mostly a registry entry and a test.
- Hybrid models can be added without rewriting the KV manager.

**Bad**
- The cache spec adds design work before it pays off.
- No hybrid, multimodal or MLA model in v1.

**Risks**
| Risk | Mitigation |
|---|---|
| Cache spec designed wrong for State layers | Review it against Qwen3.5's layout before v1 freezes the interface |
| Config differences slip past the normaliser | Per-model golden logit tests |

## How we check it
- Golden test per supported model: first-N logits and greedy output match Hugging Face `transformers` within tolerance (reference produced by `tools/`). First milestone: v0.1 for Qwen3-0.6B.
- Adding a second Llama-layout model (Qwen2.5 or Llama 3) needs no change outside the registry entry. Checked at phase 2.
- Unit test: a fake model with mixed PagedKV and SlidingKV layers runs through the cache manager. v1.0.

## Links
- [model-architectures](../research/domains/model-architectures.md) (R6 recommendation, usage table)
- [memory-and-kv-cache](../research/domains/memory-and-kv-cache.md)
- [vllm](../research/engines/vllm.md), [llama-cpp](../research/engines/llama-cpp.md)
- [recommended-stack](../research/recommended-stack.md), sections 4 and 5
- [research README](../research/README.md), row R6
