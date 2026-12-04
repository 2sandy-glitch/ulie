# src/sampler/

**Owner:** Santhosh · **Status:** in progress (T16 CPU sampler) · **Last updated:** 2026-12-01 · **Applies to:** v0.1.0 (December 2026)

Picks the next token from logits.

| Item | Plan |
|---|---|
| Goes here | Greedy, temperature, top-k, top-p, per-request seed with counter-based Philox RNG (D29), stop tokens and stop strings |
| Never here | Batch-dependent randomness (a token must not depend on batch make-up) |
| Key interfaces | `SamplingParams`, `Sampler::sample`, `StopChecker` |
| Depends on | core, ops |
| Planned build day | Day 8, 2026-12-07 (T16); GPU sampler Day 12 (T24) |

Design: [sampler](../../docs/design/modules/sampler.md) ·
Layout: [repository-layout.md](../../docs/developer-guide/repository-layout.md)
