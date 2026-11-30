# src/engine/

**Owner:** Santhosh · **Status:** planned · **Last updated:** 2026-11-30 · **Applies to:** v0.1.0 (December 2026)

The engine loop: one thread that owns scheduler and KV state and drives the model.

| Item | Plan |
|---|---|
| Goes here | Step loop with depth knob (1 now), output placeholders, state rows separate from batch slots, `StepInputs` builder, model runner, request cancel |
| Never here | HTTP code, sampling maths, vendor headers |
| Key interfaces | `Engine::add_request`, `Engine::step`, `StepInputs`, `ModelRunner` |
| Depends on | core, loader, models, tokenizer, ops, backends, kv, sched, sampler |
| Planned build day | Day 7, 2026-12-06 (T15); GPU forward Day 12 (T25) |

Shape rules: [D28](../../docs/decisions.md) and [D29](../../docs/decisions.md).

Design: [engine-loop](../../docs/design/modules/engine-loop.md) ·
Layout: [repository-layout.md](../../docs/developer-guide/repository-layout.md)
