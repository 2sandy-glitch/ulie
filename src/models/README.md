# src/models/

**Owner:** Santhosh · **Status:** planned · **Last updated:** 2026-11-30 · **Applies to:** v0.1.0 (December 2026)

Turns a Hugging Face config into one normalised model description and runs the forward pass.

| Item | Plan |
|---|---|
| Goes here | Config normaliser, architecture registry for the Llama-layout family (Qwen3, Qwen2.5, Llama 3), layer graph built from ops |
| Never here | Kernels or vendor calls (use `ops/`), tokenizer logic, unknown architectures (refused, not guessed) |
| Key interfaces | `ModelConfig`, `ArchRegistry`, `Model::forward(StepInputs&)` (D29) |
| Depends on | core, loader, ops |
| Planned build day | Day 4, 2026-12-03 (T08); CPU forward Day 5 (T11) |

Design: [models](../../docs/design/modules/models.md) ·
Layout: [repository-layout.md](../../docs/developer-guide/repository-layout.md)
