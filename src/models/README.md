# src/models/

**Owner:** Santhosh · **Status:** in progress (T08, T11) · **Last updated:** 2026-12-01 · **Applies to:** v0.1.0 (December 2026)

Turns a Hugging Face config into one normalised model description and runs the forward pass.

| Item | Plan |
|---|---|
| Goes here | Config normaliser, architecture registry for the Llama-layout family (Qwen3, Qwen2.5, Llama 3), layer graph built from ops |
| Never here | Kernels or vendor calls (use `ops/`), tokenizer logic, unknown architectures (refused, not guessed) |
| Key interfaces | `ModelConfig` ([model_config.h](../../include/ulie/model_config.h)), architecture registry ([model_registry.h](../../include/ulie/model_registry.h)), weight map ([model_weights.h](../../include/ulie/model_weights.h)); later `Model::forward(StepInputs&)` (D29). Files: [module page](../../docs/design/modules/models.md#as-built-t08-2026-12-01) |
| Depends on | core, loader, ops |
| Planned build day | Day 4, 2026-12-03 (T08); CPU forward Day 5 (T11) |

`cpu/` (T11, library `ulie::models_cpu`): FP32 weight store, contiguous KV cache, decoder layer and
`LlamaCpuModel` on the CPU kernel table ([as built](../../docs/design/modules/models.md#as-built-t11-2026-12-01)).

Design: [models](../../docs/design/modules/models.md) ·
Layout: [repository-layout.md](../../docs/developer-guide/repository-layout.md)
