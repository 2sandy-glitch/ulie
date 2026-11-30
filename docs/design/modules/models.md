# Module: models

**Owner:** Santhosh · **Status:** planned · **Last updated:** 2026-11-30 · **Applies to:** v0.1.0 (December 2026)

Folder: `src/models/`. Part of [architecture v2](../README.md).

## Purpose

Know how to build each supported model from its `config.json` and weights, using ops from the
[ops registry](ops-registry.md). Adding a model in the same family is a registry entry, not new
engine code.

## Responsibilities

| Area | What it does |
|---|---|
| Config normaliser | Read `config.json` into one `ModelConfig`: layers, heads, KV heads, head dim, RoPE settings, norm eps, tie embeddings. Unknown keys that change the maths are errors |
| Architecture registry | Map the architecture string (`Qwen3ForCausalLM`, `Qwen2ForCausalLM`, `LlamaForCausalLM`) to an `ArchSpec` |
| Weight-name map | Map file names to ULIE names, per architecture |
| Layer builder | The Llama-layout decoder: embedding, N x (RMSNorm, attention with optional QK-norm and bias, RMSNorm, gated MLP), final norm, LM head |
| RoPE layout | default and `llama3` scaling in December; others later |
| Per-layer cache spec | Each layer declares its KV need (PagedKV now; SlidingKV, State later) |

## Interface sketch

```cpp
struct ModelConfig { int layers, hidden, heads, kv_heads, head_dim, vocab;
                     float rms_eps; RopeConfig rope; bool qk_norm, qkv_bias, tie_embed; };

struct ArchSpec {
  Result<ModelConfig> (*normalise)(const Json&);
  WeightNameMap names;
  Result<std::unique_ptr<Model>> (*build)(const ModelConfig&, const WeightSource&,
                                          Device&, Placement&);
};

class ModelRegistry {
 public:
  void add(std::string arch, ArchSpec);
  Result<const ArchSpec*> find(std::string_view arch) const;  // unknown => clear error
};
```

## Supported in v0.1.0

| Model | Status |
|---|---|
| Qwen3 (0.6B first; any size that fits) | Must, golden-tested |
| Qwen2.5 | Must |
| Llama 3 / 3.1 / 3.2 | Must |
| Mistral | Stretch |

## Depends on

[core](core.md), [loader](loader.md), [ops-registry](ops-registry.md). Used by the model runner
in [engine-loop](engine-loop.md).

## Build days

| Day | Date | Work |
|---|---|---|
| 2-3 | 2026-12-01 to 2026-12-02 | Config normaliser, registry, Qwen3 entry |
| 4-5 | 2026-12-03 to 2026-12-04 | Layer builder on the CPU backend; Qwen3-0.6B greedy matches Hugging Face; Qwen2.5 and Llama 3 entries |

## Tests

- Golden: Qwen3-0.6B CPU FP32 greedy tokens equal Hugging Face exactly; per-layer activation diffs
  within tolerance (D27).
- Tiny random-weight configs per architecture for CI (no downloads).
- Config files with unknown maths keys are refused.

## Not in v0.1.0

MoE, sliding window, MLA, hybrid linear attention, image input. See [plan/roadmap.md](../../plan/roadmap.md).

## Decisions

D14, D32, [ADR-0009](../../adr/0009-model-architecture-registry-and-scope.md).
How to add one: [developer-guide/adding-a-model.md](../../developer-guide/adding-a-model.md).
