# Module: models

**Owner:** Santhosh · **Status:** in progress (T08) · **Last updated:** 2026-12-01 · **Applies to:** v0.1.0 (December 2026)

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
| Mistral | v0.2 |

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

## As built (T08, 2026-12-01)

Branch `feat/T08-model-registry` (stacked on T07). Namespace `ulie::models`. The layer builder,
RoPE maths and per-layer cache spec are T11 and later; T08 is the description and the checks.

### Public API

| Header | Item | What it does |
|---|---|---|
| [model_config.h](../../../include/ulie/model_config.h) | `ModelConfig` | One normalised struct: family (`kLlamaLayout`), architecture string, model type, sizes, KV heads, head dim, `rms_norm_eps`, `rope_theta`, `RopeScaling` (`kNone` / `kLlama3` + its four fields), max positions, `tie_word_embeddings`, `attention_bias` (q/k/v), `o_proj_bias`, `qk_norm`, `torch_dtype`, bos/eos/pad ids, sliding-window settings (recorded), `generation` |
| | `parse_model_config(text)`, `load_model_config(dir)` | Strict parse (1 MiB, depth 16, no duplicate keys, via the loader's `parse_strict_json`); the folder reader adds the optional `generation_config.json` and prefixes errors with the file path |
| | `GenerationDefaults`, `parse_generation_config(text)` | bos, eos list, pad, do_sample, temperature, top_k, top_p, repetition_penalty, max_new_tokens: recorded only, never applied (greedy golden mode must not pick them up) |
| | `ModelConfig::stop_token_ids()` | generation_config's eos list when present, else config.json's |
| [model_registry.h](../../../include/ulie/model_registry.h) | `ArchEntry`, `architecture_entries()`, `find_architecture(name)`, `supported_architectures()` | Registry rows are data: family, status (supported / planned + version), bias rule, QK norm, weight-name description, accepted options |
| [model_weights.h](../../../include/ulie/model_weights.h) | `expected_weights(cfg)`, `is_ignorable_weight(name)` | The weight-name map: HF names and shapes per layer, switched by bias, QK norm and tie |
| | `check_weights(cfg, ws)` -> `WeightReport`, `validate_weights(cfg, ws)` | Presence, shape and dtype (f32/f16/bf16) of every expected tensor, plus tensors the map does not know; every problem is listed, not only the first |

Change from the sketch above: `ArchSpec` holds no function pointers. One Llama-layout normaliser
reads the entry's switches (`AttentionBiasRule`, `qk_norm`), so a same-family model is one table
row. nlohmann::json stays out of public headers.

### Registry

| Architecture | Status | Bias rule | QK norm | RoPE scaling accepted |
|---|---|---|---|---|
| `Qwen3ForCausalLM` | supported | `attention_bias` switches q/k/v/o bias (default false) | yes | default |
| `Qwen2ForCausalLM` (Qwen2, Qwen2.5) | supported | q/k/v bias always, o never (as HF Qwen2); key ignored | no | default |
| `LlamaForCausalLM` (Llama 3, 3.1, 3.2) | supported | `attention_bias` switches q/k/v/o bias | no | default, llama3 |
| `MistralForCausalLM` | planned v0.2 | n/a | n/a | refused: "planned for v0.2" |

Anything else: `kUnsupported`, naming the string and listing the supported ones (FR-M22).

### Normaliser rules

| Key | Rule |
|---|---|
| `architectures` | Non-empty list of strings; the first is used (extra names logged at debug) |
| `vocab_size`, `hidden_size`, `intermediate_size`, `num_hidden_layers`, `num_attention_heads`, `max_position_embeddings` | Required JSON integers, 1..cap (caps keep every shape product inside int64) |
| `num_key_value_heads` | Default: heads. Must divide heads |
| `head_dim` | Default: hidden / heads (must divide evenly, else refused naming `head_dim`) |
| `rms_norm_eps`, `rope_theta`, `tie_word_embeddings`, `hidden_act` | Defaults 1e-6, 10000, false, `silu` (the HF defaults for all three families). `hidden_act` other than `silu` is refused |
| `rope_scaling` / `rope_parameters` | `rope_type` or old `type`; `default` = none; `llama3` needs factor, low/high freq factors (high > low) and original max positions; `linear`, `dynamic`, `yarn`, `longrope` and unknown types refused. `rope_parameters` (transformers 5) wins and may carry `rope_theta` |
| `torch_dtype` / `dtype` | float32, float16 or bfloat16; both keys read, must agree |
| `use_sliding_window`, `sliding_window`, `layer_types` | Recorded. Enabled window (or no `use_sliding_window` key with a non-null `sliding_window`, or a `sliding_attention` layer) refused: "sliding window arrives in v0.2". `layer_types` must list one `full_attention` per layer |
| `mlp_bias: true`, `partial_rotary_factor != 1`, `quantization_config` | Refused (`kUnsupported`); quantized checkpoints arrive in v0.3 |
| Others (`attention_dropout`, `initializer_range`, `use_cache`, ...) | Ignored; each logged at debug ("config key ignored") |

Error codes: invalid JSON, wrong type or missing field `kParseError`; bad sizes `kOutOfRange`;
unbuilt features `kUnsupported`. Every message names the field.

### Weight-name map

`model.embed_tokens.weight [vocab, hidden]`; per layer `self_attn.{q,k,v,o}_proj.weight`
(`[heads*head_dim, hidden]`, `[kv*head_dim, hidden]` x2, `[hidden, heads*head_dim]`), q/k/v bias
when `attention_bias`, o bias when `o_proj_bias`, `self_attn.{q,k}_norm.weight [head_dim]` when
`qk_norm`, `input_layernorm` and `post_attention_layernorm [hidden]`, `mlp.{gate,up}_proj
[inter, hidden]`, `mlp.down_proj [hidden, inter]`; `model.norm.weight`; `lm_head.weight` (required
unless tied; when tied it may still be present, as in Qwen3-0.6B, and must then match). The only
ignorable extra is `*.rotary_emb.inv_freq`. Mixed float dtypes are accepted (some checkpoints
store norms in f32).

### Files (`src/models/`, one job per file)

| File | Job |
|---|---|
| `config_fields.{h,cpp}` | `ConfigFields`: typed reads of one JSON object that name the field; logs unread keys |
| `rope_config.{h,cpp}` | RoPE base and scaling from either key spelling |
| `llama_layout_normaliser.{h,cpp}` | The Llama-layout normaliser: sizes, defaults, bias rule, refusals |
| `model_config.cpp` | `parse_model_config`, enum names, `stop_token_ids` |
| `generation_config.cpp` | `parse_generation_config` |
| `config_loader.cpp` | `load_model_config(dir)` |
| `arch_registry.cpp` | Registry table and lookup |
| `weight_map.cpp`, `weight_validator.cpp` | Expected weights; `check_weights` / `validate_weights` |

The strict JSON parse and `MappedFile` are the loader's private helpers, reached through a private
include path (as the loader reaches `checked_math.h`).

### Tests

| Test | What |
|---|---|
| `tests/unit/models/model_config_test.cpp` | Real configs in [tests/data/configs](../../../tests/data/configs/README.md) (Qwen3-0.6B, Qwen2.5-0.5B-Instruct, Llama-3.2-1B-Instruct, tiny Qwen3 / Qwen2.5 / Llama 3.2 / Mistral); defaults; bias rules; RoPE spellings and refusals; wrong types and missing fields named; bad sizes; unknown keys logged at debug |
| `generation_config_test.cpp` | Recorded values (repetition_penalty kept, not applied); folder loading; file-named errors; size cap |
| `arch_registry_test.cpp` | Each entry, Mistral planned v0.2, unknown names listed |
| `weight_validator_test.cpp` | Map shapes and switches; synthetic safetensors with missing, mis-shaped, wrong-dtype and unexpected tensors all reported at once |
| `tests/integration/models/real_model_config_test.cpp` | `load_model_config` + `validate_weights` on Qwen3-0.6B and the three tiny models from the HF cache (skipped with a download hint when absent) |

## Decisions

D14, D32, [ADR-0009](../../adr/0009-model-architecture-registry-and-scope.md).
How to add one: [developer-guide/adding-a-model.md](../../developer-guide/adding-a-model.md).
