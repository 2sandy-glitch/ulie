# Module: models

**Owner:** Santhosh · **Status:** in progress (T08, T11, ST6, T46) · **Last updated:** 2026-12-31 · **Applies to:** v0.1.0 (December 2026)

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
| Mistral | v0.2 (ST6 CPU, T38 GPU; golden-tested on a tiny random model) |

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
| [model_config.h](../../../include/ulie/model_config.h) | `ModelConfig` | One normalised struct: family (`kLlamaLayout`), architecture string, model type, sizes, KV heads, head dim, `rms_norm_eps`, `rope_theta`, `RopeScaling` (`kNone` / `kLlama3` + its four fields), max positions, `tie_word_embeddings`, `attention_bias` (q/k/v), `o_proj_bias`, `qk_norm`, `torch_dtype`, bos/eos/pad ids, sliding-window settings (`attention_window(config, layer)` gives each layer's window, T37), `generation` |
| | `parse_model_config(text)`, `load_model_config(dir)` | Strict parse (1 MiB, depth 16, no duplicate keys, via the loader's `parse_strict_json`); the folder reader adds the optional `generation_config.json` and prefixes errors with the file path |
| | `GenerationDefaults`, `parse_generation_config(text)` | bos, eos list, pad, do_sample, temperature, top_k, top_p, repetition_penalty, max_new_tokens: recorded only, never applied (greedy golden mode must not pick them up) |
| | `ModelConfig::stop_token_ids()` | generation_config's eos list when present, else config.json's. `load_model_config` refuses ids outside the vocabulary (`out_of_range`): the engine compares them as 32-bit numbers |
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
| `MistralForCausalLM` (7B v0.1, v0.2, v0.3) | supported (ST6) | never; `attention_bias: true` refused | no | default, llama3 |

Anything else: `kUnsupported`, naming the string and listing the supported ones (FR-M22).

### Normaliser rules

| Key | Rule |
|---|---|
| `architectures` | Non-empty list of strings; the first is used (extra names logged at debug) |
| `vocab_size`, `hidden_size`, `intermediate_size`, `num_hidden_layers`, `num_attention_heads`, `max_position_embeddings` | Required JSON integers, 1..cap (caps keep every shape product inside int64) |
| `num_key_value_heads` | Default: heads (Mistral: 8 when the key is absent, heads when null, as `MistralConfig`). Must divide heads |
| `head_dim` | Default: hidden / heads (must divide evenly, else refused naming `head_dim`) |
| `rms_norm_eps`, `rope_theta`, `tie_word_embeddings`, `hidden_act` | Defaults 1e-6, 10000, false, `silu` (the HF defaults for all three families). `hidden_act` other than `silu` is refused |
| `rope_scaling` / `rope_parameters` | `rope_type` or old `type`; `default` = none; `llama3` needs factor, low/high freq factors (high > low) and original max positions; `linear`, `dynamic`, `yarn`, `longrope` and unknown types refused. `rope_parameters` (transformers 5) wins and may carry `rope_theta` |
| `torch_dtype` / `dtype` | float32, float16 or bfloat16; both keys read, must agree |
| `use_sliding_window`, `sliding_window`, `max_window_layers`, `layer_types` | Qwen2 and Qwen3 (T37): with `use_sliding_window`, layer i uses `sliding_window` when i >= `max_window_layers`, as transformers builds `layer_types`. Absent keys take transformers' defaults (4096, 28); a null `sliding_window` means no window. An explicit `layer_types` must agree layer by layer. Llama refuses a window (transformers' Llama has none). Mistral has its own rule, see [As built (ST6)](#as-built-st6-2026-12-22). CPU and GPU (T38) |
| `mlp_bias: true`, `partial_rotary_factor != 1`, `quantization_config` | Refused (`kUnsupported`) by `parse_model_config`. INT4 checkpoints have their own reader for `quantization_config`, see [As built (T46)](#as-built-t46-branch-featt46-int4-loader) and [As built (T47)](#as-built-t47-branch-featt47-int4-direct) |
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

## As built (T11, 2026-12-01)

Branch `feat/T11-cpu-forward` (merges T08, T09, T10). Library `ulie::models_cpu`, namespace
`ulie::models::cpu`, folder `src/models/cpu/`. A clean FP32 reference path on the CPU: no paged KV
(T12, T14), no scheduler (T13), greedy only (sampler T16). Headers are internal
(`"models/cpu/<name>.h"`), like the CPU backend's; no new public header.

| File | Job |
|---|---|
| `aligned_floats.{h,cpp}` | `AlignedFloats`: owned, zero-filled, 64-byte aligned float array (size rounded to whole cache lines) |
| `weight_store.{h,cpp}` | `WeightStore::load(cfg, source)`: `validate_weights`, then every tensor the forward reads is widened to FP32 once (F32 copied, BF16/F16 exact); unaligned safetensors data is copied in 16K-element chunks. Tied models use the embedding as `lm_head` (a stored `lm_head.weight` is not loaded). `LlamaWeights` / `LayerWeights`: plain pointers per layer, `nullptr` for absent bias / QK-norm |
| `contiguous_kv_cache.{h,cpp}` | `ContiguousKvCache`: per layer K and V `[capacity, kv_heads, head_dim]`; `write(layer, pos, k, v, n)`, `advance(n)`, `keys(layer)`, `values(layer)`; capacity errors are `kOutOfRange` |
| `linear.{h,cpp}` | `linear()`: `y = x W^T (+ b)` on the table's GEMM (`trans_b`); with a bias, y is pre-filled and beta = 1 (torch `addmm` order) |
| `decoder_layer.{h,cpp}` | `decoder_layer_forward()`: RMSNorm, q/k/v (+ bias), per-head QK RMSNorm (Qwen3), RoPE on q and k, write K/V to the cache, `attention_causal` over past + new, o_proj (+ bias), residual add, RMSNorm, SwiGLU MLP, residual add. `LayerWorkspace` holds the scratch rows |
| `llama_cpu_model.{h,cpp}` | `LlamaCpuModel::load(dir, logger[, kernels])` (config + safetensors + `WeightStore`, logs `model loaded` with `weights_bytes` and `load_ms`), `from_parts`, `new_cache(capacity)`, `forward(ids, cache, logits, trace)`: embedding, layers, final norm on every row, LM head on the last row only. `TraceFn` sees the embedding, each layer output and the final norm (the golden hooks) |

Numerics that follow Hugging Face transformers 5.24 (eager attention, float32):

| Item | ULIE |
|---|---|
| RoPE `inv_freq` | Float32 in HF's order (`rope_inv_freq`, changed in T11; was double): bit-exact with transformers except where torch's vector `pow` is itself 1 ulp off (1 of 64 values for Qwen3-0.6B). Llama 3 scaling also in float32 |
| RoPE angle, cos, sin | `pos * inv_freq` as a float product; cos and sin in double, rounded once (torch's float cos differs by 1 ulp on ~6% of angles; within tolerance) |
| `rms_norm_eps`, attention scale | Rounded to float (`head_dim ** -0.5`), as torch applies python scalars to float32 tensors |
| Greedy | `argmax`: first index on ties, as `torch.argmax` |

Memory (laptop, measured): Qwen3-0.6B holds 2,384,199,680 bytes (2.38 GB) of FP32 weights;
loading takes 2.3 s from a warm page cache. The KV cache of one sequence is
`layers x 2 x tokens x kv_heads x head_dim x 4` bytes (Qwen3-0.6B in FP32: 224 KiB per token).

Golden results (laptop i5-9500, GCC 15 Release, 2026-12-01; tolerance proposal `rtol 1e-5,
atol 1e-6` against the tensor's own max|golden|). Greedy ids are exact for all 4 models x 8 prompts.
Worst error over the 8 prompts, and the share of the limit it uses:

| Model | GEMM | Top-20 logits | Full logits | Layer outputs | Final norm |
|---|---|---|---|---|---|
| Qwen3-0.6B | OpenBLAS 0.3.32 | 7.6e-5 (0.22) | 6.4e-5 (0.20) | 6.4e-3 (0.43, cjk layer 27) | 1.1e-4 (0.22) |
| Qwen3-0.6B | blocked (double sums) | 2.1e-5 (0.08) | 5.2e-5 (0.15) | 6.8e-3 (0.51, emoji layer 27) | 1.2e-4 (0.36) |
| tiny Qwen3 | OpenBLAS | 2.2e-8 (0.02) | 1.7e-8 (0.01) | 3.7e-6 (0.13) | 1.2e-5 (0.45) |
| tiny Qwen2.5 | OpenBLAS | 2.8e-8 (0.02) | 1.0e-8 (0.01) | 1.4e-6 (0.05) | 3.1e-6 (0.12) |
| tiny Llama 3.2 | OpenBLAS | 1.9e-8 (0.01) | 1.6e-8 (0.01) | 1.3e-6 (0.05) | 1.6e-6 (0.06) |

The embedding is bit-exact everywhere. The tightest check is Qwen3-0.6B's last layer: the
residual stream carries an outlier channel near 6568 from layer 2 to 26, which sets the absolute
error, and at layer 27 the tensor's max falls to about 1330, so the scaled limit shrinks five times.
`ULIE_GOLDEN_VERBOSE=1` prints every layer's error; `ULIE_GOLDEN_GEMM=blocked` runs the built-in
GEMM even when BLAS is linked.

Tests: `tests/unit/models_cpu/` (weight store conversion and alignment, tied embeddings, refusal;
KV cache writes and capacity; one decoder layer vs a naive double loop with and without bias and
QK-norm, prefill vs token-by-token; greedy on a tiny random checkpoint: KV-cache decode equals full
recompute, stop ids, trace points, errors) and `tests/integration/models/golden_forward_test.cpp`
(label `golden`).

## As built (T14, 2026-12-01)

`LlamaCpuModel::forward_paged(PagedBatch, CpuPagedKvCache&, logits)` runs one flattened batch
(vLLM style): `token_ids`, `positions` and `token_seq` (page-table row) per token, the CSR page
table, and `logit_tokens` (rows whose logits are wanted). Slots are computed once per step;
`decoder_layer_forward_paged` shares `attention_inputs` and `attention_output_and_mlp` with the
contiguous layer, so the only difference is the KV write and the attention call. The LM head runs
as one GEMM over the wanted rows. `new_paged_cache(blocks, block_size)` makes the storage.

The dense attention changed in T14 (one query token at a time on dot, softmax, axpy; see
[backend-cpu](backend-cpu.md)), so the T11 numbers above moved slightly. Re-run on the laptop
(GCC 15 Release, OpenBLAS 0.3.32, 2026-12-01, machine shared with other builds):

| Model | Ids | Top-20 logits | Full logits | Layer outputs | Final norm | Paged vs contiguous |
|---|---|---|---|---|---|---|
| Qwen3-0.6B | exact 8/8 | 5.3e-5 (0.17) | 5.8e-5 (0.18) | 6.4e-3 (0.43, cjk layer 27) | 1.1e-4 (0.22) | bit-identical 8/8 |
| tiny Qwen3 | exact 8/8 | 2.6e-8 (0.02) | 2.1e-8 (0.02) | 2.1e-6 (0.07) | 4.4e-6 (0.17) | bit-identical 8/8 |
| tiny Qwen2.5 | exact 8/8 | 2.8e-8 (0.02) | 1.3e-8 (0.01) | 1.7e-6 (0.05) | 3.8e-6 (0.15) | bit-identical 8/8 |
| tiny Llama 3.2 | exact 8/8 | 1.5e-8 (0.01) | 1.5e-8 (0.01) | 1.2e-6 (0.05) | 1.4e-6 (0.06) | bit-identical 8/8 |

The golden test runs every prompt on the contiguous cache (all HF checks), then on the paged cache
(block size 16) and requires the same ids, bit-identical logits at every step and bit-identical
prefill activations. `tests/integration/models/batched_forward_test.cpp` (label `golden`) runs the
8 prompts of each model together with the blocked GEMM in 3 schedules and requires every prompt's
logits bit-identical to running it alone; it passes for all 4 models.

## As built (RFC-0009, GGUF files in the `ulie` commands, 2026-12-30)

`generate`, `serve`, `bench` and `selftest` take a GGUF file in `--model` and run it on the CPU. The file
gives the weights; a folder with the Hugging Face files of the same model gives everything about text.
For users: [running](../../user-guide/running.md#1c-run-a-gguf-file-cpu-rfc-0009).

| Part | What |
|---|---|
| `find_model_files` (`model_files.h`) | What `--model` and `--tokenizer` stand for. A folder is a safetensors model; a file must start with the bytes `GGUF`, whatever its name |
| `gguf_model_config` (`gguf_model.h`) | Refuses what would give wrong text without an error: a `qwen3.*` key it does not read (a sliding window, RoPE scaling), GGUF version 2, one part of a split model |
| `check_token_list` (`gguf_text.h`) | Each id of `tokenizer.json` must have the same text in the file, and each further id must be marked unused there. Names the first id that differs |
| `read_stop_ids` (`gguf_text.h`) | The end ids of `generation_config.json`, as for safetensors; without them the `eos`, `eot` and `eom` ids of the file. An id outside the vocabulary is refused |
| `open_model`, `load_model` (`cpu/open_model.h`) | The start of a CPU model for all four commands and both formats: read the config, check the memory, then read the weights |
| `check_host_memory` (`cpu/host_memory_fit.h`) | Weights and KV cache against the free memory: "memory plan" in the log, exit code 5 with a setting that fits |
| `read_usable_memory` (`backends/cpu/usable_memory.h`) | The free memory of the machine, or less when a cgroup (a container or a service) allows less. cgroup versions 1 and 2 |
| `apps/ulie/model_start.h` | What a command tells its user: the device rule, the log line "gguf model", the chat template of the file that is not used |

- **Text from the file** (keys, names, tokens) is cut to 100 bytes and escaped before a message shows it
  (`ulie::printable`).
- **Memory.** After a tensor is widened, its pages of the mapped file are given back
  (`WeightSource::release` of RFC-0006, now also `GgufFile::release`). So the peak is about the FP32
  weights and the KV cache, not also the file. This holds for safetensors models too. Measured with
  Qwen3-0.6B Q8_0 and `generate`: the plan says 2,281 MiB, the peak was 2,378 MiB.
- **The memory check** counts the FP32 weights and the KV cache. The settings it names leave 256 MiB for
  everything else; those 256 MiB are never a reason to refuse. Pages of the file cache count as free. macOS
  does not tell ULIE how much is free, so the check is skipped there, with a log line. A GPU has a plan of
  its own, because it takes other buffers (T49); both use exit code 5 and the same words.

**Tests** need no download. The test code writes a tiny Qwen3 with Q8_0 weights as a GGUF file, and its
twin: the same values as FP32 safetensors. Both must give the same bits, tokens and replies. A random
test (`GgufRecipe.*`) and the fuzz target `gguf_model_fuzz` change keys, tokens and tensors of a small
file: each file must be refused with a clean message, or run.

## As built (ST8, branch feat/ST8-bf16-weights)

How a GPU stores the weights (#59). Merged into `dev/dec-2026` on 2026-12-22 (PR #167).

| Part | Where | What |
|---|---|---|
| Policy | `weight_dtype.{h,cpp}` | `parse_weight_dtype` (`auto`, `f32`, `bf16`, `f16`; a bad value lists the accepted ones) and `resolve_weight_dtype`. `auto` gives `bf16` when the device has BF16 maths, else `f16` when it has FP16 maths, else `f32`. A forced 16-bit type is always honoured: without native maths it runs on the generic kernel. Every choice carries a one-line reason. Pure logic, tested on the CPU |
| `pick_weight_dtype` | `gpu/gpu_llama_model.{h,cpp}` | Turns the setting into a `DType` for one device and logs "weights dtype selected" (device, wanted, dtype, reason) |
| `GpuKernelOptions::weight_dtype` | same | Default `kF32`, the reference the golden tests use. With `kBF16` or `kF16` the seven projections per layer, the token embedding and the LM head are converted on the host in chunks and uploaded in 16 bits; tied embeddings keep one copy. Norms, biases, RoPE tables, activations and the KV cache stay FP32. FP16 refuses a finite weight outside its range |
| Kernels | same | Projections and the LM head use the 16-bit GEMM chain from the [ops registry](ops-registry.md#as-built-st8-branch-featst8-bf16-weights) (vendor `GemmEx`, else generic); the token lookup uses `embedding_w16`. The `GemmEx` scratch for the widest GEMM input is taken at `create()`, so a step still allocates nothing. "model on gpu" logs `weights_dtype` |
| Setting | `gpu-weight-dtype` (`ULIE_GPU_WEIGHT_DTYPE`) | Default `auto`. `ulie serve` and `ulie bench` resolve it per device ([configuration](../../user-guide/configuration.md)) |

Since [ST9](#as-built-st9-2026-12-24) the 16-bit weights come straight from the checkpoint; ST8 itself
still widened everything to FP32 on the host first.

Agreement with Hugging Face (RTX A4000, `GpuW16Golden`, information only: `tolerances.json` has
no 16-bit rule yet, D27). Qwen3-0.6B in BF16 and in FP16 gives the HF greedy ids on 8/8 prompts,
128/128 steps; the tiny random models match 53-64 of 64 steps, and every divergence is at a golden
top-1/top-2 gap of 1.6e-6 to 3.9e-5, far below the near-tie gap of 1e-3. Top-k logit error on
Qwen3-0.6B is up to 460x (BF16) and 39x (FP16) the FP32 limit, as expected from 8- and 11-bit
mantissas. FP32 is unchanged (12/12 golden tests).

Speed, `ulie bench` on the RTX A4000, FP32 -> BF16, two rounds: a single number is the average of the rounds, a range shows both ([results](../../../results/models/2026-12-22-pc-1-bf16-weights/README.md)):

| Model | Weights on GPU | decode-b1 tok/s | prefill-512 tok/s | Decode first token | serve-8 tok/s |
|---|---|---|---|---|---|
| Qwen2.5-3B | 12.34 -> 6.17 GB | 19.5 -> 28.7 | 806 -> 2,290 | 139 -> 52 ms | 106 -> 181 |
| Qwen3-0.6B | halved | 54 -> 62 | 2,871-3,502 -> 4,314-4,655 | 27.5-34.6 -> 23.8-24.2 ms | 289-331 -> 379-389 |

Decode does not reach 2x: the BF16 run reaches 57% of its own (halved) roofline against 76% for
FP32, because per-step costs that do not shrink with the weights now weigh more (follow-ups #62,
ST1, #43, #61). Qwen3-0.6B is bound by step overhead, not weight bytes.

## As built (ST7, branch feat/ST7-split-kv)

Split-KV decode attention in the GPU model (#65, D48). Merged into `dev/dec-2026` on 2026-12-22
(PR #168). The kernel is on the [kernels](kernels.md#as-built-st7-branch-featst7-split-kv) page.

| Part | What |
|---|---|
| `GpuKernelOptions::split_kv_chunk` | Keys per range, default 256; 0 turns split-KV off. Used only when the decode kernel is on |
| Workspace | Taken at `create()` for a decode step of `max_seqs` tokens, with as many ranges as the longest allowed context needs, at most 64 (past that the ranges grow) |
| Step | `stage_inputs` records the step's longest context; decode-only steps go through `paged_attention_split`, which runs the old kernel when the context fits one chunk. Mixed prefill steps are not split |
| Log | "attention selected" logs `split_kv_chunk` and `split_kv_max_splits`; `split_kv_chunk()` reports the setting |
| Setting | `split-kv-chunk` (`ULIE_SPLIT_KV_CHUNK`, `--split-kv-chunk`), default 256, read by `ulie serve` ([configuration](../../user-guide/configuration.md)) |

Golden check (RTX A4000, `GpuFallbackGolden`): with every decode step split into 4-key ranges, and
with split-KV off, Qwen3-0.6B, tiny-qwen3, tiny-qwen2.5 and tiny-llama3.2 give the HF greedy ids,
alone and through the engine (`ulie_gpu_golden_tests` 56 passed, 2 skipped: the optional extra
model). One user on Qwen3-0.6B FP32 decodes 2.2x faster at ~3,410 prompt tokens (14.6-16.5 ->
33.0-34.5 tok/s) and 1.6x at ~947; short prompts are unchanged
([results](../../../results/models/2026-12-22-pc-1-split-kv/README.md)).

## As built (ST6, 2026-12-22)

Branch `feat/ST6-mistral` (stacked on `feat/T37-sliding-window`). Mistral needs no new engine
code: it is the Llama layout with T37's sliding window on every layer. Public API unchanged.

| Item | What changed |
|---|---|
| Registry | `MistralForCausalLM` is `kSupported` (was planned v0.2); `supported_architectures()` now ends with it. Bias rule `kFromConfig`, no QK norm, weight map = the Llama layout (no Mistral-only names) |
| Normaliser | `read_mistral_window` in `llama_layout_normaliser.cpp`; `attention_bias: true` refused for Mistral |
| Weight map, CPU forward | Unchanged. The tiny checkpoint's explicit `head_dim` 8 (hidden 8 / 4 heads would give 2) goes through the existing `head_dim` path |

Mistral window rule (transformers 5.24 `MistralConfig` and `MistralAttention`):

| `config.json` | ULIE |
|---|---|
| `sliding_window` absent | 4096 on every layer (MistralConfig's default) |
| `sliding_window: null` | No window (Mistral-7B-Instruct v0.2, v0.3) |
| `sliding_window: N`, N >= 1 | Window N on every layer (Mistral-7B v0.1: 4096); `max_window_layers` stays unset, so `attention_window()` gives N for every layer |
| `sliding_window` 0 or negative | `kInvalidArgument` naming the key; a string or fraction is `kParseError` |
| `use_sliding_window`, `max_window_layers`, `layer_types` | Not Mistral keys; transformers ignores them. Accepted only when they agree (`use_sliding_window` equal to "window set", `max_window_layers` 0 when a window is set, `layer_types` all `sliding_attention` or all `full_attention` to match); otherwise `kUnsupported`, so ULIE never runs a different model from transformers |
| `attention_bias: true` | `kUnsupported`: transformers' Mistral builds q/k/v/o without bias whatever the key says |
| Other keys | The shared Llama-layout rules (RoPE `default` / `llama3`, SiLU only, no MLP bias, no quantization) |

Tests (written and run failing first, then the code):

| Test | What |
|---|---|
| `tests/unit/models/model_config_test.cpp` | Real configs of Mistral-7B v0.1 (window 4096), Instruct v0.2 (null), Instruct v0.3 (vocab 32768) and the tiny Mistral (`tests/data/configs`, revisions in its README); window set, null, absent; agreeing and contradicting extra keys; key/value heads absent and null; bad values; attention bias; shared refusals |
| `arch_registry_test.cpp` | Mistral supported; the supported list names four architectures |
| `real_model_config_test.cpp` | The tiny Mistral's config and weights validate from the HF cache |
| `golden_forward_test.cpp`, `golden_tokenizer_test.cpp` | New slugs `tiny-mistral` (`trl-internal-testing/tiny-MistralForCausalLM-0.2`, no window) and `tiny-mistral-swa` (`config_overrides: {sliding_window: 3}`, so the window matters on every prompt) |

Golden result (CPU preset, GCC Release, OpenBLAS, 2026-12-22; goldens generated with
`make_goldens.py` into a staging folder outside the repo, linked into a scratch copy for the run):
greedy ids exact on all 8 prompts for both slugs, paged bit-identical to contiguous, embedding
bit-exact; worst use of the limit 0.062 (tiny-mistral, `long` final norm) and 0.051
(tiny-mistral-swa, `long` final norm). The two goldens give different greedy ids, so a window
that is ignored fails the swa one. Regenerating gave byte-identical files. The golden files
come in their own pull request, because only Santhosh locks goldens (D27); until it is merged, the
two forward and eight tokenizer golden cases fail with "missing golden manifest".

The GPU part came with [T38](kernels.md#as-built-t38-2026-12-24); the Mistral-7B run on the A4000 is
T39 (D47).

## As built (ST9, 2026-12-24)

16-bit GPU weights without an FP32 host copy (#169).

| Part | What |
|---|---|
| `GpuLlamaModel::load(dir, device, limits, logger, kernels)` | With `bf16` or `f16`: opens the checkpoint, validates it, and converts each large tensor from its file dtype to the upload buffer 4 Mi elements at a time; pages already read are released. With `f32`: the FP32 host model as before, freed after the upload |
| `create(host, ...)` | Unchanged for callers; both go through one upload routine that reads tensors by Hugging Face name |
| `convert_tensor_to_half` (`cpu/weight_store.h`) | Equal to widening to FP32 and rounding to nearest even; the same dtype is a plain copy |
| `make_layer_shape`, `make_inv_freq` | Taken out of `LlamaCpuModel::from_parts`, shared by both models |
| `ulie serve` | On a GPU reads only `config.json` before the weights go to the device |
| `ulie bench` | The FP32 host copy is made for the FP32 golden gate and freed after it; the benchmark model loads from the files |
| Log | "model on gpu" has `weights_from`: `checkpoint` or `f32 host copy` |

To get the old path: `gpu-weight-dtype f32`.

Checked on the RTX A4000: `GpuLlamaModel.LoadEqualsCreateBitForBit` (4 families, FP32, BF16 and FP16,
files that mix three dtypes) gives identical logits; `ctest -LE golden` 906 of 906 (20 skipped);
`ulie_gpu_golden_tests`, which now load this way, 94 of 94 (4 skipped). Peak host memory with
Qwen2.5-3B: 12,356-17,767 -> 595 MiB ([results](../../../results/models/2026-12-24-pc-1-direct-16bit-load/README.md)).

## As built (ST1, branch feat/ST1-decode-graphs)

Decode steps replayed from CUDA or HIP graphs (#60). A decode step of Qwen3-0.6B launches about 500
kernels (700 with BF16 weights); a graph launches them with one call.

| Part | What |
|---|---|
| `queue_step` | Everything between staging and the wait: input copy, forward, logits and counter copies. It depends only on the step's shape, the model and device memory (D29), so the same code runs eagerly and under capture |
| `StepShape` | What the host passes by value: tokens, sequences, logit rows, split-KV range count, tiles. One graph per shape. Batch sizes are not padded to larger buckets: a padded GEMM may use another kernel, and then replay would not equal eager bit for bit |
| Per-step values | Ids, positions, page table, slots and the split-KV range length are read from the input block at its fixed address |
| Capture policy | A shape gets its graph at its third use, because a capture costs one to two eager steps (4-45 ms on Qwen3-0.6B) and a graph holds 4-6 MiB of GPU memory. At most 16 graphs; the least recently used goes first |
| Not in graphs | Steps with prefill tokens, traced steps, and every step when the decode kernel is off |
| Fallback | Any capture or launch failure logs "decode graphs failed; decode steps run eagerly" once, drops the graphs and runs that step and all later ones eagerly |
| Setting | `decode-graphs` (`ULIE_DECODE_GRAPHS`, `--decode-graphs`): `auto`, `on`, `off`. `auto` is on with CUDA and off with HIP until a replay has run on an AMD card. "decode graphs selected" logs the choice; `graph_stats()` counts captures and launches |

Sampling stays on the host (#43): the graph copies the logit rows to pinned memory and the step
still waits once for the stream.

On the RTX A4000, graphs off -> on: Qwen3-0.6B BF16 decodes 88 -> 103 tok/s for one user and
468 -> 564 tok/s for eight. Qwen2.5-3B BF16 gains a little (29.6 -> 31.8 tok/s), Qwen3-0.6B FP32
nothing clear ([results](../../../results/models/2026-12-25-pc-1-decode-graphs/README.md)).

## As built (T39, branch feat/T39-int8-weights)

INT8 weights made at load time (#50, [RFC-0007](../../rfcs/0007-int8-weights-at-load-time.md), in review), the
fallback D47 names for Mistral-7B on a 16 GB card.

| Part | What |
|---|---|
| Format (`quantize_q8.h`) | Groups of 32 weights along a row: 32 int8 values and one FP16 scale, 34 bytes instead of 64 in BF16. GGUF's Q8_0 rounding rule. Values and scales in two arrays |
| `upload_q8` | Widens, quantises and copies some rows at a time from the checkpoint, on the ST9 path: no full copy on the host |
| Steps of up to 32 tokens | `gemm_q8` multiplies straight from the packed weights and sums in FP32 |
| Larger steps | `dequant_q8` widens rows into a 32 MB buffer, then the FP32 GEMM runs |
| Not quantised | Embedding and LM head (16 bits), norms, biases, activations |
| Setting | `gpu-weight-dtype int8`; `auto` never picks it |

On the RTX 3050 (sm_86, 2026-12-26), Qwen3-0.6B with INT8 weights gives the Hugging Face ids on 6 of 8
golden prompts, 109 of 128 steps; the first differences are at gaps of 0.024 and 0.127 between the two
best tokens. One rough speed run, BF16 -> INT8: decode 56 -> 60 tok/s, prefill 1,808 -> 1,383, eight
users 261 -> 176. Mistral-7B itself still has to run on the RTX A4000 (#187).

## As built (T46, branch feat/T46-int4-loader)

INT4 weight-only checkpoints in GPTQ and AWQ form. The loader gives neutral data; the CPU model widens
it to FP32, so a whole INT4 model runs without a GPU. The GPU layout and kernels are T45, T47 and T48.

| File | Job |
|---|---|
| `int4_config`, `int4_config_reader` | Read `quantization_config`; refuse what is not built |
| `int4_weights` | Unpacks one matrix into `Int4Weights`; `dequantize_int4` gives FP32 |
| `int4_checkpoint` | Reads `config.json` of an INT4 model; checks all tensors and lists every problem |

### INT4 checkpoints

`weight = scale * (code - zero)`. In = input columns, out = output rows, g = groups. Eight 4-bit values
share one `i32`, low bits first.

| Tensor | GPTQ v1, v2 | AWQ `gemm` |
|---|---|---|
| `qweight` | `[in / 8, out]`, a word holds 8 neighbouring inputs | `[in, out / 8]`, a word holds outputs 0, 2, 4, 6, 1, 3, 5, 7 |
| `qzeros` | `[g, out / 8]`, outputs in order; v1 stores zero - 1, v2 the zero | `[g, out / 8]`, order as `qweight`; the zero itself |
| `scales` | `[g, out]` float | `[g, out]` float |
| `g_idx` | `[in]`: the group of each input. May be missing when `desc_act` is false | None |
| Last group | May be short | Always full |

| `Int4Weights` | Content |
|---|---|
| `codes` | `[out, in]`, two per byte, the even column in the low bits |
| `scales`, `scale_type` | `[out, g]` in FP32, exact; the type in the file, so they can go back without loss |
| `zeros` | `[out, g]`, 0 to 15 |
| `order` | Activation order: the columns group by group. Empty when they are in natural order |

`g_idx` decides, not `desc_act`: codes are stored in the model's column order, and `g_idx` is the only
record of the groups. It must put exactly `group_size` columns in each group.

| Refused | Why |
|---|---|
| Other methods, bits other than 4, AWQ `gemv` and others, Marlin | Other layouts |
| `dynamic`, `lm_head: true`, `rotation`, `activation`, `adapter` | They change the weights or the layout |
| AWQ without a `version`, or `zero_point: false` | The file does not say how to read it |
| A GPTQ v1 zero point stored as 15 | AutoGPTQ reads 16, GPTQModel reads 0. The file is probably damaged too: [AutoGPTQ](https://github.com/AutoGPTQ/AutoGPTQ/blob/9f7d37072917ab3a7545835f23e808294a542153/auto_gptq/nn_modules/qlinear/qlinear_cuda.py#L169-L177) overwrites the zero points after a 0 in the same word. Ways out: a symmetric file, `gptq_v2` or AWQ |
| `sym: true` with a zero point other than 8 | The file contradicts itself. The message names the likely cause: v2 words without the label (9), v1 words labelled v2 (7), or a wrong `sym` |
| A bias that the model does not have, unless it is all zeros | It would change the output |
| A projection with both `weight` and `qweight` | Two sources for one weight |

**Biases of zeros (2026-12-31).** AutoGPTQ up to 0.7.1 creates every packed layer with a bias, also where the
model has none ([source](https://github.com/AutoGPTQ/AutoGPTQ/blob/v0.7.1/auto_gptq/modeling/_utils.py#L111)),
and writes it as zeros. `validate_int4_weights` accepts such a tensor when it belongs to a packed projection
and has the right shape, a float type and only zeros, and logs one line with their number (`zero bias tensors
ignored`). Any other value is an error that names the tensor. Only these biases are read (0.55 MB in the
Qwen2 file below), before any memory is taken. The memory plan and the GPU upload go by the names of
`expected_weights`, so they never see them.

A 4-bit step times an FP16 or BF16 scale is exact in FP32. AutoAWQ multiplies in FP16, which is the same
number rounded once.

`parse_model_config` and `load_model_config` still refuse `quantization_config`. On a GPU these files stay in
INT4 (T47, below); the settings `f32`, `bf16`, `f16` and `int8` are refused for them.

Formats read from (no code copied):

| Source | Licence |
|---|---|
| [AutoGPTQ](https://github.com/AutoGPTQ/AutoGPTQ/tree/9f7d37072917ab3a7545835f23e808294a542153) | MIT |
| [GPTQModel](https://github.com/ModelCloud/GPTQModel/tree/e5755ff12d695dece83f0ab32c9da1e89a1e3087) | Apache-2.0 |
| [AutoAWQ](https://github.com/casper-hansen/AutoAWQ/tree/88e4c76b20755db275574e6a03c83c84ba3bece5) | MIT |
| [vLLM](https://github.com/vllm-project/vllm/tree/a072c124bf6ad490609466d358139f2653c2b32b) | Apache-2.0 |
| [Transformers](https://github.com/huggingface/transformers/tree/312d00aad03056da5ae56c1302b5db594b92e711) | Apache-2.0 |

Results on the CPU, 2026-12-29:

| Model | Every projection unpacks | 21 sampled weights equal the Python reference | 32 greedy tokens equal Transformers |
|---|---|---|---|
| Qwen2.5-0.5B-Instruct-GPTQ-Int4 | 168 of 168 | Bit for bit | 3 of 3 prompts (same text) |
| Qwen2.5-0.5B-Instruct-AWQ | 168 of 168 | Bit for bit | 3 of 3 prompts (same text) |
| Qwen3-4B-AWQ | 252 of 252 | Bit for bit | Not run: FP32 needs about 16 GB |
| Qwen2-0.5B-Instruct-GPTQ-Int4 (2026-12-31) | 168 of 168; 96 zero biases ignored | Bit for bit | Not run |

The reference is [tools/int4](../../../tools/int4/README.md); Transformers ran in FP32 on its weights. Not
tested on a real file: a Qwen3 GPTQ INT4 checkpoint (we found no small official one), activation order,
`gptq_v2` and asymmetric GPTQ. Unit tests cover the last three.

## As built (T47, branch feat/T47-int4-direct)

A GPTQ or AWQ checkpoint on the GPU keeps its projections in INT4. A local draft of RFC-0008 (in review); the
kernels are on the [kernels](kernels.md) page. No GPU has run it yet.

| Part | What |
|---|---|
| `pack_q4` | One layout from both formats, without changing a value. Refuses activation order (`desc_act`), other group sizes, and scales that neither FP16 nor BF16 holds |
| `GpuLlamaModel::load` | Packs and uploads one projection at a time, into one buffer each |
| Not in INT4 | Embedding and LM head, and a projection the file left as a float: 16 bits. Norms and biases: FP32 |
| Setting | `auto` or `int4`; other values are refused for these checkpoints, `int4` for all others |
| Scratch memory | 32 MB for widened rows, only when a step may have more rows than `q4_direct` takes |
| Scratch memory with `q4_tensor_core` (T48) | In place of the 32 MB: the activations in BF16 tiles, `q4_tile_values(max tokens, widest projection)` values of 2 bytes. That is 38 MiB for 2,048 tokens and 9,728 columns |

## As built (T49, branch feat/T49-memory-fit)

Says before loading whether a model fits on the GPU, and how much context is left (D32, NFR-R01). It knows
every weight type, also GPTQ and AWQ checkpoints (T47).

| Part | What |
|---|---|
| `plan_memory` (`memory_plan.h`) | The bytes of every buffer `GpuLlamaModel` takes, from `config.json`, the dtypes and the step limits: weights, KV blocks, workspace. Host code; no GPU needed |
| `check_memory_fit` (`memory_fit.h`) | Runs before anything large is allocated or read. Logs "memory plan" (below) and refuses a model that cannot fit |
| `options_that_fit` | The settings the refusal names: a smaller KV cache, `gpu-kv-dtype int8`, smaller weights, and smaller steps only when nothing else helps. They leave 256 MiB for the driver |
| `explain_out_of_memory` | Adds the same numbers and settings to an allocation that fails later |
| `GpuMemoryCheck` (`gpu/gpu_memory_check.h`) | Connects the three to `GpuLlamaModel::load` and `create` |
| `int4_weight_bytes` (`memory_plan_int4.h`) | The size of an INT4 weight after RFC-0008 (in review): codes, scales and zero points in one buffer |
| `int4_layout` (`int4_checkpoint.h`) | What the plan needs from a GPTQ or AWQ checkpoint before its weights are read: the group size, symmetric or not, and the projections left as floats. The scratch memory depends on the INT4 kernels that were chosen: 32 MiB for widened rows, or the activations in BF16 tiles for `q4_tensor_core`, and both for `q4_widen_bf16` |

"memory plan" holds the bytes for weights, KV cache and workspace, the free bytes, the KV bytes per
token, the KV block size, the blocks and tokens in the cache, and the largest `kv-cache-mib` that fits.

**When a model is refused.** A model that would fit must not be refused, and the free memory that a
driver reports is not exact:

| The plan is | Answer |
|---|---|
| at most the free memory | Load |
| more than the whole card | Refuse |
| in between | Ask the driver for that many bytes once and give them back. It says no: refuse. It says yes: load, with a warning |

The last row is for drivers like the one under WSL2. There, an idle RTX 3050 with 6143 MiB reports
5153 MiB free, but 5888 MiB run at full speed (about 110 GB/s). And an allocation did not fail up to the
8960 MiB tried: what does not fit goes to system memory, at about 20 GB/s. Before this check, a KV cache of
8192 MiB "loaded" on that card. So under WSL2 a model in the last row starts, may be slow, and says so in
the log.

**Checked so far** on the RTX 3050 (WSL2, 2026-12-29), against the v0.2 program with Qwen3-0.6B, nine
runs over FP32, BF16, FP16 and INT8 weights, FP32 and int8 KV, and `kv-cache-mib` 512 to 4096:

| Compared | Difference |
|---|---|
| Weights and KV cache, plan and program log | 0 bytes |
| nvidia-smi and the plan in whole 2 MiB pages | 91 to 99 MiB: the CUDA context, kernel code and cuBLAS |
| nvidia-smi and the plain sum of the buffers | 144 to 290 MiB (2.6 to 13.7 %), mostly page rounding |

Not run yet on a GPU: the check inside `GpuLlamaModel`, `GpuMemoryPlan.*` and
`GpuInt4Model.TheMemoryPlanEqualsWhatIsAllocated` (plan against allocated bytes, workspace included), and
the refusal of Qwen2.5-3B in BF16 on the 6 GB card.

## Decisions

D14, D32, [ADR-0009](../../adr/0009-model-architecture-registry-and-scope.md).
How to add one: [developer-guide/adding-a-model.md](../../developer-guide/adding-a-model.md).
