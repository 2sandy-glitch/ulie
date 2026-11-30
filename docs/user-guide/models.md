# Models

**Owner:** Santhosh · **Status:** planned · **Last updated:** 2026-11-30 · **Applies to:** v0.1.0 (December 2026)

> **Planned for v0.1.0.** "Supported" will mean: greedy output checked against Hugging Face
> `transformers` with locked golden tests ([testing](../developer-guide/testing.md)). Until a row
> says "verified", treat it as planned.

## 1. Model size

ULIE runs any model that fits in the memory you have (D32). Before loading, it prints the memory
it needs for weights, KV cache and workspace. If the model does not fit, it stops and suggests fixes.
In v0.1.0 weights are FP32/FP16/BF16, so large models need large memory. INT4 weight-only models
(for example 32B or 70B on 24/48 GB cards) are a v1.0 Must, after December.

## 2. Format

| Format | v0.1.0 | Notes |
|---|---|---|
| Hugging Face safetensors (single file or sharded with index) | Must | Memory-mapped. Every tensor name, shape and dtype is checked; unknown or missing tensors are errors |
| `config.json`, `generation_config.json` | Must | Normalised into one internal config |
| `tokenizer.json`, chat template from `tokenizer_config.json` | Must | Through the Hugging Face tokenizers library (Rust C shim) |
| GGUF | No | After v0.1.0 |
| Pre-quantized checkpoints (GPTQ, AWQ) | No | After v0.1.0 (INT4 is a v1.0 Must) |

## 3. Architectures

The v0.1.0 family is the Llama layout: RMSNorm, RoPE, grouped-query attention, SiLU-gated MLP.

| Family | Example checkpoints | v0.1.0 | Status |
|---|---|---|---|
| Qwen3 (dense) | Qwen3-0.6B (reference model), larger Qwen3 dense models | Must | Planned |
| Qwen2.5 | Qwen2.5-0.5B-Instruct and larger | Must | Planned |
| Llama 3 / 3.1 / 3.2 | Llama-3.2-1B-Instruct and larger | Must | Planned |
| Mistral | Mistral-7B-Instruct | Stretch | Planned |
| MoE (Qwen3-MoE, Mixtral) | n/a | No | After v0.1.0 |
| Others | n/a | No | Ask with the "model request" issue form |

Gated checkpoints (such as Llama) need you to accept the licence on Hugging Face first. ULIE never
downloads models itself in v0.1.0.

## 4. Dtypes per device

| Device feature | What ULIE does |
|---|---|
| BF16 model on a device without BF16 | Refuses with a clear message unless `--dtype fp16` or `auto` is set; never converts silently |
| FP16 overflow risk on some models | Listed per model in this page once tested |
| CPU | FP32 compute; FP16/BF16 weights converted on load |

## 5. Verified models table

Filled in during the testing window (2026-12-20 to 2026-12-24).

| Model | Device | Dtype | Greedy match vs HF | Date | Tested by |
|---|---|---|---|---|---|
| Qwen3-0.6B | CPU | FP32 | untested | | Santhosh |
| Qwen3-0.6B | NVIDIA | FP16 | untested | | Santhosh |
| Qwen3-0.6B | AMD | FP16 | untested | | Santhosh |

## Adding a model

See [developer-guide/adding-a-model.md](../developer-guide/adding-a-model.md).
