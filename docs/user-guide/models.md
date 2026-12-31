# Models

**Owner:** Santhosh · **Status:** planned · **Last updated:** 2026-12-30 · **Applies to:** v0.1.0-v0.6.0 (December 2026)

> **Planned for v0.1.0 to v0.6.0.** "Supported" will mean: greedy output checked against Hugging Face
> `transformers` with locked golden tests ([testing](../developer-guide/testing.md)). Until a row
> says "verified", treat it as planned. Version contents: [plan/scope.md](../plan/scope.md).

## What ULIE runs

Decoder-only text LLMs: text in, text out. ULIE does not run image, speech or embedding models,
and it does not train or fine-tune models.

## 1. Model size

ULIE runs any model that fits in the memory you have (D32). Before loading, it prints the memory
it needs for weights, KV cache and workspace. If the model does not fit, it stops and suggests fixes.
This is the log line "memory plan" ([running](running.md#2-start-up-sequence-ulie-serve)). On a GPU its
`max_kv_cache_mib` and `max_kv_tokens` say how large the KV cache can be. On the CPU it compares the FP32
weights and the KV cache with the free memory; this check is skipped on macOS.
v0.1 and v0.2 load FP32/FP16/BF16 weights, so large models need large memory. INT4 weight-only
models (GPTQ, AWQ, GGUF Q4_K) arrive in v0.3. Larger MoE models can keep some experts on the CPU
(v0.5).

## 2. Format

| Format | Version | Notes |
|---|---|---|
| Hugging Face safetensors (single file or sharded with index) | v0.1 | Memory-mapped. Every tensor name, shape and dtype is checked; unknown or missing tensors are errors |
| `config.json`, `generation_config.json` | v0.1 | Normalised into one internal config. Settings ULIE has not built yet (RoPE types other than `default` and `llama3`, activations other than SiLU, quantization) stop loading with a message naming the key. An end-of-sequence id outside the vocabulary stops loading too. Sampling settings in `generation_config.json` are read but never applied by themselves |
| `tokenizer.json`, chat template from `tokenizer_config.json` | v0.1 | Through the Hugging Face tokenizers library (Rust C shim) |
| Pre-quantized INT4 checkpoints (GPTQ, AWQ) | v0.3 | Weight-only INT4: GPTQ v1 and v2, AWQ version `gemm`. The extra biases of zeros in files of AutoGPTQ up to 0.7.1, such as the official Qwen2 ones, are ignored. On a GPU the projections stay in 4 bits; it takes groups of 32, 64, 128 or a whole row, without an activation order (`desc_act`). On the CPU any group size and order load, but run as FP32 and need FP32 memory. Not run on a GPU yet |
| GGUF | v0.3 | On the CPU, in all four model commands: architecture `qwen3`, one file, tensor types F32, F16, BF16, Q8_0, Q4_K, Q5_K, Q6_K, widened to FP32 at load. Files from older and current llama.cpp versions (four dimensions for every tensor, since December 2026). Needs the model's `tokenizer.json` beside it ([how](running.md#1c-run-a-gguf-file-cpu-rfc-0009)) |

## 3. Architectures

| Family | Example checkpoints | Version | Note |
|---|---|---|---|
| Qwen3 (dense) | Qwen3-0.6B (reference model), larger Qwen3 dense models | v0.1 | Llama layout |
| Qwen2.5 | Qwen2.5-0.5B-Instruct and larger | v0.1 | Llama layout |
| Llama 3 / 3.1 / 3.2 | Llama-3.2-1B-Instruct and larger | v0.1 | Llama layout |
| Mistral | Mistral-7B v0.1, Mistral-7B-Instruct v0.2 and v0.3 | v0.2 | Llama layout; `sliding_window` on every layer, on the CPU and the GPU. Tiny random Mistral equals HF on both |
| SmolLM | SmolLM2 checkpoints | Easy add | Same layout; added through the registry |
| MoE: Qwen3-MoE, Mixtral, OLMoE, Qwen1.5-MoE | OLMoE-1B-7B or Qwen1.5-MoE-A2.7B (small proof) | v0.5 | Larger ones with CPU-expert offload or a rented GPU |
| Gemma, Phi | n/a | Not planned yet | Small differences; can be added through the registry on request |
| DeepSeek V3 (MLA + MoE) | n/a | After v1.0 | Needs MLA |
| Qwen3.5 (hybrid linear attention) | n/a | v1.x | Needs linear attention |
| Mamba, RWKV, T5/BART, encoder-only, image and speech models | n/a | Not planned | Outside "What ULIE runs" |

Other requests: use the "model request" issue form. Gated checkpoints (such as Llama) need you to
accept the licence on Hugging Face first. ULIE never downloads models itself.

## 4. Attention and building blocks

| Block | Version |
|---|---|
| Multi-head attention (MHA), grouped-query (GQA), multi-query (MQA) | v0.1 |
| RoPE | v0.1 |
| Paged attention (paged KV cache) | v0.1 |
| RMSNorm | v0.1 |
| SiLU / SwiGLU MLP | v0.1 |
| Sliding-window attention | v0.2 |
| MoE routing | v0.5 |
| Multi-head latent attention (MLA) | After v1.0 |
| Linear and hybrid attention | v1.x |

## 5. Dtypes per device

| Device feature | What ULIE does |
|---|---|
| BF16 model on a device without BF16 | Refuses with a clear message unless `--dtype fp16` or `auto` is set; never converts silently |
| FP16 overflow risk on some models | Listed per model in this page once tested |
| FP8 KV cache on a GPU without FP8 math (such as Ampere) | Experimental in v0.3 |
| CPU | FP32 compute; FP16/BF16 weights converted on load |

## 6. Verified models table

Filled in during the testing window (2026-12-20 to 2026-12-24).

| Model | Device | Dtype | Greedy match vs HF | Date | Tested by | Notes |
|---|---|---|---|---|---|---|
| Qwen3-0.6B | CPU | FP32 | untested | | Santhosh | |
| Qwen3-0.6B | NVIDIA | FP16 | untested | | Santhosh | |
| Qwen3-0.6B | AMD | FP16 | untested | | Santhosh | Only if a rented AMD run happens |
| Qwen3-14B | NVIDIA RTX A4000 16 GB | INT4 | untested | | Santhosh | Proof point (v0.3) |
| A 4B-8B model (chosen by measured fit) | NVIDIA RTX 3050 6 GB | INT4 | untested | | Santhosh | Proof point (v0.3); context limit to be stated after measuring |

## Adding a model

See [developer-guide/adding-a-model.md](../developer-guide/adding-a-model.md).
