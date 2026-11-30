# 7. Model support

**Status:** 🟢 v1.0 draft, 2026-11-24, accepted pending owner review · **Built from:** [model-architectures](../research/domains/model-architectures.md), [model-formats-and-loading](../research/domains/model-formats-and-loading.md), [quantization-and-optimization](../research/domains/quantization-and-optimization.md), [llama-cpp](../research/engines/llama-cpp.md), [testing-and-benchmarking](../research/domains/testing-and-benchmarking.md), [recommended-stack](../research/recommended-stack.md) sections 5 and 8, [feasibility](../research/feasibility.md), decisions [D11](../decisions.md), [D14](../decisions.md), [D15](../decisions.md), [ADR-0006](../adr/0006-tokenizer-hf-tokenizers-via-c-shim.md), [ADR-0009](../adr/0009-model-architecture-registry-and-scope.md), [ADR-0010](../adr/0010-model-formats-safetensors-then-gguf.md), [ADR-0021](../adr/0021-testing-and-benchmarking-approach.md), [architecture §4.5](../design-history/architecture.md)

> **Amendment 2026-11-30 (Santhosh; D23-D35).** This PRD is now a detailed requirements reference under the doc freeze ([D25](../decisions.md)). Where it disagrees with the December plan, the plan wins: v0.1.0 scope and dates are in [plan/scope.md](../plan/scope.md) and [plan/timeline.md](../plan/timeline.md) ([D26](../decisions.md)); M1-M5 are now the long-term [roadmap](../plan/roadmap.md). Any model size that fits the device is in scope; INT4 weight-only (FR-M73) is a v1.0 Must, aimed at 32B/70B on 24/48 GB cards ([D32](../decisions.md)). v0.1.0 covers the Llama-layout family (Qwen3, Qwen2.5, Llama 3).

This section owns the **FR-M** requirements: which models ULIE runs, how it finds and reads
them, how it turns text into tokens, how it builds chat prompts, and which number formats
(precisions and quantization types) it accepts.

## 7.1 The idea in plain English

- Supporting Llama does not mean Qwen loads. A model counts as **supported** only when it has a
  registry entry **and** a passing correctness test. "Supported" always means "tested".
- About half of the downloads of the top text models use one layout, the **Llama layout**
  (RMSNorm, RoPE, grouped-query attention, SwiGLU). Qwen3, Qwen2.5, Llama 3 and Mistral differ only
  in a few switches. ULIE builds that layout well first
  ([model-architectures F1, F2](../research/domains/model-architectures.md)).
- New models mix layer types (sliding window, linear attention, Mamba). So each layer declares
  the cache it needs from day one, even though v1 only builds two cache kinds
  ([ADR-0009](../adr/0009-model-architecture-registry-and-scope.md)).
- ULIE reads **safetensors** first and **GGUF** later in v1. It never reads pickle files
  ([D15](../decisions.md)).
- ULIE **reuses** the Hugging Face tokenizer and a C++ Jinja engine for chat templates. A wrong
  token id fails silently, so we use the reference code ([D11](../decisions.md)).
- C++ has no "fall back to Hugging Face Transformers" escape hatch, unlike vLLM. Every
  architecture we support is code we write and test, so the list stays short and usage-driven
  ([model-architectures F7](../research/domains/model-architectures.md)).

### Priorities and milestones
Priorities are Must / Should / Could / Later / Won't. M1-M5: see [README](README.md#milestones).

## 7.2 Model scope at a glance

| Family / feature | Example models | What it needs | Priority | First milestone |
|---|---|---|---|---|
| Llama-layout dense: Qwen3 | Qwen3-0.6B (first model) | QK-norm, GQA, tied embeddings, RoPE θ=1M | Must | M1 |
| Llama-layout dense: Qwen2 / Qwen2.5 | Qwen2.5-0.5B, Qwen2.5-1.5B-Instruct | QKV bias | Must | M2 |
| Llama-layout dense: Llama 3.x | Llama-3.2-1B-Instruct, SmolLM2-135M (CI) | `llama3` RoPE scaling | Must | M4 |
| Llama-layout dense: Mistral | Mistral-7B-Instruct-v0.3 | Same block as Llama; sliding window only if the config sets it (FR-M07) | Must | M4 |
| Llama-layout dense: SmolLM3 | SmolLM3-3B | NoPE layers (FR-M04) | Should | M4 |
| Reasoning models | Qwen3-0.6B (thinking on by default), DeepSeek-R1-Distill-Qwen-1.5B | No new layers; `enable_thinking` in the template; `<think>` markers | Must | M2 |
| Per-layer sliding window (`layer_types`) | Mistral 7B, tiny random checkpoints | `SlidingKV` cache kind | Should | M4 |
| Mixture of Experts, softmax top-k | Qwen3-MoE (tiny random in CI), OLMoE-1B-7B, Mixtral | Router, naive expert compute | Should | M4 |
| GPT-2 | gpt2 (124M) | Learned positions, LayerNorm, GELU, fused Conv1D weights | Could (warm-up only) | M1 |
| Hybrid linear attention | Qwen3.5-0.8B / 2B (text path) | `State` cache kind, Gated DeltaNet kernels | Later (first after v1) | after v1.0 |
| Mamba-2 hybrids | granite-4.0-h-tiny, Nemotron-H | `State` cache kind, Mamba-2 kernels | Later | after v1.0 |
| Gemma 3/4 extras, gpt-oss, MLA (DeepSeek/Kimi/GLM), vision | Gemma 4 E2B, gpt-oss-20b, Qwen3-VL-2B | Sandwich norms, softcap, sinks, MXFP4, `Latent` cache, vision encoder | Later | after v1.0 |
| Encoder-decoder, pure Mamba, RWKV, diffusion LMs | T5, FLAN-T5, mamba2-130m | Separate execution model | Won't | n/a |

Source: [ADR-0009](../adr/0009-model-architecture-registry-and-scope.md), [model-architectures
recommendation](../research/domains/model-architectures.md), [feasibility §1-2](../research/feasibility.md).
Why the order: Llama-layout dense is about 51 % of downloads among the top 100 text repos with a
known architecture; hybrids are the fastest-growing group but their kernels are young
([model-architectures F2](../research/domains/model-architectures.md)).

## 7.3 Architectures and layer features

| ID | Requirement | Priority | How verified | First milestone | Source |
|---|---|---|---|---|---|
| FR-M01 | Run the Llama-layout dense block: RMSNorm, RoPE, MHA/GQA/MQA as one attention op with an `n_kv_heads` parameter, SwiGLU MLP, tied or untied embeddings. First model: Qwen3-0.6B, with QK-norm | Must | Golden test (FR-M40) on Qwen3-0.6B, CPU FP32 | M1 | [ADR-0009](../adr/0009-model-architecture-registry-and-scope.md), [model-architectures F1, F3](../research/domains/model-architectures.md) |
| FR-M02 | Support the Qwen2 / Qwen2.5 switch (QKV bias). Qwen2.5-1.5B-Instruct is the main reference model for GPU numbers | Must | Golden test on Qwen2.5-0.5B (CPU) and Qwen2.5-1.5B-Instruct (T4, FP16) | M2 | [ADR-0009](../adr/0009-model-architecture-registry-and-scope.md), [nfr.md REF-T](../nfr.md) |
| FR-M03 | Support Llama 3.x (`llama3` RoPE scaling). CI uses an Apache-licensed Llama-layout model (SmolLM2-135M) and tiny random checkpoints, because Llama 3.2 is gated. The Llama-3.2-1B golden test runs only in comparison-marked jobs, locally or in CI with the HF token as a CI secret ([ADR-0022](../adr/0022-licence-and-dependency-licence-policy.md) §5) | Must | Tiny random `LlamaForCausalLM` golden test in CI; Llama-3.2-1B golden test in a comparison job, logged | M4 | [model-architectures F8](../research/domains/model-architectures.md), [feasibility risk 10](../research/feasibility.md), [ADR-0021](../adr/0021-testing-and-benchmarking-approach.md) |
| FR-M04 | Support per-layer RoPE on/off (NoPE layers, SmolLM3) and partial rotary (`partial_rotary_factor`) | Should | Tiny random checkpoints with these settings pass the golden test | M4 | [model-architectures F4](../research/domains/model-architectures.md) |
| FR-M05 | RoPE scaling types `default`, `linear`, `llama3` and `yarn` are built. Each type only changes how the host builds the cos/sin table; one RoPE kernel serves all. `longrope`, `dynamic` and `mrope` are refused with a clear error until built | Must (`default` at M1; others at M4) | Unit test: each table builder matches the HF `transformers` table within 1e-6. Refusal test for each unbuilt type | M1 | [model-architectures F4](../research/domains/model-architectures.md) |
| FR-M06 | The RoPE pair layout (rotate-half vs interleaved) is part of each registry entry, never guessed | Must | Golden test fails if the layout is swapped (negative test) | M1 | [model-architectures F4](../research/domains/model-architectures.md) |
| FR-M07 | Per-layer sliding window from `layer_types` (or a model-wide `sliding_window`): attention mask plus a `SlidingKV` cache that frees blocks older than the window | Should | Tiny random model with mixed sliding/full layers matches HF; KV block count stays bounded on a long run | M4 | [ADR-0009](../adr/0009-model-architecture-registry-and-scope.md), [model-architectures F3](../research/domains/model-architectures.md) |
| FR-M08 | Mixture of Experts with a softmax top-k router (`norm_topk_prob` true or false). Expert compute starts naive (gather, run MLP, scatter) behind one MoE op, so a grouped GEMM can replace it later | Should | tiny-Qwen3MoeForCausalLM golden test in CPU CI; OLMoE-1B-7B golden test on a T4; MoE speed reported, including misses | M4 | [ADR-0009](../adr/0009-model-architecture-registry-and-scope.md), [model-architectures F5](../research/domains/model-architectures.md) |
| FR-M09 | MoE router extras: shared experts, sigmoid scoring with bias (`noaux_tc`), group limits, dense first layers, `routed_scaling_factor` | Could | Tiny random checkpoints for each option pass the golden test | M5 | [model-architectures F5](../research/domains/model-architectures.md) |
| FR-M10 | Grouped-GEMM MoE kernel behind the same MoE op as FR-M08 | Could | Same golden test; speed vs naive path reported | M5 | [recommended-stack §6](../research/recommended-stack.md) |
| FR-M11 | Reasoning models need no new layers. The registry entry names the model's think markers (for example `<think>` / `</think>`) so the API layer can split `reasoning_content` from the answer (the API field itself is owned by FR-A, [section 9](api.md)) | Must | Streaming test: markers found and split on Qwen3-0.6B (M2) and DeepSeek-R1-Distill-Qwen-1.5B (M4) | M2 (M4) | [model-architectures F6](../research/domains/model-architectures.md), [ADR-0009](../adr/0009-model-architecture-registry-and-scope.md) |
| FR-M12 | GPT-2 as an optional warm-up model (learned positions, LayerNorm, GELU, transposed Conv1D weights) | Could | Golden test on gpt2 (124M), CPU | M1 | [ADR-0009](../adr/0009-model-architecture-registry-and-scope.md) |
| FR-M13 | Hybrid linear-attention models (Qwen3.5 text path, Gated DeltaNet + gated full attention), using the `State` cache kind | Later | Planned after v1: golden test on Qwen3.5-0.8B | after v1.0 | [feasibility §2](../research/feasibility.md), [model-architectures F6](../research/domains/model-architectures.md) |
| FR-M14 | Mamba-2 hybrids, Gemma 3/4 extras, gpt-oss (sinks, MXFP4), MLA models, vision encoders | Later | Each gets its own done-check when planned | after v1.0 | [model-architectures recommendation](../research/domains/model-architectures.md) |
| FR-M15 | Encoder-decoder models (T5, BART), pure Mamba, RWKV and diffusion LMs are not supported. Their configs fail with the FR-M22 error. Scope owned by NG-06 | Won't | Negative test: a FLAN-T5 config is refused with a clear message | n/a | [ADR-0009](../adr/0009-model-architecture-registry-and-scope.md), [model-architectures F6](../research/domains/model-architectures.md) |
| FR-M16 | Support Mistral (`MistralForCausalLM`) through the Llama-layout builder. The sliding window is handled by FR-M07 when the config sets it | Must | Golden test on a tiny random `MistralForCausalLM` in CI; Mistral-7B-Instruct-v0.3 golden test on a rented GPU | M4 | [ADR-0009](../adr/0009-model-architecture-registry-and-scope.md), [D14](../decisions.md) |

## 7.4 Model registry, config and model interface

| ID | Requirement | Priority | How verified | First milestone | Source |
|---|---|---|---|---|---|
| FR-M20 | An **architecture registry** maps the `architectures` string in `config.json` (or `general.architecture` in GGUF) to one entry: config normaliser, weight-name map (HF and GGUF columns), layer builder, RoPE layout, supported options. Many strings may share one builder (`LlamaForCausalLM`, `Qwen2ForCausalLM`, `Qwen3ForCausalLM`, `MistralForCausalLM` → one dense decoder builder) | Must | Unit test per registry entry | M1 | [ADR-0009](../adr/0009-model-architecture-registry-and-scope.md), [model-architectures F7](../research/domains/model-architectures.md) |
| FR-M21 | A **config normaliser** turns HF config variants into one internal `ModelConfig`: all sizes (layers, hidden size, heads, KV heads, head dim, vocab, intermediate size, norm epsilon), `rope_scaling` / `rope_type` / `rope_parameters`, `layer_types`, `sliding_window`, `tie_word_embeddings`. New sizes of a known family need no code change | Must | Load Qwen3-0.6B and a tiny random Qwen3 with the same code. Unit tests for each config key spelling | M1 | [model-architectures F4](../research/domains/model-architectures.md), [recommended-stack §5](../research/recommended-stack.md) |
| FR-M22 | Unknown architecture, or an unknown config key that changes the maths (for example an unbuilt RoPE type), stops loading with an error that names the key and lists what is supported. Keys that do not change the maths are ignored and logged at debug level | Must | Test with edited configs: unknown architecture, unknown RoPE type, unknown norm type | M1 | [ADR-0009](../adr/0009-model-architecture-registry-and-scope.md), [model-architectures recommendation](../research/domains/model-architectures.md) |
| FR-M23 | **Removed:** duplicate of FR-K10 (per-layer cache spec), which owns the rule, priorities and milestones. Models fill the spec through the registry entry (FR-M20) | Removed | n/a | n/a | [ADR-0009](../adr/0009-model-architecture-registry-and-scope.md), [model-architectures F6](../research/domains/model-architectures.md) |
| FR-M24 | The model interface takes flattened tokens and positions (no batch dimension), has a separate `embed(input_ids)` step and an optional `inputs_embeds` input (hook for later multimodal), and computes logits only for the positions that need them | Must (`inputs_embeds` hook: Should) | Unit test: logits for the last token only equal the matching rows of full logits. Interface review against [architecture §6.3](../design-history/architecture.md) | M1 | [model-architectures recommendation](../research/domains/model-architectures.md) |
| FR-M25 | Layers and KV are sized from **local** head counts, so tensor parallelism can be added without changing model code (the parallel seams themselves are NFR-SC03) | Must | Unit test with an all-ones parallel config | M3 | [distributed-inference](../research/domains/distributed-inference.md), [nfr.md NFR-SC03](../nfr.md), [AR-10](architecture.md) |
| FR-M26 | Read `generation_config.json` when present: EOS token ids and default sampling values. Request values override defaults. Missing file → defaults from the tokenizer's special tokens | Must (EOS); Should (sampling defaults) | Test: Qwen3-0.6B stops on each EOS id listed in its `generation_config.json` | M1 | [model-formats-and-loading F7](../research/domains/model-formats-and-loading.md) |
| FR-M27 | **Removed:** duplicate of AR-15 (adding a model family touches only `src/models/`, Must, M2), which owns the rule | Removed | n/a | n/a | [ADR-0009](../adr/0009-model-architecture-registry-and-scope.md) |

## 7.5 Formats and loading

Parser safety (strict checks, fuzzing, pickle refusal, hashes) is owned by section 2 of
[nfr.md](../nfr.md): NFR-S01 to NFR-S05 and NFR-S09, NFR-S10. This section states what loading
must do; those IDs state how safely it does it.

| ID | Requirement | Priority | How verified | First milestone | Source |
|---|---|---|---|---|---|
| FR-M30 | A `WeightSource` interface hands out named tensors with dtype, shape and layout. Each format has its own reader. Backends never parse files (AR-06) | Must | Code review and include check; the same model loaded from safetensors and GGUF gives the same named tensors for F16 | M1 | [ADR-0010](../adr/0010-model-formats-safetensors-then-gguf.md), [AR-06](architecture.md) |
| FR-M31 | **Safetensors** reader: own C++ code, memory-mapped, sharded checkpoints via `model.safetensors.index.json`. Accepted weight dtypes: F32, F16, BF16, plus the integer dtypes that quantized layouts need (FR-M73). Strictness rules are NFR-S03 | Must | Shapes and checksums of every tensor match a Python dump for Qwen3-0.6B and a sharded tiny model | M1 | [ADR-0010](../adr/0010-model-formats-safetensors-then-gguf.md), [model-formats-and-loading F3, F8](../research/domains/model-formats-and-loading.md) |
| FR-M32 | Map checkpoint names to internal slots per architecture (fused or split QKV and gate-up, tied embeddings, biases). Missing, extra or wrongly shaped tensors are reported by name and stop the load; shapes are checked against the normalised config before any data is copied | Must | Tests with a checkpoint missing one tensor, with one extra tensor, and with one wrong shape | M1 | [model-formats-and-loading F7](../research/domains/model-formats-and-loading.md) |
| FR-M33 | Model location: a local directory, or `<repo>@<commit>` resolved to `snapshots/<commit>/` in the standard Hugging Face cache. Downloading stays with `hf download`; ULIE has no downloader. Pinning and hash checks are NFR-S09 and NFR-S10 | Must | Test: a model given as `repo@commit` loads from a prepared HF cache with no network | M1 | [model-formats-and-loading F10](../research/domains/model-formats-and-loading.md), [recommended-stack §5](../research/recommended-stack.md) |
| FR-M34 | Pickle checkpoints are refused (NFR-S01). An offline `tools/convert_to_safetensors.py` (PyTorch ≥ 2.6, prints a trust warning) converts them | Must | Converter round-trip test on a tiny model: converted file passes the golden test | M1 | [ADR-0010](../adr/0010-model-formats-safetensors-then-gguf.md), [model-formats-and-loading F5](../research/domains/model-formats-and-loading.md) |
| FR-M35 | Weights load with mmap plus a pinned staging buffer and async copies to the GPU. Faster loaders (pread, prefetch, streaming) are not in v1. Load-time targets are NFR-P26 and NFR-P27 | Must | Cold-start script stage "weights loaded" (NFR-P27) | M2 | [model-formats-and-loading F8](../research/domains/model-formats-and-loading.md) |
| FR-M36 | **GGUF v3** reader (little-endian): metadata, tensor info, `general.architecture` mapped to the registry, `blk.N.*` names mapped through the GGUF column of the weight map (FR-M20). Big-endian files and other versions are refused. Strictness rules are NFR-S05 | Should | Load a Qwen3-0.6B F16 GGUF; tensors equal those of the safetensors file after name mapping; greedy output matches llama.cpp | M4 | [D15](../decisions.md), [ADR-0010](../adr/0010-model-formats-safetensors-then-gguf.md), [model-formats-and-loading F4](../research/domains/model-formats-and-loading.md) |
| FR-M37 | Any Q/K weight permutation done by llama.cpp's converter is undone or matched per architecture. It is not assumed either way: a logits comparison decides | Should | Golden logits of a GGUF model match the same model's safetensors logits within the FR-M40 tolerance | M4 | [model-formats-and-loading F4](../research/domains/model-formats-and-loading.md) (marked unverified there), [feasibility risk 4](../research/feasibility.md) |
| FR-M38 | ONNX, TensorRT engine plans and MLX files are not input formats. Scope owned by NG-11 | Won't | Loading one gives a clear "unsupported format" error | n/a | [ADR-0010](../adr/0010-model-formats-safetensors-then-gguf.md), [model-formats-and-loading F6](../research/domains/model-formats-and-loading.md) |
| FR-M39 | The `model_loaded` log line, `/v1/models` metadata and the `ulie_engine_info` metric show the format, architecture, weight dtype and quant format actually in use (owned by NFR-LG18 and NFR-R15; listed here so model loading fills them) | Must | Covered by the NFR-LG18 and NFR-R15 tests | M2 | [ADR-0019](../adr/0019-observability-metrics-and-profiling-markers.md), [observability](../research/domains/observability.md), [nfr.md](../nfr.md) |

## 7.6 Correctness: what "supported" means

| ID | Requirement | Priority | How verified | First milestone | Source |
|---|---|---|---|---|---|
| FR-M40 | Every registered architecture has a **golden test**: reference logits and greedy output made by Hugging Face `transformers` (in `tools/` only). CPU FP32: logits within about 1e-4 max absolute difference. GPU FP16/BF16: top-k logprob overlap where tokens differ (vLLM method) and greedy match on at least 99 % of prompts at batch 1 | Must | CPU CI on every PR; GPU job at each milestone | M1 | [ADR-0021](../adr/0021-testing-and-benchmarking-approach.md), [testing-and-benchmarking](../research/domains/testing-and-benchmarking.md) |
| FR-M41 | Every registered architecture also has a tiny random-weight checkpoint (for example `trl-internal-testing/tiny-*`) that runs in CPU CI in seconds | Must | CI job lists one tiny test per registry entry; a registry entry without one fails a CI check | M1 | [model-architectures recommendation](../research/domains/model-architectures.md) |
| FR-M42 | A published **model compatibility table** lists each model × precision × device as tested, untested or out of scope, with the commit and date of the last pass. Nothing is called supported without a passing test | Must | Script builds the table from CI and milestone results; review at each milestone | M2 | [quantization-and-optimization, impact on PRD](../research/domains/quantization-and-optimization.md), [feasibility phase 4](../research/feasibility.md) |
| FR-M43 | An **FP16-safe list** for the T4: each model run in FP16 on a T4 is checked for overflow (no NaN or inf in activations or logits over the golden prompts). A model that overflows is marked "not FP16-safe" in the table, not silently patched | Must | Golden test on the T4 also scans for NaN/inf | M2 | [feasibility risk 4](../research/feasibility.md), [quantization-and-optimization §2](../research/domains/quantization-and-optimization.md) |
| FR-M44 | Test and benchmark configs name only models on the allow-list in [section 16](licensing-and-maintenance.md) (Apache-2.0 or MIT). Gated models (Llama) appear only in configs marked "comparison", run locally or in CI with the HF token as a secret, and are never baked into images (NFR-S30). The model's licence is logged (NFR-LG19) | Must | CI fails if a test or benchmark config names a model outside the list; review of each `results/` folder's licence field | M1 | [feasibility risk 10](../research/feasibility.md), [licensing-and-maintainability](../research/domains/licensing-and-maintainability.md) |

## 7.7 Tokenizer

| ID | Requirement | Priority | How verified | First milestone | Source |
|---|---|---|---|---|---|
| FR-M50 | Tokenization uses Hugging Face `tokenizers`, pinned to the stable v0.23.x line, called through our own small Rust `extern "C"` shim, behind a C++ `Tokenizer` interface (`encode`, `decode`, `decode_stream`, special tokens, vocab size). It reads `tokenizer.json` | Must | Golden-id test (FR-M51) | M1 | [D11](../decisions.md), [ADR-0006](../adr/0006-tokenizer-hf-tokenizers-via-c-shim.md), [model-formats-and-loading F9](../research/domains/model-formats-and-loading.md) |
| FR-M51 | **Golden-id test**: for every supported model, a fixed text set (ASCII, CJK, Indic scripts, emoji, whitespace runs, special and added tokens such as `<\|im_start\|>`) encodes to the same ids as Python `transformers`, and decodes back to the same text | Must | CPU CI on every PR; fixtures made by `tools/` | M1 | [ADR-0006](../adr/0006-tokenizer-hf-tokenizers-via-c-shim.md) |
| FR-M52 | Upgrading the `tokenizers` version is a deliberate change: the pinned version moves only when the golden-id test passes on every supported model. v1.0 release candidates are not used | Must | CI; version recorded in the SBOM | M1 | [ADR-0006](../adr/0006-tokenizer-hf-tokenizers-via-c-shim.md), [model-formats-and-loading F9](../research/domains/model-formats-and-loading.md) |
| FR-M53 | The shim builds on every Tier 1 and Tier 2 CI runner (Linux x86-64 and arm64, Windows, macOS). If it proves too costly, `tokenizers-cpp` is the fallback behind the same interface | Must (shim); Could (fallback) | CI matrix green | M1 | [ADR-0006](../adr/0006-tokenizer-hf-tokenizers-via-c-shim.md), [feasibility risk 9](../research/feasibility.md) |
| FR-M54 | Streaming detokenization never emits broken UTF-8: bytes of a character split across tokens are held back until the character is complete. Stop strings that span tokens are handled by the serving layer on top of this (FR-A, [section 9](api.md)) | Must | Streaming test with Tamil, Hindi, CJK and emoji: concatenated stream equals the full decode, and every chunk is valid UTF-8 | M2 | [recommended-stack §2, §5](../research/recommended-stack.md), [model-formats-and-loading recommendation](../research/domains/model-formats-and-loading.md) |
| FR-M55 | For GGUF models, the tokenizer comes from the matching Hugging Face repo's `tokenizer.json` by default (as vLLM advises). Reading `tokenizer.ggml.*` keys is Later | Should (HF repo); Later (GGUF keys) | Test: GGUF model plus HF tokenizer passes the golden-id test | M4 | [ADR-0006](../adr/0006-tokenizer-hf-tokenizers-via-c-shim.md), [model-formats-and-loading F4](../research/domains/model-formats-and-loading.md) |
| FR-M56 | Own byte-level BPE for GPT-2, as a learning milestone. It must pass the same golden-id test. It is never the default | Could | Golden-id test on the GPT-2 vocab | M1 | [D11](../decisions.md), [ADR-0006](../adr/0006-tokenizer-hf-tokenizers-via-c-shim.md) |
| FR-M57 | sentencepiece (`tokenizer.model`) is added only when a target model ships no `tokenizer.json`. tiktoken-style files are not read | Later | Planned check when scheduled | after v1.0 | [model-formats-and-loading recommendation](../research/domains/model-formats-and-loading.md) |

## 7.8 Chat templates

Template sandboxing and render limits are owned by NFR-S07; "templates come from the model only"
is NFR-S08. The `/v1/chat/completions` request handling is FR-A ([section 9](api.md)).

| ID | Requirement | Priority | How verified | First milestone | Source |
|---|---|---|---|---|---|
| FR-M60 | Chat prompts are built by rendering the model's own Jinja chat template (`chat_template` in `tokenizer_config.json`) with a reused C++ Jinja engine (llama.cpp `common/jinja` or minja, picked after a licence and fit review). No per-family templates are hand-written in C++ | Must | For each supported chat model, a fixed set of conversations (system, multi-turn, empty system) renders to exactly the text of `apply_chat_template` in Python | M2 | [recommended-stack §2](../research/recommended-stack.md), [model-formats-and-loading F9](../research/domains/model-formats-and-loading.md), [ADR-0020](../adr/0020-security-model.md) |
| FR-M61 | Template variables `add_generation_prompt` and `enable_thinking` are supported, so thinking can be switched off per request on Qwen3-style models | Must | Render test with `enable_thinking` true and false matches Python | M2 | [model-architectures F6](../research/domains/model-architectures.md) |
| FR-M62 | A model with no chat template still serves `/v1/completions`; `/v1/chat/completions` returns a clear 4xx that says the model has no template. The operator may point to a template file in config (never per request; NFR-S08) | Should | API test with a base model that has no template | M2 | [api-and-serving](../research/domains/api-and-serving.md) ("Validation" row), [ADR-0020](../adr/0020-security-model.md), [NFR-S08](../nfr.md) |
| FR-M63 | Tool definitions passed into the template (`tools` variable) for tool calling, with a Qwen/Hermes-style tool parser first | Later (v1.x) | Planned with the tool-calling work (FR-A) | after v1.0 | [feasibility §2](../research/feasibility.md), [recommended-stack §2](../research/recommended-stack.md) |

## 7.9 Precisions and quantization

### What runs where (v1 plan)
"M_n" = first milestone tested. "–" = not in v1. "✗" = the hardware cannot do it. Every cell
must end up as tested or untested in the compatibility table (FR-M42); nothing is "supported
everywhere" ([quantization-and-optimization, impact on PRD](../research/domains/quantization-and-optimization.md)).

| Weight / compute precision | x86 CPU (AVX2) | T4 (sm75, free) | RTX 3090 / 4090, L4 (sm86 / sm89) | MI300X (gfx942) |
|---|---|---|---|---|
| FP32 (reference) | M1 | – | – | – |
| FP16 | M1 (FP16 weights, FP32 compute) | M2 | M3 | M5 |
| BF16 | M1 (loaded, computed in FP32) | ✗ (FP16 only with an explicit flag) | M3 | M5 |
| INT4 weight-only, GPTQ / AWQ | – | M4 | M4 | Later |
| GGUF Q8_0, Q4_K, Q5_K, Q6_K | M4 | M4 (dequant to FP16 at load first) | M4 | Later |
| FP8 W8A8 | ✗ | ✗ | Later (sm89 only) | Later (FNUZ variant) |

KV cache precision (int8, FP8) is part of the KV cache manager: see [section 8](functional-requirements.md)
and NFR-P25. Hardware facts: the T4 has no BF16 and no FP8 compute; MI300X uses the FNUZ FP8
encoding, not OCP ([quantization-and-optimization §2](../research/domains/quantization-and-optimization.md)).

| ID | Requirement | Priority | How verified | First milestone | Source |
|---|---|---|---|---|---|
| FR-M70 | FP32 on CPU is the reference path for every model. BF16 and FP16 checkpoints load on CPU and compute in FP32 by default; FP16-weight / FP32-compute is a CPU variant. The effective dtypes are logged (NFR-LG18) | Must | Golden test at CPU FP32 (FR-M40); FP16-weight variant passes with GPU tolerances | M1 | [recommended-stack §8](../research/recommended-stack.md), [nfr.md REF-C](../nfr.md) |
| FR-M71 | FP16 on NVIDIA GPUs from the T4 (sm75) up, with FP32 accumulation where the kernel allows | Must | Golden test on the T4 (GPU tolerances) and FP16-safe check (FR-M43) | M2 | [recommended-stack §8](../research/recommended-stack.md) |
| FR-M72 | BF16 on GPUs that support it (sm80 and up, MI300X). On the T4, a BF16 model is **refused** unless the user asks for FP16 explicitly (`--dtype fp16` or `--allow-fallback`); the cast is then logged and shown as the effective dtype. The refusal case is owned by BC-16; the principle by NFR-R14 and AR-05 | Must | Golden test in BF16 on an L4. Refusal test owned by BC-16 | M2 (refusal), M3 (BF16 run) | [D10](../decisions.md), [AR-05](architecture.md), [nfr.md NFR-R14](../nfr.md) |
| FR-M73 | INT4 weight-only checkpoints (GPTQ and AWQ, 4-bit, group size 128) in safetensors, on NVIDIA GPUs: a Marlin-style GEMM (Apache-2.0) for batches, our own dequant-GEMV for batch 1 | Should | Perplexity, KL divergence and same-top-token % vs FP16 reported (FR-M75); speed vs FP16 reported | M4 | [recommended-stack §6, §8](../research/recommended-stack.md), [quantization-and-optimization §4](../research/domains/quantization-and-optimization.md), [feasibility phase 4](../research/feasibility.md) |
| FR-M74 | A quantization method is a plug-in unit: weight layout + loader rule + kernels, registered in the ops registry with the devices it runs on. An unsupported (method × device) pair fails at load with a clear message | Must | Unit test with a fake device that lacks the method | M4 | [quantization-and-optimization, impact on PRD](../research/domains/quantization-and-optimization.md), [AR-04](architecture.md) |
| FR-M75 | **Quality gate per quant type.** Each claimed quant type ships perplexity, KL divergence and same-top-token % vs the FP16 model, on a fixed small model and a fixed WikiText-2 slice; a small lm-evaluation-harness task set is run at milestones. At least one GGUF type is re-checked in CPU CI. No speed number is published for a config that fails (NFR-P03) | Must (for each type that ships) | Own quality tool output committed per type; CI job for one GGUF type | M4 | [quantization-and-optimization §9](../research/domains/quantization-and-optimization.md), [nfr.md NFR-P03](../nfr.md) |
| FR-M76 | FP8 W8A8 (cuBLASLt FP8, per-tensor scales) on sm89+ and FP8 on MI300X | Later (v1.x) | Planned on a rented L4 | after v1.0 | [D15](../decisions.md), [recommended-stack §8](../research/recommended-stack.md), [feasibility §2](../research/feasibility.md) |
| FR-M77 | SmoothQuant INT8 W8A8, FP4 (NVFP4 / MXFP4), GGUF i-quants and other GGUF types beyond FR-M80 | Later | Planned check when scheduled | after v1.0 | [recommended-stack §8](../research/recommended-stack.md) |
| FR-M78 | ULIE does not make quantized checkpoints. Users quantize offline with llm-compressor, GPTQModel or `llama-quantize`; ULIE only reads the result. Scope owned by NG-12 | Won't | Scope review; docs say so | n/a | [quantization-and-optimization §4](../research/domains/quantization-and-optimization.md) |

## 7.10 GGUF types

| ID | Requirement | Priority | How verified | First milestone | Source |
|---|---|---|---|---|---|
| FR-M80 | GGUF tensor types in v1: **F32, F16, BF16, Q8_0, Q4_K, Q5_K, Q6_K**. Q5_K and Q6_K are needed because Q4_K_M files contain all three K types. CPU first, then CUDA | Should | Load a Q8_0 and a Q4_K_M file of the same model on CPU, then on a T4 | M4 | [D15](../decisions.md), [llama-cpp](../research/engines/llama-cpp.md), [recommended-stack §8](../research/recommended-stack.md) |
| FR-M81 | Dequantized blocks are bit-for-bit equal to ggml's reference dequant (ggml, MIT, used as test oracle) for every type in FR-M80 | Should | Per-type unit test over random blocks and every block of one real file | M4 | [ADR-0010](../adr/0010-model-formats-safetensors-then-gguf.md), [llama-cpp](../research/engines/llama-cpp.md) |
| FR-M82 | A real Q4_K_M model's greedy output matches llama.cpp, and its logits match within the FR-M40 GPU tolerance; KL vs FP16 is reported (FR-M75) | Should | Side-by-side run with a pinned llama.cpp version | M4 | [feasibility phase 4](../research/feasibility.md), [ADR-0010](../adr/0010-model-formats-safetensors-then-gguf.md) |
| FR-M83 | GPU path for GGUF types: dequantize to FP16 at load first; then fused dequant + GEMV kernels for Q8_0, Q4_K, Q5_K, Q6_K, each checked against its CPU twin (AR-03) | Should (dequant at load); Could (fused kernels) | Kernel test grid vs CPU twin; memory use and speed reported for both paths | M4 | [recommended-stack §6](../research/recommended-stack.md), [quantization-and-optimization §5](../research/domains/quantization-and-optimization.md) |
| FR-M84 | Any GGUF tensor type not in FR-M80 stops the load with an error naming the tensor and type and listing the supported types. GGUF type lists change over time, so the list is fixed, not open-ended | Must (once GGUF ships) | Test with a Q4_0 and an IQ4_XS file | M4 | [model-formats-and-loading risks](../research/domains/model-formats-and-loading.md) |

Reference quality numbers from llama.cpp (Llama 3 8B, WikiText-2): Q8_0 KL 0.0014 and 97.7 %
same top token; Q6_K 0.0055 and 96.0 %; Q4_K_M 0.0313 and 91.9 %
([quantization-and-optimization §5](../research/domains/quantization-and-optimization.md)). Our
FR-M75 numbers are compared with these.

## 7.11 Test models

All are small enough for the stated hardware. Sizes are params × bytes
([model-architectures F8](../research/domains/model-architectures.md)).

| Purpose | Model | Size | Runs on | Licence | Used by |
|---|---|---|---|---|---|
| First model, CPU reference | Qwen/Qwen3-0.6B | 3.0 GB FP32 | Laptop, T4 | Apache-2.0 | FR-M01, REF-C, REF-T0 |
| QKV bias; main GPU reference | Qwen/Qwen2.5-0.5B, Qwen2.5-1.5B-Instruct | 2 / 6 GB FP32 | Laptop, T4, L4 | Apache-2.0 | FR-M02, REF-T, REF-L |
| Llama layout in CI | SmolLM2-135M, tiny random `LlamaForCausalLM`, tiny random `MistralForCausalLM` | tiny | CI | Apache-2.0 / none stated | FR-M03, FR-M16, FR-M41 |
| Mistral, real weights | mistralai/Mistral-7B-Instruct-v0.3 | 14.5 GB BF16 | Rented L4 or RTX 3090/4090 | Apache-2.0 | FR-M16 |
| `llama3` RoPE, real weights | meta-llama/Llama-3.2-1B-Instruct | 5 GB FP32 | Laptop or CI comparison job (HF token as a secret) | Llama 3.2 community licence, gated | FR-M03 |
| MoE in CI | trl-internal-testing/tiny-Qwen3MoeForCausalLM | tiny | CI | none stated | FR-M08 |
| MoE, real weights | allenai/OLMoE-1B-7B-0924 | 13.8 GB BF16 | T4 (tight) | Apache-2.0 | FR-M08 |
| Reasoning | Qwen3-0.6B; DeepSeek-R1-Distill-Qwen-1.5B (licence checked before use) | small | Laptop, T4 | Apache-2.0 / to check | FR-M11 |
| After v1 | Qwen3.5-0.8B / 2B | 3.5 / 9 GB FP32 | Laptop | Apache-2.0 | FR-M13 |

## 7.12 What this section does not own

| Topic | Owner |
|---|---|
| Pickle refusal, strict safetensors and GGUF parsing, fuzzing, hashes, revision pinning | NFR-S01 to NFR-S05, NFR-S09, NFR-S10 in [nfr.md](../nfr.md) |
| Template sandbox and render limits; no request-supplied templates | NFR-S07, NFR-S08 |
| No silent device or precision change | NFR-R14, NFR-R15, AR-05 |
| KV cache kinds, block sizes, int8 / FP8 KV | Section 8 (FR-K) and NFR-P22 to NFR-P25 |
| Kernels, ops registry, backends, device capability checks | Section 8 (FR-G), section 6 (BC), [architecture §4.6-4.7](../design-history/architecture.md) |
| `reasoning_content`, stop strings, tool calls, `/tokenize` | Section 9 (FR-A) |
| Load time and cold start | NFR-P26, NFR-P27 |

## 7.13 Open questions for the owner

| # | Question | Default until answered | Source |
|---|---|---|---|
| 1 | Which INT4 checkpoint layout first: GPTQ (most common) or compressed-tensors (llm-compressor's current output)? | GPTQ first, AWQ second | [quantization-and-optimization, open questions](../research/domains/quantization-and-optimization.md) |
| 2 | Is the own GPT-2 BPE (FR-M56) worth keeping as a learning milestone? | Kept as Could | [model-formats-and-loading, open questions](../research/domains/model-formats-and-loading.md) |
| 3 | Which C++ Jinja engine: llama.cpp `common/jinja` (MIT) or minja (licence not yet checked)? | Decided by a licence and fit review before M2 | [model-formats-and-loading F9](../research/domains/model-formats-and-loading.md) |
| 4 | Is Llama-3.2-1B (gated) acceptable for local checks and published results? | Comparison runs only (local, or CI with the token as a secret); public results use Apache-2.0 models. Publication in public tables is owner point 2 of [section 16](licensing-and-maintenance.md) | [feasibility risk 10](../research/feasibility.md) |
