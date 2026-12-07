# Domain 2: Model architecture compatibility

**Priority:** Critical · **Status:** ✅ researched 2026-11-24 (draft, awaiting owner review) · **Feeds PRD sections:** Model support; Architecture (model registry)

Scope as given: [brief.md, domain 2](../brief.md). This note holds the analysis.

## Plain-English summary
- Most popular open models today are still built on the **"Llama layout"**: RMSNorm, RoPE, grouped-query attention (GQA) and a SwiGLU MLP. Llama 3, Qwen2.5, Qwen3, Mistral and SmolLM3 differ only in small switches (bias on/off, QK-norm on/off, sliding window on/off, RoPE scaling type). **One configurable implementation covers roughly half of all downloads** of the top text models.
- The big change since the earlier decisions (23 Nov) is **what "modern" means in late 2026**. The newest Qwen releases (Qwen3.5, 3.6, 3.8), GLM-5.3-Flash, NVIDIA Nemotron 3 and IBM Granite 4 are **hybrids**: most layers are linear attention or Mamba-2 (a fixed-size "state" instead of a growing KV cache), with a full-attention layer every few layers. Mixture-of-Experts (MoE) is now normal for anything above ~20B parameters.
- So the earlier plan (GPT-2, then Qwen2.5 / Llama 3, MoE later) is right about the **order** but too narrow in its **design**. The cache manager and the model interface must be built so that a layer can own a KV cache, a sliding-window KV cache, a compressed (MLA) cache or a recurrent state. Adding that later means a rewrite.
- The brief is right that we need an **architecture registry** and that MoE and hybrids matter. It is not realistic for one developer to implement encoder-decoder (T5), pure Mamba, multimodal and MLA in v1. Even vLLM has pushed encoder-decoder models out to plugins.
- **Reasoning models are not a new architecture.** DeepSeek-R1 distills are Qwen2 / Llama models; Qwen3 is one model with a thinking switch. They need a `<think>` output parser and chat-template support, not new layers. This is cheap and should be in v1.
- Recommended scope: v1 = **Llama-layout dense family** (first model Qwen3-0.6B) + **per-layer sliding window** + **MoE (Qwen3-MoE style)** + reasoning parsing. First post-v1 architecture = **hybrid linear attention (Qwen3.5)**, then Mamba-2 hybrids. MLA, vision and gpt-oss later. T5 and pure Mamba: not planned.
- GPT-2 becomes optional. It is a nice warm-up but almost nothing in it transfers to current models, and Qwen3-0.6B runs on the 14 GB laptop in fp32.
- Recommendation on **R6: a middle path, medium-high confidence.** Keep the earlier phasing, adopt the brief's registry and its wider family list as a *design* requirement, and implement families in order of usage per unit of work.

## Questions to answer
- What differs between the families in the brief (dense, MoE, multimodal, reasoning, encoder-decoder, Mamba, hybrid) at the layer level
- Attention variants: MHA, MQA, GQA, MLA, sliding window; what each needs from the KV cache and kernels
- RoPE variants (scaling methods, partial rotary) and how configs express them
- Norms and activations across families; MoE routing and shared experts
- What a model architecture registry looks like in vLLM, SGLang and llama.cpp; what our standard execution interface should be
- Which families are in v1, which later, which out of scope; justify by usage and effort

## Sources
Primary sources used (all checked 2026-11-24 unless marked):

| # | Source | What it gave |
|---|---|---|
| S1 | Hugging Face `config.json` files of ~35 models, fetched from `https://huggingface.co/<id>/resolve/main/config.json` (e.g. [Qwen3-8B](https://huggingface.co/Qwen/Qwen3-8B/blob/main/config.json), [Qwen3.6-35B-A3B](https://huggingface.co/Qwen/Qwen3.6-35B-A3B/blob/main/config.json), [DeepSeek-V3](https://huggingface.co/deepseek-ai/DeepSeek-V3/blob/main/config.json), [gpt-oss-20b](https://huggingface.co/openai/gpt-oss-20b/blob/main/config.json), [gemma-4-26B-A4B-it](https://huggingface.co/google/gemma-4-26B-A4B-it/blob/main/config.json), [Nemotron-3-Nano-30B-A3B](https://huggingface.co/nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-BF16/blob/main/config.json)) | Exact layer features per family |
| S2 | Hugging Face Hub API, `/api/models?pipeline_tag=text-generation&sort=downloads&limit=100` and `pipeline_tag=image-text-to-text&limit=50` | Download counts by architecture |
| S3 | Hugging Face `transformers` modeling code on `main`: [qwen3](https://github.com/huggingface/transformers/blob/main/src/transformers/models/qwen3/modeling_qwen3.py), [gemma3](https://github.com/huggingface/transformers/blob/main/src/transformers/models/gemma3/modeling_gemma3.py), [llama4](https://github.com/huggingface/transformers/blob/main/src/transformers/models/llama4/modeling_llama4.py), [gpt_oss](https://github.com/huggingface/transformers/blob/main/src/transformers/models/gpt_oss/modeling_gpt_oss.py), [qwen3_next](https://github.com/huggingface/transformers/blob/main/src/transformers/models/qwen3_next/modeling_qwen3_next.py), [t5](https://github.com/huggingface/transformers/blob/main/src/transformers/models/t5/modeling_t5.py) | Confirmed QK-norm, sandwich norms, NoPE layers, attention sinks, Gated DeltaNet, T5 relative bias |
| S4 | [vLLM supported models](https://docs.vllm.ai/en/latest/models/supported_models.html) and [vLLM "implementing a model"](https://docs.vllm.ai/en/latest/contributing/model/basic.html) | vLLM's registry, interfaces, coverage |
| S5 | [vLLM releases](https://github.com/vllm-project/vllm/releases) | Latest version v0.34.0 (16 Nov); Transformers-backend changes |
| S6 | [llama.cpp `src/llama-arch.cpp`](https://github.com/ggml-org/llama.cpp/blob/master/src/llama-arch.cpp) and [HOWTO-add-model.md](https://github.com/ggml-org/llama.cpp/blob/master/docs/development/HOWTO-add-model.md) | llama.cpp's registry and how a model is added |
| S7 | [Qwen3.5-9B model card](https://huggingface.co/Qwen/Qwen3.5-9B) | Hybrid layout, licence, context, thinking mode |
| S8 | [Google Open Source blog: Gemma 4 under Apache 2.0](https://opensource.googleblog.com/2026/03/gemma-4-expanding-the-gemmaverse-with-apache-20.html) | Gemma 4 licence and sizes |
| S9 | Papers: MQA ([Shazeer 2019, arXiv:1911.02150](https://arxiv.org/abs/1911.02150)); GQA ([Ainslie et al. 2023, arXiv:2305.13245](https://arxiv.org/abs/2305.13245)); MLA ([DeepSeek-V2, arXiv:2405.04434](https://arxiv.org/abs/2405.04434)); [DeepSeek-V3, arXiv:2412.19437](https://arxiv.org/abs/2412.19437); RoPE ([Su et al., arXiv:2104.09864](https://arxiv.org/abs/2104.09864)); YaRN ([arXiv:2309.00071](https://arxiv.org/abs/2309.00071)); Mistral 7B sliding window ([arXiv:2310.06825](https://arxiv.org/abs/2310.06825)); Mixtral ([arXiv:2401.04088](https://arxiv.org/abs/2401.04088)); Mamba ([arXiv:2312.00752](https://arxiv.org/abs/2312.00752)); Mamba-2 ([arXiv:2405.21060](https://arxiv.org/abs/2405.21060)); Gated DeltaNet ([arXiv:2412.06464](https://arxiv.org/abs/2412.06464)); Jamba ([arXiv:2403.19887](https://arxiv.org/abs/2403.19887)); T5 ([arXiv:1910.10683](https://arxiv.org/abs/1910.10683)); SwiGLU ([arXiv:2002.05202](https://arxiv.org/abs/2002.05202)); RMSNorm ([arXiv:1910.07467](https://arxiv.org/abs/1910.07467)) | Background on each technique |

Credit: the "one layout, many switches" view follows how llama.cpp and vLLM organise their model code; the usage numbers are our own count from the Hub API.

## Findings

### F1. What the popular families actually look like (from their configs)
Source: S1, S3 (checked 2026-11-24). "GQA 32/8" means 32 query heads sharing 8 KV heads.

| Model (architecture string) | Attention | Position | Norm | MLP | Special |
|---|---|---|---|---|---|
| GPT-2 (`GPT2LMHeadModel`) | MHA | Learned absolute | LayerNorm | GELU | Fused `c_attn`, Conv1D (transposed) weights |
| Llama 3.2 1B (`LlamaForCausalLM`) | GQA 32/8 | RoPE θ=500k, `llama3` scaling ×32 | RMSNorm | SwiGLU | Tied embeddings in small sizes |
| Qwen2.5-0.5B (`Qwen2ForCausalLM`) | GQA 14/2 | RoPE θ=1M | RMSNorm | SwiGLU | **QKV bias** |
| Qwen3-8B (`Qwen3ForCausalLM`) | GQA 32/8, head_dim 128 | RoPE θ=1M | RMSNorm + **QK-norm** (`q_norm`, `k_norm`) | SwiGLU | No QKV bias |
| Mistral 7B v0.1 (`MistralForCausalLM`) | GQA 32/8 | RoPE θ=10k | RMSNorm | SwiGLU | **Sliding window 4096** |
| Phi-4-mini (`Phi3ForCausalLM`) | GQA 24/8 | RoPE, **partial rotary 0.75**, `longrope` (per-dim factor lists) | RMSNorm | SwiGLU | Fused QKV and gate-up weights |
| SmolLM3-3B (`SmolLM3ForCausalLM`) | GQA 16/4 | RoPE θ=5M; some layers **NoPE** | RMSNorm | SwiGLU | Per-layer RoPE on/off |
| Gemma 3 4B (`Gemma3ForConditionalGeneration`) | GQA 8/4, head_dim 256 | Two RoPE bases (local 10k, global 1M), linear ×8 | RMSNorm with `1 + weight`, **sandwich norms** (pre and post), QK-norm | GELU-tanh gated | **5 local (window 1024) : 1 global**; vision tower |
| Gemma 4 26B-A4B (`Gemma4ForConditionalGeneration`) | GQA, local window 1024, 5:1 local:global; global head_dim 512, K=V option | Per-layer-type RoPE; global uses partial rotary 0.25, `proportional` type | as Gemma 3 | GELU-tanh, **MoE 128 experts top-8** | Final logit softcap 30; vision and audio |
| gpt-oss-20b (`GptOssForCausalLM`) | GQA 64/8, **alternating sliding (128) / full** | RoPE + YaRN ×32 | RMSNorm | **MoE 32 experts top-4**, clamped SwiGLU | **Attention sinks**, attention bias, MXFP4 weights |
| Mixtral 8x7B (`MixtralForCausalLM`) | GQA 32/8 | RoPE θ=1M | RMSNorm | **MoE 8 experts top-2** | Softmax router |
| Qwen3-30B-A3B (`Qwen3MoeForCausalLM`) | GQA 32/4 | RoPE θ=1M | RMSNorm + QK-norm | **MoE 128 experts top-8**, no shared expert | Most-downloaded MoE layout |
| GLM-4.5-Air (`Glm4MoeForCausalLM`) | GQA 96/8 | RoPE, partial rotary 0.5 | RMSNorm | MoE 128 top-8 + **1 shared expert** | Attention bias |
| DeepSeek-V3 / R1 (`DeepseekV3ForCausalLM`) | **MLA** (kv_lora_rank 512, rope dim 64) | Decoupled RoPE + YaRN ×40 | RMSNorm | MoE 256 top-8 + 1 shared; **sigmoid router with bias (`noaux_tc`)**, group-limited | First 3 layers dense; MTP head. Kimi K2 reuses this class |
| DeepSeek-V3.2 / GLM-5 (`DeepseekV32…`, `GlmMoeDsa…`) | MLA + **DeepSeek Sparse Attention** (indexer, top-2048 tokens) | as V3 | RMSNorm | as V3 | Extra "indexer" heads |
| DeepSeek-V4-Flash (`DeepseekV4ForCausalLM`) | New: 1 KV head, head_dim 512, per-layer compression ratios, sliding 128, indexer | YaRN, extra `compress_rope_theta` | RMSNorm | MoE 256 top-6, `sqrtsoftplus` scoring, hash layers, FP4 experts | Context 1M; very new, few engines verified (unverified) |
| Qwen3.5-9B / 3.6 / 3.8 (`Qwen3_5ForConditionalGeneration`, `Qwen3_5Moe…`) | **Hybrid: 3 Gated DeltaNet (linear attention) : 1 gated full attention** | M-RoPE (multimodal), partial rotary 0.25, θ=10M | RMSNorm | Dense SwiGLU or MoE 256 top-8 + shared | Vision tower; output gate on attention; recurrent state in fp32; MTP layer |
| GLM-5.3-Flash (`Glm5NextForConditionalGeneration`) | **Hybrid: 3 linear attention : 1 MLA sparse attention** | – | – | MoE 288 experts | Created 2026-08-25, MIT licence |
| Nemotron-3-Nano-30B-A3B (`NemotronHForCausalLM`) | **Hybrid: Mamba-2 + a few GQA layers** (pattern string `MEMEM*E…`) | RoPE | RMSNorm | MoE 128 top-6 + shared, **ReLU²** | SSM state 128, fp32 state cache |
| Granite 4.0-H-Tiny (`GraniteMoeHybridForCausalLM`) | **Hybrid: Mamba-2 : attention ≈ 9:1** | none in attention (θ given, unused: unverified) | RMSNorm | MoE 64 top-6 | Apache-2.0, 7B total |
| T5 / FLAN-T5 (`T5ForConditionalGeneration`) | Encoder self-attn + decoder self-attn + **cross-attention** | **Relative position bias** (bucketed) | RMSNorm-like (no mean) | ReLU (T5) / gated-GELU (FLAN-T5) | Two stacks, two caches |
| Mamba / Mamba-2 130M | **No attention**: selective SSM, conv1d | none | RMSNorm | none (mixer only) | Fixed-size state per sequence |

What this shows:
1. **Dense Llama layout** = 5 switches on top of one block: QKV bias, QK-norm, sliding window, RoPE scaling type, partial rotary. Gemma adds 3 more (sandwich norms, `1+w` norm, softcap).
2. **Per-layer variation is now normal.** Configs carry a `layer_types` list (`sliding_attention` / `full_attention` / `linear_attention` / `mamba`), or a pattern string (Nemotron-H). The engine must build each layer from that list, not assume all layers are equal.
3. **MoE shapes vary in the router**, not in the experts: softmax top-k (Mixtral, Qwen3-MoE, gpt-oss), sigmoid + bias with group limits (DeepSeek-V3, GLM-5), shared experts (DeepSeek, GLM, Qwen3.5-MoE, Nemotron), and first-k-dense layers.
4. **Multimodal is creeping into "text" models.** Qwen3.5 and Gemma 3/4 checkpoints are `…ForConditionalGeneration` with a vision tower. A text-only engine must load the language part and skip vision weights, and must accept M-RoPE configs (for text-only input, M-RoPE positions reduce to normal 1-D positions; per the Qwen2-VL design: unverified for Qwen3.5's interleaved variant).

### F2. Usage: which architectures people actually download
Source: S2, Hub API, sorted by downloads (checked 2026-11-24). The Hub's `downloads` field counts roughly the last 30 days (Hub convention; exact definition unverified). Caveats: CI pipelines inflate tiny and classic models (GPT-2, `trl-internal-testing/tiny-*`); 27 of the top 100 text repos are GGUF with no `config.json` architecture; Qwen3.5/3.8 repos are tagged `image-text-to-text`, so they are missing from the text list.

**Top 100 text-generation repos, grouped (known architectures only, 208 M downloads):**

| Group | Architectures | Downloads (30 d) | Share |
|---|---|---|---|
| Llama-layout dense | Qwen3, Qwen2, Llama, Mistral | 106.1 M | **51 %** |
| GPT-2 | GPT2LMHeadModel | 37.0 M | 18 % (mostly CI/tests, unverified) |
| MLA / DeepSeek-style MoE | DeepSeek V3, V3.2, V4; GLM-5 (MoE-DSA); GLM-4.7-Flash | 21.3 M | 10 % |
| Hybrid (linear attention or Mamba-2) | Qwen3.5 (+MoE), Nemotron-H | 12.7 M | 6 % |
| Gemma 4 | Gemma4ForConditionalGeneration | 8.6 M | 4 % |
| gpt-oss | GptOssForCausalLM | 7.8 M | 4 % |
| Qwen3-MoE | Qwen3MoeForCausalLM | 4.9 M | 2 % |
| Other (OPT, GPT-NeoX, BLOOM, Gemma 2, GLM-4.5) | – | 9.8 M | 5 % |

**Top 50 image-text-to-text repos:** the largest known group is the hybrid Qwen3.5 family (dense + MoE, incl. Qwen3.8-27B created 2026-08-05): **49.1 M**, then Florence-2 (22.8 M, encoder-decoder vision model), Gemma 4 (14.4 M), Qwen3-VL (7.9 M), Qwen2.5-VL (6.9 M), GLM-5.3-Flash hybrid (6.4 M).

Reading both lists together (rough, since GGUF repos are unclassified): Llama-layout dense is still the single biggest group (~1/3 of all known downloads), and **hybrid linear-attention models are now the second biggest (~1/5)** and the fastest growing, because every new Qwen release uses that layout. Encoder-decoder text LLMs barely appear (FLAN-T5-small: 207 k downloads in 30 days, S2).

### F3. Attention variants and what they need from the cache and kernels

| Variant | What it is | KV cache per token per layer | Kernel need | Who uses it |
|---|---|---|---|---|
| MHA | Every query head has its own K and V | `2 × n_heads × head_dim` | Standard attention | GPT-2, T5, old models |
| MQA | All query heads share 1 K/V head ([S9 MQA](https://arxiv.org/abs/1911.02150)) | `2 × 1 × head_dim` | Same kernel, `n_kv_heads = 1` | Gemma 3 1B, Gemma 4 E2B |
| GQA | Groups of query heads share a K/V head ([S9 GQA](https://arxiv.org/abs/2305.13245)) | `2 × n_kv_heads × head_dim` | Same kernel with a head-group index | Almost every current model |
| Sliding window | Each token attends only to the last W tokens ([Mistral](https://arxiv.org/abs/2310.06825)) | as GQA, but only W tokens kept | Mask + cache that frees old blocks | Mistral, Gemma 3/4, gpt-oss, DeepSeek-V4 |
| Attention sinks (learned) | A learned per-head logit added to the softmax denominator | none extra | Small change to softmax | gpt-oss |
| MLA | K and V rebuilt from one small latent vector + a separate RoPE part ([DeepSeek-V2](https://arxiv.org/abs/2405.04434)) | `kv_lora_rank + rope_dim` (512 + 64), shared by all heads | Different kernel ("absorbed" form for decode); head dims 192/128 | DeepSeek V2/V3/R1, Kimi K2, GLM-4.7-Flash, GLM-5 |
| Sparse attention (DSA) | An indexer picks top-k past tokens; MLA runs over those | MLA cache + indexer keys | Indexer + gather kernel | DeepSeek-V3.2, GLM-5 |
| Linear attention / SSM (Gated DeltaNet, Mamba-2) | Recurrent state updated each token ([Gated DeltaNet](https://arxiv.org/abs/2412.06464), [Mamba-2](https://arxiv.org/abs/2405.21060)) | **none**; a fixed state per sequence (e.g. heads × 128 × 128, fp32) plus a short conv buffer | Chunked scan for prefill, recurrent step for decode, causal conv1d | Qwen3.5, GLM-5.3-Flash, Nemotron-H, Granite 4-H, Jamba |
| Cross-attention | Decoder attends to encoder outputs | a second, fixed-length cache per request | Standard kernel, non-causal | T5, BART, Whisper |

Worked KV sizes (our arithmetic from S1 configs, bf16, per token across all layers):

| Model | Calculation | KV per token |
|---|---|---|
| Qwen3-8B (GQA, 36 layers) | 36 × 2 × 8 × 128 × 2 B | 144 KiB |
| Hypothetical Qwen3-8B with MHA | 36 × 2 × 32 × 128 × 2 B | 576 KiB (4× more) |
| DeepSeek-V3 (MLA, 61 layers) | 61 × (512 + 64) × 2 B | ~69 KiB (for a 671B model) |
| Qwen3.5-9B (8 of 32 layers have KV) | 8 × 2 × 4 × 256 × 2 B | 32 KiB, plus a fixed recurrent state per sequence |

Key design consequence: GQA, MQA and MHA are **one kernel with one parameter**. Sliding window is a mask and a cache-eviction rule. MLA, linear attention and cross-attention each need a **different cache layout**. vLLM handles this with per-layer cache specs and separate Mamba/linear-attention backends (S4: hybrids "inherit `IsHybrid`", Mamba-like layers "implement state dtype and shape methods").

### F4. RoPE and its variants (how configs express them)
Source: S1 configs, S9 papers.
- **Base RoPE** ([Su et al.](https://arxiv.org/abs/2104.09864)): rotate pairs of dims by angle `pos × θ^(-2i/d)`. Configs give `rope_theta` (10k to 10M seen).
- **Scaling types seen in real configs** (`rope_scaling.type` / `rope_type`, newer configs use `rope_parameters`): `linear` (Gemma 3), `llama3` (Llama 3.1/3.2: low/high frequency factors), `yarn` (DeepSeek, gpt-oss, Kimi; [YaRN](https://arxiv.org/abs/2309.00071), with `mscale`), `longrope` (Phi: per-dimension factor lists), `dynamic` NTK (older models; not seen in our sample), `mrope` / interleaved M-RoPE (Qwen-VL, Qwen3.5), `proportional` (Gemma 4 global layers: semantics not checked, unverified).
- **Partial rotary**: only a fraction of each head is rotated (`partial_rotary_factor` 0.25 in Qwen3.5 and Gemma 4 global, 0.5 in GLM-4.5, 0.75 in Phi-4-mini).
- **Per-layer RoPE**: different θ for local and global layers (Gemma 3/4); no RoPE at all on some layers (SmolLM3, Llama 4 `no_rope_layers`, S3).
- **Two layouts for the pairs**: "rotate half" (Hugging Face / NeoX style) vs interleaved pairs (original Meta / GPT-J style, GLM-5 `rope_interleave: true`). llama.cpp records this as a per-architecture "rope type" (S6). Getting this wrong gives fluent-looking garbage, so it belongs in the registry entry.
- Config key drift: older configs use `rope_scaling` with `type`, newer ones `rope_type`, newest `rope_parameters` (possibly nested per layer type, Gemma 4). A **config normaliser** step is needed.

Effort: the RoPE kernel takes a precomputed `cos/sin` table or per-dim inverse frequencies. All scaling types except M-RoPE only change how that table is computed on the host. So: one kernel, a table builder per type.

### F5. Norms, activations and MoE routing
- **Norms:** RMSNorm almost everywhere ([RMSNorm](https://arxiv.org/abs/1910.07467)); LayerNorm in GPT-2, OPT, BLOOM and Nemotron variants; Gemma's `x * (1 + w)` form (S3, `1.0 + self.weight`); QK-norm (per-head RMSNorm on Q and K) in Qwen3, Gemma 3/4, OLMo 2; sandwich (pre + post) norms in Gemma 2/3/4; gated RMSNorm inside Gated DeltaNet and Mamba-2. Most "1 + w" style offsets can be folded into the weights at load time, as llama.cpp advises (S6).
- **Activations:** SiLU-gated (SwiGLU, [Shazeer 2020](https://arxiv.org/abs/2002.05202)) dominates; GELU-tanh gated (Gemma); plain GELU (GPT-2); ReLU (T5); ReLU² (Nemotron-H MLP); clamped SwiGLU with `limit` and `alpha` (gpt-oss, S3). Logit soft-capping: Gemma 2 attention and final logits, Gemma 4 final logits (30.0).
- **MoE:** experts are plain gated MLPs. The parts that differ:

| Router feature | Values seen | Where |
|---|---|---|
| Scoring | softmax; sigmoid; `sqrtsoftplus` | Mixtral/Qwen3-MoE/gpt-oss; DeepSeek-V3/GLM; DeepSeek-V4 |
| Top-k | 2, 4, 6, 8, 10 of 8–512 experts | Mixtral; gpt-oss; Nemotron; Qwen3-MoE; Qwen3-Next |
| Renormalise top-k weights | `norm_topk_prob` true/false | most |
| Bias-corrected selection, group-limited | `topk_method: noaux_tc`, `n_group`, `topk_group` | DeepSeek-V3, GLM-5 |
| Shared experts | 0 or 1 (always-on expert) | DeepSeek, GLM, Qwen3.5-MoE, Nemotron |
| Dense first layers | `first_k_dense_replace` 1–3 | DeepSeek, GLM |
| Scale | `routed_scaling_factor` 1.5–2.5 | DeepSeek, GLM, Nemotron |

  A naive MoE (for each expert: gather its tokens, run the MLP, scatter back) is ~200 lines and correct. The fast version needs a **grouped GEMM** and token permutation kernels; that is a kernels question (R2) and the reason vLLM and SGLang carry fused MoE kernels.

### F6. Encoder-decoder, Mamba, multimodal, reasoning: the execution-model differences
- **Encoder-decoder (T5):** two stacks, a one-shot encoder pass per request, a decoder with self-attention cache and a cross-attention cache sized by the input, relative position buckets instead of RoPE (S3: `relative_attention_bias`, `EncDecAttention`). The scheduler must run "encode" steps and "decode" steps. **vLLM no longer lists native encoder-decoder LLMs; its docs point BART and Florence-2 to a plugin** (S4). Usage of T5-family text models is small (F2).
- **Pure Mamba (SSM):** no attention, no KV cache; a fixed state per sequence. Prefix caching and paged blocks don't apply in the usual way. Pure Mamba LMs are rare in downloads (`state-spaces/mamba2-130m`: ~3 k in 30 days, S2). But **Mamba-2 is a core layer of hybrid models** (Nemotron-H, Granite 4-H, Jamba).
- **Hybrids:** need both a paged KV cache (attention layers) and a state cache (linear/Mamba layers) per sequence. Prefix caching and preemption become harder: the state must be snapshotted at chunk boundaries (vLLM added and then removed a `mamba_cache_mode="all"` option in v0.32, S5: shows this is still moving).
- **Multimodal:** a vision encoder (a ViT, non-causal) turns images into embeddings that replace placeholder tokens; plus M-RoPE positions; plus image preprocessing in the server. vLLM's model interface takes `inputs_embeds` and an `embed_input_ids` method so the language model can be reused inside a multimodal model (S4). That's a cheap hook to include now.
- **Reasoning models:** same layers as their base. DeepSeek-R1-Distill-Qwen-1.5B is literally `Qwen2ForCausalLM` (S1). Qwen3 and Qwen3.5 are one model with thinking on by default and an `enable_thinking` switch in the chat template (S7). The work is: chat templates, a `<think>…</think>` parser that returns `reasoning_content` separately, and long-output limits. DeepSeek-R1 itself is DeepSeek-V3 (MLA + MoE), so serving it is an MLA question.

### F7. How the reference engines structure their registries
| Engine | Registry key | Unit of a model | Shared building blocks | Escape hatch | Add-a-model cost |
|---|---|---|---|---|---|
| vLLM v0.34.0 (S4, S5) | `config.json` `architectures` string | A Python class per architecture: `forward(input_ids, positions, intermediate_tensors, inputs_embeds)`, flattened tokens (no batch dim), plus `load_weights` | `Attention`, parallel linear layers, MoE layers, `MambaMixer2`; interfaces `IsHybrid`, `IsAttentionFree`, `MambaBase` | **Transformers backend**: `--model-impl transformers` runs any compatible HF model; release notes say v0.32.0 moved several architectures (Glm, Arcee, GPT-NeoX) onto it (S5, summary of the page, not cross-checked) | One file (~300–600 lines) per family; plugins for out-of-tree models |
| llama.cpp (S6) | GGUF `general.architecture` string; 180 named architectures in `LLM_ARCH_NAMES` (counted 2026-11-24) | One C++ struct per architecture with `build_arch_graph` that composes ggml ops | Shared helpers for attention, FFN, MoE; per-arch "rope type" | none: conversion to GGUF is required | ~8 files touched: converter, `constants.py`, `tensor_mapping.py`, `llama-arch.*`, loader, `llama-model.cpp`; tests on CPU/CUDA/Metal |
| SGLang | `architectures` string → `EntryClass` in a model file; also a Transformers fallback (unverified: docs page moved, 404 at docs.sglang.io on 2026-11-24) | Python class, similar to vLLM | Its own layers (RadixAttention etc.) | Transformers fallback (unverified) | Similar to vLLM |

Common pattern: **architecture string → builder; shapes from config; weights mapped by name; layers composed from shared blocks; special layers (MLA, Mamba) are separate blocks with their own cache spec.** llama.cpp's experience also gives two practical lessons (S6): fold constant tweaks into weights at load time, and never rename an architecture key after files exist.

Notable trend: vLLM is leaning on the Hugging Face Transformers modeling code as a fallback and for some architectures (S4, S5). For a C++ engine (D6) that escape hatch does not exist, so **every architecture we support is code we write and test**. That argues for a narrow, usage-driven list.

### F8. What can be tested on our hardware
Source: S2 (parameter counts from the Hub API, licences from model cards), checked 2026-11-24. Memory figures are our arithmetic (params × bytes).

| Purpose | Model | Params | bf16/fp32 size | Fits | Licence |
|---|---|---|---|---|---|
| First real model, CPU | Qwen/Qwen3-0.6B | 0.75 B | 3.0 GB fp32 | Laptop (14 GB) | Apache-2.0 |
| Llama layout with bias | Qwen/Qwen2.5-0.5B / 1.5B-Instruct | 0.5 / 1.5 B | 2 / 6 GB fp32 | Laptop | Apache-2.0 |
| Llama 3 RoPE scaling | meta-llama/Llama-3.2-1B-Instruct | 1.2 B | 5 GB fp32 | Laptop | Llama 3.2 community licence, **gated** (our unauthenticated fetch got HTTP 401) |
| MoE correctness (fast CI) | trl-internal-testing/tiny-Qwen3MoeForCausalLM | 2.6 M (random weights) | tiny | CI | none stated |
| Real MoE | allenai/OLMoE-1B-7B-0924 | 6.9 B | 13.8 GB bf16 | T4 16 GB (tight) or Kaggle 2×T4 | Apache-2.0 |
| Popular MoE | Qwen/Qwen3-30B-A3B | 30.5 B | 61 GB bf16 | rented 80 GB GPU, or 4-bit on 2×T4 (needs weight quant, R7) | Apache-2.0 |
| Hybrid linear attention | Qwen/Qwen3.5-0.8B / 2B | 0.87 / 2.3 B | 3.5 / 9 GB fp32 | Laptop | Apache-2.0 |
| Hybrid Mamba-2 + MoE | ibm-granite/granite-4.0-h-tiny | 6.9 B | 13.9 GB bf16 | T4 (tight) | Apache-2.0 |
| Sliding window + sinks + MoE | openai/gpt-oss-20b | 20.9 B | ~13 GB in MXFP4 (size from OpenAI's release, unverified here) | T4 16 GB only with MXFP4 support | Apache-2.0 |
| Multimodal (later) | Qwen/Qwen3-VL-2B-Instruct | 2.1 B | 8.5 GB fp32 | Laptop | Apache-2.0 |
| Gemma layout | google/gemma-4-E2B-it | 5.1 B (incl. per-layer embeddings) | – | T4 | Apache-2.0 (S8: Gemma 4 is Apache-2.0, released 2 Apr 2026) |
| Encoder-decoder | google/flan-t5-small | 77 M | tiny | Laptop | Apache-2.0 |

Notes: the T4 has no bf16 tensor cores, so T4 runs use fp16; Gemma-family activations are reported to overflow in fp16 (community reports, unverified). MLA models: no small official checkpoint found; GLM-4.7-Flash is the smallest MLA model in the top-100 list (size not checked, unverified).

## Options
Effort is a rough person-week estimate for this one developer with Claude writing code (unverified, our judgement). "Coverage" refers to F2.

| Option | What is in v1 | Effort | Coverage | Performance / portability | Learning value | Risk |
|---|---|---|---|---|---|---|
| **A. Earlier decision as written** (D-era PRD) | GPT-2, then Llama family (Qwen2.5, Llama 3); MoE later; registry with fixed "one KV cache per layer" | Low | ~1/3 of downloads, mostly 2024-era models | Fine | Medium: GPT-2 transfers little | High: Qwen3.5/hybrids and MoE need a cache/interface rewrite later; demo models look dated to users in 2026 |
| **B. Brief in full** | Dense + MoE + MLA + multimodal + encoder-decoder + Mamba + hybrids, with a registry | Very high (many months) | Near full | Each family half-done; kernels per family on 3+ backends | Broad but shallow | Very high: one developer, no local GPU, many families untestable on budget hardware (DeepSeek-V3: 671B) |
| **C. Usage-driven core, general design (recommended)** | Llama-layout dense family (incl. QK-norm, bias, sliding window, partial rotary, RoPE scaling types) + MoE (Qwen3-MoE, then shared experts) + reasoning parsing; registry and **per-layer cache specs** designed for MLA, state and cross-attention, but only full/sliding KV implemented | Medium | Dense ~1/3 + Qwen3-MoE + reasoning distills; hybrids unlocked next with no redesign | Good: each implemented path gets real kernels and tuning | High: MoE routing, sliding-window cache, registry design are core techniques of modern engines | Medium: MoE throughput needs grouped GEMM (R2) |
| **D. Bet on the newest layout** | Start with hybrid Qwen3.5 (Gated DeltaNet + attention) instead of plain dense | Medium-high | Fastest-growing group (~1/5) | Linear-attention kernels are young; few references outside Triton/PyTorch (flash-linear-attention); hard on 3 backends | Very high, rare skill | High for a first engine: paged-KV, prefix caching and chunked prefill all get harder at once |
| **E. Delegate breadth to a library** | Run model code through an existing library (e.g. ggml graphs or HF Transformers) and build only scheduling/serving | Low | Very high | Inherits the library | Low on the model side | Conflicts with D6 (C++, own kernels) and the learning goal |

## Recommendation

**R6: Option C, a middle path. Confidence: medium-high.**
- Keep the earlier decision's **sequencing** (one family done properly before the next). It is right for one developer.
- Adopt the brief's **architecture registry and standard execution interface**, designed now for the full family list, because adding cache types later is the expensive part.
- **Implement** families in order of (usage × testability) ÷ effort, using the late-2026 picture, not the 2024 one.

### Phased model scope
| Phase | Families / features | Test models | Why |
|---|---|---|---|
| v1 Must | **Llama-layout dense**: Qwen3, Qwen2/2.5, Llama 3.x, SmolLM3 (NoPE layers), Mistral; switches for QKV bias, QK-norm, tied embeddings, partial rotary; RoPE types default / linear / `llama3` / `yarn` | Qwen3-0.6B (first model), Qwen2.5-0.5B/1.5B, Llama-3.2-1B, tiny random checkpoints in CI | ~1/3 of all downloads with one block |
| v1 Must | **Reasoning support**: chat templates with `enable_thinking`, `<think>` parser → `reasoning_content` | Qwen3-0.6B, DeepSeek-R1-Distill-Qwen-1.5B | No new layers; high user value |
| v1 Should | **Per-layer `layer_types` + sliding-window KV** (eviction of old blocks) | Mistral 7B or gpt-oss attention pattern on tiny random models | Needed by Gemma 3/4, gpt-oss, Mistral; forces the per-layer cache design early |
| v1 Should | **MoE**: softmax top-k (Qwen3-MoE, Mixtral), then shared experts and sigmoid/`noaux_tc` router; naive path first, grouped GEMM as an optimisation | tiny-Qwen3MoeForCausalLM (CI), OLMoE-1B-7B (T4), Qwen3-30B-A3B (rented) | MoE is the default above ~20B; MoE scheduling is a strong learning topic |
| v1 Could | GPT-2 as an optional warm-up | gpt2 | Simple, many tutorials (nanoGPT, llm.c); but transfers little |
| v1.x (first after v1) | **Hybrid linear attention**: Gated DeltaNet + gated attention (Qwen3.5/3.6/3.8 text path), recurrent-state cache, skip vision weights | Qwen3.5-0.8B / 2B on the laptop | Second-largest and fastest-growing group; small models run on CPU |
| v1.x | **Mamba-2 hybrids** (Nemotron-H, Granite 4-H) reusing the state cache | granite-4.0-h-tiny | Same cache abstraction as above |
| Later | Gemma 3/4 extras (sandwich norms, softcap, dual RoPE); gpt-oss (sinks, MXFP4, R7); vision encoders (Qwen3-VL / Qwen3.5 vision); MLA (DeepSeek/Kimi/GLM) | as F8 | Each is real work; MLA needs big GPUs to test with real weights |
| Won't (plan) | Encoder-decoder (T5, FLAN-T5, BART); pure Mamba-1; RWKV; diffusion LMs | – | Low usage; separate execution model; vLLM itself moved encoder-decoder to plugins |

### Registry and standard execution interface (design to build in v1)
1. **Registry entry** = `architecture string → {config normaliser, weight-name map, layer builder, rope layout, supported options}`. Many strings map to one builder (e.g. `LlamaForCausalLM`, `Qwen2ForCausalLM`, `Qwen3ForCausalLM`, `MistralForCausalLM` → `DecoderLM`).
2. **Config normaliser** turns HF config variants (`rope_scaling` / `rope_type` / `rope_parameters`, `layer_types` / pattern strings, `text_config` nesting) into one internal `ModelConfig`. Unknown keys that change maths → refuse with a clear error (keeps FR-M10).
3. **Layers built from a per-layer list** of block kinds: `{mixer: full_attn | sliding_attn(W) | mla | linear_attn | mamba2, mlp: dense | moe, norms: pre | sandwich, rope: on | off}`.
4. **Per-layer cache spec**: each mixer declares what it needs (`PagedKV(n_kv_heads, head_dim)`, `SlidingKV(W)`, `Latent(dim)`, `State(shape, dtype)`). The cache manager (domain 5) allocates by spec. v1 implements only `PagedKV` and `SlidingKV`, but the interface exists from day one.
5. **Model interface** (extends the PRD's `forward(BatchMetadata, KvView, logits)`): flattened tokens and positions (vLLM style); an `embed(input_ids)` step and an optional `inputs_embeds` input (hook for multimodal); per-layer cache views; separate `compute_logits` (so only last-token logits are computed).
6. **Every registered architecture** has HF reference logits (generated by Python tools, D6) and a tiny random-weight CI test. This makes "supported" mean "tested".

### Reuse / abstract / build
| Component | Approach | Choice | Why |
|---|---|---|---|
| Model maths reference | Reuse | HF `transformers` modeling code + configs, used from `tools/` to produce reference logits | The ground truth that checkpoints are trained against |
| Weight-name maps | Build (borrow tables) | Own maps per architecture, cross-checked against llama.cpp `tensor_mapping.py` and vLLM `load_weights` | Small; must be exact |
| Config normaliser | Build | C++ on top of a JSON library | Key drift is real (F4) |
| Architecture registry | Build | String → builder table, as in vLLM / llama.cpp | Core design, high learning value, small |
| Layer blocks (attention wrapper, MLP, MoE router, RMSNorm, RoPE table builder) | Build | Composable blocks driven by `layer_types` | Engine's core; core engine logic |
| Attention kernels (GQA/MQA/MHA, sliding) | Abstract | One backend op with `n_kv_heads` and window; implementation decided by R2 | Kernel strategy belongs to domains 4/5/7 |
| MoE expert compute | Abstract | Naive gather/scatter first; grouped GEMM behind the same op later (vendor or own, R2) | Correct first, fast second |
| Linear-attention / Mamba-2 kernels | Defer | Study flash-linear-attention and ggml implementations before choosing | Young kernels; after v1 |
| MLA kernels | Defer | – | Needs large GPUs to validate |
| Vision encoders, M-RoPE | Defer | Interface hook (`inputs_embeds`) only | Large surface |
| Encoder-decoder support | Skip | – | Low usage, separate scheduler path |
| Reasoning parser | Build | Small streaming `<think>` splitter | Cheap, user-visible |
| Chat templates | Reuse (domain 3/9) | A Jinja-subset engine such as Google's `minja` used by llama.cpp (not re-checked today, unverified) | Templates change per model; avoid hand-writing each |
| Test fixtures | Reuse | `trl-internal-testing/tiny-*` random checkpoints + own HF-generated logits | Fast CPU CI for every architecture |

## Impact on the PRD
Requirements to add or change (in [../../prd/model-support.md](../../prd/model-support.md), [../../prd/architecture.md](../../prd/architecture.md), [../../prd/goals-and-non-goals.md](../../prd/goals-and-non-goals.md), [../../prd/scope-and-phases.md](../../prd/scope-and-phases.md)):

| Change | Detail |
|---|---|
| Change: first model | GPT-2 from **Must (v0.3)** to **Could**; Qwen3-0.6B (or Qwen2.5-0.5B) becomes the first model on CPU. M1 milestone wording changes accordingly |
| Change: Llama family row | Add Qwen3 (QK-norm), SmolLM3 (NoPE layers), partial rotary, RoPE types `linear`/`llama3`/`yarn`; Qwen3-0.6B / Qwen2.5-1.5B for headline numbers |
| Change: Mistral / sliding window | Could → **Should**, generalised to per-layer `layer_types` |
| Change: MoE | Later → **Should (v1)**, naive path first; grouped GEMM tied to R2 |
| Add: reasoning | **Must**: `enable_thinking` in templates, `reasoning_content` in API responses (domain 9) |
| Add: hybrid linear attention | New row, **v1.x (first after v1)**: Qwen3.5 text path, recurrent-state cache |
| Change: state-space / hybrid row | Split: Mamba-2 hybrids **v1.x**; pure Mamba **Won't** |
| Keep: NG3 multimodal, NG4 encoder-decoder | Keep as non-goals for v1, mark R6 settled; multimodal moves to "Later" with the `inputs_embeds` hook in v1 |
| Add: FR-M18 | Per-layer cache spec in the model interface (`PagedKV`, `SlidingKV`; room for `Latent`, `State`) |
| Add: FR-M19 | Config normaliser handles `rope_scaling` / `rope_parameters` / `layer_types` / `text_config`; refuses unknown maths-changing keys |
| Add: FR-M20 | Load the language model from `…ForConditionalGeneration` checkpoints and skip vision/audio weights, with a log line |
| Change: AR-6 | Verified by adding MoE (not only the Llama family) without touching scheduler or server |
| Add: NFR | Each architecture has a tiny random-weight CI test plus real-model logits test |
| Add: licence note | Prefer ungated Apache-2.0 models (Qwen, OLMoE, Granite, Gemma 4) for CI; Llama is gated and needs a token |

Risks:
- MoE throughput depends on grouped-GEMM work (R2); a naive MoE will look slow next to vLLM. Report it honestly.
- Hybrid models are where the ecosystem is moving; if v1 slips, the engine may ship without support for the newest Qwen. The cache-spec design keeps this a feature, not a rewrite.
- Config formats drift (three RoPE key styles in one year). The normaliser needs tests per model.
- fp16 on T4 may overflow for some families (Gemma: unverified).

Open questions for the owner:
1. Is dropping GPT-2 as the required first model acceptable, or is it wanted as a learning warm-up?
2. Should MoE be a v1 Must (stronger project story) or Should (less risk)?
3. Is a rented 80 GB GPU for a few hours acceptable to test Qwen3-30B-A3B in bf16, or should MoE testing stay on OLMoE-1B-7B / 4-bit?
4. Is hybrid linear attention (Qwen3.5) the right first post-v1 target, or is vision (multimodal) more important to the owner's job goals?
