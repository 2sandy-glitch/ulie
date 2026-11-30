# Attention variants: MHA, MQA, GQA, MLA, sliding window, linear/hybrid

**Status:** research note, written 2026-11-25. Builds on
[../../domains/model-architectures.md](../../domains/model-architectures.md) (F3) and
[../../domains/memory-and-kv-cache.md](../../domains/memory-and-kv-cache.md) (F1).
Claims carry a link and "(checked 2026-11-25)". "Unverified" means not re-read at the source today.

## 1. Plain-English summary

- **The KV cache is what limits serving.** Every attention variant in this note is, at heart, a
  different answer to one question: "how many bytes per past token must we keep and re-read?"
- **MHA** (multi-head attention): every query head has its own key and value head. Best quality,
  biggest cache.
- **MQA** (multi-query): all query heads share one K/V head. Smallest cache, some quality loss.
- **GQA** (grouped-query): groups of query heads share a K/V head. The default in almost every
  model today (Llama 3, Qwen2.5/3, Mistral). For the engine it is **one kernel with one extra
  number** (`n_kv_heads`).
- **MLA** (DeepSeek multi-head latent attention): store one small compressed vector per token and
  rebuild K and V from it. Cache shrinks ~70x vs. MHA for DeepSeek-V3, but needs its own kernel.
- **Sliding window**: a layer only looks at the last W tokens, so its cache stops growing.
  Modern models mix local (window) and global (full) layers.
- **Linear attention / hybrids** (Gated DeltaNet, Mamba-2): most layers keep a **fixed-size
  state** instead of a growing cache; a few full-attention layers remain. This is how the newest
  Qwen models are built.
- **For ULIE:** GQA (covers MHA/MQA) in Phase 1, sliding window in Phase 4 (v1.0 Should), hybrid
  linear attention first after v1, MLA after that. The `CacheKind` enum already has a slot for each.

**Everyday analogy: a class taking notes in a lecture.**
- MHA: every student (query head) keeps their own full notebook (K/V head).
- GQA: students sit in groups of 4-8 and share one notebook per table.
- MQA: the whole class shares one notebook.
- MLA: the class keeps one tiny shorthand summary per minute, and each student expands it in
  their head when they need it (more thinking, much less paper).
- Sliding window: you only keep the last 10 pages; older pages go in the bin.
- Linear attention: no notebook at all, just one whiteboard that everyone keeps updating. Fixed
  size, but older details fade.

## 2. The problem it solves

During decode, each new token must read the **whole KV cache** of its sequence once per layer.
Decode is memory-bound, so bytes read per token ≈ time per token. The cache also decides how many
sequences fit in GPU memory, which decides throughput.

```
KV bytes per token = 2 (K and V) x layers x n_kv_heads x head_dim x bytes_per_element
KV bytes per sequence = (KV bytes per token) x tokens in context
```

Numbers (fp16/bf16, configs from Hugging Face, checked 2026-11-25 for Qwen2.5-1.5B and Qwen3-0.6B;
Llama-3.1-8B from [memory-and-kv-cache.md](../../domains/memory-and-kv-cache.md), checked 2026-11-24):

| Model | Layout | KV per token | 32K-token sequence | Same model if MHA |
|---|---|---|---|---|
| Qwen3-0.6B | GQA 16 Q / 8 KV, d=128, 28 layers | 112 KiB | 3.5 GiB | 224 KiB/token |
| Qwen2.5-1.5B | GQA 12 Q / 2 KV, d=128, 28 layers | 28 KiB | 0.875 GiB | 168 KiB/token (6x) |
| Llama-3.1-8B | GQA 32 Q / 8 KV, d=128, 32 layers | 128 KiB | 4 GiB (16 GiB at 128K) | 512 KiB/token (4x) |
| DeepSeek-V3 (671B) | MLA, latent 512 + RoPE 64, 61 layers | ~69 KiB | 2.1 GiB | ~4.8 MiB/token (~71x) |

What this means on a T4 (15 GiB usable): Llama-3.1-8B in int4 (~4.5 GiB) leaves ~9 GiB for KV.
That is ~74K tokens with GQA, but only ~18K with MHA. Throughput (sequences in flight) is 4x
lower with MHA for the same memory.

**Latency.** Decode attention reads every K/V byte once. With GQA group size g, each K/V byte is
used by g query heads, so arithmetic intensity ≈ g FLOP/byte (fp16)
([inference-fundamentals.md](../../domains/inference-fundamentals.md)). MHA has g = 1: the
GPU's maths units sit idle while memory streams. MQA/MLA push g to 16-128, so the same bytes do
far more work.

## 3. How it works, step by step

### 3.1 MHA, MQA, GQA: one formula

For a token at position t, per query head i:

```
q_i = W_q,i h_t                         (head_dim)
k_j = W_k,kv(i) h_j , v_j = W_v,kv(i) h_j   for past j <= t
score_ij = (q_i . k_j) / sqrt(head_dim)
p_ij = softmax_j(score_ij)
o_i  = sum_j p_ij v_j
kv(i) = floor(i / g),   g = n_q_heads / n_kv_heads
```

- MHA: g = 1. MQA: g = n_q_heads. GQA: anything in between.
- The only engine change: query head i reads K/V head `i / g`.

```
GQA, Qwen2.5-1.5B (12 query heads, 2 KV heads, g = 6)

 Q heads:  q0 q1 q2 q3 q4 q5 | q6 q7 q8 q9 q10 q11
                 \  |  /              \  |  /
 KV heads:        kv0                   kv1
```

**Worked example, Qwen2.5-1.5B** (hidden 1536, 12 heads, 2 KV heads, 28 layers):
- head_dim = 1536 / 12 = 128.
- Per token per layer: K = 2 x 128 = 256 values, V = 256 values. 512 values x 2 B = 1 KiB.
- x 28 layers = 28 KiB per token (28,672 B).
- 8K-token chat: 8192 x 28 KiB = 224 MiB. A batch of 32 such chats: 7 GiB. Fits a T4 next to
  the 2.9 GiB fp16 weights.
- With MHA (12 KV heads): 168 KiB/token, 32 chats x 8K = 42 GiB. Does not fit.

**The grouped-kernel trick.** A good decode kernel loads each K/V block once and computes all g
query heads against it (FlashInfer and vLLM call it "GQA grouping"; TensorRT-LLM's XQA kernel
does the same for MQA/GQA ([TRT-LLM GPT attention docs](https://nvidia.github.io/TensorRT-LLM/advanced/gpt-attention.html), checked 2026-11-25)).
A naive kernel that loops over query heads re-reads the same K/V g times and loses the win.

### 3.2 MLA (DeepSeek-V2/V3)

Store a compressed latent instead of K and V ([DeepSeek-V2, arXiv:2405.04434](https://arxiv.org/abs/2405.04434), checked 2026-11-25):

```
c_t   = W_DKV h_t                 latent, d_c = 512       <- cached
kR_t  = RoPE(W_KR h_t)            RoPE key, d_R = 64, shared by all heads  <- cached
k_t,i = [ W_UK,i c_t ; kR_t ]     per-head key, 128 + 64 = 192 dims (not cached)
v_t,i = W_UV,i c_t                per-head value, 128 dims (not cached)
```

RoPE is kept in a separate small part because rotation does not commute with the up-projection.

**Weight absorption (the decode trick).** Matrix products are associative:

```
q_i . (W_UK,i c_j) = (W_UK,i^T q_i) . c_j = q~_i . c_j        q~_i has 512 dims
o_i = W_UV,i ( sum_j p_ij c_j )                              apply W_UV once, after attention
```

So in decode, every head attends directly over the latents. This is **MQA with one shared
"KV head"** whose key is 576 wide (512 + 64) and whose value is the 512-wide latent. llama.cpp's
MLA load log shows exactly this: `n_embd_head_k = 576`, `n_embd_head_v = 512`, `n_head_kv = 1`
([PR #12801](https://github.com/ggml-org/llama.cpp/pull/12801), checked 2026-11-25).

Worked numbers, DeepSeek-V3 (61 layers, 128 heads):
- MLA cache: 61 x (512 + 64) x 2 B = 70,272 B ≈ 69 KiB per token.
- Same model with MHA: 61 x 128 x (192 + 128) x 2 B ≈ 4.77 MiB per token. Ratio ≈ 71x.
- Group size g = 128, so decode attention is close to compute-bound: good on H100/B200, which is
  why MLA kernels are tuned for big GPUs.

For prefill, engines usually do the opposite: expand K and V and run normal attention, because
absorption makes each score cost 576 multiplies instead of 192.

### 3.3 Sliding window (local attention)

Token t only attends to positions `t-W+1 .. t`
([Mistral 7B, arXiv:2310.06825](https://arxiv.org/abs/2310.06825), checked 2026-11-25).

```
mask(t, j) = allowed  if  t - W < j <= t
cache size per sequence = min(tokens, W) x per-token bytes  (per layer)
```

Two ways to store it:
1. **Rolling buffer** (Mistral paper): slot = position mod W. Simple, fixed memory.
2. **Paged, free old blocks** (vLLM): keep the normal block table, return blocks that fall wholly
   outside the window to the free list
   ([vLLM hybrid KV cache manager](https://docs.vllm.ai/en/latest/design/hybrid_kv_cache_manager.html), checked 2026-11-25).

Information still flows further than W: after k layers, a token can be influenced by tokens W x k
back (Mistral: 4096 x 32 ≈ 131K, checked 2026-11-25).

**Interleaved local/global.** Gemma 3 uses 5 local (W = 1024) : 1 global layers. Worked example:
a 32K sequence, 6 layers of equal KV size S per token per layer:
- all global: 6 x 32768 x S
- 5:1: 5 x 1024 x S + 1 x 32768 x S = 37,888 S vs 196,608 S, about 5.2x less.

### 3.4 Linear attention and hybrids

Drop the softmax and attention becomes a running sum
([Katharopoulos et al. 2020, arXiv:2006.16236](https://arxiv.org/abs/2006.16236), unverified today):

```
S_t = S_{t-1} + k_t v_t^T            state, d_k x d_v per head (fixed size)
o_t = S_t^T q_t
```

Gated DeltaNet ([arXiv:2412.06464](https://arxiv.org/abs/2412.06464), unverified today) adds a
decay gate alpha and a "delta rule" overwrite beta:

```
S_t = alpha_t S_{t-1} (I - beta_t k_t k_t^T) + beta_t v_t k_t^T
```

- Decode: one state update per token per head. Cost and memory do not grow with context.
- Prefill: a "chunked" parallel form (process 64-token chunks with matrix multiplies, pass the
  state between chunks).
- Weakness: a fixed state cannot recall everything exactly, so hybrids keep some full-attention
  layers.

**Worked example, Qwen3-Next-80B-A3B** (48 layers = 12 x (3 Gated DeltaNet + 1 gated attention);
attention 16 Q / 2 KV heads, head_dim 256; DeltaNet 32 value heads, 16 QK heads, dim 128
([model card](https://huggingface.co/Qwen/Qwen3-Next-80B-A3B-Instruct), checked 2026-11-25)):
- Full-attention KV: 12 layers x 2 x 2 x 256 x 2 B = 24 KiB per token. 32K tokens: 768 MiB.
- DeltaNet state: 36 layers x 32 heads x 128 x 128 x 4 B (fp32) = 72 MiB per sequence, **fixed**
  (state dtype fp32 per [model-architectures.md](../../domains/model-architectures.md); exact
  Qwen3-Next state dtype unverified). Plus a small conv1d buffer.
- If all 48 layers were full attention: 96 KiB per token, 3 GiB at 32K.

## 4. Key papers and history

| Year | Paper | Idea |
|---|---|---|
| 2017 | Attention Is All You Need ([arXiv:1706.03762](https://arxiv.org/abs/1706.03762)) | MHA |
| 2019 | Fast Transformer Decoding: One Write-Head is All You Need ([arXiv:1911.02150](https://arxiv.org/abs/1911.02150)) | MQA: one K/V head, faster decode |
| 2020 | Longformer ([arXiv:2004.05150](https://arxiv.org/abs/2004.05150)) | Sliding window + a few global tokens |
| 2020 | Transformers are RNNs ([arXiv:2006.16236](https://arxiv.org/abs/2006.16236)) | Linear attention as a recurrence |
| 2023 | GQA ([arXiv:2305.13245](https://arxiv.org/abs/2305.13245)) | K/V head groups; uptrain MHA checkpoints with ~5% of pre-training compute; quality near MHA, speed near MQA (checked 2026-11-25) |
| 2023 | Mistral 7B ([arXiv:2310.06825](https://arxiv.org/abs/2310.06825)) | Sliding window 4096 + rolling buffer cache |
| 2023 | StreamingLLM ([arXiv:2309.17453](https://arxiv.org/abs/2309.17453)) | Keep "attention sink" tokens + a window |
| 2023 | Mamba ([arXiv:2312.00752](https://arxiv.org/abs/2312.00752)) | Selective state-space model |
| 2024 | Jamba ([arXiv:2403.19887](https://arxiv.org/abs/2403.19887)) | Mamba + attention hybrid in production |
| 2024 | DeepSeek-V2 ([arXiv:2405.04434](https://arxiv.org/abs/2405.04434)) | MLA: KV cache -93.3% vs DeepSeek 67B (checked 2026-11-25) |
| 2024 | Mamba-2 ([arXiv:2405.21060](https://arxiv.org/abs/2405.21060)) | SSMs as structured attention, faster chunked scan |
| 2024 | Gated DeltaNet ([arXiv:2412.06464](https://arxiv.org/abs/2412.06464)) | Gate + delta rule linear attention |
| 2024 | DeepSeek-V3 ([arXiv:2412.19437](https://arxiv.org/abs/2412.19437)) | MLA at 671B scale |
| 2025 | Gemma 3 report ([arXiv:2503.19786](https://arxiv.org/abs/2503.19786)) | 5:1 local:global, W = 1024 |
| 2025 | Qwen3-Next | 3:1 Gated DeltaNet : gated attention hybrid |
| 2025-26 | DeepSeek-V3.2 DSA, Qwen3.5, GLM-5.3-Flash, Nemotron-H | Sparse top-k over MLA; hybrids become mainstream ([model-architectures.md](../../domains/model-architectures.md)) |

## 5. How engines implement it

| Engine | GQA / MQA | Sliding window | MLA | Linear / hybrid |
|---|---|---|---|---|
| vLLM | All backends take `num_kv_heads`; FlashAttention / FlashInfer group heads | `SlidingWindowSpec`; hybrid KV cache manager frees out-of-window blocks into a shared LRU | `MLAAttentionSpec` (stores latent only, `head_size_v = 0`); MLA backends incl. FlashMLA, FlashInfer, CUTLASS, Triton | `MambaSpec`; state cached at block boundaries for prefix caching |
| SGLang | Standard; FlashInfer / FA3 / Triton backends | Hybrid SWA memory pool (name unverified) | Weight absorption on by default; backends FlashMLA, FA3, FlashInfer, CutlassMLA, TRTLLM MLA, Triton via `--attention-backend` | Qwen3-Next / Qwen3.5 supported (unverified version) |
| TensorRT-LLM | GPT attention plugin; XQA kernel for MQA/GQA decode, on by default | Cyclic KV cache ("circular buffer"), `max_attention_window_size`, per-layer windows; not with beam search | DeepSeek MLA in PyTorch backend (unverified detail) | Mamba support (unverified) |
| llama.cpp | `n_head_kv` from GGUF; `ggml_flash_attn_ext` broadcasts K/V | `llama-kv-cache-iswa.cpp`: two caches (SWA + full) | Merged Apr 2025 (PR #12801): latent stored as one KV head (K 576, V 512); old GGUFs without MLA tensors get no saving | `llama-memory-recurrent.cpp`, `llama-memory-hybrid.cpp`; DSA caches `llama-kv-cache-dsa*.cpp` |
| LMDeploy | TurboMind native | Gemma 3 only on PyTorch engine | DeepSeek-V2/V2.5 on TurboMind with KV int8/int4; V3/V3.2 on PyTorch engine (BF16) | Qwen3.5 on TurboMind (KV int8); Qwen3-Next on PyTorch engine |

Sources: [vLLM kv_cache_interface.py](https://github.com/vllm-project/vllm/blob/main/vllm/v1/kv_cache_interface.py),
[vLLM hybrid manager design](https://docs.vllm.ai/en/latest/design/hybrid_kv_cache_manager.html),
[SGLang DeepSeek docs](https://docs.sglang.ai/references/deepseek.html),
[TRT-LLM GPT attention](https://nvidia.github.io/TensorRT-LLM/advanced/gpt-attention.html),
[llama.cpp src/](https://github.com/ggml-org/llama.cpp/tree/master/src),
[LMDeploy supported models](https://lmdeploy.readthedocs.io/en/latest/supported_models/supported_models.html)
(all checked 2026-11-25).

**Key differences**
- **Sliding window storage:** TRT-LLM uses a ring buffer; vLLM keeps paging and frees blocks;
  llama.cpp keeps two separate caches. Ring buffers are simplest but break prefix sharing.
- **Hybrid page sizes:** vLLM has one memory pool, so all groups must share a page size. For
  Mamba layers it raises the attention block size until the state fits, then pads the state.
  Its coordinator supports exactly two groups (full + one other) (checked 2026-11-25).
- **Prefix cache + sliding window (vLLM):** find the longest full-attention hit left to right,
  then the longest sliding-window hit right to left within it. A window layer needs only the last
  W-1 tokens cached for a hit.
- **MLA prefill vs decode:** SGLang and vLLM use the absorbed form for decode and expanded K/V
  for prefill.
- **MLA kernel hardware:** FlashMLA's current release targets Blackwell (SM100/SM103); Hopper
  support was dropped in its 2026-09-30 release, pinned commit `ba89a34` for Hopper
  ([FlashMLA README](https://github.com/deepseek-ai/FlashMLA), checked 2026-11-25).

## 6. Hardware and model requirements / limits

| Variant | Needs from the model | Needs from hardware / kernels | Limits |
|---|---|---|---|
| GQA/MQA | Trained (or uptrained) that way; `num_key_value_heads` in config | Any GPU/CPU; kernel must group heads | Tensor parallel: n_kv_heads must divide by TP size, or K/V heads are replicated (Qwen2.5-1.5B has 2: TP > 2 replicates) |
| MLA | Trained with MLA (or converted, e.g. TransMLA, unverified) | Dedicated kernel; head dims 576/512 not in many kernels; fast kernels on Hopper/Blackwell | TP cannot split the single latent head: every GPU holds the full cache (so engines use data-parallel attention) |
| Sliding window | `sliding_window`, `layer_types` / `max_window_layers` in config | Mask support in kernel; block-free logic | Qwen2.5 configs carry `sliding_window` but `use_sliding_window: false`: ignore W when false (checked 2026-11-25) |
| Linear / hybrid | Hybrid layer list in config | Chunked-scan kernel (prefill), recurrent kernel (decode), causal conv1d; fp32 state | Prefix caching harder (state only at checkpoints); speculative decoding needs state rollback |

T4 (sm75) specifics: FlashAttention-2 does not run on Turing; head_dim 256 (Gemma, Qwen3-Next
attention) is outside many prebuilt kernels; no FP8. All of GQA, sliding window and linear
attention can still be done with own kernels. MLA performance work is not realistic on a T4,
but MLA correctness is.

## 7. Measured gains, and when it does NOT help

| Variant | Claimed gain | Conditions | Source |
|---|---|---|---|
| MLA | KV cache -93.3%, max generation throughput 5.76x | DeepSeek-V2 vs DeepSeek 67B (also MoE, so not MLA alone) | [arXiv:2405.04434](https://arxiv.org/abs/2405.04434) (checked 2026-11-25) |
| GQA | Quality close to MHA, speed comparable to MQA | T5-XXL uptrained with 5% compute | [arXiv:2305.13245](https://arxiv.org/abs/2305.13245) (checked 2026-11-25) |
| Sliding window | 2x speed at 16K tokens, W = 4096; cache memory 8x lower at 32K "without impacting model quality" | Mistral 7B with FlashAttention / xFormers changes | [arXiv:2310.06825](https://arxiv.org/abs/2310.06825) (checked 2026-11-25) |
| Local:global | KV memory overhead 60% (global only) to under 15% with sliding windows of 1024; minimal perplexity impact | 32K context, Gemma 3 2B-class ablation | [arXiv:2503.19786](https://arxiv.org/abs/2503.19786) (checked 2026-11-25) |
| Hybrid linear | "10 times inference throughput for context over 32K tokens" | Qwen3-Next-80B-A3B-Base vs Qwen3-32B-Base (also MoE, 3B active) | [model card](https://huggingface.co/Qwen/Qwen3-Next-80B-A3B-Instruct) (checked 2026-11-25) |
| MLA in SGLang | 3x to 7x throughput vs baseline | SGLang v0.3, DeepSeek-V2, absorption + FP8 + grouped decode | [LMSYS blog](https://www.lmsys.org/blog/2024-09-04-sglang-v0-3) (unverified numbers) |

**When it does NOT help**
- **Short contexts, small batches:** with 512-token prompts the KV cache is small next to the
  weights; decode time is weight reads, not KV reads.
- **Prefill:** prefill is compute-bound; fewer KV heads barely change it. MLA prefill is even more
  maths than MHA.
- **Sliding window with short prompts:** below W tokens it changes nothing.
- **Linear attention on exact recall tasks** (copying, "needle" lookups) is weaker; that is why
  hybrids keep full layers. Under ~4-8K tokens a hybrid may be no faster.
- **Big gains are often bundled:** DeepSeek-V2 and Qwen3-Next also changed MoE and active params,
  so the headline numbers are not MLA or linear attention alone.

## 8. Pitfalls and common bugs

1. **Wrong head mapping:** using `i % n_kv` instead of `i / g`. Output looks fluent but wrong.
   Golden-logit tests catch it.
2. **head_dim from hidden_size:** Qwen3 has an explicit `head_dim` (128 at hidden 1024, 16 heads,
   so not 1024/16 = 64). Always read `head_dim` first.
3. **Sliding window off-by-one:** W tokens including self (`t-W < j <= t`) vs W before self.
   HF and each engine differ; match HF for the model.
4. **Ignoring `use_sliding_window: false`** (Qwen2.5) or `max_window_layers` (which layers use
   the window).
5. **Freeing window blocks shared by a prefix cache:** must respect ref counts.
6. **Ring buffer + RoPE:** positions must be the real positions, not slot indices.
7. **MLA RoPE part:** applying RoPE to the latent, or using the wrong interleave layout for the
   64-dim RoPE slice.
8. **MLA absorption precision:** pre-multiplying W_UK^T into W_q in bf16 changes rounding; keep
   fp32 for the fold or do it at runtime.
9. **Memory estimator using one formula for all layers:** hybrids need per-layer-kind sums
   (KV tokens for full, min(tokens, W) for window, fixed state for linear).
10. **Linear state in bf16:** drifts over long sequences; keep fp32.
11. **Hybrid prefix cache:** a cached KV prefix is useless without the matching recurrent state
    at the same position.
12. **TP with few KV heads:** splitting 2 KV heads over 4 GPUs needs replication, not splitting.

## 9. How ULIE should do it

ULIE already reserves the slots: `enum class CacheKind { PagedKV, SlidingKV, Latent, State }` and
`LayerCacheSpec { kind, kv_heads_local, head_dim, window }`
([architecture.md](../../../design-history/architecture.md) 4.4 and the registry interface;
[ADR-0009](../../../adr/0009-model-architecture-registry-and-scope.md),
[ADR-0016](../../../adr/0016-paged-kv-cache-and-prefix-index.md); decision D14 in
[decisions.md](../../../decisions.md)).

```
config.json --normaliser--> per-layer list:
  layer 0: PagedKV  {kv_heads 8, head_dim 128}
  layer 5: SlidingKV{kv_heads 8, head_dim 128, window 1024}
  layer 3: State    {heads 32, dk 128, dv 128, fp32}     (post-v1)
  layer k: Latent   {latent 512, rope 64}                 (later)
        |
        v
 KV manager: one block pool for PagedKV + SlidingKV (same page bytes per layer group)
             separate fixed slot pool for State (one slot per running sequence)
        |
        v
 ops registry: attention(desc{n_q, n_kv, head_dim, window, kind}) -> CPU ref | own CUDA | FlashInfer
```

| Step | What | Milestone | Decision link |
|---|---|---|---|
| 1 | GQA in CPU reference and own paged decode kernel; MHA = n_kv == n_q, MQA = n_kv == 1. Kernel loads each K/V block once for the g query heads. Test on Qwen3-0.6B (16/8) and Qwen2.5-1.5B (12/2, g = 6) | Phase 1 (v0.1) | D10, D14, ADR-0004 |
| 2 | Memory estimator sums per-layer kinds; KV/token printed at load (Qwen3-0.6B must print 112 KiB) | Phase 1 | ADR-0016 |
| 3 | SlidingKV: mask in kernels + free blocks fully outside the window (vLLM style, keeps block tables and prefix cache; no ring buffer). Mistral 7B and Gemma 3 as tests | Phase 4 (v1.0 Should) | D14, ADR-0009 |
| 4 | Prefix cache with window layers: hit only if the last W-1 tokens' blocks are present | Phase 4 | ADR-0016 |
| 5 | State: separate fixed-slot pool, chunked-scan + recurrent kernels, fp32 state; prefix cache **off** for hybrid models at first; Qwen3.5 small model as target | First after v1 (Phase 5) | D14, ADR-0009 |
| 6 | Latent (MLA): CPU reference first (learning), then absorbed decode kernel as "MQA with K 576 / V 512" reusing the paged decode kernel shape; prefill with expanded K/V | Later (after hybrids) | ADR-0009 |

Design choices and why:
- **No single global page size requirement** like vLLM: State does not need paging (fixed size
  per sequence), so a separate slot pool is simpler for one developer.
- **Reuse the GQA kernel for MLA decode** where possible: absorbed MLA is MQA with odd head dims.
- Per D20, benchmark sliding window against vLLM and llama.cpp on Mistral-7B at 16K-32K.
- Open item: review `LayerCacheSpec` against Qwen3.5 before v1 freezes it (ADR-0009 risk table).
  It probably needs `state_shape` and `state_dtype` fields.

## 10. Hands-on exercises

All run on the laptop CPU unless marked Kaggle T4. Use a venv: `python -m venv .venv && . .venv/bin/activate`.

**E1. KV-size calculator from real configs (CPU, 15 min).**
```bash
pip install huggingface_hub
python - <<'EOF'
import json
from huggingface_hub import hf_hub_download
for repo in ["Qwen/Qwen3-0.6B", "Qwen/Qwen2.5-1.5B", "mistralai/Mistral-7B-v0.1"]:
    c = json.load(open(hf_hub_download(repo, "config.json")))
    L, nq = c["num_hidden_layers"], c["num_attention_heads"]
    nkv = c.get("num_key_value_heads", nq)
    d = c.get("head_dim") or c["hidden_size"] // nq
    per_tok = 2 * L * nkv * d * 2
    print(repo, f"g={nq//nkv}", f"{per_tok/1024:.0f} KiB/token",
          f"MHA would be {2*L*nq*d*2/1024:.0f} KiB", "window:", c.get("sliding_window"))
EOF
```
Expected: Qwen3-0.6B 112 KiB, Qwen2.5-1.5B 28 KiB. (Mistral may need a Hugging Face login.)

**E2. MHA = GQA = MQA in one function (CPU, numpy).** Write `attn(q, K, V, n_kv)` where q has
shape (n_q, d), K/V shape (T, n_kv, d). Use `kv = i // (n_q // n_kv)`. Check: (a) with n_kv = n_q
it matches a per-head loop; (b) GQA result equals MHA after `np.repeat(K, g, axis=1)`; (c) time
both versions at T = 32K and see that the repeat version moves g times more bytes.

**E3. Sliding window + rolling buffer (CPU, numpy).** Run decode for 100 tokens with W = 16 two
ways: full cache with mask `t-W < j <= t`, and a ring buffer of 16 slots (slot = pos % W, RoPE
on real positions). Assert outputs match to 1e-5. Then break it on purpose (rotate by slot index)
and watch the error.

**E4. MLA absorption equivalence (CPU, numpy, small dims).** d_model 64, heads 4, d_c 16,
d_head 8, d_R 4. Compute attention the naive way (expand K, V per head) and the absorbed way
(`q~ = W_UK^T q`, attend over c, then apply W_UV). Assert `allclose`. Count cached floats per
token: naive 2 x 4 x 8 = 64 vs latent 16 + 4 = 20.

**E5. Linear attention recurrent vs parallel (CPU) + see real KV on T4 (Kaggle).**
- CPU: implement `S += outer(k, v); o = S.T @ q` and the parallel form
  `O = tril(Q K^T) V`; check equal. Add a decay gate alpha and compare.
- Kaggle T4: `pip install vllm` (pin the version that still supports sm75, check first), then
  `vllm serve Qwen/Qwen2.5-1.5B-Instruct --dtype half --max-model-len 8192` and read the startup
  log line with the KV cache size in tokens. Repeat with `Qwen/Qwen3-0.6B`. Explain why the
  smaller model fits **fewer** KV tokens per GiB (112 vs 28 KiB/token).
- Alternative on CPU: `llama-cli -m qwen2.5-1.5b-instruct-q4_k_m.gguf -c 8192 -n 16 -p hi` and
  read the `llama_kv_cache` size line; expect ~224 MiB at fp16 (8192 x 28 KiB).

## 11. Quiz

1. Qwen2.5-1.5B has 12 query heads and 2 KV heads. What is g, and which KV head does query head 7 read?
2. Compute KV per token for Llama-3.1-8B in fp16, and for the same model with 8-bit KV.
3. Why does MLA decode look like MQA to the kernel?
4. Why does GQA barely speed up prefill?
5. Gemma-style 5:1 local (W = 1024) : global. At 1K tokens, how much KV do you save vs all-global?
6. Why is prefix caching harder for hybrid linear-attention models?

<details>
<summary>Answers</summary>

1. g = 12 / 2 = 6. Head 7 reads KV head 7 / 6 = 1 (integer division).
2. 2 x 32 x 8 x 128 x 2 B = 131,072 B = 128 KiB; 8-bit KV = 64 KiB (+ a few % for scales).
3. After absorbing W_UK into the query and W_UV after attention, all heads attend over the same
   cached vector per token (512 latent + 64 RoPE). One shared K/V "head" = MQA, with K dim 576 and
   V dim 512.
4. Prefill is compute-bound (big matrix multiplies over many tokens); the number of KV heads changes
   bytes, not the maths of Q x K^T much. GQA's win is bytes read during decode and cache capacity.
5. Nothing. Below W tokens, local layers keep every token, same as global.
6. The KV part of a prefix can be shared block by block, but a linear layer's state is one
   matrix summarising the whole prefix. You can only reuse it at positions where you saved a
   checkpoint, and it must match the KV prefix exactly.
</details>

## 12. Sources

All checked 2026-11-25 unless marked.
- MQA: https://arxiv.org/abs/1911.02150 (unverified today; cited in model-architectures.md)
- GQA: https://arxiv.org/abs/2305.13245
- DeepSeek-V2 (MLA): https://arxiv.org/abs/2405.04434
- DeepSeek-V3: https://arxiv.org/abs/2412.19437 (unverified today)
- Mistral 7B (sliding window, rolling buffer): https://arxiv.org/abs/2310.06825
- Gemma 3 technical report: https://arxiv.org/abs/2503.19786
- Longformer: https://arxiv.org/abs/2004.05150 (unverified today)
- Linear attention: https://arxiv.org/abs/2006.16236 (unverified today)
- Gated DeltaNet: https://arxiv.org/abs/2412.06464 (unverified today)
- Mamba / Mamba-2 / Jamba: https://arxiv.org/abs/2312.00752, https://arxiv.org/abs/2405.21060, https://arxiv.org/abs/2403.19887 (unverified today)
- StreamingLLM: https://arxiv.org/abs/2309.17453 (checked 2026-11-24 in memory-and-kv-cache.md)
- Qwen3-Next model card: https://huggingface.co/Qwen/Qwen3-Next-80B-A3B-Instruct
- Configs: https://huggingface.co/Qwen/Qwen2.5-1.5B/raw/main/config.json, https://huggingface.co/Qwen/Qwen3-0.6B/raw/main/config.json
- vLLM KV cache specs: https://github.com/vllm-project/vllm/blob/main/vllm/v1/kv_cache_interface.py
- vLLM hybrid KV cache manager: https://docs.vllm.ai/en/latest/design/hybrid_kv_cache_manager.html
- SGLang DeepSeek / MLA: https://docs.sglang.ai/references/deepseek.html ; https://www.lmsys.org/blog/2024-09-04-sglang-v0-3 (numbers unverified)
- TensorRT-LLM GPT attention: https://nvidia.github.io/TensorRT-LLM/advanced/gpt-attention.html
- llama.cpp MLA PR: https://github.com/ggml-org/llama.cpp/pull/12801 ; source tree https://github.com/ggml-org/llama.cpp/tree/master/src
- LMDeploy supported models: https://lmdeploy.readthedocs.io/en/latest/supported_models/supported_models.html
- FlashMLA: https://github.com/deepseek-ai/FlashMLA
- ULIE: [decisions.md](../../../decisions.md) D10, D14, D20; [architecture.md](../../../design-history/architecture.md) 4.4;
  [ADR-0009](../../../adr/0009-model-architecture-registry-and-scope.md); [ADR-0016](../../../adr/0016-paged-kv-cache-and-prefix-index.md);
  [model-architectures.md](../../domains/model-architectures.md); [memory-and-kv-cache.md](../../domains/memory-and-kv-cache.md)
