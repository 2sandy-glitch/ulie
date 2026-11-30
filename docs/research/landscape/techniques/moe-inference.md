# Mixture-of-Experts (MoE) inference

Status: research note, written 2026-11-25. Part of the ULIE landscape study.
Scope: routing, grouped GEMM, memory vs compute, small-GPU strategies, expert offloading.
Related ULIE docs: [decisions D10 and D14](../../../decisions.md),
[architecture 4.5 and 4.6](../../../design-history/architecture.md),
[recommended stack section 6](../../recommended-stack.md),
[model-architectures F5](../../domains/model-architectures.md).

Every external claim has a link and "(checked 2026-11-25)". Claims marked **unverified** come
from secondary sources or from memory and were not confirmed against a primary source.

---

## 1. Plain-English summary

- An MoE layer replaces the one big MLP in each transformer block with many smaller MLPs
  ("experts") plus a tiny "router".
- For each token, the router picks the top-k experts (for example 8 of 128). Only those run.
- So a model can have 30B parameters but use only about 3B of them per token. Compute per token
  is that of a ~3B model. Quality is closer to a much bigger dense model.
- The catch: **all** experts must still sit in memory. Memory is set by total size; compute is
  set by active size.
- At batch 1 an MoE is cheap to decode (few bytes read per token). At large batch nearly every
  expert is touched, so the memory-read advantage mostly disappears.
- Each expert sees only a few tokens per step. Running one small matmul per expert is slow.
  Engines sort tokens by expert and run one **grouped GEMM** kernel for all experts at once.
- On small GPUs the usual trick is **offloading**: keep attention on the GPU and put expert
  weights in CPU RAM, either computing them on the CPU (llama.cpp `--cpu-moe`, Fiddler,
  KTransformers) or copying hot experts to the GPU (expert caches).
- For ULIE: MoE is a v1 "Should" (D14). Build a naive, correct CPU reference first; put a
  grouped-GEMM GPU path behind the same op later.

**Everyday analogy.** A hospital with 128 specialist doctors. A triage nurse (the router) looks
at each patient (token) and sends them to the 8 most suitable doctors. Each patient sees only 8
doctors, so treatment is quick. But the hospital still has to pay rent for all 128 offices
(memory). On a busy day (big batch) every office is in use. On a quiet day most sit idle, and
it is cheaper to keep rarely used doctors in a cheaper building across town (CPU RAM) and call
them in when needed (offloading).

---

## 2. The problem it solves (with numbers)

Dense models pay for every parameter on every token. Quality grows with parameters, but so does
compute (about 2 FLOPs per parameter per token) and bytes read per decode step.

MoE breaks the link between "parameters stored" and "parameters used per token".

| Model | Total params | Active params / token | Ratio | Source |
|---|---|---|---|---|
| Mixtral 8x7B | ~47B | ~13B | 3.6x | [Mixtral paper](https://arxiv.org/abs/2401.04088) (checked 2026-11-25) |
| OLMoE-1B-7B | ~6.9B | ~1.3B | 5.3x | [config](https://huggingface.co/allenai/OLMoE-1B-7B-0924/raw/main/config.json), worked out below (checked 2026-11-25) |
| Qwen3-30B-A3B | ~30.5B | ~3.3B | 9x | [config](https://huggingface.co/Qwen/Qwen3-30B-A3B/raw/main/config.json), worked out below (checked 2026-11-25) |
| DeepSeek-V3 | 671B | 37B | 18x | [DeepSeek-V3 paper](https://arxiv.org/html/2412.19437) (checked 2026-11-25) |

What this means for the three resources:

| Resource | Dense 30B | MoE 30B-A3B | Comment |
|---|---|---|---|
| Weight memory (BF16) | ~61 GB | ~61 GB | **No saving.** All experts must be loaded somewhere |
| FLOPs per token | ~61 GFLOP | ~6.7 GFLOP | ~9x less compute |
| Bytes read per decode step, batch 1 | ~61 GB | ~6.7 GB | ~9x less, so ~9x faster decode on the same bandwidth |
| Bytes read per decode step, batch 64 | ~61 GB | ~60 GB | Almost all experts touched (section 3.4) |

Latency sketch on a T4 (320 GB/s HBM, 16 GB). BF16 Qwen3-30B-A3B does not fit at all. In a
~4.5-bit format the active weights are ~1.9 GB per token, so the bandwidth ceiling is roughly
320 / 1.9 = ~170 tokens/s at batch 1, **if** all 18-19 GB of weights fitted. They do not, which
is why offloading (section 5, 9) is the real small-GPU story.

---

## 3. How it works, step by step

### 3.1 The layer

```
 hidden x (1 token, d=2048)
      |
      +--> router: logits = x . W_g        (W_g is d x E, E = 128)
      |        |
      |        v
      |    scores = softmax(logits)  (or sigmoid, see 3.3)
      |    pick top-k indices i1..ik and weights w1..wk   (k = 8)
      |    (optional) renormalise: w_j = w_j / sum(w)
      |
      +--> expert i1: y1 = W_down_i1 ( SiLU(W_gate_i1 x) * (W_up_i1 x) )
      +--> expert i2: y2 = ...
      ...  (only k experts run)
      |
      v
 out = w1*y1 + w2*y2 + ... + wk*yk   (+ shared expert output, if the model has one)
```

Formula (softmax top-k, Mixtral / Qwen3-MoE / OLMoE style):

```
p      = softmax(x W_g)                      # E probabilities
T      = TopK(p, k)                          # chosen expert ids
w_i    = p_i / sum_{j in T} p_j   if norm_topk_prob else p_i      (for i in T)
MoE(x) = sum_{i in T} w_i * FFN_i(x)
FFN_i  = W_down_i ( SiLU(W_gate_i x) ⊙ W_up_i x )
```

Note: Qwen3-30B-A3B has `norm_topk_prob: true`; OLMoE has `norm_topk_prob: false`. Getting this
flag wrong gives plausible but wrong text (section 8).

### 3.2 Worked example: Qwen3-30B-A3B

From [config.json](https://huggingface.co/Qwen/Qwen3-30B-A3B/raw/main/config.json) (checked
2026-11-25): 48 layers, hidden d = 2048, `moe_intermediate_size` f = 768, 128 experts, 8 per
token, 32 Q heads / 4 KV heads, head_dim 128, vocab 151,936, untied embeddings.

| Part | Formula | Per layer | x 48 layers / total |
|---|---|---|---|
| One expert | 3 x d x f = 3 x 2048 x 768 | 4.72 M | - |
| All experts | 128 x 4.72 M | 604 M | **28.99 B** |
| Router | d x E = 2048 x 128 | 0.26 M | 12.6 M |
| Attention | Q 2048x4096 + K 2048x512 + V 2048x512 + O 4096x2048 | 18.9 M | 0.91 B |
| Embedding + LM head | 2 x 151,936 x 2048 | - | 0.62 B |
| **Total** | | | **~30.5 B** |
| **Active** | 8 experts x 4.72 M x 48 + attention + head + router | | **~3.3 B** |

Memory:
- BF16: 30.5 B x 2 bytes = **61 GB**. Q4_K-class GGUF (~4.5-5 bits/weight): **~17-19 GB**
  (unverified exact file size).
- Per decode token at batch 1, the experts read are 8 x 4.72 M x 48 = 1.81 B weights = 3.6 GB in
  BF16, or about 1 GB in 4-bit.

### 3.3 Router variants (what actually differs between models)

| Variant | Scoring | Selection | Weight | Models |
|---|---|---|---|---|
| Softmax top-k | softmax over all E | top-k on probs | probs (opt. renormalised) | Mixtral, Qwen3-MoE, OLMoE |
| Softmax-after-topk | raw logits | top-k on logits | softmax over the k picked | gpt-oss (unverified), llama.cpp `SOFTMAX_WEIGHT` |
| Sigmoid + bias (aux-loss-free) | sigmoid(x . e_i) | top-k on s_i + b_i | s_i (no bias), renormalised | DeepSeek-V3, GLM |
| Group-limited | as above | pick best groups first, then top-k inside | as above | DeepSeek-V3 (`n_group`, `topk_group`) |
| sqrt-softplus | sqrt(softplus(logit)) | top-k | as above | DeepSeek-V4 (unverified) |
| Shared expert | always-on extra MLP added to the sum | - | 1 (or gated) | DeepSeek, GLM, Qwen3.5-MoE, Nemotron |

DeepSeek-V3: "the bias term is only used for routing"; the gate value comes from the original
sigmoid score ([paper, eqs. 13-16](https://arxiv.org/html/2412.19437), checked 2026-11-25).
llama.cpp mirrors this with a comment "leave probs unbiased as it's later used to get expert
weights" ([llama-graph.cpp `build_moe_ffn`](https://github.com/ggml-org/llama.cpp/blob/master/src/llama-graph.cpp), checked 2026-11-25).

### 3.4 Memory vs compute: how many experts does a batch touch?

If routing were uniform and independent, a batch of B tokens touches on average:

```
distinct_experts(B) = E * (1 - (1 - k/E)^B)
tokens_per_expert   = B * k / E
```

Qwen3-30B-A3B (E = 128, k = 8):

| Batch B | Distinct experts touched | Fraction of expert bytes read | Avg tokens per expert |
|---|---|---|---|
| 1 | 8 | 6 % | 0.06 |
| 8 | 51.6 | 40 % | 0.5 |
| 32 | 111.8 | 87 % | 2 |
| 64 | 125.9 | 98 % | 4 |
| 512 | 128 | 100 % | 32 |

Two lessons:
1. **Decode at batch 1 is MoE's sweet spot** (memory-bound, few bytes).
2. **Even at batch 64, each expert GEMM has only ~4 rows.** That is far below what a tensor core
   needs to be compute-bound. The expert matmuls stay memory-bound until B x k / E reaches
   roughly 64-128 tokens per expert. That is why large MoE serving uses expert parallelism and
   huge batches, and why small-batch MoE needs grouped GEMM to avoid launch overhead.

Real routing is not uniform. Some experts are "hot", which helps caches (section 5.3) and hurts
load balance in expert parallelism.

### 3.5 Grouped GEMM: running all experts in one kernel

Naive loop (correct, slow on GPU):

```
for e in 0..E-1:
    rows = tokens routed to e           # gather
    if rows empty: continue
    y[rows] += w[rows,e] * FFN_e(x[rows])  # 3 small GEMMs + scatter
```

That is up to 3 x 128 = 384 tiny GEMM launches per layer, x 48 layers.

Fused/grouped version (what vLLM, SGLang, TRT-LLM and LMDeploy do):

```
 step 1  topk_ids [B, k]  ->  sort (token,slot) pairs by expert id      "permute"
 step 2  pad each expert's group to a multiple of BLOCK_M               "align block size"
          expert 0: t3 t9 t17 -- | expert 1: t1 -- -- -- | expert 5: t2 t4 t8 t11 | ...
 step 3  ONE kernel launch; each thread block owns (expert e, tile of BLOCK_M rows, tile of N)
          and multiplies its rows by W_e  (gate+up fused, then SiLU*mul)
 step 4  same for W_down
 step 5  multiply by router weight and scatter-add back to token order   "unpermute + reduce"
```

In vLLM these steps are `moe_align_block_size` and the Triton `fused_moe_kernel`
([fused_moe.py docs](https://docs.vllm.ai/en/stable/api/vllm/model_executor/layers/fused_moe/fused_moe/),
checked 2026-11-25). MegaBlocks reframed the same idea as block-sparse matmul and removed token
dropping ([paper](https://arxiv.org/abs/2211.15841), checked 2026-11-25).

### 3.6 Offloading, in one picture

```
           GPU (16 GB)                          CPU RAM (e.g. 30 GB)
 +----------------------------+          +-----------------------------+
 | embeddings, attention,      |  x (4KB) | routed expert weights        |
 | norms, router, KV cache,    | -------> | (most of the bytes)          |
 | shared experts,             |          | option A: compute here (AVX) |
 | hot-expert cache (option B) | <------- | option B: copy expert -> GPU |
 +----------------------------+  y (4KB) +-----------------------------+
```

Option A moves **activations** (a few KB per token per layer). Option B moves **weights** (MBs
per expert). At batch 1, A wins; for long prompts (prefill), copying weights once and reusing them
for thousands of tokens wins. Fiddler states exactly this trade-off
([arXiv 2402.07033](https://arxiv.org/abs/2402.07033), checked 2026-11-25).

---

## 4. Key papers and history

| Year | Paper | Idea |
|---|---|---|
| 1991 | Jacobs et al., "Adaptive Mixtures of Local Experts" | Original gated experts idea (unverified link) |
| 2017 | [Shazeer et al., Sparsely-Gated MoE](https://arxiv.org/abs/1701.06538) | Noisy top-k gating, load-balancing loss, 137B LSTM MoE |
| 2020 | [GShard](https://arxiv.org/abs/2006.16668) | Top-2 routing, expert capacity, experts sharded across devices |
| 2021 | [Switch Transformer](https://arxiv.org/abs/2101.03961) | Top-1 routing, capacity factor, token dropping |
| 2022 | [MegaBlocks](https://arxiv.org/abs/2211.15841) | Block-sparse grouped GEMM, no dropped tokens; up to 40% faster than Tutel |
| 2023 | [Eliseev & Mazur, MoE offloading](https://arxiv.org/abs/2312.17238) | LRU expert cache + speculative expert prefetch; Mixtral on Colab T4 |
| 2024 | [Mixtral of Experts](https://arxiv.org/abs/2401.04088) | Open 8-expert top-2 model; MoE goes mainstream |
| 2024 | [DeepSeekMoE](https://arxiv.org/abs/2401.06066) | Fine-grained experts + shared experts |
| 2024 | [Fiddler](https://arxiv.org/abs/2402.07033) | Compute experts on the CPU, move activations not weights |
| 2024 | [OLMoE](https://arxiv.org/abs/2409.02060) | Fully open 7B/1.3B MoE; good small study model |
| 2024 | [DeepSeek-V3](https://arxiv.org/abs/2412.19437) | Sigmoid router, aux-loss-free bias balancing, node-limited routing, 671B/37B |
| 2025 | [Qwen3 tech report](https://arxiv.org/abs/2505.09388) | 128 experts top-8, no shared expert, global-batch balancing (unverified detail) |
| 2025 | [KTransformers (SOSP '25)](https://madsys.cs.tsinghua.edu.cn/publication/ktransformers-unleashing-the-full-potential-of-cpu/gpu-hybrid-inference-for-moe-models/) | AMX/AVX-512 CPU expert kernels + GPU attention; expert deferral |
| 2025 | [DeepEP](https://github.com/deepseek-ai/DeepEP) | All-to-all dispatch/combine kernels for expert parallelism |

---

## 5. How engines implement it

| Engine | Router + top-k | Expert compute | Parallelism / offload | Source pointer |
|---|---|---|---|---|
| vLLM | `fused_moe/router/`, fused top-k softmax kernels | Triton `fused_moe_kernel` + `moe_align_block_size`; "modular kernel" lets CUTLASS, FlashInfer, DeepGEMM, Marlin backends plug in; tuned JSON configs per GPU in `configs/` | `--enable-expert-parallel`; `prepare_finalize/` for all2all (DeepEP etc.); EPLB (`eplb_triton.py`) | [`vllm/model_executor/layers/fused_moe/`](https://github.com/vllm-project/vllm/tree/main/vllm/model_executor/layers/fused_moe) |
| SGLang | `topk.py`, `hash_topk.py` | `fused_moe_triton/`, `cutlass_moe.py`, FlashInfer/TRT-LLM MoE wrappers, `moe_runner/` | `ep_moe/`, `token_dispatcher/` (DeepEP); `kt_ep_wrapper.py` = KTransformers CPU/GPU hybrid | [`python/sglang/srt/layers/moe/`](https://github.com/sgl-project/sglang/tree/main/python/sglang/srt/layers/moe) |
| TensorRT-LLM | `moeTopKFuncs.cuh`, `moe_utils.cuh` | CUTLASS grouped MoE GEMM in `kernels/moe/`; "MoE as dense GEMM" for low-latency Blackwell | Wide EP, all2all comm kernels (`moeCommKernelsCommon.h`) | [`cpp/tensorrt_llm/kernels/`](https://github.com/NVIDIA/TensorRT-LLM/tree/main/cpp/tensorrt_llm/kernels), [blog](https://nvidia.github.io/TensorRT-LLM/blogs/tech_blog/blog24_MoE_as_Dense_GEMM.html) |
| llama.cpp | `build_moe_ffn`: softmax, sigmoid, softmax-weight, sqrt-softplus; `exp_probs_b` bias; group limit; `ggml_argsort_top_k` | `ggml_mul_mat_id` (one op indexes expert weights by id), merged gate/up option | `--cpu-moe`, `--n-cpu-moe N`, `-ot "exps=CPU"`, `--moe-cache-mib N` GPU expert cache | [`src/llama-graph.cpp`](https://github.com/ggml-org/llama.cpp/blob/master/src/llama-graph.cpp), [server README](https://github.com/ggml-org/llama.cpp/blob/master/tools/server/README.md) |
| LMDeploy (TurboMind) | C++ gate + top-k | CUTLASS-style fused grouped kernels (`src/turbomind/kernels/gemm/`, `moe_utils_v2`); a cuBLAS grouped path for SM100 was proposed in PR #4490 (merge unverified) | TP; serves Qwen3-30B-A3B 4-bit | [lmdeploy repo](https://github.com/InternLM/lmdeploy), [PR #4490](https://github.com/InternLM/lmdeploy/pull/4490) |
| KTransformers | GPU | CPU experts with AMX (prefill) / AVX-512 (decode), NUMA-aware | CPU/GPU hybrid; now an SGLang backend | [LMSYS blog](https://www.lmsys.org/blog/2025-10-22-KTransformers), [paper](https://madsys.cs.tsinghua.edu.cn/publication/ktransformers-unleashing-the-full-potential-of-cpu/gpu-hybrid-inference-for-moe-models/SOSP25-chen.pdf) |
| HF transformers | Python loop | Loop over experts (gather, MLP, `index_add_`) | none | `modeling_qwen3_moe.py` (ULIE's correctness oracle, ADR-0021) |

All directory listings checked 2026-11-25 via the GitHub contents API.

Main differences:
- **Who owns the routing kernel.** vLLM, SGLang and TRT-LLM fuse softmax + top-k + renormalise
  into one small kernel. llama.cpp builds it from generic graph ops.
- **Grouped GEMM style.** GPU engines permute tokens and launch one grouped kernel.
  llama.cpp's `ggml_mul_mat_id` is a generic "matmul with per-row weight index" op; each backend
  decides how to batch it.
- **Target.** vLLM, SGLang and TRT-LLM optimise big-batch, multi-GPU expert parallelism.
  llama.cpp and KTransformers optimise one GPU + lots of CPU RAM. ULIE's hardware is the second
  kind.
- **Tuning tables.** vLLM ships per-GPU JSON tile configs, keyed by E, N and device name. A GPU
  without a table (like the T4) falls back to defaults (unverified how much slower).

---

## 6. Hardware and model requirements / limits

| Constraint | Effect |
|---|---|
| Memory = total params | 30B-A3B needs ~61 GB BF16, ~18 GB 4-bit. Does not fit a T4 (16 GB) or the owner's laptop (14 GB RAM) in one place |
| Kaggle | 2x T4 (16 GB each) and ~29-30 GB system RAM (RAM figure unverified). Q4 Qwen3-30B-A3B fits RAM + GPU split |
| T4 (sm75) | FP16 only on tensor cores, no BF16/FP8 compute. Many fused MoE backends (Marlin MoE, DeepGEMM, FP8/FP4 MoE) need sm80/sm90+ (unverified per backend) |
| PCIe | T4 is PCIe 3.0 x16, ~16 GB/s peak (unverified sustained). Copying one Qwen3 expert (4.72 M x 2 B = 9.4 MB FP16) takes ~0.6 ms; 8 experts x 48 layers per token = ~3.6 GB = ~0.23 s, i.e. weight-streaming caps decode near ~4 tok/s |
| CPU compute for experts | Laptop DDR4 ~30-40 GB/s (unverified). Q4 active experts ~1 GB/token -> ceiling ~30-40 tok/s for Qwen3-30B-A3B if all weights were in RAM |
| Model shapes | E from 8 to 512, k from 1 to 10, optional shared expert, first-k dense layers (DeepSeek-V3: first 3) |
| Expert parallelism | Needs fast interconnect (NVLink / InfiniBand) for all2all; out of scope for ULIE budget ([architecture](../../../design-history/architecture.md) "Multi-node, pipeline/expert/context parallelism") |

---

## 7. Measured gains (and when it does not help)

| Result | Conditions | Source |
|---|---|---|
| Mixtral-8x7B 2.09 tok/s on Colab T4 vs 0.66 tok/s naive offloading (3.2x) | 2-bit HQQ experts, 4-bit attention, LRU cache k=4, speculative prefetch | [Eliseev & Mazur Table 2](https://arxiv.org/html/2312.17238) (checked 2026-11-25) |
| Same, LRU cache alone: 1.17 -> 1.57 tok/s on T4; prefetch adds to 2.09 | same | same |
| 8.2x (RTX 6000) and 10.1x (L4) lower single-batch latency vs offloading baselines | Mixtral-8x7B unquantized, 24 GB GPU, 32-48 core Xeon | [Fiddler](https://arxiv.org/abs/2402.07033) (checked 2026-11-25) |
| >3 tok/s for 90 GB unquantized Mixtral on one 24 GB GPU | same | [Fiddler README](https://github.com/efeslab/fiddler) (checked 2026-11-25) |
| Prefill 4.62-19.74x, decode 1.25-4.09x over prior hybrid systems | DeepSeek-V3/R1 class, Xeon with AMX + GPU | KTransformers abstract via mirror (**unverified** against the English PDF) |
| Up to 40% faster than Tutel (training) | MegaBlocks block-sparse kernels | [MegaBlocks](https://arxiv.org/abs/2211.15841) (checked 2026-11-25) |
| ~9x less compute than a 30B dense model | Qwen3-30B-A3B active 3.3B of 30.5B | Section 3.2 (own arithmetic) |

When MoE (or a given MoE trick) does **not** help:
- **Large-batch decode on one GPU.** At B = 64 almost every expert is read (section 3.4), so bytes
  per step approach a dense model of the same total size. You still save compute, but decode was
  memory-bound anyway.
- **When the model does not fit.** A 30B-A3B model needs 30B worth of memory. A 3B dense model
  with the same active size is far easier to host.
- **CPU-expert offloading for prefill.** Thousands of prompt tokens make expert work
  compute-bound; a laptop CPU is ~50-100x slower than a GPU there. llama.cpp has a threshold
  (`GGML_OP_OFFLOAD_MIN_BATCH`, default 32) above which it copies weights to the GPU instead
  ([guide](https://huggingface.co/blog/Doctor-Shotgun/llamacpp-moe-offload-guide), checked 2026-11-25).
- **Expert caches with random routing.** If routing has little locality, an LRU cache thrashes
  and every miss pays a PCIe copy.
- **Tiny models.** With f = 768, an expert GEMM per token is tiny; kernel launch and routing
  overhead can dominate unless fused.

---

## 8. Pitfalls and common bugs

| Pitfall | Symptom | Guard |
|---|---|---|
| Wrong `norm_topk_prob` (renormalise or not) | Fluent but subtly wrong text; logits off by a few % | Compare logits with HF on a tiny random model per architecture |
| Softmax before vs after top-k | Same as above | Router variant is an explicit enum in the config normaliser, never guessed |
| Bias used in the weight (DeepSeek `e_score_correction_bias`) | Wrong outputs; bias only selects | Unit test: bias changes selection, not weights |
| Ties in top-k | Non-deterministic expert choice between CPU and GPU | Stable tie-break by lowest expert id, document it |
| Router computed in FP16 | Different experts picked vs reference; drift over long outputs | Router logits + softmax in FP32 (HF and vLLM do this, unverified for every engine) |
| Forgetting shared expert or first-k dense layers | Garbage from layer 0 | Per-layer "MLP kind" in the layer spec |
| Scatter-add race / wrong token order after unpermute | Correct for B=1, wrong for B>1 | Test with B > 1 and duplicated tokens |
| Padding rows in grouped GEMM read as real tokens | Out-of-bounds reads, NaNs | Sentinel index, masked loads |
| Empty experts | Zero-size GEMM crash in a vendor library | Skip empty groups |
| Weight name zoo (`experts.N.gate_proj` vs fused `gate_up_proj` vs GGUF `ffn_gate_exps`) | Load failures or silent transposes | `WeightSource` maps names once; shape checks at load |
| Offload count direction | `--n-cpu-moe` behaviour surprises (README says "first N layers", one guide says it counts from the highest layers) | Treat as unverified; in ULIE, take an explicit list of layer ids |
| Benchmarking with random prompts | Routing locality differs from real text, cache hit rates misleading | Benchmark on real chat traces |

---

## 9. How ULIE should do it

Grounding in ULIE decisions:
- **D14 / [ADR-0009](../../../adr/0009-model-architecture-registry-and-scope.md):** MoE
  (Qwen3-MoE style) is a v1 **Should**, after the Llama-layout dense family.
- **D10 / [ADR-0004](../../../adr/0004-kernel-strategy-split-hybrid.md):** "MoE expert compute:
  naive gather/scatter first; grouped GEMM later behind the same op" (abstract).
- **D15 / [ADR-0010](../../../adr/0010-model-formats-safetensors-then-gguf.md):** GGUF with
  Q4_K etc. is how a 30B-A3B model fits the owner's hardware.
- **[ADR-0005](../../../adr/0005-backend-abstraction.md):** every op has a CPU reference;
  ops registry picks the implementation at load.
- **[ADR-0021](../../../adr/0021-testing-and-benchmarking-approach.md):** HF transformers is the
  logits oracle; tiny random-weight models in CI.
- Expert parallelism across GPUs: out of scope on this budget ([architecture](../../../design-history/architecture.md)).

Design sketch:

```
 LayerSpec.mlp_kind = Dense | MoE{E, k, router: RouterKind, norm_topk, n_shared,
                                  group: {n_group, topk_group} | none, act}
 RouterKind = SoftmaxTopK | TopKThenSoftmax | SigmoidBias | SqrtSoftplus

 op moe_route(x[B,d], W_g, bias?) -> ids[B,k] int32, w[B,k] fp32     // FP32 always
 op moe_experts(x[B,d], ids, w, ExpertWeights[E]) -> y[B,d]
        impl CPU-ref : loop over experts, gather/scatter         (Phase 4, first)
        impl CUDA-v1 : permute + loop of cuBLAS GEMMs per non-empty expert
        impl CUDA-v2 : permute + align + one grouped GEMM kernel (own, learning)
        impl CUDA-lib: CUTLASS grouped GEMM if licence/arch fit  (later)
 ExpertPlacement per layer: GPU | CPU-compute | CPU-store + GPU cache   (offload)
```

Milestones (labels from [architecture](../../../design-history/architecture.md)):

| Phase | MoE work | Exit check |
|---|---|---|
| 1 (basic runtime) | Nothing MoE yet; keep `LayerSpec` able to say "MoE" so the registry is ready (D14) | Dense Qwen3-0.6B passes |
| 2 (performance) | Learning exercise only: CUDA permute + per-expert GEMM loop on a tiny random MoE | Matches CPU ref within FP16 tolerance |
| 4 (breadth, v1.0) | **Qwen3-MoE support (Should):** router variants, CPU reference, GGUF `*_exps` tensors, CUDA-v1, `ExpertPlacement=CPU-compute` (llama.cpp-style offload) | OLMoE-1B-7B and Qwen3-30B-A3B logits match HF; Qwen3-30B-A3B Q4 runs on Kaggle T4 + RAM; benchmark vs llama.cpp `--cpu-moe` (D20) |
| 5 (advanced) | CUDA-v2 own grouped GEMM; GPU expert LRU cache; DeepSeek sigmoid/group router + MLA | Beats CUDA-v1 at B >= 8; documented hit rates |

Choices and reasons:
- **Offload by computing experts on the CPU first (Fiddler / llama.cpp style), not by copying
  weights.** ULIE's real hardware is one T4 + RAM; at batch 1 moving 4 KB of activations beats
  moving MBs of weights.
- **Grouped GEMM is ULIE's to build later, not now.** The CUDA-v1 loop is correct and simple;
  own grouped GEMM is an excellent learning milestone, like own FlashAttention (D10).
- **No new ADR needed yet** for the naive path; one is needed before adding expert offload
  placement, since it changes the memory planner. Proposed title: "ADR-00xx: MoE expert placement
  and offload".

---

## 10. Hands-on exercises

All run on the owner's laptop (6 cores, 14 GB RAM) or a free Kaggle T4 notebook.

**E1. Write an MoE layer and check it against HF (CPU, ~1 GB RAM).**
```bash
python -m venv .venv && . .venv/bin/activate
pip install "torch==2.*" --index-url https://download.pytorch.org/whl/cpu
pip install transformers numpy
```
```python
import torch, numpy as np
from transformers import Qwen3MoeConfig
from transformers.models.qwen3_moe.modeling_qwen3_moe import Qwen3MoeSparseMoeBlock
cfg = Qwen3MoeConfig(hidden_size=64, moe_intermediate_size=32, num_experts=16,
                     num_experts_per_tok=4, norm_topk_prob=True)
blk = Qwen3MoeSparseMoeBlock(cfg).eval()
x = torch.randn(1, 5, 64)
ref = blk(x)[0] if isinstance(blk(x), tuple) else blk(x)
# TODO: your numpy version: router -> softmax -> top-k -> renorm -> loop over experts
# read weights from blk.gate.weight and blk.experts (layout differs by transformers version)
# assert np.allclose(mine, ref.detach().numpy(), atol=1e-5)
```
Then flip `norm_topk_prob` and see how much the output changes.

**E2. Simulate expert coverage vs batch (CPU, seconds).**
```python
import numpy as np
E, k = 128, 8
for B in [1, 8, 32, 64, 256]:
    hits = [len(np.unique(np.concatenate([np.random.choice(E, k, replace=False) for _ in range(B)])))
            for _ in range(200)]
    print(B, np.mean(hits), E*(1-(1-k/E)**B))
```
Compare with the table in 3.4. Bonus: use skewed probabilities (Zipf) and watch coverage drop.

**E3. Small MoE vs dense on your laptop with llama.cpp (CPU).**
```bash
git clone https://github.com/ggml-org/llama.cpp && cd llama.cpp
cmake -B build -DCMAKE_BUILD_TYPE=Release && cmake --build build -j6
hf download <an OLMoE-1B-7B Q4_K_M GGUF repo> --include "*Q4_K_M*" --local-dir models  # repo name unverified
hf download Qwen/Qwen2.5-1.5B-Instruct-GGUF --include "*q4_k_m*" --local-dir models
./build/bin/llama-bench -m models/<olmoe>.gguf -t 6 -p 128 -n 64
./build/bin/llama-bench -m models/qwen2.5-1.5b-instruct-q4_k_m.gguf -t 6 -p 128 -n 64
```
Predict first: OLMoE has ~1.3B active of ~6.9B, so decode speed should be close to the 1.5B
dense model but its file ~3x bigger. Write down predicted vs measured.

**E4. Offload sweep on Kaggle T4 (GPU, ~1 hour).** Notebook with GPU T4 enabled:
```bash
git clone https://github.com/ggml-org/llama.cpp && cd llama.cpp
cmake -B build -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=75 && cmake --build build -j4
hf download Qwen/Qwen3-30B-A3B-GGUF --include "*Q4_K_M*" --local-dir m   # check repo/file names
for N in 48 40 32 24 16; do
  ./build/bin/llama-bench -m m/*Q4_K_M*.gguf -ngl 99 --n-cpu-moe $N -p 512 -n 64 -t 4
done
./build/bin/llama-bench -m m/*Q4_K_M*.gguf -ngl 99 -ot "exps=CPU" -p 512 -n 64 -t 4
```
Plot tok/s (prefill and decode) vs N. Explain the shape with the PCIe and CPU-bandwidth numbers in
section 6. If `llama-bench` rejects `--n-cpu-moe`, use `llama-cli` / `llama-server` timings
instead (bench flag support unverified).

**E5. Loop vs grouped GEMM microbenchmark (Kaggle T4, PyTorch).**
```python
import torch, time
E, k, d, f = 128, 8, 2048, 768
W = torch.randn(E, d, f, device="cuda", dtype=torch.float16)
for B in [1, 8, 64, 512]:
    x = torch.randn(B, d, device="cuda", dtype=torch.float16)
    ids = torch.stack([torch.randperm(E, device="cuda")[:k] for _ in range(B)])
    flat = ids.flatten(); order = flat.argsort(); tok = order // k   # permute
    xs = x[tok]; counts = torch.bincount(flat, minlength=E).tolist()
    def loop():
        outs, s = [], 0
        for e, c in enumerate(counts):
            if c: outs.append(xs[s:s+c] @ W[e]); s += c
        return outs
    torch.cuda.synchronize(); t = time.time()
    for _ in range(20): loop()
    torch.cuda.synchronize(); print(B, "loop ms", (time.time()-t)/20*1e3)
```
Then add a padded `torch.bmm` version (pad each group to max count) and compare. Count kernel
launches with `torch.profiler`. This is the motivation for one grouped kernel.

---

## 11. Quiz

1. Qwen3-30B-A3B: why does it need ~61 GB in BF16 even though only ~3.3B params are active?
2. With E = 128, k = 8 and uniform routing, about how many distinct experts does a batch of 32
   touch, and how many tokens does each expert see on average?
3. In DeepSeek-V3, what is the bias term `b_i` used for, and what is it **not** used for?
4. Why do engines permute tokens and use one grouped GEMM instead of looping over experts?
5. On one T4 with lots of CPU RAM, at batch 1, is it better to copy expert weights to the GPU or
   to run experts on the CPU? Why? When does the answer flip?
6. Which ULIE decision makes MoE a v1 Should, and what is ULIE's planned first implementation of
   the expert compute op?

<details>
<summary>Answers</summary>

1. All 128 experts per layer must be stored because any token can pick any expert. Memory scales
   with total params (30.5B x 2 bytes), compute with active params.
2. 128 x (1 - (120/128)^32) = ~112 experts (87 %); 32 x 8 / 128 = 2 tokens per expert.
3. Only for choosing the top-k experts (load balancing without an auxiliary loss). It is not
   added into the gating weight that scales each expert's output.
4. Each expert sees only a few tokens, so per-expert GEMMs are tiny; hundreds of launches per
   layer waste time and leave the GPU idle. Sorting tokens by expert and running one kernel
   over all (expert, tile) pairs keeps the GPU busy.
5. Run on the CPU: you move a few KB of activations instead of MBs of weights over ~16 GB/s PCIe.
   It flips for large batches or long prefill, where each copied expert is reused by many tokens
   and GPU compute wins (llama.cpp's offload threshold is 32 tokens by default).
6. D14 (ADR-0009). Per D10 and the stack table: a naive gather/scatter CPU reference, then a CUDA
   path, with grouped GEMM later behind the same `moe_experts` op.

</details>

---

## 12. Sources

All checked 2026-11-25 unless marked unverified.

Papers
- Shazeer et al. 2017: https://arxiv.org/abs/1701.06538
- GShard 2020: https://arxiv.org/abs/2006.16668
- Switch Transformer 2021: https://arxiv.org/abs/2101.03961
- MegaBlocks 2022: https://arxiv.org/abs/2211.15841
- Eliseev & Mazur 2023: https://arxiv.org/abs/2312.17238 (Table 2 in https://arxiv.org/html/2312.17238)
- Mixtral 2024: https://arxiv.org/abs/2401.04088
- DeepSeekMoE 2024: https://arxiv.org/abs/2401.06066
- Fiddler 2024 / ICLR 2025: https://arxiv.org/abs/2402.07033, code https://github.com/efeslab/fiddler
- OLMoE 2024: https://arxiv.org/abs/2409.02060
- DeepSeek-V3 2024: https://arxiv.org/html/2412.19437
- Qwen3 technical report 2025: https://arxiv.org/abs/2505.09388 (details unverified)
- KTransformers SOSP '25: https://madsys.cs.tsinghua.edu.cn/publication/ktransformers-unleashing-the-full-potential-of-cpu/gpu-hybrid-inference-for-moe-models/ ; integration blog https://www.lmsys.org/blog/2025-10-22-KTransformers

Model configs
- Qwen3-30B-A3B: https://huggingface.co/Qwen/Qwen3-30B-A3B/raw/main/config.json
- OLMoE-1B-7B-0924: https://huggingface.co/allenai/OLMoE-1B-7B-0924/raw/main/config.json

Engine source and docs
- vLLM fused MoE: https://github.com/vllm-project/vllm/tree/main/vllm/model_executor/layers/fused_moe ;
  docs https://docs.vllm.ai/en/stable/api/vllm/model_executor/layers/fused_moe/fused_moe/
- SGLang MoE: https://github.com/sgl-project/sglang/tree/main/python/sglang/srt/layers/moe
- TensorRT-LLM kernels: https://github.com/NVIDIA/TensorRT-LLM/tree/main/cpp/tensorrt_llm/kernels ;
  MoE as dense GEMM blog https://nvidia.github.io/TensorRT-LLM/blogs/tech_blog/blog24_MoE_as_Dense_GEMM.html
- llama.cpp `build_moe_ffn`: https://github.com/ggml-org/llama.cpp/blob/master/src/llama-graph.cpp ;
  flags https://github.com/ggml-org/llama.cpp/blob/master/tools/server/README.md
- llama.cpp MoE offload guide (community, Jan 2026): https://huggingface.co/blog/Doctor-Shotgun/llamacpp-moe-offload-guide
- LMDeploy: https://github.com/InternLM/lmdeploy ; PR #4490 https://github.com/InternLM/lmdeploy/pull/4490
- DeepEP: https://github.com/deepseek-ai/DeepEP

ULIE internal: see the links at the top of this note and in section 9.
