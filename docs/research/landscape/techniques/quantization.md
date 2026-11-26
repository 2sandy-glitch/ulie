# Technique: Quantization for LLM inference

**Status:** researched 2026-11-25 (draft, awaiting owner review) · **Scope:** INT8 / INT4 / FP8 / FP4,
GPTQ, AWQ, SmoothQuant, GGUF k-quants, KV-cache quantization, hardware support, quality checks.
**Builds on:** [domain 7: quantization-and-optimization](../../domains/quantization-and-optimization.md)
(the deeper hardware and library tables live there; this note is the learning-first version and
adds maths, worked examples, engine source pointers and exercises).

All facts carry a link and "(checked 2026-11-25)" unless they were already checked on 2026-11-24 in
the domain note (then marked "(domain 7, checked 2026-11-24)"). "Unverified" means not re-read from a
primary source this round.

---

## 1. Plain-English summary

- **Quantization stores numbers in fewer bits.** A weight that used 16 bits (FP16/BF16) is stored
  in 8, 4 or even 2 bits, plus a small "scale" that says how big the numbers in a group are.
- **Decode is limited by memory reads, not maths.** At batch 1, every new token reads every weight
  once. Half the bytes means up to twice the tokens per second, and a bigger model fits on the GPU.
- **Two families:** *weight-only* (W4A16, W8A16: weights small, maths still in 16-bit; best for
  decode) and *weight + activation* (W8A8 INT8 or FP8, W4A4 FP4: the maths itself runs in low
  precision; best for big batches and prefill).
- **The KV cache can be quantized too.** An 8-bit KV cache holds about 2x the tokens, so about 2x
  the concurrent requests fit in the same memory.
- **Clever methods protect the few numbers that matter.** GPTQ corrects rounding errors using
  second-order maths; AWQ scales up "salient" channels before rounding; SmoothQuant moves activation
  outliers into the weights so 8-bit activations work.
- **Hardware decides what is fast.** The free T4 has INT8/INT4 tensor cores but no BF16 and no
  FP8. FP8 needs Ada/Hopper (sm89+); FP4 needs Blackwell.
- **Quality is measured, never assumed.** Use perplexity, KL divergence vs the 16-bit model, and
  "same top token" %. Q8_0 is nearly lossless; Q4_K_M costs a little; below 4 bits quality drops fast.

**Everyday analogy.** A photo library. RAW files (FP16) are huge. JPEG (4-bit) keeps what the eye
notices and throws away fine detail, so ten times more photos fit on the phone and they open faster.
A good JPEG encoder spends more bits on faces (AWQ's salient channels) than on the sky. If you
compress too hard (2-bit), faces go blocky. You check by comparing with the RAW (KL divergence).

## 2. The problem it solves (with numbers)

| Problem | Number | Source |
|---|---|---|
| Weights of Llama-3.1-8B in BF16 | ~16 GB (8.03 B params x 2 bytes). Does not fit a 16 GB T4 with any KV cache | arithmetic |
| Same model at Q4_K_M | 4.58 GiB (Llama 3 8B), ~3.3x smaller | [llama.cpp perplexity README](https://github.com/ggml-org/llama.cpp/blob/master/tools/perplexity/README.md) (domain 7, checked 2026-11-24) |
| KV cache, Llama-3.1-8B, FP16 | 2 (K,V) x 32 layers x 8 KV heads x 128 dim x 2 B = **128 KiB per token**; one 128k-token sequence = 16 GiB | arithmetic from the model config |
| Decode speed ceiling | tokens/s <= memory bandwidth / bytes read per token. T4 = 320 GB/s | [T4 datasheet](https://nvidia.com/content/dam/en-zz/Solutions/Data-Center/tesla-t4/t4-tensor-core-datasheet.pdf) (domain 7) |
| INT4 kernel speed-up | Marlin: near-ideal ~4x over FP16 at batch up to 16-32; up to 2.8x end to end in vLLM | [Marlin paper](https://arxiv.org/abs/2408.11743) (domain 7) |

Why memory, not compute: at batch 1, each weight is used for one multiply-add per token
(2 FLOPs per 2 bytes in FP16 = 1 FLOP/byte). The T4 can do ~65 TFLOPS FP16 but read only 320 GB/s,
so it would need ~200 FLOPs/byte to be compute-bound. Decode is ~200x below that line. Every byte
saved is speed gained. Prefill (hundreds of tokens per weight read) *is* compute-bound, so
weight-only quantization helps it little; W8A8 / FP8 helps there.

## 3. How it works, step by step

### 3.1 The basic formula (uniform affine quantization)

```
 quantize:    q = clamp( round(x / s) + z , qmin, qmax )
 dequantize:  x' = s * (q - z)

 symmetric  (z = 0):   s = max|x| / qmax             INT4: qmax = 7,   INT8: qmax = 127
 asymmetric (z != 0):  s = (max x - min x) / (2^b - 1),  z = round(-min x / s)
```

**Granularity** = how many numbers share one scale: per-tensor (1 scale), per-channel (1 per output
row), per-group (1 per 32 / 64 / 128 weights), per-token (activations / KV), per-block (GGUF, MX).
Smaller groups = less error, more scale bytes.

### 3.2 Worked example: one INT4 group

Group of weights `w = [0.12, -0.50, 0.33, 0.02]`, symmetric INT4:

```
 s  = 0.50 / 7 = 0.0714
 q  = round(w / s) = round([1.68, -7.00, 4.62, 0.28]) = [2, -7, 5, 0]
 x' = s * q        = [0.143, -0.500, 0.357, 0.000]
 error            = [+0.023, 0.000, +0.027, -0.020]   (always <= s/2 = 0.036)
```

Now add **one outlier**, 5.0, to the same group: `s = 5.0/7 = 0.714`, so 0.12, 0.33 and 0.02 all round
to 0. Three weights are lost to save one. This is *the* core problem of LLM quantization: rare large
values (outliers) blow up the scale. Every method below is a way to handle outliers.

### 3.3 Worked example: Qwen2.5-1.5B on a T4

Config ([config.json](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct/raw/main/config.json), checked 2026-11-25):
hidden 1536, intermediate 8960, 28 layers, 12 query heads, **2 KV heads**, head dim 128, vocab
151936, tied embeddings, BF16.

```
 embedding (tied with lm_head)  151936 x 1536            = 233.4 M params
 per layer: q,o 2 x 1536x1536 + k,v 2 x 1536x256 = 5.51 M
            MLP 3 x 1536x8960                    = 41.29 M
 28 layers                                              = 1,310.2 M params
 total                                                  ~ 1.54 B params
```

| Format | Linear layers | Embedding / lm_head (kept FP16) | Total | Bytes read per decode token | T4 ceiling (320 GB/s) |
|---|---|---|---|---|---|
| FP16 | 2.62 GB | 0.47 GB | 3.09 GB | ~3.09 GB | ~104 tok/s |
| INT8 per-channel (W8A16) | 1.31 GB | 0.47 GB | 1.78 GB | ~1.78 GB | ~180 tok/s |
| INT4, group 128 (4 + 16/128 = 4.125 bits) | 0.68 GB | 0.47 GB | 1.14 GB | ~1.14 GB | ~280 tok/s |

These are *ceilings* (roofline), not measurements. Real kernels reach some fraction of them. Note how
the FP16 lm_head (151936-word vocab) becomes 40% of the bytes at INT4: small models with big
vocabularies gain less than "4x".

**KV cache for the same model:** 2 x 28 x 2 x 128 x 2 B = **28 KiB per token** (FP16). INT8 with one
FP16 scale per token per head: 14 KiB + 224 B = ~14.2 KiB, so **1.97x** more tokens in the same
memory. That matches ULIE's M4 target of ">= 1.9x token capacity" ([PRD milestones](../../../prd/milestones.md)).

### 3.4 GPTQ (weight-only, 3-4 bit, "fix the error as you go")

For one linear layer with calibration inputs X, GPTQ minimises the output error
`|| W X - Q(W) X ||^2`. It quantizes one column at a time and pushes each column's rounding error
onto the columns not yet quantized, using the inverse Hessian `H = 2 X X^T`:

```
 for each column j:
     q_j   = quant(w_j)
     e     = (w_j - q_j) / [H^-1]_jj
     w_k  -= e * [H^-1]_jk      for all later columns k > j
```

Calibration: ~128 text samples. A 175B model quantizes in ~4 GPU hours
([GPTQ paper](https://arxiv.org/abs/2210.17323), domain 7). Engines only *read* the result: packed
INT4 `qweight`, `scales`, `qzeros`, optional `g_idx` (act-order permutation).

### 3.5 AWQ (weight-only, 4 bit, "protect the important channels")

Observation: ~1% of input channels (those with large *activations*) matter most. Instead of keeping
them in FP16 (awkward for kernels), AWQ multiplies those weight columns by a scale `s > 1` before
rounding and divides the activation by `s`. The maths is unchanged, but the important weights now use
more of the 4-bit grid:

```
 y = W x = (W * diag(s)) (diag(s)^-1 x)       s = s_X ^ alpha,  alpha grid-searched in [0, 1]
```

`s_X` = average magnitude of each activation channel. The `1/s` is folded into the previous layer
(RMSNorm weight), so it costs nothing at run time ([AWQ paper](https://arxiv.org/abs/2306.00978), domain 7).

### 3.6 SmoothQuant (W8A8 INT8, "move the outliers into the weights")

Activations have huge outlier channels (e.g. 60 when others are ~1); weights are smooth. Per-channel
scale `s_j = max|X_j|^alpha / max|W_j|^(1-alpha)`, alpha = 0.5 by default
([SmoothQuant paper](https://arxiv.org/abs/2211.10438), domain 7).

Worked example: channel max |X| = 60, weight column max |W| = 0.5, alpha 0.5:
`s = sqrt(60) / sqrt(0.5) = 7.75 / 0.707 = 10.95`. New activation max = 60 / 10.95 = 5.48; new
weight max = 0.5 x 10.95 = 5.48. Both are now easy to put in INT8, and the GEMM runs on INT8 tensor
cores (the T4 has these: 130 TOPS INT8).

### 3.7 FP8 and FP4 (float formats with built-in range)

| Format | Layout | Largest value | Typical use |
|---|---|---|---|
| FP8 E4M3 | 1 sign, 4 exponent, 3 mantissa | 448 | weights, activations, KV |
| FP8 E5M2 | 1 sign, 5 exponent, 2 mantissa | 57344 | gradients; some KV caches |
| NVFP4 | E2M1 values, one FP8 E4M3 scale per 16 values + one FP32 per tensor; ~4.5 bits/value | 6 x scale | Blackwell W4A4 |
| MXFP4 (OCP) | E2M1 values, one E8M0 (power-of-two) scale per 32 values | 6 x scale | Blackwell, MI350 |

Sources: [FP8 formats paper](https://arxiv.org/abs/2209.05433) (E4M3/E5M2 limits; unverified this round),
[NVIDIA NVFP4 blog](https://developer.nvidia.com/blog/introducing-nvfp4-for-efficient-and-accurate-low-precision-inference/) (checked 2026-11-25).
A float format keeps *relative* error roughly constant (E4M3: up to ~6% per value), so outliers
hurt less than with INT8. FP8 W8A8 with per-tensor scales is the "easy" quant on sm89+.

### 3.8 GGUF k-quants (block formats from llama.cpp)

From [ggml-common.h](https://raw.githubusercontent.com/ggml-org/llama.cpp/master/ggml/src/ggml-common.h) (checked 2026-11-25):

```
 Q8_0 : 32 weights | fp16 d | 32 x int8          -> 34 B / 32 = 8.5 bits/weight     x = d*q
 Q4_0 : 32 weights | fp16 d | 16 B nibbles       -> 18 B / 32 = 4.5 bits/weight     x = d*q
 Q4_K : super-block of 256 = 8 sub-blocks of 32
        fp16 d, fp16 dmin | 12 B of 6-bit (scale, min) pairs | 128 B nibbles
        -> 144 B / 256 = 4.5 bits/weight               x = d*sc_i*q - dmin*m_i
 Q6_K : 256 = 16 sub-blocks of 16 | 8-bit scales | fp16 d -> 6.5625 bits/weight
```

"Q4_K_M" is a *file recipe*, not a type: mostly Q4_K, with some tensors (e.g. parts of attention V
and FFN down) in Q5_K/Q6_K. So a Q4_K_M reader needs three kernels. An optional *importance matrix*
(imatrix) from calibration text weights the rounding toward the inputs that matter.

### 3.9 KV-cache quantization

```
 write path (per new token, per KV head, 128 values):
     s = max|k| / 127 ;  k_q = round(k / s)  -> store int8[128] + fp16 s
 read path (inside attention, no separate pass):
     score = (q . k_q) * s / sqrt(d)          V likewise: sum_t p_t * s_t * v_q,t
```

Keys have outlier *channels*; values do not. That is why KIVI quantizes keys per-channel and values
per-token at 2 bits ([KIVI](https://arxiv.org/abs/2402.02750), domain 7). 8-bit per-token-head is
safe without calibration.

## 4. Key papers and history

| Year | Paper / spec | Idea |
|---|---|---|
| 2018 | Jacob et al., [Quantization and Training of NNs for Integer-Arithmetic-Only Inference](https://arxiv.org/abs/1712.05877) | The affine `s, z` scheme still used today |
| 2022 | Dettmers et al., [LLM.int8()](https://arxiv.org/abs/2208.07339) | Outlier features appear at ~6.7B params; mixed INT8 + FP16 for outlier columns |
| 2022 | Micikevicius et al., [FP8 Formats for Deep Learning](https://arxiv.org/abs/2209.05433) | E4M3 / E5M2 |
| 2022 | Frantar et al., [GPTQ](https://arxiv.org/abs/2210.17323) | Hessian-based error correction, 3-4 bit weights in hours |
| 2022 | Xiao et al., [SmoothQuant](https://arxiv.org/abs/2211.10438) | Migrate activation outliers into weights; W8A8 |
| 2023 | Lin et al., [AWQ](https://arxiv.org/abs/2306.00978) | Activation-aware scaling of salient channels; MLSys 2024 best paper |
| 2023 | Dettmers et al., [QLoRA / NF4](https://arxiv.org/abs/2305.14314) | 4-bit NormalFloat (bitsandbytes) |
| 2023 | Rouhani et al., [Microscaling formats](https://arxiv.org/abs/2310.10537) | MXFP8/6/4 with shared E8M0 block scales (OCP) |
| 2023 | llama.cpp k-quants (PR by ikawrakow) | Super-block formats Q2_K-Q6_K (no paper; source code is the spec) |
| 2024 | Hooper et al., [KVQuant](https://arxiv.org/abs/2401.18079); Liu et al., [KIVI](https://arxiv.org/abs/2402.02750) | 2-4 bit KV caches; per-channel keys |
| 2024 | Egiazarian et al., [AQLM](https://arxiv.org/abs/2401.06118) | Vector (codebook) quantization at ~2 bits |
| 2024 | Ashkboos et al., [QuaRot](https://arxiv.org/abs/2404.00456); Liu et al., [SpinQuant](https://arxiv.org/abs/2405.16406) | Rotate (Hadamard) to remove outliers, enabling W4A4 + 4-bit KV |
| 2024 | Lin et al., [QServe](https://arxiv.org/abs/2405.04532) | W4A8KV4 system co-design |
| 2024 | Frantar et al., [Marlin](https://arxiv.org/abs/2408.11743) | Near-ideal INT4 x FP16 GEMM up to batch ~32 |
| 2025 | NVIDIA NVFP4 (Blackwell) | 16-value blocks, FP8 scales; ~1% loss vs FP8 claimed on DeepSeek-R1 (vendor figure, unverified) |

## 5. How engines implement it

| Engine | Weight formats | KV cache | How chosen | Kernels | Source pointer |
|---|---|---|---|---|---|
| **vLLM** | GPTQ, AWQ (Marlin on sm75*/sm80+), compressed-tensors (INT8/FP8 W8A8, W4A16), FP8, bitsandbytes, GGUF (experimental plug-in) | `--kv-cache-dtype fp8 / fp8_e4m3 / fp8_e5m2`; scales 1.0 or calibrated per tensor / per head (per-head needs llm-compressor + FlashAttention backend) | Read from checkpoint `quantization_config`; `--quantization` override | Marlin, CUTLASS, FlashInfer | `vllm/model_executor/layers/quantization/`; [docs](https://docs.vllm.ai/en/latest/features/quantization/), [KV docs](https://docs.vllm.ai/en/latest/features/quantization/quantized_kvcache/) (checked 2026-11-25) |
| **SGLang** | awq, awq_marlin, gptq_marlin (plain gptq removed on NVIDIA), compressed-tensors, fp8, w8a8_int8, w8a8_fp8, modelopt_fp8/fp4, mxfp4, gguf, bitsandbytes ... | `--kv-cache-dtype` (values not on the quant page; unverified) | Offline checkpoints recommended; online `--quantization fp8` | sgl-kernel, FlashInfer, Marlin, DeepGEMM, aiter (AMD) | `python/sglang/srt/layers/quantization/` (path unverified); [docs](https://docs.sglang.io/advanced_features/quantization.html) (checked 2026-11-25) |
| **TensorRT-LLM** | FP8 (per-tensor, block, rowwise), NVFP4, MXFP4, W4A16 / W4A8 AWQ and GPTQ | FP8 KV (Ampere+), NVFP4 KV (Blackwell sm100) | Checkpoints made with NVIDIA ModelOpt (`examples/llm_ptq`) | Own CUTLASS / TRT kernels | [quantization docs](https://nvidia.github.io/TensorRT-LLM/features/quantization.html) (checked 2026-11-25) |
| **llama.cpp** | All GGUF types: Q4_0...Q8_0, Q2_K-Q6_K, IQ*, F16/BF16 | `-ctk / -ctv`: f32, f16, bf16, f8_e4m3, q8_0, q4_0, q4_1, iq4_nl, q5_0, q5_1 (default f16) | Type stored per tensor in the file; `llama-quantize` makes files | CPU SIMD (`ggml-cpu`), CUDA MMQ (int8 tensor cores) / MMVQ (batch 1), else dequant + cuBLAS | `ggml/src/ggml-quants.c`, `ggml/src/ggml-cuda/mmq.cu`; [server README](https://github.com/ggml-org/llama.cpp/blob/master/tools/server/README.md) (checked 2026-11-25) |
| **LMDeploy** | AWQ W4A16 (TurboMind), SmoothQuant W8A8 (PyTorch engine), FP8 (unverified detail) | **Online** int8 / int4, asymmetric, per-head per-token, no calibration: `--quant-policy 8 / 4`; `42` = "TurboQuant" K4/V2 (PyTorch engine only) | `lmdeploy lite auto_awq` makes AWQ checkpoints | TurboMind CUDA kernels | [KV quant docs](https://lmdeploy.readthedocs.io/en/latest/quantization/kv_quant.html) (checked 2026-11-25) |
| **Ollama** | GGUF via llama.cpp / ggml | `OLLAMA_KV_CACHE_TYPE=q8_0` (unverified) | Model tag picks the file (e.g. `:q4_K_M`) | ggml | unverified this round |
| **ONNX Runtime GenAI** | INT4 weight-only via a `MatMulNBits` op (unverified) | unverified | Model builder chooses precision | ORT EPs | unverified this round |

**Main differences.**
- *Who makes the checkpoint:* vLLM/SGLang/ULIE read checkpoints made by external tools
  (llm-compressor, GPTQModel, ModelOpt). LMDeploy and llama.cpp ship their own quantizers.
- *KV scales:* vLLM and TensorRT-LLM use *static* scales (1.0 or calibrated); LMDeploy and
  llama.cpp's q8_0 compute scales *online* per token, which needs no calibration file. ULIE's plan
  (int8 per-token-head symmetric, FR-K11) is the online style.
- *GGUF:* native and complete only in llama.cpp; vLLM calls its own support "highly experimental"
  (domain 7).
- *Hardware gates:* SGLang removed plain `gptq` on NVIDIA in favour of `gptq_marlin`; TensorRT-LLM's
  FP8 GEMM needs Ada+, but FP8 KV is listed for Ampere too (storage, not FP8 maths).

## 6. Hardware and model requirements / limits

| GPU (arch) | Useful formats | Not available | Notes |
|---|---|---|---|
| x86 CPU (your laptop, AVX2) | GGUF Q8_0/Q4_K, INT8 dot products | FP8, FP4 | Bandwidth-bound; Q4_K_M ~3x faster than F16 at batch 1 (expected, measure it) |
| T4 (sm75, free Kaggle) | FP16, INT8 tensor cores, INT4 weight-only (Marlin partial), int8 KV | BF16, FP8, FP4, Marlin MXFP4 | 320 GB/s; 16 GB |
| RTX 3090 / A100 (sm80/86) | + BF16, full Marlin | FP8 maths | |
| L4 / RTX 4090 (sm89) | + FP8 W8A8, FP8 KV | FP4 | L4 from ~$0.44/h (domain 7) |
| H100 (sm90) | + FP8 at scale, FA3 FP8 | FP4 | |
| B200 (sm100) | + NVFP4 / MXFP4 W4A4, NVFP4 KV | | Expensive |
| MI300X (gfx942) | FP8 **FNUZ** variant (not OCP) | FP4 | FP8 files not portable to MI350 (OCP) |

Model limits:
- Models with large activation outliers (most LLMs above ~6.7B, per LLM.int8()) break naive
  per-tensor INT8 activations. Weight-only INT4 is safe; W8A8 needs SmoothQuant or FP8.
- **Small models suffer more** from 4-bit and 2-bit than large ones (less redundancy). Expect a bigger
  KL hit on Qwen2.5-1.5B than on Llama-3.1-8B; measure it.
- Embedding and lm_head are usually left in 16-bit (or Q6_K in GGUF): quantizing them hurts quality.
- Group size must divide the input dimension (128 divides 1536 and 8960 for Qwen2.5-1.5B).
- Sliding-window layers are more sensitive to KV quantization (vLLM allows skipping them; domain 7).

## 7. Measured gains (with conditions) and when it does NOT help

| Claim | Conditions | Source |
|---|---|---|
| Q8_0 PPL 6.234 vs F16 6.233; KLD 0.0014; 97.7% same top token | Llama 3 8B, Wikitext-2, CUDA | [llama.cpp perplexity README](https://github.com/ggml-org/llama.cpp/blob/master/tools/perplexity/README.md) (domain 7) |
| Q4_K_M PPL 6.407, KLD 0.031, 91.9% same top; Q2_K PPL 9.75, 71.1% | same | same |
| Marlin ~4x kernel speed-up up to batch 16-32; 2.8x end to end | A10/A100-class, vLLM | [Marlin](https://arxiv.org/abs/2408.11743) |
| GPTQ 3.25x (A100), 4.5x (A6000) over FP16 | OPT-175B, batch 1 | [GPTQ](https://arxiv.org/abs/2210.17323) |
| AWQ >3x over HF FP16 | TinyChat, edge and desktop GPUs | [AWQ](https://arxiv.org/abs/2306.00978) |
| SmoothQuant up to 1.56x speed, 2x memory | W8A8 vs FP16, FasterTransformer | [SmoothQuant](https://arxiv.org/abs/2211.10438) |
| KV int8: 1.27-1.28x RPS; int4: 1.39x (Llama-2 7B/13B); only 1.05-1.07x on internlm2-7b | LMDeploy, vs FP16 KV; int8 accuracy "nearly unchanged" on OpenCompass | [LMDeploy KV docs](https://lmdeploy.readthedocs.io/en/latest/quantization/kv_quant.html) (checked 2026-11-25) |
| KIVI 2-bit KV: 2.6x less peak memory, 2.35-3.47x throughput | research code | [KIVI](https://arxiv.org/abs/2402.02750) |

**When it does NOT help (or hurts):**
- **Compute-bound work with weight-only quant.** Long prefills and big batches: W4A16 must
  dequantize to FP16 before the GEMM, so it can be *slower* than FP16 cuBLAS above batch ~64-128
  (Marlin's gains fade there).
- **KV quant when KV is not the limit.** Short prompts at low concurrency: the extra
  quant/dequant work costs a little and gives nothing (see internlm2's 1.05x above: its GQA cache
  was already small).
- **Tiny models with huge vocabularies:** the 16-bit lm_head dominates (40% of bytes for
  Qwen2.5-1.5B at INT4, section 3.3).
- **Hardware without the format:** FP8 on a T4 is storage only; any FP8 *maths* gets emulated or refused.
- **Low-bit on small models / reasoning tasks:** perplexity can look fine while GSM8K-style
  multi-step answers drop. Always run a task set too.

## 8. Pitfalls and common bugs

| Pitfall | What goes wrong | Guard |
|---|---|---|
| Packing order | INT4 nibbles packed low-first vs high-first; GPTQ packs 8 values per int32 along the *input* dim | Unit test: pack/unpack round-trip against the reference tool |
| GPTQ `qzeros` off-by-one | Older GPTQ checkpoints store `zero - 1`; loaders add 1 back (unverified per version) | Compare dequantized tensor to the original FP16 within s/2 |
| `act_order` / `g_idx` | Columns are permuted; ignoring `g_idx` gives garbage that still "runs" | Golden-logit test per checkpoint |
| Scale dtype overflow | FP16 scales overflow for huge groups; BF16 scales lose precision | Accumulate in FP32; test min/max blocks |
| Q/K permutation in GGUF | llama.cpp's converter permutes Q/K for RoPE layout | ULIE FR-M37: logits compare decides |
| FP8 variants | E4M3 (OCP) vs E4M3FNUZ (MI300): same bits mean different numbers | Refuse cross-variant loads |
| Silent fallback | Engine quietly dequantizes to FP16 and reports "INT4" speed | Log effective format (ULIE FR-M39) |
| Static KV scale = 1.0 | Values > 448 clip in FP8 KV | Calibrated scales, or online per-token scales |
| Perplexity only | Small PPL change hides big shifts on some tokens | Use KL divergence + top-token % |
| Wrong rounding | `trunc` instead of round-to-nearest, or different tie rule than ggml | Bit-exact test vs ggml (FR-M81) |
| Quantizing embeddings / lm_head / norms | Large quality loss | Keep them 16-bit unless the format says otherwise |

## 9. How ULIE should do it

Decisions already made: [D10](../../../decisions.md) (own KV-quant and GGUF kernels, reuse GEMM),
[D12](../../../decisions.md) (CUDA first, HIP-portable), [D15](../../../decisions.md) (safetensors first,
GGUF F32/F16/BF16/Q8_0/Q4_K/Q5_K/Q6_K as v1 Should), [ADR-0004](../../../adr/0004-kernel-strategy-split-hybrid.md),
[ADR-0005](../../../adr/0005-backend-abstraction.md), [ADR-0010](../../../adr/0010-model-formats-safetensors-then-gguf.md),
[ADR-0016](../../../adr/0016-paged-kv-cache-and-prefix-index.md), and
[recommended-stack section 8](../../recommended-stack.md). PRD rows: FR-M70 to FR-M81, FR-K11, FR-K12,
FR-G14, FR-G16, FR-G18 ([model-support 7.9](../../../prd/model-support.md),
[functional-requirements](../../../prd/functional-requirements.md)).

### Design sketch

```
 checkpoint (safetensors: quantization_config | GGUF: per-tensor type)
        |
        v
 WeightSource  --->  QuantMethod registry  (FR-M74: layout + loader rule + kernels + caps)
                        |  "gptq_w4g128", "awq_w4g128", "gguf_q4_k", "gguf_q8_0", "fp16"
                        v
                  load-time check: method x DeviceCaps -> supported? else clear error (AR-05)
                        |
                        v
 Ops registry:  linear(x, QuantTensor W)  -> picks {Marlin-style, own dequant-GEMV, CPU ref}
                attention(q, paged KV<int8|fp16|fp8>) -> dequant fused inside (FR-G14)
                kv_write(k, v) -> quantize fused (per-token-head scale, int8)
```

```cpp
struct QuantTensor {          // what backends see; never a file format (AR-06)
  QuantKind kind;             // F16, Q8_0, Q4_K, GPTQ_W4, AWQ_W4, ...
  Shape shape; int group;     // group = 128, 32, 256 (super-block)
  Buffer* data; Buffer* scales; Buffer* zeros;  // zeros/g_idx optional
};
```

### Order of work (fits the PRD milestones)

| Step | What | Milestone | Hardware |
|---|---|---|---|
| 1 | CPU reference: `quantize()/dequantize()` for int8 per-token-head and Q8_0, tested by round-trip | M1-M3 (learning, small) | laptop |
| 2 | Quality tool `ulie-quality`: PPL + KL + top-token vs FP16 logits on a fixed WikiText-2 slice (FR-M75) | before any quant ships, M4 | laptop, T4 |
| 3 | **int8 KV** fused into KV write + paged decode attention; >= 1.9x capacity (FR-K11, FR-G14) | **M4, Must** | T4 |
| 4 | GGUF Q8_0 -> Q4_K/Q5_K/Q6_K dequant on CPU, bit-exact vs ggml (FR-M80/81, FR-G16) | M4, Should | laptop |
| 5 | GGUF on GPU: dequant to FP16 at load, then own dequant-GEMV | M4, Should | T4 |
| 6 | INT4 GPTQ/AWQ g128: own dequant-GEMV (batch 1) + Marlin-style GEMM (batches) (FR-M73, FR-G18) | M4, Should | T4, then RTX 4090/L4 |
| 7 | FP8 E4M3 KV on sm89+ (FR-K12) | M4, Should | L4 |
| 8 | FP8 W8A8 via cuBLASLt (FR-M76); SmoothQuant, FP4, 2-bit KV (FR-M77) | after v1.0 | L4/H100, B200 |

Advice for the owner:
- Build steps 1-2 first. A quality tool before any kernel turns "it seems fine" into a number.
- Online per-token-head KV scales (LMDeploy / llama.cpp style) need no calibration files and work
  on the T4; keep static scales as a later option.
- **One open point for review:** the PRD refuses FP8 KV on the T4. FP8 *storage* would work on any
  GPU (convert in the kernel, as vLLM does), but int8 gives the same 2x on T4 with real tensor-core
  support, so the refusal is reasonable. Keep it, and say why in the compatibility table.
- ULIE never makes checkpoints (FR-M78): use llm-compressor / GPTQModel / `llama-quantize`.

## 10. Hands-on exercises

**E1. Outliers and group size (CPU, ~15 min, numpy).**
```bash
pip install numpy safetensors huggingface_hub
huggingface-cli download Qwen/Qwen2.5-1.5B-Instruct model.safetensors --local-dir q15
```
```python
import numpy as np; from safetensors import safe_open
f = safe_open("q15/model.safetensors", "np")          # if BF16 fails, use framework "pt" then .float().numpy()
W = f.get_tensor("model.layers.10.mlp.down_proj.weight").astype(np.float32)  # [1536, 8960]
def q4(W, g):                                          # symmetric INT4, groups along input dim
    Wg = W.reshape(W.shape[0], -1, g); s = np.abs(Wg).max(-1, keepdims=True) / 7
    return (np.clip(np.round(Wg / s), -8, 7) * s).reshape(W.shape)
for g in (32, 128, 8960):  print(g, np.mean((W - q4(W, g))**2))
```
Then multiply by a random input `x` and compare `W@x` vs `q4(W)@x`. Question: how much does
per-channel (g = 8960) lose vs g = 128? Find the 5 largest |W| values and see what they do to their group.

**E2. GGUF quality ladder with KL divergence (CPU, ~1 h).**
```bash
git clone https://github.com/ggml-org/llama.cpp && cd llama.cpp
cmake -B build -DCMAKE_BUILD_TYPE=Release && cmake --build build -j6
huggingface-cli download Qwen/Qwen2.5-1.5B-Instruct-GGUF qwen2.5-1.5b-instruct-fp16.gguf --local-dir m
./scripts/get-wikitext-2.sh        # gives wikitext-2-raw/wiki.test.raw (script name: unverified)
for t in Q8_0 Q6_K Q4_K_M Q3_K_M Q2_K; do ./build/bin/llama-quantize m/qwen2.5-1.5b-instruct-fp16.gguf m/$t.gguf $t; done
./build/bin/llama-perplexity -m m/qwen2.5-1.5b-instruct-fp16.gguf -f wikitext-2-raw/wiki.test.raw -c 512 --chunks 40 --kl-divergence-base m/base.kld -t 6
for t in Q8_0 Q6_K Q4_K_M Q3_K_M Q2_K; do ./build/bin/llama-perplexity -m m/$t.gguf --kl-divergence-base m/base.kld --kl-divergence -c 512 --chunks 40 -t 6; done
./build/bin/llama-bench -m m/qwen2.5-1.5b-instruct-fp16.gguf -m m/Q4_K_M.gguf -p 256 -n 64 -t 6
```
Fill a table: size, PPL, mean KLD, same-top %, tokens/s. Compare with the Llama 3 8B table in
section 7: does the small model lose more at Q4_K_M?

**E3. KV-cache quantization in llama.cpp (CPU, ~20 min).** Re-run the KLD command on the F16
model with `-ctk q8_0 -ctv q8_0 -fa on`, then `-ctk q4_0 -ctv q4_0 -fa on`. Note the KV-buffer size
printed at start-up and the KLD. Check: does the KV size match 28 KiB/token x context for f16?

**E4. Own int8 KV attention in numpy (CPU, ~30 min).** This is ULIE's FR-K11 in miniature.
```python
# pip install torch transformers  (CPU wheels)
from transformers import AutoModelForCausalLM, AutoTokenizer; import torch, numpy as np
m = AutoModelForCausalLM.from_pretrained("Qwen/Qwen2.5-0.5B-Instruct", torch_dtype=torch.float32)
ids = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-0.5B-Instruct")("A long paragraph ...", return_tensors="pt").input_ids
out = m(ids, use_cache=True); K, V = out.past_key_values[5]   # [1, kv_heads, T, 64]; API differs by version
def q8(x):  s = np.abs(x).max(-1, keepdims=True) / 127; return np.round(x / s).astype(np.int8), s
# quantize K,V per token per head; compute softmax(qK^T/sqrt d)V with both; report max abs error and KL of the probs
```
Then try per-channel keys (scale over the token axis): is the key error smaller (KIVI's insight)?

**E5. INT4 vs FP16 on a Kaggle T4 (GPU, ~45 min, free).** In a T4 notebook:
```bash
pip install vllm          # if the latest wheel no longer supports sm75, pin an older one (unverified)
vllm bench latency --model Qwen/Qwen2.5-1.5B-Instruct --dtype half --batch-size 1 --input-len 128 --output-len 128
vllm bench latency --model Qwen/Qwen2.5-1.5B-Instruct-AWQ --dtype half --batch-size 1 --input-len 128 --output-len 128
vllm bench throughput --model Qwen/Qwen2.5-1.5B-Instruct-AWQ --dtype half --input-len 512 --output-len 128 --num-prompts 200
```
Compare measured tok/s with the ceilings in section 3.3 (104 vs 280). Write down the % of roofline
and which kernel vLLM picked (it logs it). Try `--kv-cache-dtype fp8` and record whether the T4
accepts it.

## 11. Quiz

1. Why does INT4 weight-only quantization speed up decode at batch 1 but barely help a long prefill?
2. A group of 128 weights has one value of 5.0 and the rest below 0.4. What happens with symmetric
   INT4, and name two ways to fix it.
3. Compute the FP16 KV cache per token for Llama-3.1-8B (32 layers, 8 KV heads, head dim 128).
4. What does AWQ scale, and why does the scaling cost nothing at run time?
5. Why can a quantized model have nearly the same perplexity but a worse KL divergence?
6. Can the T4 run FP8 W8A8? What should ULIE use instead for a 2x KV cache there?

<details>
<summary>Answers</summary>

1. Decode reads every weight once per token, so it is memory-bound and 4x fewer bytes means up to
   ~4x speed. Prefill reuses each weight for hundreds of tokens, so it is compute-bound; weight-only
   INT4 still does FP16 maths (plus dequant), so it saves little.
2. The scale becomes 5.0/7 = 0.71, so every weight below 0.36 rounds to 0. Fixes: smaller groups,
   keep outliers separately (LLM.int8()), AWQ-style scaling, GPTQ error correction, rotations
   (QuaRot), or a float format (FP8).
3. 2 x 32 x 8 x 128 x 2 bytes = 131,072 bytes = 128 KiB per token.
4. It multiplies salient weight input channels by s (chosen from activation magnitudes) and divides
   the activations by s; the 1/s is folded into the previous layer's weights (e.g. RMSNorm gamma).
5. Perplexity only looks at the probability of the correct next token, averaged. KL compares the
   whole distribution, so it catches shifts on other tokens and on rare positions that average out.
6. No: the T4 (sm75) has no FP8 hardware. Use int8 per-token-head KV (FR-K11), which runs on the T4
   and gives ~1.97x capacity for Qwen2.5-1.5B.

</details>

## 12. Sources

Checked 2026-11-25 in this note:
- Qwen2.5-1.5B-Instruct config: https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct/raw/main/config.json
- vLLM quantized KV cache: https://docs.vllm.ai/en/latest/features/quantization/quantized_kvcache/
- SGLang quantization: https://docs.sglang.io/advanced_features/quantization.html
- TensorRT-LLM quantization: https://nvidia.github.io/TensorRT-LLM/features/quantization.html
- LMDeploy KV quantization: https://lmdeploy.readthedocs.io/en/latest/quantization/kv_quant.html
- llama.cpp server README (KV cache types): https://github.com/ggml-org/llama.cpp/blob/master/tools/server/README.md
- ggml block layouts: https://raw.githubusercontent.com/ggml-org/llama.cpp/master/ggml/src/ggml-common.h
- NVIDIA NVFP4 blog: https://developer.nvidia.com/blog/introducing-nvfp4-for-efficient-and-accurate-low-precision-inference/

Checked 2026-11-24 via [domain 7](../../domains/quantization-and-optimization.md): vLLM quantization table,
llama.cpp perplexity and quantize READMEs, T4 datasheet, Marlin / GPTQ / AWQ / SmoothQuant / KIVI
papers, ROCm precision page, FlashInfer and FlashAttention repos.

Papers (links in section 4): Jacob 2018, LLM.int8(), FP8 formats, GPTQ, SmoothQuant, AWQ, QLoRA,
Microscaling, KVQuant, KIVI, AQLM, QuaRot, SpinQuant, QServe, Marlin.

**Unverified in this note:** FP8 E4M3/E5M2 max values (from memory of the FP8 paper); SGLang
`--kv-cache-dtype` values and source path; vLLM source path; Ollama `OLLAMA_KV_CACHE_TYPE`; ONNX
Runtime GenAI `MatMulNBits`; LMDeploy FP8 support; GPTQ `qzeros` off-by-one per version; whether the
latest vLLM wheel still supports sm75; llama.cpp wikitext script name; NVFP4's "~1% vs FP8" claim
(vendor figure); all "ceiling" tok/s numbers are arithmetic, not measurements.
