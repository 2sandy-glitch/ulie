# Domain 7: Quantization and model optimization

**Priority:** High · **Status:** ✅ researched 2026-11-24 (draft, awaiting owner review) · **Feeds PRD sections:** Functional (precision); Model support; Non-functional

Scope as given: [brief.md, domain 7](../brief.md). This note holds the analysis.

## Plain-English summary
- **Quantization** stores weights (and sometimes activations or the KV cache) in fewer bits. Decode is limited by memory reads, so fewer bytes per weight means faster tokens and bigger models per GPU.
- **Not every format runs on every GPU.** The free Kaggle/Colab GPU (T4, "Turing") has FP16 and INT8/INT4 tensor cores but **no BF16 and no FP8**. FlashAttention-2 does not run on it at all. FP8 needs Ada/Hopper (NVIDIA) or MI300+ (AMD), and AMD's MI300 uses a *different* FP8 variant from everyone else.
- **The ecosystem has settled on a few formats:** 4-bit weight-only (GPTQ / AWQ, run by Marlin-style kernels), 8-bit FP8 (newer GPUs), and GGUF k-quants (llama.cpp, mostly CPU and consumer GPUs). Supporting those three covers most public checkpoints.
- **The best kernels are years of expert work** (FlashAttention 2/3/4, FlashInfer, Marlin, CUTLASS). All are open source with permissive licences (BSD-3, Apache-2.0, MIT). Matching them alone is not realistic.
- **R2 (own kernels vs reuse):** recommended middle path. Reuse mature kernels for the fast path (vendor BLAS, FlashInfer/FlashAttention, Marlin). Write your own kernels as a *reference and learning* set (RMSNorm, RoPE, sampling, a paged decode attention, Q8_0/Q4_K dequant). Benchmark them against the libraries and publish the honest gap. Everything sits behind one kernel interface.
- **R7 (GGUF):** recommended "yes, but narrow". Read GGUF in v1 for a small set of types (F16, Q8_0, Q4_K_M), first on the CPU path. GGUF is where most quantized public models live, and the container format is simple. Full k-quant / i-quant GPU kernels come later or come from ggml.
- **Quality is checked, not assumed:** perplexity plus KL divergence against the FP16 model (llama.cpp's method), top-token agreement, and a small task benchmark. Every quant type the engine claims needs these numbers.
- **Cheap wins first:** CUDA graphs (about 1.2x at batch 1, per NVIDIA), fused norm/RoPE/activation kernels, and an FP8 or INT8 KV cache are small jobs compared with writing a new attention kernel.

## Questions to answer
- Which precisions in v1 (FP16/BF16 certainly; FP8, INT8, INT4?) per GPU generation
- Weight-only (GPTQ, AWQ) vs weight+activation (SmoothQuant); which pre-quantized checkpoints to accept
- GGUF quant types: read them or not
- KV cache quantization (links to domain 5)
- Kernel fusion, FlashAttention, CUDA/HIP graphs: expected gains and effort
- How to validate quality after quantization (perplexity, task accuracy)
- Added: which kernel libraries exist per vendor (NVIDIA, AMD, Intel, CPU), and their licences
- Added: R2 (own kernels vs reuse) and R7 (GGUF in v1) from the README's "decisions to re-examine"

## Sources
Papers (primary):
- GPTQ, Frantar et al., ICLR 2023: [arXiv 2210.17323](https://arxiv.org/abs/2210.17323)
- AWQ, Lin et al., MLSys 2024 best paper: [arXiv 2306.00978](https://arxiv.org/abs/2306.00978)
- SmoothQuant, Xiao et al., ICML 2023: [arXiv 2211.10438](https://arxiv.org/abs/2211.10438)
- Marlin, Frantar et al.: [arXiv 2408.11743](https://arxiv.org/abs/2408.11743)
- KIVI (2-bit KV cache), Liu et al., ICML 2024: [arXiv 2402.02750](https://arxiv.org/abs/2402.02750)
- FlashAttention-3, Shah et al.: [arXiv 2407.08608](https://arxiv.org/abs/2407.08608)
- FlashInfer, Ye et al., MLSys 2025: [arXiv 2501.01005](https://arxiv.org/abs/2501.01005)

Docs and source code:
- vLLM quantization hardware table: [docs.vllm.ai/en/latest/features/quantization](https://docs.vllm.ai/en/latest/features/quantization/); KV cache quant: [quantized_kvcache](https://docs.vllm.ai/en/latest/features/quantization/quantized_kvcache/); GGUF: [gguf](https://docs.vllm.ai/en/latest/features/quantization/gguf/)
- FlashAttention repo: [Dao-AILab/flash-attention](https://github.com/Dao-AILab/flash-attention); FlashInfer repo: [flashinfer-ai/flashinfer](https://github.com/flashinfer-ai/flashinfer)
- llama.cpp: [quantize README](https://github.com/ggml-org/llama.cpp/blob/master/tools/quantize/README.md), [perplexity README](https://github.com/ggml-org/llama.cpp/blob/master/tools/perplexity/README.md), [build.md](https://github.com/ggml-org/llama.cpp/blob/master/docs/build.md), [v1.0.0 release](https://github.com/ggml-org/llama.cpp/releases/tag/v1.0.0)
- AMD ROCm precision support: [rocm.docs.amd.com precision-support](https://rocm.docs.amd.com/en/latest/reference/precision-support.html)
- NVIDIA: [T4 datasheet](https://nvidia.com/content/dam/en-zz/Solutions/Data-Center/tesla-t4/t4-tensor-core-datasheet.pdf), [TensorRT support matrix](https://docs.nvidia.com/deeplearning/tensorrt/latest/getting-started/support-matrix.html), [CUDA EULA](https://docs.nvidia.com/cuda/eula/index.html), [CUDA graphs in llama.cpp blog](https://developer.nvidia.com/blog/optimizing-llama-cpp-ai-inference-with-cuda-graphs/), [CUTLASS licence](https://github.com/NVIDIA/cutlass/blob/main/LICENSE.txt)
- Intel: [IPEX repo (retired)](https://github.com/intel/intel-extension-for-pytorch), [sycl-tla](https://github.com/intel/sycl-tla), [oneDNN](https://github.com/uxlfoundation/oneDNN)
- Arm: [KleidiAI](https://github.com/ARM-software/kleidiai)
- Licences and latest releases: GitHub REST API (`/repos/{owner}/{repo}` and `/releases/latest`), queried 2026-11-24.

## Findings

### 1. Precision formats in one table
| Format | Bits/weight | What it is | Typical use | Notes |
|---|---|---|---|---|
| FP32 | 32 | Full float | Reference, CPU fallback | Too slow and big for serving |
| FP16 | 16 | Half float, 5-bit exponent | Default on T4 and older | Can overflow on models trained in BF16 |
| BF16 | 16 | 8-bit exponent, same range as FP32 | Default for most new checkpoints | Needs Ampere+ on NVIDIA (see 2) |
| FP8 (E4M3 / E5M2) | 8 | 8-bit float | Weights + activations (W8A8), KV cache | Ada/Hopper/Blackwell; AMD MI300 uses "FNUZ" variant, MI350/RDNA4 use OCP variant |
| INT8 | 8 | Integer + scale | W8A8 (SmoothQuant), W8A16, KV cache | Broad hardware support, incl. T4 and CPUs |
| INT4 | 4 | Integer + per-group scale/zero | Weight-only (GPTQ, AWQ), W4A16 | The main "fit a bigger model" format |
| FP4 (NVFP4 / MXFP4) | 4 | 4-bit float with block scale | Blackwell, MI350 | Too new and too costly to rent for this project |
| GGUF k-quants / i-quants | ~2-8.5 | Block formats with super-block scales | llama.cpp ecosystem, CPU, consumer GPU | See 5 |

### 2. Per-GPU hardware support (what the silicon can do)
| GPU (arch, compute cap.) | Where you can get it | FP16 TC | BF16 | INT8 TC | FP8 | FP4 | FlashAttention | Source |
|---|---|---|---|---|---|---|---|---|
| T4 (Turing, sm75) | Kaggle / Colab free | ✅ 65 TFLOPS | ❌ | ✅ 130 TOPS (INT4 260) | ❌ | ❌ | FA2 ❌ (only a separate "flash-attention-turing" subset); FlashInfer ✅ | [T4 datasheet](https://nvidia.com/content/dam/en-zz/Solutions/Data-Center/tesla-t4/t4-tensor-core-datasheet.pdf), [FA README](https://github.com/Dao-AILab/flash-attention), [FlashInfer README](https://github.com/flashinfer-ai/flashinfer) (checked 2026-11-24) |
| A10 / A100 / RTX 30xx (Ampere, sm80/86) | Rented | ✅ | ✅ | ✅ | ❌ | ❌ | FA2 ✅ | [FA README](https://github.com/Dao-AILab/flash-attention) (checked 2026-11-24) |
| L4 / L40S / RTX 4090 (Ada, sm89) | Rented (L4 from $0.44/h) | ✅ | ✅ | ✅ | ✅ | ❌ | FA2 ✅ | [vLLM table](https://docs.vllm.ai/en/latest/features/quantization/), [RunPod pricing](https://www.runpod.io/pricing) (checked 2026-11-24) |
| H100 (Hopper, sm90) | Rented ($1.99-4.39/h) | ✅ | ✅ | ✅ | ✅ | ❌ | FA2, FA3 (beta, FP8 fwd), FA4 | [FA README](https://github.com/Dao-AILab/flash-attention), [RunPod pricing](https://www.runpod.io/pricing) (checked 2026-11-24) |
| B200 (Blackwell, sm100) | Rented, expensive | ✅ | ✅ | ✅ | ✅ | ✅ | FA4 | [FA README](https://github.com/Dao-AILab/flash-attention); FP4 per-arch detail unverified (TensorRT matrix is interactive) |
| MI300X / MI325 (CDNA3) | Some clouds | ✅ | ✅ | ✅ | FNUZ only | ❌ | FA via CK / Triton backends | [ROCm precision page](https://rocm.docs.amd.com/en/latest/reference/precision-support.html) (checked 2026-11-24) |
| MI350 / MI355 (CDNA4) | Few clouds | ✅ | ✅ | ✅ | OCP | ✅ (+FP6) | CK backend | same |
| RDNA3 / RDNA4 (Radeon) | Consumer | ✅ | ✅ | ✅ | RDNA4 OCP only | ❌ | CK backend | same |
| Intel Arc B580 / Data Center Max (Xe2 / Xe-HPC) | Few clouds | ✅ | ✅ | ✅ | unverified | ❌ | No FA port; sycl-tla kernels | [sycl-tla](https://github.com/intel/sycl-tla) (checked 2026-11-24) |
| x86 CPU (AVX2 / AVX-512 / AMX) | Your laptop | - | AMX: yes (unverified) | VNNI / AMX (unverified) | ❌ | ❌ | n/a | not checked this round |
| Arm CPU (NEON, dotprod, i8mm, SME) | Graviton, Apple, phones | - | partial | ✅ via KleidiAI | ❌ | ❌ | n/a | [KleidiAI](https://github.com/ARM-software/kleidiai) (checked 2026-11-24) |

Two facts matter most for this project:
1. **The only free GPU (T4) lacks BF16, FP8 and FlashAttention-2.** Most new models ship in BF16, so on T4 the engine must cast to FP16 (some models overflow in FP16; this needs a test) or keep FP32 accumulations. Attention on T4 must come from FlashInfer, a Turing-specific port, or our own kernel.
2. **FP8 means two encodings on AMD.** MI300 uses FNUZ, MI350/RDNA4 use OCP ([ROCm precision page](https://rocm.docs.amd.com/en/latest/reference/precision-support.html), checked 2026-11-24). An FP8 checkpoint is not portable bit-for-bit across AMD generations. (The page header showed "ROCm 10.2.0"; that version label is unverified.)

### 3. What vLLM actually supports, per quant method and hardware
vLLM is the best public evidence of "which method works where" because it ships them all. Table from the [latest docs](https://docs.vllm.ai/en/latest/features/quantization/) (developer-preview docs dated 2026-11-17, checked 2026-11-24):

| Method | Volta | Turing | Ampere | Ada | Hopper | AMD GPU | Intel GPU | x86 CPU | Arm CPU |
|---|---|---|---|---|---|---|---|---|---|
| AWQ | ❌ | ✅ | ✅ | ✅ | ✅ | ❌ | ✅ | ✅ | ❌ |
| GPTQ | ✅ | ✅ | ✅ | ✅ | ✅ | ❌ | ✅ | ✅ | ❌ |
| Marlin (GPTQ/AWQ/FP8/FP4) | ❌ | ✅* | ✅ | ✅ | ✅ | ❌ | ❌ | ❌ | ❌ |
| INT8 W8A8 (llm-compressor) | ❌ | ✅ | ✅ | ✅ | ✅ | ❌ | ❌ | ✅ | ✅ |
| FP8 W8A8 (llm-compressor) | ❌ | ❌ | ❌ | ✅ | ✅ | ✅ | ❌ | ❌ | ❌ |
| bitsandbytes | ✅ | ✅ | ✅ | ✅ | ✅ | ❌ | ❌ | ❌ | ❌ |
| GGUF | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ❌ | ❌ | ❌ |

\* Turing does not support Marlin MXFP4. Marlin always uses 16-bit activations.

Lessons: even vLLM, with hundreds of contributors, has gaps (no GPTQ/AWQ on AMD in this table, FP8 only on Ada+). The brief's warning holds: "kernel availability and hardware support must be validated independently". vLLM also says its GGUF support is "highly experimental and under-optimized" and now lives in a separate `vllm-gguf-plugin` ([vLLM GGUF docs](https://docs.vllm.ai/en/latest/features/quantization/gguf/), checked 2026-11-24).

### 4. Weight-only vs weight+activation quantization
| Method | Type | Calibration | Claimed result (paper) | Status in ecosystem |
|---|---|---|---|---|
| GPTQ | Weight-only, 3-4 bit, second-order (Hessian) error correction | ~128 samples of text | 175B model quantized in ~4 GPU hours; ~3.25x (A100) and ~4.5x (A6000) faster than FP16 ([paper](https://arxiv.org/abs/2210.17323)) | Very common on Hugging Face; tool: GPTQModel (v7.12.2, 2026-11-20, licence "NOASSERTION" on GitHub, checked 2026-11-24) |
| AWQ | Weight-only, 4 bit, protects ~1% salient channels by scaling | Small set, activation statistics | >3x over HF FP16 with TinyChat ([paper](https://arxiv.org/abs/2306.00978)) | Common; AutoAWQ repo **archived** (MIT, last push 2025-05); llm-compressor now covers AWQ (unverified detail) |
| SmoothQuant | W8A8 INT8, moves activation outliers into weights | Small set | Up to 1.56x speedup, 2x memory reduction ([paper](https://arxiv.org/abs/2211.10438)) | Used for INT8 W8A8 in vLLM / TensorRT-LLM |
| FP8 W8A8 | Weights + activations in FP8, per-tensor or per-channel scales | Optional | No paper; hardware-native on Ada/Hopper/MI300+ | The default "easy" quant on new GPUs |
| GGUF k-quants | Weight-only blocks, 2-8 bit, optional importance matrix | Optional imatrix | See 5 | llama.cpp ecosystem |

Why weight-only wins for a small engine: decode at small batch is memory-bound, so 4-bit weights give near 4x less weight traffic. Marlin shows near-ideal ~4x kernel speedup up to batch 16-32, still good at 64-128, and up to 2.8x end to end in vLLM ([Marlin paper](https://arxiv.org/abs/2408.11743), checked 2026-11-24). Weight+activation (W8A8) helps mostly in compute-bound prefill and large batches.

Main quantization tools (all produce checkpoints; the engine only needs to *read* them):
| Tool | Licence | Latest release (GitHub API, checked 2026-11-24) |
|---|---|---|
| [llm-compressor](https://github.com/vllm-project/llm-compressor) (vLLM project; writes "compressed-tensors" safetensors) | Apache-2.0 | 0.15.0, 2026-10-29 |
| [GPTQModel](https://github.com/ModelCloud/GPTQModel) | NOASSERTION (check file) | v7.12.2, 2026-11-20 |
| [AutoAWQ](https://github.com/casper-hansen/AutoAWQ) | MIT, archived | none |
| [Intel Neural Compressor](https://github.com/intel/neural-compressor) | Apache-2.0 | v3.10, 2026-09-29 |
| llama.cpp `llama-quantize` | MIT | v1.0.0, 2026-11-13 |

### 5. GGUF quant types and their measured quality
GGUF is the file format of llama.cpp/ggml (MIT licence). llama.cpp reached **v1.0.0 on 2026-11-13** (ggml v1.0.0 alongside), removing ~35 deprecated APIs and adding FP8 KV cache options ([release](https://github.com/ggml-org/llama.cpp/releases/tag/v1.0.0), checked 2026-11-24). A 1.0 suggests a steadier API to build on; whether it follows semantic versioning is unverified.

Quality from llama.cpp's own measurements, Llama 3 8B, Wikitext-2, CUDA ([perplexity README](https://github.com/ggml-org/llama.cpp/blob/master/tools/perplexity/README.md), checked 2026-11-24):

| Type | Size (GiB) | Perplexity | KL div. vs FP16 | Same top token |
|---|---|---|---|---|
| F16 | 14.97 | 6.233 | ~0 | - |
| Q8_0 | 7.96 | 6.234 | 0.0014 | 97.7% |
| Q6_K | 6.14 | 6.253 | 0.0055 | 96.0% |
| Q5_K_M | 5.33 | 6.289 | 0.0108 | - |
| Q4_K_M | 4.58 | 6.407 | 0.0313 | 91.9% |
| Q4_0 | 4.34 | 6.700 | 0.0719 | - |
| Q3_K_M | 3.74 | 6.888 | 0.1019 | - |
| Q2_K | 2.96 | 9.752 | 0.4451 | 71.1% |

Bits per weight for Llama 3.1 8B: Q8_0 8.50, Q6_K 6.56, Q4_K_M 4.89, IQ4_XS 4.46, Q2_K 3.16, IQ1_S 2.00 ([quantize README](https://github.com/ggml-org/llama.cpp/blob/master/tools/quantize/README.md), checked 2026-11-24). An "imatrix" (importance matrix from calibration text) reduces the loss of the low-bit types.

Takeaways: Q8_0 is nearly lossless; Q4_K_M is the popular sweet spot (~3.3x smaller, small loss); below 4 bits quality falls fast. Q8_0 and Q4_0 are simple block formats (32 weights + one scale); Q4_K has super-blocks with 6-bit sub-scales, more work but well documented in ggml source.

llama.cpp's CUDA backend uses its own quantized matmul kernels (MMQ) by default on GPUs with INT8 tensor cores, and falls back to FP16 cuBLAS otherwise ([build.md](https://github.com/ggml-org/llama.cpp/blob/master/docs/build.md), checked 2026-11-24). So GGUF on GPU is a solved problem *inside ggml*, not something to reproduce casually.

### 6. KV cache quantization (links to domain 5)
| Option | Evidence | Notes |
|---|---|---|
| FP8 KV (E4M3/E5M2) | vLLM supports `fp8_e4m3` (CUDA 11.8+, ROCm) and `fp8_e5m2` (CUDA); scales either 1.0 or calibrated per tensor / per head with llm-compressor ([vLLM docs](https://docs.vllm.ai/en/latest/features/quantization/quantized_kvcache/), checked 2026-11-24) | Halves KV memory vs FP16. Storage works on any GPU (convert in the kernel); fast FP8 *math* needs Ada+. Sliding-window layers are more sensitive; vLLM can skip layers |
| INT8 / Q8_0 KV | llama.cpp offers quantized KV cache types (exact flags unverified this round); FP8 KV added in v1.0.0 | Works on T4 |
| 2-bit KV (KIVI) | Keys per-channel, values per-token; 2.6x less peak memory, up to 4x batch, 2.35-3.47x throughput ([paper](https://arxiv.org/abs/2402.02750)) | Research-grade; good later experiment |

An 8-bit KV cache is a cheap, high-value feature: it doubles the tokens that fit in the cache, which directly raises batch size and throughput.

### 7. Attention kernels, fusion and graphs: gains vs effort
| Technique | Measured gain (source) | Effort for us | Hardware |
|---|---|---|---|
| FlashAttention-2 | ~2x over FA1 (paper claim, not re-checked) | Reuse: high integration effort from C++ (it is a PyTorch extension) | Ampere+ only; AMD via CK/Triton |
| FlashAttention-3 | 1.5-2.0x over FA2 on H100; 740 TFLOPS FP16 (75% use), ~1.2 PFLOPS FP8 ([paper](https://arxiv.org/abs/2407.08608)) | Reuse only; Hopper-specific (TMA, WGMMA) | H100 |
| FlashInfer | 29-69% lower inter-token latency vs compiler backends; 28-30% on long context ([paper](https://arxiv.org/abs/2501.01005)); paged/ragged KV, sampling kernels, CUDA-graph friendly | Reuse; v0.7.5.post1 (2026-11-20), Apache-2.0; JIT via Python; whether its C++ headers can be used without Python today is **unverified** (matters for R1) | sm75 (T4) to Blackwell; NVIDIA only |
| CUDA graphs | Up to 1.2x in llama.cpp, batch 1, biggest on small models + fast GPUs ([NVIDIA blog](https://developer.nvidia.com/blog/optimizing-llama-cpp-ai-inference-with-cuda-graphs/), 2024-08-07) | Low-medium: needs static shapes, so capture per batch-size bucket | NVIDIA; HIP graphs on AMD (not measured here) |
| Fused RMSNorm+residual, RoPE, SiLU-mul, dequant+GEMV | Saves memory round-trips; gains depend on model (no single source) | Low: good learning kernels | Any |
| Quantized GEMM (Marlin) | ~4x kernel at batch ≤16-32; 2.8x end to end ([paper](https://arxiv.org/abs/2408.11743)) | Reuse (Apache-2.0 kernel; vLLM keeps an extended fork) | Ampere+ (Turing partial in vLLM) |

FlashAttention licence: BSD-3-Clause; latest release v2.8.3.post2 (2026-10-13) (GitHub API, checked 2026-11-24).

### 8. Kernel libraries per vendor, with licences
| Vendor | Library | Purpose | Licence | Latest (checked 2026-11-24) |
|---|---|---|---|---|
| NVIDIA | cuBLAS / cuBLASLt | GEMM (FP16/BF16/FP8/INT8) | Proprietary; runtime libs redistributable under [CUDA EULA](https://docs.nvidia.com/cuda/eula/index.html) Attachment A | ships with CUDA |
| NVIDIA | [CUTLASS / CuTe](https://github.com/NVIDIA/cutlass) | GEMM/attention templates | BSD-3-Clause (C++); **Python CuTe DSL under NVIDIA EULA** | v4.9.0dev, 2026-11-23 |
| NVIDIA | [FlashAttention](https://github.com/Dao-AILab/flash-attention) | Attention | BSD-3-Clause | v2.8.3.post2 |
| NVIDIA | [FlashInfer](https://github.com/flashinfer-ai/flashinfer) | Paged attention, sampling, MoE, FP8/FP4 GEMM | Apache-2.0 | v0.7.5.post1 |
| NVIDIA | [Marlin](https://github.com/IST-DASLab/marlin) | INT4 x FP16 GEMM | Apache-2.0 | no releases; last push 2024-09 (maintained forks live in vLLM) |
| NVIDIA | cuDNN, TensorRT | Fused ops / full compiler | Proprietary | not checked |
| AMD | rocBLAS / [hipBLASLt](https://github.com/ROCm/hipBLASLt) | GEMM | MIT | rocm-7.2.4 tag, 2026-05-29 |
| AMD | [Composable Kernel](https://github.com/ROCm/composable_kernel) | GEMM, attention (FA's default AMD backend) | MIT | rocm-7.2.4 tag, 2026-05-28 |
| AMD | [AITER](https://github.com/ROCm/aiter) | AMD's LLM kernel collection (attention, MoE, GEMM) | MIT | v0.1.30, 2026-11-22 |
| Intel GPU | [oneDNN](https://github.com/uxlfoundation/oneDNN) | GEMM/conv, CPU + Intel GPU | Apache-2.0 | v3.14.2, 2026-11-04 |
| Intel GPU | [sycl-tla](https://github.com/intel/sycl-tla) (CUTLASS fork for SYCL) | GEMM/attention templates; PVC, Arc B580, BMG | licence not confirmed (likely BSD-3 from CUTLASS: unverified) | 0.8 (2026-03-25) per search results |
| Intel | [IPEX](https://github.com/intel/intel-extension-for-pytorch) | Was Intel's PyTorch extension | Apache-2.0; **archived 2026-03-30, end of life**; Intel says use PyTorch directly | - |
| Intel | OpenVINO | Full runtime | Apache-2.0 (unverified this round) | not checked |
| CPU (all) | ggml (llama.cpp) | Quantized CPU kernels, all GGUF types | MIT | v1.0.0 |
| CPU (x86) | oneDNN, oneMKL, AMD ZenDNN | GEMM | Apache-2.0 (oneDNN); others not checked | - |
| CPU (Arm) | [KleidiAI](https://github.com/ARM-software/kleidiai) | Int4/int8 matmul micro-kernels; plain C, no deps; used by ggml (`GGML_CPU_KLEIDIAI`) | licence in `LICENSES/` dir; Apache-2.0 likely, **unverified** | v1.33.0, 2026-10-30 |
| Portable | Triton | Kernel DSL | MIT (not re-checked); official builds Linux-only (see D2) | not checked |

Licence summary: every reusable open kernel library found is permissive (BSD-3, Apache-2.0, MIT) and fits the project's Apache-2.0 licence (D5). Watch-outs: the CuTe Python DSL (EULA), cuBLAS/cuDNN/TensorRT (proprietary but redistributable runtimes), and GPTQModel's unclear licence (only a tool, not linked).

### 9. Quality validation methods
| Method | What it catches | Cost |
|---|---|---|
| Greedy output vs Hugging Face reference (token-exact on FP32/FP16) | Bugs in our kernels | Tiny |
| Perplexity on Wikitext-2 | Overall degradation | Minutes on GPU |
| KL divergence vs FP16 logits + "same top token" % (llama.cpp method) | Subtle shifts perplexity hides; best single number for "is this quant OK" | Needs a stored FP16 logit file (11 GiB Llama 2, 37 GiB Llama 3 on full Wikitext-2), so use a slice |
| Small task set (e.g. a few hundred items of MMLU / GSM8K via lm-evaluation-harness) | Task-level harm, reasoning loss | Tens of minutes; harness licence not checked |
| Compare against the same checkpoint in vLLM / llama.cpp | Our loader or kernels vs a mature engine | Low, and great for the portfolio |

Calibration data: GPTQ/AWQ/SmoothQuant/imatrix all use a few hundred samples of generic text (C4, Wikitext, or a chat mix). The engine only needs this if it quantizes itself; reading pre-quantized checkpoints needs no calibration.

## Options

### R2: GPU kernels: own vs reuse
| Option | Effort | Performance | Portability | Learning / portfolio value |
|---|---|---|---|---|
| A. All own kernels (D7 as written: own attention, norms, RoPE, sampling, KV) | High; months per competitive kernel | Below FA2/FlashInfer for a long time (they reach 50-75% of peak with years of work) | Own HIP port possible, but you test each GPU yourself | Highest learning; risk of slow engine and unfinished features |
| B. Reuse everything (FlashInfer/FA, Marlin, vendor BLAS, ggml for CPU) | Low-medium; integration and build pain | Near state of the art | Bound to each library's hardware list (FA2 not on T4; FlashInfer NVIDIA only) | Weak: "glue around libraries" is less impressive for an inference-engineering job |
| C. Hybrid: kernel interface; reuse for the fast path; own kernels as reference + selected production kernels; publish own-vs-library benchmarks | Medium | Near state of the art on the fast path; own kernels used where they win or where nothing else runs | Each backend registers what it supports; fallbacks always exist | High: shows both kernel skill and engineering judgement, with honest numbers |

### R7: GGUF in v1
| Option | Effort | Value | Risk |
|---|---|---|---|
| A. Safetensors only (D7 / earlier decision) | Lowest | Covers HF FP16/BF16 and GPTQ/AWQ/FP8 (compressed-tensors) | Misses the biggest pool of quantized public models and the CPU story |
| B. GGUF reader + dequantize to FP16 at load | Low (parser is small: header, key-values, tensor table) | Model coverage, tokenizer metadata; no memory saving | Users expect GGUF to mean low memory |
| C. GGUF with native kernels for a narrow set (F16, Q8_0, Q4_0, Q4_K_M) on CPU first, GPU dequant-GEMV later | Medium | Real memory savings; strong learning (block formats, dequant fusion) | Each extra type is more kernel work; must match ggml numerics |
| D. Full GGUF via linking ggml as a backend | Medium (build integration) | All types, all ggml backends | Turns part of the engine into a ggml wrapper; ggml's graph model differs from ours |

### Precision set for v1
| Option | Notes |
|---|---|
| FP16/BF16 only | Simplest; ignores the brief ("do not restrict to FP16 or BF16") |
| FP16/BF16 + INT4 weight-only (GPTQ/AWQ) + 8-bit KV | Covers memory-bound decode, runs on T4, reuses Marlin or own dequant-GEMM |
| Above + FP8 W8A8 | Needs Ada/Hopper (L4 is cheap enough); hardware-native, little kernel work if using cuBLASLt |
| Above + INT8 W8A8 SmoothQuant + FP4 | Later; FP4 needs Blackwell |

## Recommendation

### R2: hybrid (option C). Confidence: medium-high
- **Reuse for the fast path:** cuBLAS(Lt)/hipBLASLt for GEMM (keeps D7's GEMM choice). FlashInfer as the main NVIDIA attention library (it is the only top library that runs from T4 to Blackwell, Apache-2.0, built for paged KV and serving). FlashAttention/CK or AITER for AMD when that backend arrives. Marlin-style kernels for INT4 GPTQ/AWQ.
- **Build your own, on purpose:** a reference set that must exist anyway for correctness and fallbacks: RMSNorm(+residual), RoPE, SiLU-mul, sampling (top-k/top-p), a paged decode-attention kernel, Q8_0/Q4_K dequant(+GEMV), and FP8/INT8 KV write/read. These are small, teach the hardware, and give the "own vs FlashInfer" benchmark that makes the portfolio honest.
- **One kernel interface (ops registry):** each backend declares supported ops x dtypes x arch; the engine picks the best available and falls back (library → own CUDA → CPU). This is what makes goals (1) and (6) real.
- **Why not A:** FA3 reaches 75% of H100 peak with Hopper-specific tricks; FlashInfer and Marlin carry years of tuning. One learning developer would spend the whole budget on attention and still lose. **Why not B:** pure glue undersells the learning goal and leaves T4 and AMD gaps unhandled.
- **Condition:** this assumes FlashInfer (or another attention library) can be called from the C++ core. FlashInfer's Python-first JIT packaging may conflict with D6 ("no Python at run time"). If it cannot be used from C++ cleanly, fall back to vLLM's or FA's compiled CUDA sources, or keep own attention longer. Verify this in the R1 work (domain 1 / vLLM teardown) before the PRD is final.
- **Effect on D7:** amend, not reverse. D7 said "own kernels for everything LLM-specific". New wording: "own kernels as reference and for selected ops; mature libraries for the fast path where they exist and win".

### R7: GGUF yes in v1, narrow (option C, with B as the first step). Confidence: medium
- v1 reads GGUF (parser + metadata + tokenizer fields) and runs F16, Q8_0 and Q4_K_M (Q4_0 optional) on the CPU backend; on GPU, start with dequant-to-FP16 at load, then a fused dequant-GEMV.
- Safetensors stays the primary format, including GPTQ/AWQ INT4 and FP8 via the compressed-tensors layout.
- Other GGUF types (Q2_K-Q6_K, IQ*) are "later", or come free if domain 1 picks ggml as the CPU backend (the brief's "CPU kernels through an established runtime").
- Why: the brief asks for GGUF, Q8_0 and Q4_K_M cover the popular choices with measured quality, the container is simple, and the kernels are excellent learning. vLLM's own GGUF support is still "experimental", so full parity is not expected of a small engine.
- Depends on: domain 3 (format/loader design) and domain 1 (CPU backend choice). If domain 1 chooses ggml for CPU, use ggml's GGUF kernels there and keep own kernels for GPU.

### Precision plan (confidence: medium-high)
| Phase | Precisions | Test hardware |
|---|---|---|
| v1 core | FP32 (CPU reference), FP16, BF16 (Ampere+; cast to FP16 on T4) | CPU, T4 |
| v1 performance | INT4 weight-only (GPTQ/AWQ, group 128), GGUF Q8_0/Q4_K_M, 8-bit KV cache (INT8 on T4, FP8 on Ada+) | T4, L4 |
| v1.x | FP8 W8A8 via cuBLASLt (Ada/Hopper), FP8 on MI300 (FNUZ) when AMD lands | L4 / H100, MI300X |
| Later | INT8 W8A8 SmoothQuant, 2-bit KV (KIVI), FP4 (Blackwell, MI350) | rented |

### Reuse / abstract / build
| Component | Approach | Choice | Confidence |
|---|---|---|---|
| Dense GEMM (FP16/BF16/FP8) | Reuse | cuBLAS(Lt), hipBLASLt; oneDNN on Intel; own GEMM only as a learning step (FR-G7) | High |
| Kernel/ops interface | Abstract | Ops registry: op x dtype x arch → implementation, with fallbacks | High |
| Attention, NVIDIA fast path | Reuse | FlashInfer (T4-Blackwell); FA3 only if Hopper matters | Medium (C++ usability unverified) |
| Attention, reference/fallback | Build | Own paged decode attention (CUDA, then HIP) + CPU | High |
| Attention, AMD | Reuse (later) | CK-based FlashAttention or AITER | Medium |
| Norm / RoPE / activation / sampling kernels | Build | Own fused kernels (small, high learning value) | High |
| INT4 weight-only GEMM | Reuse first, build simple version | Marlin-style kernel (Apache-2.0); own dequant-GEMV for batch 1 | Medium |
| GGUF container parser | Build | Own reader (small, well specified) | High |
| GGUF quant kernels | Build narrow / reuse if ggml chosen | Own Q8_0/Q4_K dequant; ggml (MIT) for the full set | Medium |
| Quantization tools (making checkpoints) | Skip | Use llm-compressor / GPTQModel / llama-quantize offline; engine only reads | High |
| KV cache quantization | Build | INT8/FP8 KV store + dequant in attention | Medium-high |
| CUDA/HIP graphs | Build | Capture decode step per batch bucket | High |
| FP8 W8A8 | Reuse (later) | cuBLASLt FP8 GEMM, per-tensor scales | Medium |
| SmoothQuant INT8, FP4 | Defer | After v1 | High |
| Quality validation harness | Build (thin) + reuse | Own PPL/KLD/top-token tool; lm-evaluation-harness for tasks | High |
| Intel GPU kernels | Defer | oneDNN / sycl-tla when an Intel backend is planned; not IPEX (retired) | Medium |
| Arm CPU kernels | Reuse (later) | KleidiAI via ggml or directly | Medium |

## Impact on the PRD
Requirements to add or change:
- **Precision matrix as a requirement:** the PRD lists each supported (precision x GPU arch) pair as tested or not tested, never "supported everywhere". Start from the table in Findings 2.
- **FR (precision):** FP16, BF16 (with automatic FP16 fallback on sm75), INT4 weight-only (GPTQ/AWQ, safetensors), 8-bit KV cache in v1; FP8 W8A8 in v1.x.
- **FR (formats):** GGUF reader in v1 with F16/Q8_0/Q4_K_M; other GGUF types "later". This changes R7 from "GGUF out of scope" to "narrow GGUF in v1".
- **Architecture:** an ops/kernel registry with capability declarations and fallbacks; backends register kernels; quant methods are plug-ins (a "quant method" = weight layout + loader + kernels).
- **FR (optimization):** CUDA graphs for decode; fused norm/RoPE/activation kernels; quantized KV cache.
- **NFR (quality):** each claimed quant type ships with perplexity, KL divergence and top-token agreement vs FP16, on a fixed small model and dataset slice, re-run in CI on CPU for at least one GGUF type.
- **Benchmarks:** "own kernel vs library kernel" results are a named deliverable (portfolio).
- **Decisions:** amend D7 per R2 above; record R2 and R7 as new decisions after owner review.

Risks:
- FlashInfer is Python/JIT-first; calling it from a C++-only binary may be hard (ties to R1). Mitigation: own attention as fallback; check vLLM's build of FA/FlashInfer sources.
- BF16-only models in FP16 on T4 may overflow (NaN/inf). Mitigation: test per model; FP32 accumulation; rent an L4 for BF16 runs.
- FP8 encodings differ (OCP vs FNUZ); FP8 checkpoints are not portable across AMD generations.
- GGUF numerics must match ggml exactly or KLD tests fail; k-quant layouts are dense bit-packing code.
- Library churn: FlashInfer releases often (v0.7.x); pin versions.
- Free GPU limits: Kaggle quota is about 30 GPU-hours/week on T4 x2 or P100, not officially documented ([gpuperhour.com](https://gpuperhour.com/blog/free-cloud-gpus-and-credits), secondary source, checked 2026-11-24). FP8 work needs rented L4 (~$0.44-0.69/h) or H100 ([RunPod](https://www.runpod.io/pricing), checked 2026-11-24).

Open questions:
- Can FlashInfer's kernels be built and called from C++ with no Python (R1 interaction)?
- Will domain 1 choose ggml (or another runtime) as the CPU backend? That decides how much GGUF kernel work is ours.
- Which INT4 checkpoint layout first: GPTQ (most common) or compressed-tensors (llm-compressor's current output)?
- Is Hopper (FA3, FP8 at scale) in scope at all given rental cost, or is L4 the top tier for v1?

Unverified items in this note: FlashAttention-2 "~2x over FA1" (not re-checked); x86 AMX/VNNI details; Intel GPU FP8; B200 FP4 per-arch detail; KleidiAI, sycl-tla, OpenVINO, Triton and lm-evaluation-harness licences; llama.cpp KV-cache type flags; the ROCm "10.2.0" page label; AutoAWQ's replacement by llm-compressor.
