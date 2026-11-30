# Inference landscape: 15 engines and 15 techniques

**Status:** written 2026-11-26 from the 30 notes in this folder (draft, awaiting owner review).
**Scope:** a map of the LLM inference world, a learning order for the owner, and proposals for
ULIE. Nothing here changes a decision. Section 5 only *proposes*; the owner decides.

## 1. Plain-English intro

An LLM inference engine takes a trained model and turns prompts into tokens, fast and cheaply.
The hard parts are memory (the KV cache), batching many users together, and fast GPU kernels.
The projects people call "inference engines" fall into three groups:

| Group | What it is | Analogy | Members (15) |
|---|---|---|---|
| **A. High-throughput serving engines** | Own the scheduler, KV cache and kernels. Built to serve many users on data-centre GPUs | A restaurant kitchen | vLLM, SGLang, TensorRT-LLM, LMDeploy, LightLLM |
| **B. Local / desktop runners** | Run one model for one person (or a small team) on a laptop, desktop or edge box. Mostly built on llama.cpp | A home kitchen | llama.cpp, Ollama, LM Studio, llamafile, LocalAI, ONNX Runtime GenAI |
| **C. Orchestration / serving platforms** | Do not compute tokens themselves. They start, route, scale and connect engines from group A | A restaurant chain's head office | NVIDIA Dynamo, Triton Inference Server, Ray Serve, KServe |

ULIE is a **group A engine** written like a **group B program** (one C++ binary, runs on a CPU).
So it copies scheduling and memory ideas from group A, packaging and CPU ideas from group B, and
only the "be a good citizen" ideas (health, metrics, KV events) from group C.

## 2. Engine comparison matrix

All facts are from the engine notes, checked 2026-11-25 or 2026-11-26. "Hardware" lists the
main targets, not every plug-in. "T4" means the owner's free Kaggle GPU (sm75).

| Engine | Group | Maker | Licence | Language | Hardware | Key technique | Best for | Maturity (version, date) |
|---|---|---|---|---|---|---|---|---|
| [vLLM](engines/vllm.md) ([repo](https://github.com/vllm-project/vllm)) | A | vLLM project (UC Berkeley origin, 2000+ contributors) | Apache-2.0 | Python + C++/CUDA, Triton | NVIDIA sm75+ (best sm80+), AMD MI300X, x86/ARM CPU (AVX2 "limited"), Linux only | PagedAttention, token-budget scheduler, async scheduling, Model Runner V2 | General multi-user GPU serving; the default choice | Very mature; v0.34.0 (16 Nov 2026), release every ~2 weeks |
| [SGLang](engines/sglang.md) ([repo](https://github.com/sgl-project/sglang)) | A | sgl-project / LMSYS | Apache-2.0 | Python + Rust + CUDA | NVIDIA (CUDA 13), AMD MI300X+, TPU/NPU plug-ins; T4 claimed, unverified | RadixAttention (radix-tree prefix cache), overlap scheduler, structured output | Shared-prefix, agent and multi-turn workloads; large MoE | Mature; v0.5.23 (2 Nov 2026), ~2 weeks |
| [TensorRT-LLM](engines/tensorrt-llm.md) ([repo](https://github.com/NVIDIA/TensorRT-LLM)) | A | NVIDIA | Apache-2.0 (+ some NVIDIA terms in wheels) | Python + C++/CUDA | NVIDIA Ampere+ only (A100, Ada, Hopper, Blackwell); no T4, no AMD, no CPU | In-flight batching, tuned fused kernels (XQA, FMHA), FP8/FP4, wide EP | Highest speed on NVIDIA data-centre GPUs | Mature, fast churn; v1.3.0 (20 Nov 2026) |
| [LMDeploy](engines/lmdeploy.md) ([repo](https://github.com/InternLM/lmdeploy)) | A | InternLM / OpenMMLab (Shanghai AI Lab) | Apache-2.0 | Python + C++20/CUDA (TurboMind) | NVIDIA sm70-sm120 (T4 per-arch kernels), AMD ROCm (PyTorch engine, from source) | TurboMind C++ engine, online int8/int4 KV, W4A16 AWQ | Quantized models on modest NVIDIA GPUs; vision-language models | Mature, slowing; v0.18.0 (28 Sep 2026) |
| [LightLLM](engines/lightllm.md) ([repo](https://github.com/ModelTC/LightLLM)) | A | ModelTC (SenseTime / Beihang) | Apache-2.0 | Python only (Triton kernels) | NVIDIA sm70+, Moore Threads MUSA; no AMD, no CPU | TokenAttention (token-level KV), peak-memory admission router | Research on scheduling; DeepSeek/Qwen MoE serving | Research-grade; v1.2.0 (10 Aug 2026), ~2 releases a year |
| [llama.cpp](engines/llama-cpp.md) ([repo](https://github.com/ggml-org/llama.cpp)) | B | ggml-org (joined Hugging Face Feb 2026) | MIT | C/C++, CUDA/HIP/Metal/Vulkan/SYCL | Almost everything: x86/ARM CPU, NVIDIA (T4 OK), AMD, Intel, Apple | GGUF k-quants, ggml backends, CPU SIMD kernels | Local and edge, quantized models, CPU; single user | Very mature; v1.0.0 (13 Nov 2026), nightly `bNNNNN` builds |
| [Ollama](engines/ollama.md) ([repo](https://github.com/ollama/ollama)) | B | Ollama (company) | MIT | Go (+ llama.cpp, MLX underneath) | CPU, NVIDIA cc5.0+ (T4 OK), AMD ROCm incl. MI300X, Apple | Model registry + one-command UX over llama.cpp/MLX | Easiest local LLM; backend for desktop apps and agents | Mature product; v0.40.18 (24 Nov 2026) |
| [LM Studio](engines/lm-studio.md) ([site](https://lmstudio.ai)) | B | Element Labs | **Proprietary app**; CLI/SDK/mlx-engine MIT | Closed core; TypeScript, Python | Windows/Linux x64 (AVX2), Apple Silicon (MLX), NVIDIA, AMD, Vulkan | Desktop GUI over llama.cpp and MLX; memory estimate before load | Trying models on a personal computer | Product; 0.4.29 (25 Nov 2026) |
| [llamafile](engines/llamafile.md) ([repo](https://github.com/mozilla-ai/llamafile)) | B | Mozilla.ai | Apache-2.0 (patches MIT) | C/C++ (Cosmopolitan), CUDA | x86-64 with AVX, ARM64; NVIDIA sm75+; AMD experimental | One file runs on every OS; tinyBLAS CPU GEMM; run-time ISA dispatch | Shipping a model as one portable file | Maintained; 0.10.6 (15 Sep 2026) |
| [LocalAI](engines/localai.md) ([repo](https://github.com/mudler/LocalAI)) | B | Ettore Di Giacinto + community | MIT | Go + C++/Python backends | Whatever its 80+ backends support: CPU, NVIDIA, AMD, Intel, Apple | OpenAI drop-in over many backends, each its own process | Self-hosted "do everything" AI server (text, image, audio) | Active; v5.0.1 (20 Nov 2026) |
| [ONNX Runtime GenAI](engines/onnxruntime-genai.md) ([repo](https://github.com/microsoft/onnxruntime-genai)) | B | Microsoft | MIT | C++ (C API), Python builder, Rust llguidance | CPU, NVIDIA (CUDA 13), WebGPU, DirectML, NPUs via WinML; no AMD ROCm | Ahead-of-time ONNX graphs per device; `MatMulNBits` int4; new paged Engine | On-device and Windows apps; small-batch serving | Fast-moving; 0.20.0 (14 Nov 2026), API "in preview" |
| [NVIDIA Dynamo](engines/nvidia-dynamo.md) ([repo](https://github.com/ai-dynamo/dynamo)) | C | NVIDIA (`ai-dynamo`) | Apache-2.0 (NIXL wheels bundle proprietary parts) | Rust + Python; NIXL in C++ | NVIDIA Ampere+ (T4 not listed); Linux; runs vLLM/SGLang/TRT-LLM | KV-aware router (global radix index), disaggregated P/D, NIXL, mocker | Multi-node serving of huge models (NVL72) | v1.7.0 (23 Nov 2026); 41-51 breaking changes per minor |
| [Triton Inference Server](engines/triton-inference-server.md) ([repo](https://github.com/triton-inference-server/server)) | C | NVIDIA | BSD-3 (TRT-LLM backend Apache-2.0) | C++ core, Python backends | NVIDIA sm75+, CPU (ORT, OpenVINO); no AMD | Multi-framework backends, dynamic batching, ensembles | Many model types (not just LLMs) in production | Long-lived; 2.75.0 (17 Nov 2026), monthly |
| [Ray Serve](engines/ray-serve.md) ([repo](https://github.com/ray-project/ray)) | C | Ray / Anyscale | Apache-2.0 | Python + C++ (Ray core) | Anything Ray schedules; LLM path via vLLM | Replicas, autoscaling, prefix-aware routing, Serve LLM | Multi-model, multi-node Python serving apps | Ray 2.60.1 (23 Nov 2026); Serve LLM API "alpha" |
| [KServe](engines/kserve.md) ([repo](https://github.com/kserve/kserve)) | C | KServe (CNCF incubating) | Apache-2.0 | Go + Python | Whatever the runtime supports, on Kubernetes 1.32+ | `InferenceService` CRDs, scale-to-zero, `LLMInferenceService` with llm-d | Standard model serving on Kubernetes | v0.21.0 (25 Sep 2026); LLM CRD is `v1alpha2` |

**Patterns worth noticing.**
- Every group A engine except TensorRT-LLM has a Python control plane. ULIE's all-C++ engine is
  closest to LMDeploy's TurboMind (one engine thread owns the block pool).
- Group B is mostly llama.cpp underneath (Ollama, LM Studio, llamafile, LocalAI). Benchmarking
  them separately mostly measures llama.cpp plus packaging.
- Group C is NVIDIA-heavy and assumes Kubernetes or Ray. None of it fits one T4, but its
  *interfaces* (health, metrics, KV events) decide whether ULIE can be routed later.
- On the T4: vLLM falls back to Triton attention (FlashInfer gated off for a sm75 bug);
  TensorRT-LLM and Dynamo do not list it; llama.cpp, LMDeploy and Ollama run well on it.

## 3. Technique x engine matrix

Key: **Y** = built in; **P** = partial, experimental or off by default; **via** = inherited from
the engine underneath; **-** = not found; **?** = not checked in our notes. Group C platforms
(Dynamo, Triton, Ray Serve, KServe) get their features from the engine they run; Dynamo has its
own column because it adds cross-replica techniques of its own.

| Technique (note) | vLLM | SGLang | TRT-LLM | LMDeploy | LightLLM | llama.cpp | Ollama | ORT GenAI | Dynamo |
|---|---|---|---|---|---|---|---|---|---|
| [Paged KV / PagedAttention](techniques/paged-attention.md) | Y (block 64) | Y (token pages, size 1) | Y (blocks) | Y (block 64) | Y (token-level) | P (token cells, no block table) | via | P (new Engine, CUDA/WebGPU) | via |
| [Continuous batching + chunked prefill](techniques/continuous-batching.md) | Y | Y | Y (in-flight batching) | Y (persistent batch) | Y | Y (fixed slots) | P (1 request per model by default) | P (Engine) | via |
| [Prefix caching](techniques/prefix-caching.md) | Y (hash chain) | Y (radix tree) | Y (radix of blocks, priorities) | P (off by default) | Y (radix, token) | P (per slot + RAM cache) | P | P (since 0.17) | Y (global index for routing) |
| [FlashAttention](techniques/flash-attention.md) | Y (sm80+) | Y (FA3/FA4) | Y (own fused FMHA) | Y (own kernels) | Y (FA3 on Hopper) | Y (own FA kernels, T4 path) | via | ? | via |
| [FlashInfer](techniques/flashinfer.md) | Y (gated to sm80+) | Y (default Ampere/Ada) | P (optional) | - | Y (dependency) | - | - | - | via |
| [CUDA / HIP graphs](techniques/cuda-graphs.md) | Y (full + piecewise) | Y | Y | Y (built at start-up) | Y (decode) | Y (patched in place) | via | Y | via |
| [Quantization (weights + KV)](techniques/quantization.md) | Y (GPTQ/AWQ/FP8; FP8 KV) | Y | Y (FP8/FP4) | Y (AWQ; online int8/int4 KV) | Y (int8/int4/FP8 KV) | Y (GGUF k-quants; q8_0/q4 KV) | via | Y (int4 `MatMulNBits`) | via |
| [Speculative decoding](techniques/speculative-decoding.md) | Y (n-gram, EAGLE-3, MTP...) | Y (EAGLE trees) | Y | P (PyTorch engine) | Y (MTP/EAGLE) | Y (draft, n-gram; works on CPU) | Y | Y | via |
| [Structured decoding](techniques/structured-decoding.md) | Y (XGrammar, llguidance) | Y (XGrammar default) | Y | P (`json_schema` only) | Y (XGrammar) | Y (GBNF) | Y (via llama-server) | Y (llguidance) | via |
| [Attention variants (GQA, SWA, MLA, hybrid)](techniques/attention-variants.md) | Y (all) | Y (all) | Y (most) | Y (most) | Y | Y (all) | via | P | via |
| [Tensor parallelism](techniques/tensor-parallelism.md) | Y | Y | Y | Y | Y | P (`row`; `tensor` experimental) | - (layer split only) | - | via |
| [Pipeline parallelism](techniques/pipeline-parallelism.md) | Y | Y | Y | - | ? | Y (layer split, helps prefill) | P (layer split) | - | via |
| [MoE inference](techniques/moe-inference.md) | Y | Y | Y | Y | Y | Y (+ CPU expert offload) | via | ? | via |
| [Expert parallelism](techniques/expert-parallelism.md) | Y | Y | Y (wide EP) | Y | Y (DeepEP) | - (offload instead) | - | - | Y (orchestrates wide EP) |
| [Disaggregated prefill/decode](techniques/disaggregated-prefill-decode.md) | P (KV connectors) | Y | Y | P | Y | - | - | - | Y (core feature, NIXL) |

**What ULIE plans for each** (from the technique notes and the plan): paged KV, continuous
batching and prefix caching in **M3**; quantized KV, CUDA graphs, attention variants (SWA), naive
MoE and own FlashAttention-style prefill in **M4**; HIP on MI300X in **M5**; speculative and
structured decoding, TP, PP, EP and P/D after v1.0 (PP/EP/P/D need more GPUs than the owner has).

## 4. Learning roadmap

The owner's order. Each step pairs one engine with the techniques it teaches best, then maps the
lessons to ULIE milestones ([plan](../../design-history/milestones.md)). Every exercise below is already
written out, with commands, in section 10 of the engine note.

### 4.1 vLLM: the reference design (start here)
| Item | Detail |
|---|---|
| What to learn | The one scheduler rule ("computed tokens catch up to known tokens" under one budget); recompute preemption, newest first; `BlockPool` with null block and LRU free list; hash-chain prefix cache; Model Runner V2 (state rows, GPU-side input prep, no sync); async scheduling; why the T4 falls back to Triton attention |
| Read first | [paged-attention](techniques/paged-attention.md), [continuous-batching](techniques/continuous-batching.md), [prefix-caching](techniques/prefix-caching.md), [cuda-graphs](techniques/cuda-graphs.md) |
| Hands-on | 1. Read the scheduler with a pencil (laptop, 90 min). 2. T4 baseline with `vllm bench serve` (Kaggle, 60 min). 3. Prefix cache on/off (30 min). 4. Force preemption, then CUDA graphs vs `--enforce-eager` (45 min). 5. CPU run on the laptop (45 min, may fail on AVX2) |
| ULIE milestones | **M1:** spike S3 ports the scheduler rule and block pool to C++ on CPU. **M2:** the T4 baseline and vLLM metric names (ADR-0019). **M3:** E3.1 paged KV pool, E3.2 scheduler, E3.4 prefix cache, E3.8 report vs vLLM. **M4:** E4.3 graphs (vLLM's full vs piecewise modes) |

### 4.2 SGLang: the other way to cache and schedule
| Item | Detail |
|---|---|
| What to learn | Radix tree with `lock_ref` counters and leaf-heap eviction; caching generated tokens on finish; prefill-or-decode steps vs vLLM's mixed step; optimistic admission and retraction; the overlap ("zero-overhead") loop with `FutureMap`; grammar objects (accept, rollback, mask) |
| Read first | [prefix-caching](techniques/prefix-caching.md), [continuous-batching](techniques/continuous-batching.md) (overlap part), [structured-decoding](techniques/structured-decoding.md), [flashinfer](techniques/flashinfer.md) |
| Hands-on | 1. Read the radix tree (laptop, 90 min). 2. Read the scheduler loops (60 min). 3. T4 baseline (Kaggle, 60 min). 4. Radix cache on/off (30 min). 5. Policy (`fcfs` vs `lpm`) and overlap on/off, then force retraction (45 min). 6. Structured output (20 min). Also read Mini-SGLang (~5k lines) |
| ULIE milestones | **M3:** E3.4 prefix cache (`PrefixIndex` interface, hash first) and E3.8 SGLang shared-prefix run (D20 Should). **M4 or v1.x:** radix index and overlap loop (E6.6 today; see proposals P4, P5). **v1.x:** E6.4 structured output with XGrammar |

### 4.3 llama.cpp: the C/C++ engine that runs everywhere
| Item | Detail |
|---|---|
| What to learn | ggml graph and backend vtables (`supports_op`); one CUDA source built for HIP (`vendors/hip.h`); run-time CPU ISA pick; GGUF and k-quant block layouts; token-cell KV with sequence bitsets (not paged); slot-based server; CUDA graphs patched in place; n-gram speculation; MoE expert offload to CPU |
| Read first | [quantization](techniques/quantization.md), [flash-attention](techniques/flash-attention.md), [attention-variants](techniques/attention-variants.md), [moe-inference](techniques/moe-inference.md), [speculative-decoding](techniques/speculative-decoding.md) |
| Hands-on | 1. CPU build and thread sweep (laptop, 30 min). 2. Make and inspect your own GGUF (45 min). 3. T4: offload, FlashAttention and KV quant (Kaggle, 60 min). 4. Server concurrency with `-np` (60 min). 5. Trace one forward pass (CPU, 30 min) |
| ULIE milestones | **M1:** E1.2 CPU backend and ops registry (vtable idea), CPU baseline (D20 Must). **M2:** E2.2 `gpu_*` portability header (S2). **M4:** E4.4 GGUF reader with ggml as oracle, E4.2 int8 KV, E4.3 graphs, E4.5 MoE, E4.8 AVX-512 variant. **M5:** E5.3 HIP on MI300X |

### 4.4 TensorRT-LLM: the NVIDIA ceiling
| Item | Detail |
|---|---|
| What to learn | Hot data structures in C++, control in Python; `GUARANTEED_NO_EVICT` vs `MAX_UTILIZATION` admission; generation-first scheduling with block-aligned chunks; radix block reuse with priorities (0-100) and host offload; per-batch-size decode graphs; FP8/FP4 and XQA kernels |
| Read first | [flash-attention](techniques/flash-attention.md), [cuda-graphs](techniques/cuda-graphs.md), [quantization](techniques/quantization.md), [speculative-decoding](techniques/speculative-decoding.md), [tensor-parallelism](techniques/tensor-parallelism.md) |
| Hands-on | 1. Code tour of the step loop (CPU, 20 min). 2. KV budget like `free_gpu_memory_fraction` (CPU, 15 min). 3. Tiny priority-LRU block cache (CPU, 1-2 h). 4. FlashInfer paged decode vs PyTorch reference (Kaggle T4, 1 h). 5. Ceiling run, overlap on/off (rented L4, ~2 h, ~$1-2) |
| ULIE milestones | **M3:** E3.2 no-evict mode and block-aligned chunks; S1 FlashInfer check. **M4:** E4.3 graphs per batch size; E4.2 FP8 KV on L4. **M5:** the one-off "NVIDIA ceiling" run (D20 Could, NFR-P16) |

### 4.5 LMDeploy: a C++ engine that cares about the T4
| Item | Detail |
|---|---|
| What to learn | TurboMind's engine thread + executor thread with reusable `BatchData` slots; "scheduler owns cache lifetime, modules own cache bytes"; reuse a block only when proven written; online per-head per-token int8/int4 KV; W4A16 with offline re-pack; per-arch (sm70/75/80) attention files |
| Read first | [quantization](techniques/quantization.md), [paged-attention](techniques/paged-attention.md), [flash-attention](techniques/flash-attention.md) |
| Hands-on | About 4 hours on a Kaggle T4: install and check; offline pipeline; server + OpenAI client; throughput FP16 vs int8 KV vs int4 KV; AWQ weights; then read `src/turbomind/engine/` on the laptop and write "what ULIE's `Scheduler::step()` does differently" |
| ULIE milestones | **M3:** E3.1/E3.2 engine-thread ownership and C++ block pool. **M4:** E4.2 int8 KV on sm75 (proof it pays), E4.6 INT4 AWQ, per-arch kernels in the ops registry. Optional extra T4 baseline (proposal P13) |

### 4.6 NVIDIA Dynamo: what sits above many engines
| Item | Detail |
|---|---|
| What to learn | xxh3 block hash chain with salt; KV events feeding a global radix index; router cost = uncached prefill blocks + active decode blocks; disaggregated P/D with NIXL descriptor lists; planner; the mocker (real scheduler, fake forward pass); why KVBM was removed |
| Read first | [disaggregated-prefill-decode](techniques/disaggregated-prefill-decode.md), [prefix-caching](techniques/prefix-caching.md) section 5.1 (routing), [expert-parallelism](techniques/expert-parallelism.md), [pipeline-parallelism](techniques/pipeline-parallelism.md) |
| Hands-on | 1. Read the router (laptop, 90 min). 2. Dynamo with the mocker on a Kaggle CPU notebook (45 min). 3. Watch KV-aware routing work (30 min). 4. Disaggregation on paper and in the mocker (45 min). 5. Optional real run on a rented Ampere/Ada GPU (~1 h) |
| ULIE milestones | **M1/M3:** the S3 fake runner grows into a `fake` timing backend (proposal P7). **M3:** E2.7/E3.x metrics a router needs. **M5:** E5.x worker mode. **v1.x:** KV events and the export/import hook (P8) |

### 4.7 The others: know what they are
| Engine | One line | One idea for ULIE |
|---|---|---|
| [LightLLM](engines/lightllm.md) | Pure-Python research engine with token-level KV | Peak-memory admission check cuts preemptions (P2) |
| [Ollama](engines/ollama.md) | Friendly Go wrapper over llama.cpp and MLX | Pick context from free memory; show where the model went (`ollama ps`) |
| [LM Studio](engines/lm-studio.md) | Closed desktop app over llama.cpp and MLX | `--estimate-only` memory plan before loading (`ulie plan`) |
| [llamafile](engines/llamafile.md) | One portable file per model (Cosmopolitan) | Run-time ISA dispatch; tinyBLAS as a CPU GEMM study; seccomp sandbox (P14) |
| [LocalAI](engines/localai.md) | OpenAI drop-in over 80+ backends | Show the worker's last stderr lines on start failure; study vllm.cpp |
| [ONNX Runtime GenAI](engines/onnxruntime-genai.md) | Microsoft's on-device runtime, ahead-of-time graphs | `logits_indices` in the flat batch; mutually exclusive sizing knobs |
| [Triton Inference Server](engines/triton-inference-server.md) | NVIDIA's multi-framework model server | Live vs ready; in-band SSE errors; queue vs compute time metrics |
| [Ray Serve](engines/ray-serve.md) | Python replicas and autoscaling on Ray | Export the load signal (waiting + running) for autoscalers |
| [KServe](engines/kserve.md) | Model serving on Kubernetes (CNCF) | `/mnt/models` convention; graceful drain; autoscaler-friendly gauges |

## 5. What this changes for ULIE (proposals only)

**Adopted 2026-11-26 (D22):** P4 (ADR-0017 amendment, FR-S21), P5 (ADR-0016 amendment, FR-K19),
P10 (ADR-0016 amendment, FR-K20). **The rest below is not decided.** Each row
names the evidence and the document it would touch, for the owner's review. Most rows *confirm*
what ADR-0016 and ADR-0017 already say; the notes found no reason to change the big choices
(own C++ engine, paged KV with hash chain, token-budget scheduler, CUDA first, HIP-portable).

### 5.1 Before M1 / M3 (cheap now, costly to retrofit)
| # | Proposal | Evidence | Would touch |
|---|---|---|---|
| P1 | Reserve block 0 as a **null block** for padding and dummy rows; free unhashed blocks first and sequence tails first | vLLM block pool ([vllm](engines/vllm.md) 4.4); LightLLM "hold" page ([lightllm](engines/lightllm.md) 9) | [ADR-0016](../../adr/0016-paged-kv-cache-and-prefix-index.md) |
| P2 | Optional **peak-memory admission check** as a `Policy` feature, after the base scheduler works; cap preemptions per step | LightLLM router (`chunked_prefill/impl.py`); vLLM has no equivalent ([lightllm](engines/lightllm.md) 4.2, 4.3) | [ADR-0017](../../adr/0017-token-budget-step-scheduler.md) |
| P3 | Turn the **long-prefill cap off when only one request** runs; make prefill chunks a **multiple of the block size** | vLLM scheduler ([vllm](engines/vllm.md) 9); TRT-LLM chunk rule ([tensorrt-llm](engines/tensorrt-llm.md) 9) | ADR-0017 |
| P4 | Plan the **overlap (async) scheduler** as a named milestone item, not "defer until profiled". Design `StepPlan` / `Executor::submit()` + `finish()` now so step n+1 can be planned while step n runs; adopt "freeing is logical at once, physical reuse is not" | Async scheduling is **on by default** in vLLM (depth 2); SGLang overlap loop; TRT-LLM overlap scheduler; LMDeploy `BatchData` slots; PP needs the same submit/finish split ([pipeline-parallelism](techniques/pipeline-parallelism.md) 9) | ADR-0017; [milestones](../../design-history/milestones.md) (move from E6.6 to M4?) |
| P5 | Make **copy-on-write** explicit: only a block with `ref_count == 1` may be written; add an `n > 1` sampling case to the S3 invariant tests. E3.9 already plans `n > 1` prompt sharing | PagedAttention paper: sharing saves 6.1-9.8% (parallel sampling) and 37.6-55.2% (beam search); pitfall row in [paged-attention](techniques/paged-attention.md) 7-8 | ADR-0016; S3 spike; E3.9 |
| P6 | Add a **`fake` timing backend** (real scheduler and block pool, forward pass sleeps by a cost model) for CPU-only scheduler and load tests in CI | Dynamo mocker ([nvidia-dynamo](engines/nvidia-dynamo.md) 4.7); S3 already uses a fake runner | [ADR-0021](../../adr/0021-testing-and-benchmarking-approach.md), [ADR-0005](../../adr/0005-backend-abstraction.md) |
| P7 | Fix a wording slip: ADR-0016's "FlashAttention needs 256-token pages" is true for **upstream FA2 only**; vLLM's FA build takes multiples of 16 | [flash-attention](techniques/flash-attention.md) 5 | ADR-0016 (text only) |
| P8 | Treat FlashInfer on sm75 as **higher risk**: vLLM gates it off on the T4 for a shared-memory bug. Gate by compute capability like vLLM, whatever S1 shows | [vllm](engines/vllm.md) 4.6; [flashinfer](techniques/flashinfer.md) 5 | [ADR-0004](../../adr/0004-kernel-strategy-split-hybrid.md), [risks](../../risks.md) RK-25, spike S1 |
| P9 | Protect **pipeline-parallel seams** now: `LayerRange` in model build, same block ids on every stage, `send`/`recv` on `Communicator` | [pipeline-parallelism](techniques/pipeline-parallelism.md) 9 | [ADR-0009](../../adr/0009-model-architecture-registry-and-scope.md), ADR-0017, E3.7 |

### 5.2 M3-M5 (fits existing epics)
| # | Proposal | Evidence | Would touch |
|---|---|---|---|
| P10 | Make the **radix-tree `PrefixIndex`** a named, measured milestone item (hash chain stays the v1 default). Also: insert generated tokens on finish; `lock_ref` evictable/protected counters; pluggable `EvictionPolicy` | SGLang, TRT-LLM, LightLLM and Dynamo all use trees; vLLM v0.34.0 shows a hash chain can also do cache-aware admission ([prefix-caching](techniques/prefix-caching.md) 5) | ADR-0016; milestones (E6.6 to M4?) |
| P11 | Router- and autoscaler-friendly gauges: waiting, running, KV use %, queued tokens, paused/preempted requests; queue-time vs compute-time split | Ray Serve, KServe/KEDA, Triton, LightLLM, Dynamo `load_metrics` | [ADR-0019](../../adr/0019-observability-metrics-and-profiling-markers.md) |
| P12 | A new ADR (next free number) **"Decode GPU graphs per batch-size bucket"** when E4.3 starts: decode only, capture at start-up only (LMDeploy), patch pointers instead of re-capture (llama.cpp), one memory pool for all shapes (SGLang) | [cuda-graphs](techniques/cuda-graphs.md) 5, 9.4 | New ADR; E4.3 |
| P13 | Benchmark set: add **LMDeploy** as a Could "quantized on T4" baseline; **vllm.cpp** (C++ vLLM V1 port) as a Could once out of alpha; ORT GenAI as an optional CPU single-stream point; Ollama only as a UX baseline | [lmdeploy](engines/lmdeploy.md) 9, [localai](engines/localai.md) 9, [onnxruntime-genai](engines/onnxruntime-genai.md) 9, [ollama](engines/ollama.md) 9 | [D20](../../decisions.md), ADR-0021 |
| P14 | Post-bind **seccomp sandbox** as a v1.x Could (careful: CUDA drivers need ioctl/mmap) | llamafile ([llamafile](engines/llamafile.md) 9) | [ADR-0020](../../adr/0020-security-model.md) |
| P15 | On worker start failure, report its **last stderr lines** | LocalAI `grpcStartupError` | [ADR-0012](../../adr/0012-staged-process-model.md) |
| P16 | Config: two KV sizing knobs (`num_blocks` xor memory fraction) are an error if both are set; optional named profiles (`t4-small`, `cpu-dev`) | ORT GenAI, TRT-LLM, KServe presets | [ADR-0013](../../adr/0013-configuration-flags-env-yaml.md) |
| P17 | Add `logits_indices` to the flat varlen batch so only the last token of each prompt chunk computes logits | ORT GenAI Engine ([onnxruntime-genai](engines/onnxruntime-genai.md) 4.4) | ADR-0016, architecture 4.3 |
| P18 | API: put ULIE-only request fields in one vendor object (like Dynamo's `nvext`); publish an OpenAPI file; define an in-band SSE error event | Dynamo, Triton | [ADR-0011](../../adr/0011-openai-compatible-http-api.md) |

### 5.3 After v1.0
| # | Proposal | Evidence | Would touch |
|---|---|---|---|
| P19 | Optional **KV event stream** (block stored/removed, monotonic ids, replay) and an async descriptor-list KV export/import hook, so Dynamo, llm-d or Ray can route to ULIE | Dynamo, KServe/llm-d, Ray `KVAwareRouter` | ADR-0016, ADR-0019 |
| P20 | Write an **"MoE expert placement and offload" ADR** before CPU expert offload (llama.cpp `--cpu-moe` style), because it changes the memory planner | [moe-inference](techniques/moe-inference.md) 9 | New ADR; E4.5 follow-up |
| P21 | Keep the PRD's refusal of FP8 KV on the T4 (int8 gives the same 2x with real support), but say why in the compatibility table | [quantization](techniques/quantization.md) 9 | PRD compatibility table (text only) |

**Not proposed** (notes agree with current decisions): Python anywhere at run time; ZMQ/gRPC
between front and engine; runtime plug-ins; multi-model servers; Kubernetes operators; a separate
KV tier manager (Dynamo removed KVBM); P/D, EP and PP before v1.

## 6. Index of all notes

Each note has the same shape: plain-English summary, facts, architecture or mechanism, how
engines do it, what ULIE should take, hands-on exercises, quiz, sources. Engine notes build on
the earlier teardowns in [../engines/](../engines/).

### Engines (15)
| Note | Group | One line |
|---|---|---|
| [engines/vllm.md](engines/vllm.md) | A | Source-level deep dive at commit b7186d1: scheduler, block pool, MRV2, async scheduling |
| [engines/sglang.md](engines/sglang.md) | A | Radix cache, scheduler loops, overlap, retraction, structured output |
| [engines/tensorrt-llm.md](engines/tensorrt-llm.md) | A | NVIDIA's engine: in-flight batching, KV reuse with priorities, graphs, quant |
| [engines/lmdeploy.md](engines/lmdeploy.md) | A | TurboMind C++ engine, persistent batch, int8/int4 KV, AWQ, per-arch kernels |
| [engines/lightllm.md](engines/lightllm.md) | A | TokenAttention, peak-memory router, pause-not-crash preemption |
| [engines/llama-cpp.md](engines/llama-cpp.md) | B | ggml backends, GGUF, CPU/GPU kernels, slot server |
| [engines/ollama.md](engines/ollama.md) | B | Go wrapper over llama.cpp/MLX: scheduler, memory fit, registry |
| [engines/lm-studio.md](engines/lm-studio.md) | B | Closed desktop app; open CLI/SDK; memory estimator |
| [engines/llamafile.md](engines/llamafile.md) | B | Cosmopolitan single file, tinyBLAS, ISA dispatch, sandbox |
| [engines/localai.md](engines/localai.md) | B | OpenAI drop-in over 80+ backend processes; vllm.cpp |
| [engines/onnxruntime-genai.md](engines/onnxruntime-genai.md) | B | ONNX model builder, int4 MatMulNBits, new paged Engine |
| [engines/nvidia-dynamo.md](engines/nvidia-dynamo.md) | C | KV-aware router, P/D with NIXL, planner, mocker |
| [engines/triton-inference-server.md](engines/triton-inference-server.md) | C | Multi-framework server, dynamic batching, LLM backends |
| [engines/ray-serve.md](engines/ray-serve.md) | C | Replicas, autoscaling, Serve LLM, prefix-aware routing |
| [engines/kserve.md](engines/kserve.md) | C | Kubernetes CRDs, LLMInferenceService with llm-d, scale to zero |

### Techniques (15)
| Note | Area | ULIE milestone |
|---|---|---|
| [techniques/paged-attention.md](techniques/paged-attention.md) | KV memory: blocks, block tables, ref counts, copy-on-write | M3 (E3.1, E3.3) |
| [techniques/continuous-batching.md](techniques/continuous-batching.md) | Scheduling: iteration-level batching, chunked prefill, preemption | M3 (E3.2) |
| [techniques/prefix-caching.md](techniques/prefix-caching.md) | KV reuse: hash chain vs radix tree, cache-aware routing | M3 (E3.4) |
| [techniques/flash-attention.md](techniques/flash-attention.md) | Kernels: FlashAttention 1-4, split-KV decode | M3 (E3.3), M4 (E4.7) |
| [techniques/flashinfer.md](techniques/flashinfer.md) | Kernel library: paged decode/prefill, use from C++ | Spike S1, M3 (E3.3) |
| [techniques/cuda-graphs.md](techniques/cuda-graphs.md) | Launch overhead: CUDA and HIP graphs | M4 (E4.3) |
| [techniques/quantization.md](techniques/quantization.md) | INT8/INT4/FP8/FP4, GPTQ, AWQ, GGUF, KV quant | M4 (E4.2, E4.4, E4.6) |
| [techniques/attention-variants.md](techniques/attention-variants.md) | MHA, MQA, GQA, MLA, sliding window, linear/hybrid | M1 (GQA), M4 (E4.5), v1.x (E6.1) |
| [techniques/moe-inference.md](techniques/moe-inference.md) | MoE routing, grouped GEMM, expert offload | M4 (E4.5), later |
| [techniques/speculative-decoding.md](techniques/speculative-decoding.md) | Draft/verify: n-gram, draft model, EAGLE, MTP | After v1.0 |
| [techniques/structured-decoding.md](techniques/structured-decoding.md) | Grammar-constrained output: XGrammar, llguidance, GBNF | After v1.0 (E6.4) |
| [techniques/tensor-parallelism.md](techniques/tensor-parallelism.md) | Split each layer across GPUs; all-reduce | Seams M3 (E3.7); TP=2 after v1.0 |
| [techniques/pipeline-parallelism.md](techniques/pipeline-parallelism.md) | Split layers into stages; micro-batches | Seams now; after v1.0 |
| [techniques/expert-parallelism.md](techniques/expert-parallelism.md) | Spread MoE experts over GPUs; all-to-all | Not on this budget |
| [techniques/disaggregated-prefill-decode.md](techniques/disaggregated-prefill-decode.md) | Separate prefill and decode workers; KV transfer | Hook only in v1 |
