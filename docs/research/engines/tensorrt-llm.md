# Engine teardown: TensorRT-LLM

**Status:** ✅ researched 2026-11-24 (draft, awaiting owner review) · **Study:** Kernel optimization, quantization, GPU execution, KV cache, parallelism · **Reference for:** NVIDIA-specific performance engineering · **Settles (evidence for):** R1, R2, R4
Deeper source read: [../landscape/engines/tensorrt-llm.md](../landscape/engines/tensorrt-llm.md).

Scope as given: [brief.md, section 3](../brief.md). Nothing was run by hand for this note (no GPU in this session); see "Hands-on" for the plan.

## Plain-English summary
- **TensorRT-LLM is no longer a "TensorRT" engine.** Release 1.3.0 (20 Nov 2026) removed the TensorRT engine-build path completely. "PyTorch is the only backend." TensorRT is not even a dependency any more. The name is history.
- **NVIDIA moved its own engine from a C++ runtime to Python orchestration.** The C++ `Executor` API, the batch manager API and the `cpp_only` build were removed in 1.3.0. The loop, scheduler logic and server are Python. The heavy parts (kernels, KV cache manager, schedulers) are C++/CUDA, called from Python through bindings. NVIDIA's stated reason: "usability" and "developer efficiency". This matters for **R1**: D6 cited TensorRT-LLM as a C++-core example; that is no longer true.
- **Its speed comes from kernels, and there are hundreds of them.** Many are written for one model, one GPU generation and even one tensor-parallel size (for example `minimaxM3Sm107Tp8`). Even NVIDIA reuses outside kernels: FlashInfer (now required for sampling), Marlin, DeepGEMM, FlashMLA, DeepEP, CUTLASS. A solo developer cannot compete with this. That matters for **R2**.
- **NVIDIA only, Linux only, Ampere and newer.** No AMD, no Intel, no CPU path. Windows was deprecated in 0.18. The free T4 (Turing) is not supported. So it shows what peak NVIDIA performance costs: total lock-in. That matters for **R4**.
- **Its runtime design is very worth copying:** a paged KV cache with a radix tree for prefix reuse, priority-based eviction and host offload; a capacity scheduler with a "never evict" mode; generation-first in-flight batching with a token budget; an overlap scheduler; and an attention-backend interface with a slow reference backend next to fast ones.
- **Recommendations:** R1: hybrid, but "C++ core library + Python on top", with a native C++ server kept possible (medium). R2: own kernels for learning and the T4, reused fast kernels behind one interface, exactly the TensorRT-LLM attention-backend pattern (medium-high). R4: CUDA first, kept HIP-portable; never let NVIDIA-only fast paths leak into the core (medium-high).
- **For benchmarks:** TensorRT-LLM is a "ceiling" reference on a rented Ada/Ampere GPU (L4 ~$0.44/h), not something to run on Kaggle/Colab.

## Questions
1. What is TensorRT-LLM today (late 2026): backends, languages, licence, release cadence?
2. How does a request flow through it (server → executor → scheduler → KV cache → model → sampler)?
3. How does it get its speed: kernels, quantization, CUDA graphs, overlap scheduling, parallelism?
4. How are in-flight batching and the KV cache designed, and what can a small engine copy?
5. What hardware, OS and precisions does it support, and what does "NVIDIA only" cost?
6. What do these facts say about **R1** (all C++ vs hybrid), **R2** (own kernels vs reuse) and **R4** (NVIDIA+AMD at start vs CUDA first)?
7. Which pieces can tinyserve reuse, which should it only copy as ideas, and which should it build?

## Sources
Primary sources only, all checked 2026-11-24.

| # | Source | Used for |
|---|---|---|
| S1 | [GitHub repo NVIDIA/TensorRT-LLM](https://github.com/NVIDIA/TensorRT-LLM) | Licence badge, stars, layout |
| S2 | [Release v1.3.0 notes](https://github.com/NVIDIA/TensorRT-LLM/releases/tag/v1.3.0) and [releases list](https://github.com/NVIDIA/TensorRT-LLM/releases) | Breaking changes, versions, dates |
| S3 | [TensorRT backend removal guide](https://github.com/NVIDIA/TensorRT-LLM/blob/main/docs/source/legacy/tensorrt-backend-removal.md) | What was removed and replaced |
| S4 | [Architecture overview (docs, updated 16 Nov 2026, commit ab2dfeb)](https://nvidia.github.io/TensorRT-LLM/developer-guide/overview.html) | Request flow, PyExecutor |
| S5 | [PyTorch backend arch overview (1.3.0rc29, updated 26 Sep 2026)](https://nvidia.github.io/TensorRT-LLM/1.3.0rc29/torch/arch_overview.html) and [0.20.0 PyTorch backend page](https://nvidia.github.io/TensorRT-LLM/0.20.0/torch.html) | C++ bindings under Python interfaces; motive |
| S6 | Source: [`_torch/pyexecutor`](https://github.com/NVIDIA/TensorRT-LLM/tree/main/tensorrt_llm/_torch/pyexecutor), [`scheduler/scheduler.py`](https://github.com/NVIDIA/TensorRT-LLM/blob/main/tensorrt_llm/_torch/pyexecutor/scheduler/scheduler.py), [`cpp/tensorrt_llm`](https://github.com/NVIDIA/TensorRT-LLM/tree/main/cpp/tensorrt_llm), [`cpp/tensorrt_llm/kernels`](https://github.com/NVIDIA/TensorRT-LLM/tree/main/cpp/tensorrt_llm/kernels) | Language split, kernel list |
| S7 | [KV cache system (1.3.0)](https://nvidia.github.io/TensorRT-LLM/1.3.0/features/kvcache.html) | Blocks, reuse, eviction, offload, V2 |
| S8 | [Attention (1.3.0)](https://nvidia.github.io/TensorRT-LLM/1.3.0/features/attention.html) | Attention backends and interface |
| S9 | [Paged attention, IFB and scheduling (1.3.0rc29)](https://nvidia.github.io/TensorRT-LLM/1.3.0rc29/features/paged-attention-ifb-scheduler.html) | In-flight batching, token budget, chunked prefill |
| S10 | [Overlap scheduler (1.3.0)](https://nvidia.github.io/TensorRT-LLM/1.3.0/features/overlap-scheduler.html) | CPU/GPU overlap |
| S11 | [Torch compile and piecewise CUDA graph (1.3.0)](https://nvidia.github.io/TensorRT-LLM/1.3.0/features/torch_compile_and_piecewise_cuda_graph.html) | CUDA graphs, fusion passes |
| S12 | [Quantization (1.3.0)](https://nvidia.github.io/TensorRT-LLM/1.3.0/features/quantization.html) | Quant methods per GPU |
| S13 | [Parallelism (1.3.0)](https://nvidia.github.io/TensorRT-LLM/1.3.0/features/parallel-strategy.html) | TP/PP/EP/DP-attention/CP |
| S14 | [Supported hardware (1.3.0)](https://nvidia.github.io/TensorRT-LLM/1.3.0/supported-hardware.html), [support matrix (1.3.0rc20, updated 27 Jun 2026)](https://nvidia.github.io/TensorRT-LLM/1.3.0rc20/legacy/reference/support-matrix.html), [installation guide (1.3.0)](https://nvidia.github.io/TensorRT-LLM/1.3.0/installation/installation-guide.html) | GPUs, OS, precisions |
| S15 | [Supported models (1.3.0)](https://nvidia.github.io/TensorRT-LLM/1.3.0/models/supported-models.html) | Model coverage |
| S16 | [trtllm-serve (1.3.0)](https://nvidia.github.io/TensorRT-LLM/1.3.0/commands/trtllm-serve/trtllm-serve.html) | OpenAI server |
| S17 | [Release notes 0.17-0.21](https://nvidia.github.io/TensorRT-LLM/0.21.0/release-notes.html), [1.0.0 release notes](https://nvidia.github.io/TensorRT-LLM/1.0.0/release-notes.html) | History: Windows deprecation, open-sourcing, PyTorch default |
| S18 | [LICENSE file](https://raw.githubusercontent.com/NVIDIA/TensorRT-LLM/main/LICENSE); [PyPI tensorrt-llm JSON](https://pypi.org/pypi/tensorrt-llm/json) | Licence, deps, release dates |
| S19 | [Performance overview (1.3.0)](https://nvidia.github.io/TensorRT-LLM/1.3.0/developer-guide/perf-overview.html) | NVIDIA's published numbers |
| S20 | [FlashInfer on PyPI](https://pypi.org/project/flashinfer-python/) / [repo](https://github.com/flashinfer-ai/flashinfer); [tokenspeed-trtllm-kernel on PyPI](https://pypi.org/project/tokenspeed-trtllm-kernel/) | Reusing TRT-LLM kernels outside TRT-LLM |
| S21 | [RunPod pricing](https://www.runpod.io/pricing) | Rental cost for a hands-on run |

## Findings

### F1. Facts (checked 2026-11-24)
| Item | Value | Source |
|---|---|---|
| Latest stable | **1.3.0**, PyPI upload 2026-11-20 | [S2], [S18] |
| Latest pre-release | 1.4.0rc4 (18 Nov); the repo badge already shows 1.4.0rc5 | [S2], [S1] |
| Cadence | 1.0.0 2025-09-24, 1.1.0 2025-12-19, 1.2.0 2026-03-12, 1.2.1 2026-04-20, 1.3.0 2026-11-20 (from PyPI); many rc builds between | [S18] |
| Repo licence | Apache-2.0 for NVIDIA's code; the LICENSE file also bundles MIT, BSD-3 (CUTLASS, flash-attention) and the **LTX-2 Community License** (only for `_torch/visual_gen/models/ltx2/`; revenue limit of $10M, use restrictions). This mix is why GitHub's API reports "NOASSERTION" | [S18] |
| Wheel licence | PyPI metadata says "NVIDIA Software License Agreement, Apache License 2.0, and others" | [S18] |
| Not all source | `cpp/tensorrt_llm/kernels/internal_cutlass_kernels/x86_64-linux-gnu/` holds a prebuilt `tensorrt_llm_internal_cutlass_kernels_static.tar.xz`. Contents and licence of that archive: **unverified** | [S6] |
| Popularity | ~15.1k stars, ~3.0k forks | [S1] |
| Python | 3.10 and 3.12 | [S2] |
| Toolchain | CUDA Toolkit 13.4.1, PyTorch 2.14.0, base container `nvcr.io/nvidia/pytorch:26.09-py3` | [S2] |
| OS | Linux x86_64 or aarch64 only ("Tested on Ubuntu 24.04"). Windows "deprecated as of v0.18.0" | [S14], [S17] |
| Container | `nvcr.io/nvidia/tensorrt-llm/release:1.3.0` | [S14] |
| Python deps of the wheel | About 60, including `torch`, `flashinfer-python==0.6.18`, `xgrammar`, `llguidance`, `fastapi`, `uvicorn`, `transformers==5.5.4`, `nvidia-nccl-cu13`, `mpi4py`, `pyzmq`, `prometheus_client` | [S18] |
| Language split | GitHub's language bar did not render; split **unverified**. Structure: C++/CUDA under `cpp/` (kernels, batch_manager, runtime, executor, nanobind, thop, deep_gemm, deep_ep, flash_mla, nccl_extensions); Python under `tensorrt_llm/` | [S6] |

### F2. History: from "engine compiler" to "PyTorch runtime with fast kernels"
| Version (date) | Change | Source |
|---|---|---|
| 0.x (2023-24) | Model written in a TensorRT graph DSL, compiled by `trtllm-build` into an engine locked to one GPU type and TensorRT version; run by a C++ runtime (batch manager, later the `Executor` API) | [S3], [S17] |
| 0.12 | C++ batch manager API deprecated in favour of the C++ `Executor` API | [S17] |
| 0.17 (2025-01) | PyTorch workflow added as **experimental**, "to enhance the usability of the system and improve developer efficiency" | [S17], [S5] |
| 0.18 (2025-04) | Windows deprecated | [S17] |
| 0.19 / 0.20 | C++ runtime open-sourced; XQA kernels open-sourced | [S17] |
| 1.0.0 (2025-09) | "Promote PyTorch to be the default LLM backend"; LLM API stable | [S17] |
| 1.3.0 (2026-11) | TensorRT backend removed; `trtllm-build` removed; **legacy C++ Executor and runtime APIs removed, `cpp_only` build option removed**; TensorRT, ModelOpt and ONNX no longer dependencies; `TorchSampler` (which requires FlashInfer) is the only sampler; AutoDeploy removed | [S2], [S3] |

Model coverage tracks this: the PyTorch backend listed 27 architecture rows in mid-2026 [S14] and **46** in the 1.3.0 docs [S15]. Encoder-decoder (T5, BART, Whisper) and hybrid Mamba (Nemotron-H, Qwen3-Next) moved over too [S15]. In other words, once models were written in plain PyTorch, coverage grew fast.

### F3. Architecture: how a request flows (PyTorch backend, 1.3.0)
```
trtllm-serve (FastAPI, OpenAI API)  or  LLM() Python API
   │  tokenize / detokenize in the LLM API process
   ▼
PyExecutor worker process, one per GPU rank (MPI or Ray to launch)     <- Python loop
   loop: fetch requests → _schedule → prepare KV resources → _forward_step → _sample_async → _process_previous_batch
   │            │                      │                         │                │
   │   Scheduler (Python interface,    KVCacheManager            ModelEngine      TorchSampler
   │   C++ CapacityScheduler and       (Python interface,        (PyTorch model,  (FlashInfer
   │   MicroBatchScheduler via         C++ "V1" manager or       CUDA graphs,     sampling)
   │   nanobind; Python mirrors exist) V2 with cpp/python        torch.compile,
   │                                   backends)                 custom C++ ops)
   ▼
CUDA kernels: own (cpp/tensorrt_llm/kernels), CUTLASS, DeepGEMM, FlashMLA, Marlin, FlashInfer; NCCL / DeepEP for comms
```
Evidence:
- The LLM API "orchestrates the creation of a dedicated `PyExecutor(Worker)` process on each rank"; PyExecutor runs "a continuous background loop" [S4].
- "Both CapacityScheduler and MicroBatchScheduler currently use C++ bindings. However, since the interfaces are implemented in Python, customization is possible." Same for the KVCacheManager [S5].
- Source confirms: `scheduler.py` imports `tensorrt_llm.bindings.internal` and wraps `CapacityScheduler` / `MicroBatchScheduler`; it also has `PyMicroBatchScheduler`, a pure-Python mirror of the C++ one [S6].
- KV cache manager V2 has a `cpp` backend (default) and a `python` backend (`TLLM_KV_CACHE_MANAGER_V2_BACKEND=python`) [S7].
- Reliability helpers live in the executor folder: `hang_detector.py`, `hang_diagnostics.py`, `error_classification.py`, `gpu_keepalive.py` [S6]. (What they do in detail: not read, **unverified**.)

**Pattern:** keep the *data structures that run every step* (block allocator, radix tree, schedulers) and the *kernels* in C++/CUDA. Keep the *control flow, model definitions, server and config* in Python. Hide the Python overhead with an overlap scheduler and CUDA graphs (F6).

### F4. In-flight batching and scheduling
- Iteration-level batching: prefill ("context") and decode ("generation") sequences run in the same step. Inputs are **packed** (no padding). Context sequences come first in the batch tensor [S9].
- **Generation first:** "TRT-LLM prioritizes scheduling requests in generation phase first" [S9]. Running requests are never starved by new ones.
- Two limits per step: `max_batch_size` (requests) and `max_num_tokens` (default 8192 tokens after padding removal) [S9].
- **Capacity scheduler policies** (source): `GuaranteedNoEvictPolicy` (default; reserves KV for a request's whole output, so it is never paused), `MaxUtilizationPolicy` (packs more, may pause), `MaxRequestsPolicy` [S6]. Then a micro-batch scheduler picks the step's batch under the token budget.
- **Chunked prefill:** long prompts are split over several steps; every chunk except the last must be a multiple of the KV block size [S9].
- **Overlap scheduler** (on by default): the GPU starts step n+1 before the CPU has finished post-processing step n. Cost: "one extra decoding step", in return for "significantly" higher throughput [S10].
- Newer files hint at more: `gen_preemption.py`, `prefix_wait_planner.py`, `waiting_queue.py`, `scheduler_v2.py` [S6] (contents not read).

### F5. KV cache
| Feature | How TensorRT-LLM does it [S7] | Copy for tinyserve? |
|---|---|---|
| Layout | Pool of fixed-size blocks; tokens per block a power of two; several layers packed into one block | Yes (blocks); layer-packing optional |
| GQA/MQA | Blocks sized by KV-head groups, not query heads | Yes (falls out of the formula in domain 5) |
| Pools | One pool per (attention window, head count); split by a static fraction, which NVIDIA itself calls "not optimal" | Learn from the admitted weakness |
| Prefix reuse | Filled blocks go into a **radix search tree**; on by default; partial-block reuse; keys use a 256-bit cryptographic hash; `cache_salt` isolates tenants | Yes; salting is a cheap security win (domain 13) |
| Eviction | **Prioritised LRU**: priority 0-100 (default 35), LRU within a priority; only leaf blocks can be evicted; per-token-range retention policies | Plain LRU first; priorities later |
| Offload | Evicted blocks copied to host memory (`host_cache_size`, default 0 = off) and copied back on reuse | Later phase |
| Sizing | `free_gpu_memory_fraction` default 0.9, or `max_tokens`, whichever is smaller | Yes, same knobs |
| KV dtype | FP8 (and INT8) KV with a per-tensor scale, dequantised inside the attention kernel [S8]; NVFP4 KV on Blackwell [S12] | INT8/FP8 KV later |
| Sliding window | Per-layer window list; blocks leaving the window are freed | Needed for Gemma/Mistral-style models |
| Hybrid models | Manager V2 also sizes Mamba state pools; needs a "recurrent-state snapshot policy" for reuse | Note for domain 2 |

### F6. Where the speed comes from
1. **Kernels.** `cpp/tensorrt_llm/kernels` has about 38 sub-folders [S6]: context FMHA, masked MHA for decode, XQA (decode attention for MQA/GQA), `trtllmGenKernels`, CUTLASS GEMMs, MoE, Marlin, FlashMLA, fused RMSNorm+quant, fused sampling, LoRA, Mamba scan, speculative decoding, custom all-reduce, and many **model-, GPU- and TP-specific** folders (`llama4MinLatencyKernels`, `dsv3MinLatencyKernels`, `minimaxM3Sm107Tp2/Tp4/Tp8`). This is hand-tuning at a scale only a vendor team can maintain.
2. **Reused outside kernels.** FlashInfer is a hard dependency (sampling, one attention backend) [S2], [S18]; Marlin (NVFP4 on Hopper/Ada, MoE backend) [S2]; DeepGEMM, DeepEP and FlashMLA folders are in `cpp/` [S6]; CUTLASS and flash-attention are listed in the LICENSE [S18].
3. **Attention backends behind one interface** [S8]: `TrtllmAttention` (default, "recommended choice for production"), `FlashInferAttention`, and `VanillaAttention` ("a reference implementation... not recommended for production"). A backend implements an `AttentionBackend` class (created per layer, `forward(q, k, v, metadata)`) and an `AttentionMetadata` class (batch and KV block data, filled once per step in `prepare`). Metadata tensors must not be reallocated after warm-up, so CUDA graphs keep working.
4. **CUDA graphs and torch.compile** [S11]: a graph per batch size for pure decode steps; a "piecewise" graph for prefill/mixed steps, where attention runs eagerly and the rest replays. torch.compile does light fusion, including "AllReduce + Residual + RMSNorm" (optionally with FP8/FP4 quant). No speed-up numbers are given.
5. **Overlap scheduler** (F4).
6. **Quantization** (F7) and **parallelism** (F8).

NVIDIA's own reference numbers (offline max throughput, `trtllm-bench`, synthetic data, "should not be considered as the peak") [S19]: Llama 3.3 70B FP8 on H200 TP2, 1000/1000 tokens: **2,587 output tokens/s/GPU**; Qwen3-30B-A3B FP4 on one B200: **26,971 tokens/s/GPU**. These are datacenter GPUs we will not rent for routine work.

### F7. Quantization support (1.3.0) [S12]
| GPU | FP8 per-tensor | FP8 block | NVFP4 / MXFP4 | FP8 KV | W4A16 AWQ/GPTQ | W4A8 AWQ/GPTQ |
|---|---|---|---|---|---|---|
| Blackwell sm100/103 | Yes | Yes | Yes | Yes | Yes | Yes |
| Blackwell sm120 | Yes | – | Yes | Yes | – | – |
| Hopper | Yes | Yes | – (W4A16 NVFP4 via Marlin) | Yes | Yes | Yes |
| Ada (L4, L40, 4090) | Yes | – | – (W4A16 NVFP4 via Marlin) | Yes | Yes | Yes |
| Ampere (A100, A10) | – | – | – | Yes | Yes | – |
| Turing (T4) | not listed | | | | | |

- Checkpoints come pre-quantized from NVIDIA Model Optimizer (ModelOpt), e.g. `nvidia/Llama-3.1-8B-Instruct-FP8`, or are quantized offline with ModelOpt [S12].
- INT8 SmoothQuant and weight-only INT8/INT4 are not on the current quantization page; they were part of the old TensorRT path. Whether they still work on the PyTorch path: **unverified**.
- Lesson: support is a **(method × GPU generation)** matrix, and even NVIDIA leaves many cells empty. This matches domain 7.

### F8. Parallelism [S13]
TP, PP, DP-attention (attention weights replicated, KV split by request), EP, hybrid ETP, Wide-EP (expert replication and load balancing, tuned for GB200 multi-node NVLink) and CP. Rule: `moe_tensor_parallel_size × moe_expert_parallel_size = tensor_parallel_size`. Configured by YAML or `trtllm-serve --tp_size/--pp_size/--ep_size/--cp_size`; multi-node through Slurm `srun --mpi=pmix` + `trtllm-llmapi-launch` [S16]. Comms: NCCL (wheel dep), custom all-reduce kernels, DeepEP, user buffers [S6], [S11], [S18]. Domain 8 covers this in depth.

### F9. Serving layer [S16]
`trtllm-serve` (FastAPI per the `--middleware` flag) exposes `/v1/completions`, `/v1/chat/completions`, `/v1/responses`, `/v1/models`, `/health`, `/metrics` (beta; each stat returned to only one caller), `/version`. Config by YAML, CLI flags win over YAML since 1.3.0 [S2]. No documented readiness probe or graceful shutdown on that page. Structured output through xgrammar / llguidance (wheel deps) [S18].

### F10. What it does well / its limits
| Does well | Limits |
|---|---|
| Top NVIDIA throughput, especially FP8/FP4 on Hopper/Blackwell [S19] | NVIDIA only; no AMD, Intel or CPU path at all |
| Very complete KV cache (radix reuse, priorities, offload, salting) [S7] | Linux only; Windows deprecated [S14], [S17] |
| Clean seams: attention backends, MoE backends, scheduler policies [S6], [S8] | Ampere+ only; the free T4 is outside the matrix [S14] |
| Fast model coverage now that models are plain PyTorch (46 archs) [S15] | Very heavy: ~60 Python deps, pinned torch/transformers/FlashInfer versions [S18] |
| OpenAI server, metrics, disaggregated serving built in [S16] | Big breaking changes between minor releases (1.3.0 list is long) [S2] |
| Honest about limits in docs (static pool split "not optimal") [S7] | Some code ships as a prebuilt static archive [S6]; mixed licences incl. LTX-2 [S18] |

### F11. Reusing TensorRT-LLM pieces outside TensorRT-LLM
- **FlashInfer** lists TensorRT-LLM among its kernel backends and claims "Support for SM75 (Turing) and later" (Apache-2.0, latest 0.7.5.post1) [S20]. This is the most realistic way to get TRT-LLM-class kernels, and it runs on the T4. Which FlashInfer kernels run on SM75 exactly: **unverified** per kernel.
- **tokenspeed-trtllm-kernel** on PyPI: "Standalone TensorRT-LLM CUDA kernels as PyTorch custom ops", Apache-2.0, version 1.3.0.post20260924 [S20]. Publisher, kernel list and GPU coverage: **unverified**. Treat as a curiosity, not a dependency.
- Copying source files from `cpp/tensorrt_llm/kernels` is allowed by Apache-2.0 (keep notices), but they assume Ampere+ and TRT-LLM's internal headers. Not worth it for v1.

### F12. Hands-on
Not run in this session (no GPU). Plan for one "ceiling" run, consistent with the [benchmark protocol](../../design-history/benchmarking.md) and domain 14:
- GPU: RunPod **L4** (Ada, sm89, on NVIDIA's precision table), $0.44/h community, $0.69/h secure; or RTX 4090 (sm89) $0.34/h community [S21] (checked 2026-11-24). Consumer cards are not on the "Supported Hardware" page, so they are community support only [S14].
- Software: `nvcr.io/nvidia/tensorrt-llm/release:1.3.0`; `trtllm-serve Qwen/Qwen2.5-1.5B-Instruct` (no build step now) [S3], [S14].
- Measure TTFT, TPOT, throughput over a concurrency curve, same client as for vLLM; FP16, then FP8 KV.
- Budget: ~4 h ≈ $2-3. Status: **to do**; numbers will be added here with the environment.

## Options

### R1: core language
| Option | What TensorRT-LLM's history says | Effort | Performance | Portability / deploy | Learning value |
|---|---|---|---|---|---|
| A. All C++, no Python at run time (D6) | NVIDIA ran exactly this (C++ batch manager → `Executor`) for ~2 years, then removed it in 1.3.0 for "usability" and "developer efficiency" | High | Best possible CPU overhead | Best: small binary, Windows-friendly | High in C++ systems; slower model coverage |
| B. Python engine, C++/CUDA only in kernels | Close to today's TRT-LLM loop, but TRT-LLM still keeps scheduler and KV manager in C++ | Low | Needs overlap scheduling + CUDA graphs to hide Python overhead | Heavy images; Linux-centred | Lower "systems" depth |
| C. Hybrid: C++ core library (KV manager, scheduler, kernels, model runner) with a C API; thin Python bindings; server in Python first, native C++ server allowed later | This is TRT-LLM's split: C++ data structures + kernels, Python control on top | Medium | Near A for the hot path | Keeps a native binary possible (deployment note's need) | High: C++ core + real bindings work |

### R2: GPU kernels
| Option | Evidence from TRT-LLM | Fit |
|---|---|---|
| K1. Own kernels for everything (D1/D6 reading) | Even NVIDIA reuses FlashInfer, Marlin, DeepGEMM, FlashMLA, DeepEP, CUTLASS (F6) | Unrealistic for one person; slow numbers |
| K2. Reuse everything | Fastest, but the reused kernels mostly need Ampere+ (TRT-LLM's own kernels do) and the owner's free GPU is a T4 | Weak learning story; T4 gaps |
| K3. Hybrid: own reference/learning kernels + reused fast kernels behind one interface (D7 extended) | TRT-LLM ships exactly this: `VanillaAttention` reference + `TrtllmAttention` + `FlashInferAttention` behind `AttentionBackend` | Best of both; testable on T4 and Ampere+ |

### R4: GPU backends at start
| Option | Evidence from TRT-LLM | Fit |
|---|---|---|
| A. NVIDIA and AMD from day one | TRT-LLM shows how far the NVIDIA path alone goes; its fastest kernels are per-arch (sm89/sm90/sm100/sm107) and would never port | Doubles kernel validation at the start; AMD costs more to rent (hardware note) |
| B. CUDA only, AMD "later" with no preparation | TRT-LLM never added another vendor; its abstractions (attention, MoE backends, comms) assume CUDA | Risk: AMD in phase 4 becomes a rewrite |
| C. CUDA first, written HIP-portable, NVIDIA-only fast paths isolated as optional backends | Matches how TRT-LLM isolates arch-specific kernels behind backends, but adds the vendor seam TRT-LLM never needed | Good |

## Recommendation

### R1: option C (hybrid with a C++ core). Confidence: medium
- The strongest new fact: **NVIDIA had an all-C++ runtime and removed it** (F2). D6's reason "it's how production engines' cores are built (TensorRT-LLM...)" is out of date. vLLM and SGLang are Python-orchestrated too (see their teardowns).
- But TRT-LLM did **not** go "all Python". It kept the per-step data structures (KV block manager, radix tree, capacity and micro-batch schedulers) and all kernels in C++ (F3). That split is the useful lesson.
- For tinyserve: build the core (KV cache manager, scheduler, model runner, kernels) as a **C++ library with a C API**. Put a Python layer on top (bindings, tests, an early OpenAI server if domain 9 shows it ships faster). Keep a native C++ server possible, because the deployment note values a small binary and Windows support, which TRT-LLM gave up.
- Why only medium: the final call also depends on domain 9 (server effort) and domain 10 (images, Windows). If the owner values "one binary" above speed of delivery, A stays defensible. The TRT-LLM evidence only shows that NVIDIA, with a large team, preferred velocity.

### R2: option K3 (hybrid). Confidence: medium-high
- Write own kernels where they teach the most and where reuse fails on the T4: RMSNorm, RoPE, SiLU-mul, sampling, KV write, a paged decode attention, INT8 KV.
- Reuse for speed: cuBLAS(Lt); FlashInfer (contains TRT-LLM kernels, claims SM75+) or FlashAttention on Ampere+; Marlin for 4-bit.
- Copy TRT-LLM's interface idea directly: an attention backend = `{metadata prepare once per step, forward per layer}`, with a reference backend that is always available and used to check the fast ones. Metadata buffers fixed after warm-up so CUDA graphs work.
- Do not try to match TRT-LLM's per-model, per-TP kernels. Publish the honest gap instead.
- This agrees with domains 4, 5 and 7, which reached K3/K4 on other evidence.

### R4: option C (CUDA first, HIP-portable). Confidence: medium-high
- TRT-LLM is the clearest proof that chasing NVIDIA peak performance means NVIDIA-only code (FP4, trtllm-gen kernels, MNNVL, sm107-only kernels). Its seams were never built for a second vendor.
- So: CUDA first (cheap and free GPUs are NVIDIA), but the core never calls CUDA directly; kernels go through a thin portability header; any NVIDIA-only fast path (FP8/FP4 GEMM, Hopper features) is an **optional** registry entry, never the only one.
- AMD validation at milestones on rented hardware, as the hardware and deployment notes already recommend.

### Reuse / abstract / build
| Component | Decision | What exactly | Why (TRT-LLM evidence) |
|---|---|---|---|
| TensorRT-LLM as a whole (as a backend or dependency) | **Skip** | Not linked, not embedded | NVIDIA/Linux/Ampere+ only, ~60 pinned deps, big breaking changes per release, no T4 (F1, F10) |
| TensorRT (graph compiler) / TRT engines | **Skip** | – | Even TRT-LLM dropped it (F2) |
| TRT-LLM as a benchmark reference | **Reuse (tool)** | One ceiling run with `trtllm-serve` on an L4 | Cheap ($2-3), credible comparison (F12) |
| GEMM | **Reuse** | cuBLAS(Lt) / hipBLAS(Lt) | TRT-LLM itself uses CUTLASS/vendor GEMMs |
| Fast attention on Ampere+ | **Reuse, optional** | FlashInfer (has TRT-LLM kernels) or FlashAttention, behind the registry | TRT-LLM depends on FlashInfer too (F6) |
| 4-bit weight GEMM | **Reuse** | Marlin | TRT-LLM added Marlin in 1.3.0 (F6) |
| Reference attention + LLM-specific small kernels | **Build** | Own CUDA C++, HIP-portable | Learning goal; T4 coverage; reference to check fast kernels (like `VanillaAttention`) |
| Attention backend interface | **Abstract (build)** | `prepare(metadata)` per step + `forward` per layer; fixed buffers after warm-up | Copied from TRT-LLM [S8] |
| KV cache manager (blocks, radix prefix tree, LRU, later priorities and host offload, salting) | **Build** | C++ | Core learning; TRT-LLM keeps it in C++ for speed (F3, F5) |
| Scheduler (generation-first, token budget, no-evict and max-utilisation policies, chunked prefill) | **Build** | C++ with policy interface | Small, central, well documented by TRT-LLM (F4) |
| Overlap scheduling | **Build, later** | Run step n+1 while post-processing step n | Proven win; adds one step of lag (F4) |
| CUDA graphs | **Build** | Per-batch-size decode graphs first | Big win at small batch; TRT-LLM pattern (F6) |
| Quantized checkpoints | **Reuse format** | Accept ModelOpt FP8 / AWQ / GPTQ safetensors on GPUs that support them | Don't build a quantizer (F7) |
| Comms (multi-GPU, later) | **Reuse** | NCCL / RCCL | Same as TRT-LLM; never build |
| OpenAI server | **Build (thin)** | Domain 9 decides language | TRT-LLM's endpoint list is a good checklist (F9) |
| Hang detection / error classification | **Build** | Watchdog + error classes | TRT-LLM has dedicated modules (F3); domain 11 |
| Model-/TP-specific kernels, Wide-EP, FP4, MNNVL | **Skip** | – | Datacenter-only; unrentable on budget |

## Impact on the PRD
**Requirements to add or change**
- Architecture: the core (KV cache manager, scheduler, model runner, kernel registry) is a C++ library with a stable C API; bindings and server sit on top (R1, pending domains 9/10).
- Kernel registry: every op has a reference implementation that runs everywhere we support, plus optional fast implementations chosen by capability at load time (R2).
- Attention interface: per-step metadata preparation + per-layer forward; buffers fixed after warm-up so CUDA graphs can be captured.
- KV cache: blocks (power-of-two tokens), radix-tree prefix reuse (on by default, with a per-tenant salt), LRU eviction of leaf blocks, `gpu_memory_fraction` and `max_tokens` knobs. Later: priorities, host offload, FP8/INT8 KV.
- Scheduler: generation-first; limits `max_batch_size` and `max_num_tokens`; policies "no-evict" (default) and "max-utilisation"; chunked prefill with chunks aligned to block size.
- GPU portability rule: core code never calls CUDA directly; NVIDIA-only paths are optional (R4).
- Benchmarks: TensorRT-LLM 1.3.x is a one-off ceiling comparison on an L4-class GPU (agrees with domain 14, R13).
- Non-goals: TensorRT engines as input or backend; FP4; Wide-EP; multi-node NVLink features.

**Risks**
- R1 hybrid adds a binding layer (build, packaging, two languages to debug). Mitigation: a C API keeps the boundary small.
- Reused kernels (FlashInfer) pin versions tightly and are packaged for Python/JIT; using them from a C++ core may be awkward (also noted in domain 4). Mitigation: they are optional registry entries.
- TRT-LLM changes fast (1.4 rc already out): every fact here may age within months; re-check before the PRD freeze.

**Open questions**
- Does the owner accept that D6's "TensorRT-LLM is C++-core" premise no longer holds, and does that change his R1 view?
- Is FlashInfer usable from C++ without Python (header-only use) in its current version? **Unverified**; check before relying on it.
- What exactly is inside `internal_cutlass_kernels` (prebuilt) and under which licence? Only matters if we ever copy TRT-LLM code.
- Hands-on numbers for TRT-LLM on an L4 are still to be measured.
