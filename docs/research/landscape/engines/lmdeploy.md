# Engine deep dive: LMDeploy (TurboMind + PyTorch engine)

**Status:** researched 2026-11-26 (draft, awaiting owner review).

Source code was read from a sparse shallow clone of `main` at commit
[`f3e6252`](https://github.com/InternLM/lmdeploy/commit/f3e625205470ceee1d24effd3b74d220ff7a18e5)
(committed 2026-11-25), called "@f3e6252" below. File paths are relative to the repo root;
line numbers are at that commit. "Own reading" means I read the code myself and nobody else has
confirmed my reading. "Vendor claim" means the number comes from the LMDeploy team, with no
independent check.

## 1. Plain-English summary
- **What it is.** An LLM serving toolkit from Shanghai AI Lab's InternLM / OpenMMLab team. One
  Python package (`lmdeploy`) with **two engines** behind one API:
  - **TurboMind:** a C++20/CUDA engine. Grew out of NVIDIA FasterTransformer. Fastest path, but
    supports fewer models and NVIDIA only.
  - **PyTorch engine:** pure Python on PyTorch, with Triton kernels. Supports more models and
    more hardware (Ascend, Cambricon, MACA, ROCm). Easier to extend.
- **Auto pick.** If TurboMind is built and knows the model, it is used. Otherwise LMDeploy falls
  back to the PyTorch engine with a log warning (`lmdeploy/archs.py:10-42`).
- **"Persistent batch".** LMDeploy's name for continuous batching. The batch lives as long as the
  server; requests join free slots and leave when done.
- **Blocked KV cache.** The KV cache is a pool of fixed-size blocks (default 64 tokens). Old
  blocks are evicted least-recently-used first, and a prefix trie lets new requests reuse them.
- **Quantization is its speciality.** 4-bit weights (AWQ / GPTQ, "W4A16") and int8 / int4 KV
  cache run on every NVIDIA GPU from **V100 (sm70) and T4 (sm75)** upward. That is rare: most
  engines' fast paths start at sm80.
- **For ULIE:** TurboMind is the closest existing design to ULIE (C++ engine, own CUDA kernels,
  T4 supported). Copy its engine-thread / executor-thread split, its "scheduler owns cache
  lifetime, modules own cache bytes" rule, and its idea of per-architecture kernel files. Do not
  copy its Python-only front end or its two-engine split.

**Everyday analogy.** LMDeploy is a **restaurant with two kitchens**. The **TurboMind** kitchen is
a fast, custom-built line with its own knives (hand-written CUDA kernels); it cooks a fixed menu
very quickly. The **PyTorch** kitchen is a general kitchen with standard tools; it is slower but
can cook almost any dish and runs in other buildings (Ascend, AMD). One host (the API server)
takes every order and sends it to the fast kitchen if that kitchen knows the dish, else to the
general one. Both kitchens store prepared bases in numbered tubs (KV blocks); the house trick is
that they **vacuum-pack** the tubs (int8 / int4 KV) so twice or four times as many fit in the fridge.

## 2. Facts
| Item | Value | Source |
|---|---|---|
| Maker | InternLM / OpenMMLab (Shanghai AI Laboratory). Copyright headers say "OpenMMLab" | [repo](https://github.com/InternLM/lmdeploy), `src/turbomind/engine/engine_config.h:1` @f3e6252 (checked 2026-11-26) |
| Licence | Apache-2.0 | [repo](https://github.com/InternLM/lmdeploy) (checked 2026-11-26) |
| Languages | Python (API server, PyTorch engine, Triton kernels, quantization tools); C++20 + CUDA (TurboMind in `src/turbomind/`). GitHub language split not captured: **unverified** | repo tree @f3e6252; [installation](https://github.com/InternLM/lmdeploy/blob/main/docs/en/get_started/installation.md) (checked 2026-11-26) |
| Latest version | **v0.18.0, 28 Sep 2026** (marked Latest). Releases: v0.15.0 31 Jul, v0.16.0 19 Aug, v0.17.0 1 Sep, v0.18.0 28 Sep. No release since; `main` still says `0.18.0` (`lmdeploy/version.py:3`) | [releases](https://github.com/InternLM/lmdeploy/releases), [PyPI](https://pypi.org/project/lmdeploy/) (checked 2026-11-26) |
| Wheels | Linux x86-64 (glibc 2.28+) and Windows x86-64, CPython 3.10-3.14. Default wheels built against CUDA 12.8 since v0.13.0 (README) | [PyPI](https://pypi.org/project/lmdeploy/) (checked 2026-11-26) |
| Activity | 8.2k stars, 787 forks, ~549 open issues, ~124 open PRs; last commit 25 Nov 2026 | [repo](https://github.com/InternLM/lmdeploy) (checked 2026-11-26) |
| Paper | "LMDeploy Accelerates Mixed-Precision LLM Inference with TurboMind", arXiv 2508.15601 (v1 21 Aug 2025, v2 15 May 2026). README says accepted to EuroSys 2027 (**not checked against the EuroSys programme**) | [arXiv](https://arxiv.org/abs/2508.15601) (checked 2026-11-26) |
| Main use | Serving chat LLMs and vision-language models (InternVL, Qwen-VL) with an OpenAI-compatible server, especially quantized models | [README](https://github.com/InternLM/lmdeploy) (checked 2026-11-26) |

## 3. Architecture
```text
                 clients (OpenAI / Anthropic / /generate)
                                  |
                +-----------------v------------------+
                | lmdeploy/serve  (FastAPI, Python)  |   tokenize, chat template,
                | AsyncEngine / pipeline()           |   detokenize, parsers, metrics
                +-----------------+------------------+
                                  | autoget_backend()  (lmdeploy/archs.py)
                 +----------------+-----------------+
                 |                                  |
   +-------------v--------------+     +-------------v---------------+
   | TurboMind (C++20 / CUDA)   |     | PyTorch engine (Python)     |
   | via Python binding         |     | lmdeploy/pytorch/engine     |
   |                            |     |                             |
   | Gateway: RequestQueue +    |     | RequestManager -> Engine    |
   |   signal thread (callbacks)|     |   loop (asyncio)            |
   | Engine thread:             |     | Scheduler (paging/):        |
   |   admit -> Scheduler::     |     |   prefill OR decode step    |
   |   Schedule -> setup host   |     |   block manager, recompute  |
   |   buffers (BatchData)      |     |   eviction, block trie      |
   |        | queue  ^ queue    |     | ModelAgent: patched HF      |
   | Executor thread (CUDA):    |     |   model, CUDA graphs        |
   |   kPrepare/kForward/kUnprep|     | Kernels: Triton, FA3, some  |
   | LanguageModel modules      |     |   TurboMind GEMMs           |
   | Kernels: own attention +   |     | Backends: CUDA, ROCm,       |
   |   own GEMM (sm70..sm120)   |     |   Ascend, Cambricon, MACA   |
   +----------------------------+     +-----------------------------+
```

**Request lifecycle in TurboMind** (own reading of `src/turbomind/engine/README.md` and
`engine.cc`, @f3e6252):
1. The API server tokenizes the prompt and calls the TurboMind Python binding.
2. `Gateway` puts the `Request` into a `RequestQueue`. Queue calls may run on any thread.
3. The **engine thread** (`Engine::Impl::InternalThreadEntry()`) pops new requests. It admits
   at most `max_batch_size` live sequences (`engine.cc:794`). Each `Request` becomes a
   `Sequence`, the engine-side mutable state.
4. `Scheduler::Schedule()` (`scheduler.cc:1018`) runs one "transaction": plan each request,
   allocate blocks (evicting old ones if needed), decide which sequences run and how many tokens
   each feeds (`history_len`, `input_len`), and plan cache copies.
5. The engine thread fills a `BatchData` slot (host buffers + CUDA events) and pushes it to the
   **model executor thread**.
6. The executor runs `BatchOp::kPrepare`, `kForward`, `kUnprep` over the model modules
   (input processing, attention, FFN/MoE, generation/sampling, output), then returns the slot.
7. The engine thread updates each `Sequence` with new tokens. The `Gateway` signal thread runs
   user callbacks (streaming) so callbacks never block scheduling.
8. With `async_ > 0` there are several `BatchData` "phases", so the engine prepares step n+1
   while the GPU runs step n (`engine_config.h:34`; default `0` = synchronous).

**Request lifecycle in the PyTorch engine** (own reading of `lmdeploy/pytorch/engine/engine_loop.py`
and `paging/scheduler.py`): an asyncio loop gets requests from `RequestManager`, asks the
`Scheduler` for **either** a prefill batch (`schedule()`, line 362) **or** decode growth for running
sequences (`schedule_running()`, line 396), runs the model through `ModelAgent`, then streams
results back. Prefill and decode are separate steps here, unlike TurboMind.

## 4. Key techniques and how LMDeploy implements them
### 4.1 Persistent batch (continuous batching)
- **Idea:** N batch slots live for the whole server life. A finished request frees its slot at
  once; a waiting one takes it next step ([TurboMind doc](https://github.com/InternLM/lmdeploy/blob/main/docs/en/inference/turbomind.md), checked 2026-11-26).
- **How:** two limits checked each step: live sequences (`max_batch_size`, `engine.cc:794`) and
  tokens per forward (`ForwardTokenResource(max_forward_token_num)`, `engine.cc:463`).
  `RunRequiredAdmission()` (`scheduler.cc:1105-1217`) walks requests in **arrival order**
  (sorted by `unique_id`, `scheduler.cc:1074-1076`), asks `resource.Test(s)` how many tokens fit,
  and clamps the forward span. A long prompt is therefore cut into chunks across steps (chunked
  prefill; LMDeploy's README calls it "dynamic split&fuse"). Decode and prefill tokens share one
  forward. Own reading.
- **Out of memory:** the loop evicts older cache blocks; if that is not enough, this request and
  all later ones wait for the next step (`scheduler.cc:1180-1186`). No later request can steal
  memory from an earlier one (`max_evict_ts >= cutoff` check, line 1130).

### 4.2 Blocked KV cache and prefix caching
- **Old design (still in the docs):** one "slot" per sequence, LRU eviction, and evicted
  sequences kept as token IDs to be re-prefilled later. The `turbomind.md` doc still describes
  this, but the code has moved on. **The doc is stale.**
- **Current design** (`src/turbomind/engine/block.h`, `prefix_trie.h`, `scheduler.cc`, own reading):
  - **Logical blocks** (scheduler metadata: offset, size, refcount, prefix identity) are separate
    from **cache objects** (the GPU bytes, from `CacheBlockPool`).
  - A **prefix trie** indexes blocks by token content, so a new prompt with the same start reuses
    blocks (`enable_prefix_caching`, off by default in `EngineConfig`).
  - A block is reusable only when it is **proven produced** (`is_valid` set on publish, or
    `filled_len`). A block that merely exists is not trusted (README "resume-proof").
  - Eviction is by timestamp, oldest first (`cache_.SortedBlocks()`, `scheduler.cc:1109`).
  - The scheduler never knows what bytes mean: KV, linear-attention (GDN) state or checkpoints.
    Modules own their byte ranges. This is how hybrid models (Qwen3.5 with Gated DeltaNet) fit.
- **Block size:** `--cache-block-seq-len`, default 64. On TurboMind, a multiple of 64 below sm80
  (so on a T4), a multiple of 32 on sm80+ (`lmdeploy/cli/utils.py:582-590`).
- **Memory size:** `--cache-max-entry-count 0.8` = 80% of free GPU memory after weights goes to
  KV (`cli/utils.py:540-544`).
- **PyTorch engine:** `lmdeploy/pytorch/paging/` has a block manager, a block trie and a
  **recompute** eviction helper (`eviction_helper/recompute_eviction_helper.py`): a preempted
  sequence drops its blocks and is prefilled again later.

### 4.3 W4A16 weight quantization (AWQ / GPTQ)
- **Tooling:** `lmdeploy lite auto_awq` makes AWQ checkpoints; TurboMind also loads GPTQ and
  llm-compressor 4-bit files ([w4a16 doc](https://github.com/InternLM/lmdeploy/blob/main/docs/en/quantization/w4a16.md), checked 2026-11-26).
- **GPUs:** V100, T4/20-series, Ampere, Ada (same doc). Vendor claim: "4-bit inference
  performance is 2.4x higher than FP16" (README).
- **Kernel** (paper §3-4, [arXiv HTML](https://arxiv.org/html/2508.15601v1), checked 2026-11-26):
  weights are **re-packed offline** into the exact register order the tensor-core MMA wants
  (16x16 tile stored as 32x8, swizzle baked in), so the hot loop only loads and dequantizes. The
  paper's techniques: hardware-aware weight packing, adaptive head alignment, instruction-level
  parallelism, KV load pipeline.
- **Code:** `src/turbomind/kernels/gemm/` holds the GEMM family: `iterator_sm70.h`,
  `gemm_universal.h`, Hopper versions (`gemm_universal_sm90_*.h`), MXFP4 variants, and a
  `dispatch_cache.cu` that remembers the best kernel per shape (a small autotuner). Own reading of
  the file list only; I did not read the kernels line by line.
- The PyTorch engine reuses these kernels: `lmdeploy/pytorch/backends/cuda/turbomind_awq_modules.py`
  imports `lmdeploy.turbomind.linear`. So the "two engines" share GEMM code.

### 4.4 KV cache quantization (int8 / int4 / FP8 / TurboQuant)
- **Online, data-free**, asymmetric, per-head per-token ([kv_quant doc](https://github.com/InternLM/lmdeploy/blob/main/docs/en/quantization/kv_quant.md), checked 2026-11-26).
- Flag `--quant-policy`: `none/int4/int8/fp8/fp8_e5m2/turbo_quant` = `0/4/8/16/17/42`
  (`cli/utils.py:288-293`).
- int8 = 2x and int4 = 4x more KV blocks than FP16. Vendor claim: int8 "almost lossless", int4
  "slight loss"; RPS +30% (int8) and +40% (int4) on llama2-7b.
- **TurboQuant** (K 4-bit + V 2-bit, Hadamard rotation): **PyTorch engine only**. Vendor test on
  H200, Qwen3-30B-A3B, ShareGPT, concurrency 64: about 5x less KV memory for about 7-8% lower
  throughput.
- **Attention kernel side** (paper §3.4, §4.2): Q is rearranged **once per decode step** to match
  the low-bit K tile layout, then K/V are loaded, dequantized (int to float with scale) and fed
  to MMA in overlapped 16-value micro-tiles.

### 4.5 Attention kernels per architecture
- `src/turbomind/kernels/attention/` has one instantiation file per (arch, head dim):
  `kernel/attention_sm70_128.cu`, `attention_sm75_128.cu`, `attention_sm80_128.cu`, and so on,
  plus MMA shape implementations `impl_884.h` (sm70), `impl_1688.h` (sm75), `impl_16816.h`
  (sm80+) and `impl_simt.h` (no tensor cores). A `registry.cu` picks a kernel at run time;
  `arch.h:21` defines `Sm75 : Arch<750, 800>` (valid from sm75 up to, not including, sm80).
- The build list in `CMakeLists.txt:244-268` covers 70, 75, 80, 86, 89, 90a, 100a, 120a (plus
  72/87 for Jetson). So **a T4 gets real tensor-core kernels**, not a fallback.
- PyTorch engine: Triton `pagedattention.py` and `flashattention.py` in `lmdeploy/pytorch/kernels/cuda/`,
  FA3 on Hopper (`backends/cuda/attention/fa3.py`).

### 4.6 Other techniques (short)
| Technique | Where | Notes |
|---|---|---|
| Tensor / data / expert parallel | `EngineConfig` fields `attn_tp_size`, `attn_dp_size`, `mlp_tp_size`, `ep_size`, `attn_cp_size` | Context parallel splits a KV block over ranks |
| CUDA graphs | PyTorch engine `backends/cuda/graph_runner/` (full and piecewise) | Piecewise prefill graphs new in v0.18.0 |
| Speculative decoding | `docs/en/advance/spec_decoding.md`; v0.18.0 adds "dflash" for Qwen3.5 | Not studied in depth |
| Structured output | `apply_token_bitmask_inplace_cuda.cu` (TurboMind), `guided_process.py` (PyTorch) | Grammar bitmask on logits |
| Prefill/decode split serving | `/distserve/*` routes, Mooncake Store | Multi-node, out of ULIE v1 scope |
| Request proxy | `lmdeploy serve proxy` | Spreads requests over several api_servers |

## 5. Support matrix
| Area | TurboMind | PyTorch engine | Source |
|---|---|---|---|
| NVIDIA GPUs | sm70, 75, 80, 86, 89, 90a, 100a, 120a; Jetson 72/87 | CUDA via PyTorch + Triton (T4 not confirmed by docs: **unverified**) | `CMakeLists.txt:244-273`; [installation](https://github.com/InternLM/lmdeploy/blob/main/docs/en/get_started/installation.md) |
| AMD | No | ROCm (`LMDEPLOY_TARGET_DEVICE=rocm`, from source) | installation doc |
| Other accelerators | No | Huawei Ascend, Cambricon, MetaX MACA | installation doc, `requirements/runtime_*.txt` |
| CPU inference | No | No | none found in docs |
| OS | Linux, Windows | Linux (Triton pins are Linux-only) | PyPI, `requirements/runtime_cuda.txt` |
| Dtypes | FP16, BF16 (sm80+), FP8 (sm90), MXFP4 | FP16, BF16, FP8, W8A8 | supported_models doc, release notes |
| Weight quant | AWQ, GPTQ, llm-compressor 4-bit, MXFP4 | AWQ (via TurboMind GEMM), W8A8 (SmoothQuant), FP8 | w4a16, w8a8 docs |
| KV quant | int8, int4 | int8, int4, FP8, TurboQuant | kv_quant doc |
| Models | Llama 1-3.2, InternLM 2-3, Qwen 1.5-3.5, Mistral, Mixtral, DeepSeek-V2, InternVL, gpt-oss and more | Larger list, incl. newest MoE / DeepSeek / GLM | [supported_models](https://github.com/InternLM/lmdeploy/blob/main/docs/en/supported_models/supported_models.md) (checked 2026-11-26) |
| Formats | HF safetensors (converted at load), AWQ/GPTQ | HF safetensors | `lmdeploy/turbomind/converter.py` |
| GGUF | No | No | none found |
| LoRA | No | Yes (S-LoRA style) | pytorch.md |

## 6. API and deployment
- **Python:** `from lmdeploy import pipeline; pipe = pipeline(model, backend_config=TurbomindEngineConfig(...))`.
- **Server:** `lmdeploy serve api_server <model> --server-port 23333 [--backend turbomind|pytorch]`.
- **Routes** (own grep of `lmdeploy/serve/` @f3e6252): `/v1/chat/completions`, `/v1/completions`,
  `/v1/models`, `/v1/responses`, `/v1/messages` (Anthropic), `/generate`, `/pooling`, `/metrics`
  (Prometheus), `/health`, `/abort_request`, `/sleep`, `/wakeup`, weight-update routes for RL,
  `/distserve/*`. `/v1/embeddings` is tagged "unsupported".
- **Key flags:** `--tp`, `--session-len`, `--cache-max-entry-count`, `--cache-block-seq-len`,
  `--max-batch-size`, `--max-prefill-token-num`, `--quant-policy`, `--model-format awq|gptq`,
  `--enable-prefix-caching`.
- **Deploy:** pip wheels, `openmmlab/lmdeploy` Docker images (`docker/Dockerfile`), Jetson and
  Ascend Dockerfiles. Multi-model: `lmdeploy serve proxy` in front of several servers.

## 7. Performance (sourced) and weaknesses
| Claim | Conditions | Source | Trust |
|---|---|---|---|
| Up to 1.8x request throughput vs vLLM | Not stated in README | [README](https://github.com/InternLM/lmdeploy) (checked 2026-11-26) | Vendor claim, no setup given |
| Up to 61% lower latency (30% avg), up to 156% more throughput (58% avg) | 16 LLMs; RTX 4090, L40S, A100, H100; mixed-precision; vs vLLM 0.9.1 + Marlin, TensorRT-LLM 0.20.0, OmniServe + QServe | [arXiv 2508.15601](https://arxiv.org/html/2508.15601v1) §5.1 (checked 2026-11-26) | Peer-reviewed paper by the makers; baselines are mid-2025 versions |
| llama2-7b FP16: 14.6 req/s, 3,387 out tok/s, batch 256 | 1x A100-80G, CUDA 11.8, v0.2.0, ShareGPT-like 3000 prompts | [a100_fp16.md](https://github.com/InternLM/lmdeploy/blob/main/docs/en/benchmark/a100_fp16.md) | Vendor; **very old** (v0.2.0, early 2024) |
| int8 / int4 KV: +30% / +40% RPS | llama2-7b, GPU not stated | kv_quant doc | Vendor claim |
| TurboQuant: -7.3% throughput, ~5x KV saving | H200, Qwen3-30B-A3B, concurrency 64, 5000 requests | kv_quant doc | Vendor claim |
| Best decode speed for Llama 3 8B; lowest TTFT for Llama 3 70B Q4 at all loads; vLLM best TTFT for 8B | A100 80GB, 10/50/100 users, June 2024 | BentoML blog (could not fetch: DNS error), via [secondary summary](https://soy-tuber.github.io/localllama-insights/05_benchmarking_llm_inference_backends_vllm_lmdeploy_mlc_llm_te.html) (checked 2026-11-26) | Independent but old; exact numbers **unverified** |

**Weaknesses (own assessment + sources):**
- **Two engines = two of everything.** Features differ by engine (TurboQuant, LoRA, ROCm only
  on PyTorch). Users must read tables to know what works.
- **Docs lag code.** `inference/turbomind.md` still describes the 2023 slot-based cache.
- **TurboMind is NVIDIA-only.** No HIP port; AMD users get the slower Python engine.
- **No CPU path, no GGUF.** Not useful on the owner's laptop.
- **Smaller community** than vLLM (8.2k vs ~97k stars), mostly one lab. Fewer outside benchmarks.
- **Release gap:** nothing since 28 Sep 2026 although `main` is active.
- **Async scheduling off by default** in TurboMind (`async_ = 0`), unlike vLLM where it is on.

## 8. Strengths, weaknesses, when to choose
| Strengths | Weaknesses |
|---|---|
| Fast quantized serving on old GPUs (V100, T4) | Two engines with different feature sets |
| Own C++ engine with clear written contracts (`engine/README.md`) | TurboMind NVIDIA-only; no CPU, no GGUF |
| int4/int8 KV + AWQ + prefix cache usable together | Stale docs in places; smaller community |
| Strong VLM support (InternVL, Qwen-VL) | Vendor-heavy benchmark evidence |
| OpenAI + Anthropic + Responses API in one server | Windows wheels, but PyTorch engine Linux-centric |

**Choose LMDeploy when** you serve 4-bit models on T4 / V100 / consumer NVIDIA cards, or serve
InternLM / InternVL / Qwen-VL models. **Choose vLLM or SGLang** for widest model support, AMD,
or the biggest ecosystem. **Choose llama.cpp** for CPU or GGUF.

## 9. What ULIE should take
| Item | Action | Why | ULIE link |
|---|---|---|---|
| Engine thread + executor thread exchanging reusable `BatchData` slots with CUDA events | **Copy idea** | Same shape as ULIE's step loop; slots make async scheduling a config change (`phases`) later | [ADR 0017](../../../adr/0017-token-budget-step-scheduler.md), [ADR 0012](../../../adr/0012-staged-process-model.md) |
| "Scheduler owns cache lifetime; modules own cache bytes" rule | **Copy idea** | Keeps the KV manager model-agnostic; ready for hybrid models later | [ADR 0016](../../../adr/0016-paged-kv-cache-and-prefix-index.md) |
| "Reuse a block only when proven produced" (resume-proof) | **Copy idea** | Stops prefix-cache bugs where a half-written block is shared | [ADR 0016](../../../adr/0016-paged-kv-cache-and-prefix-index.md) |
| Arrival-order admission + "later request cannot evict an earlier one's memory" | **Copy idea** | Simple, fair, no starvation; easy to test | [ADR 0017](../../../adr/0017-token-budget-step-scheduler.md) |
| Signal thread for streaming callbacks | **Copy idea** | Slow clients never stall the scheduler | [architecture §6](../../../design-history/architecture.md) |
| Per-arch attention files (`sm70/sm75/sm80` x head dim) + run-time registry | **Copy idea** | Matches ULIE's ops registry; proves sm75 tensor-core attention is worth having on T4 | [ADR 0004](../../../adr/0004-kernel-strategy-split-hybrid.md), [ADR 0007](../../../adr/0007-gpu-backend-order-cuda-first-hip-portable.md) |
| Offline weight re-pack into MMA order for INT4 | **Copy idea** (later milestone) | Moves swizzle work out of the hot loop; read paper §4.1 before writing the INT4 GEMM | [recommended-stack §8](../../recommended-stack.md) |
| Online per-head per-token int8 KV | **Copy idea** | Already in ULIE v1 plan; LMDeploy shows it works on sm75 | [recommended-stack §8](../../recommended-stack.md) |
| TurboMind kernels as code | **Do not reuse as a dependency** | Apache-2.0 is allowed, but they are tied to TurboMind's types and NVIDIA-only; ULIE needs HIP. Study, then write own | [ADR 0022](../../../adr/0022-licence-and-dependency-licence-policy.md), [D10](../../../decisions.md) |
| Two engines behind one API | **Do differently** | One C++ engine with backends behind an interface | [ADR 0005](../../../adr/0005-backend-abstraction.md) |
| Python front end | **Do differently** | ULIE keeps the server in the same C++ binary | [ADR 0003](../../../adr/0003-language-cpp-core-and-server.md) |
| Separate prefill and decode steps (PyTorch engine) | **Do differently** | ULIE mixes them under one token budget, like TurboMind | [ADR 0017](../../../adr/0017-token-budget-step-scheduler.md) |
| Benchmark target | **Could** add LMDeploy as an extra "quantized on T4" baseline | D20 lists vLLM, llama.cpp, SGLang, TensorRT-LLM only; LMDeploy is the best T4 AWQ reference. Owner to decide | [D20](../../../decisions.md) |

## 10. Hands-on study plan (Kaggle T4, about 4 hours)
Use a Kaggle notebook with GPU "T4 x2", internet on. Model: `Qwen/Qwen2.5-1.5B-Instruct`
(about 3 GB in FP16), so it fits one T4 with room for KV.

**Step 1: install and check (15 min)**
```bash
pip install -q lmdeploy==0.18.0
python -c "import lmdeploy, torch; print(lmdeploy.__version__, torch.cuda.get_device_capability())"
# expect: 0.18.0 (7, 5)
```

**Step 2: offline pipeline on TurboMind (20 min)**
```python
from lmdeploy import pipeline, TurbomindEngineConfig
pipe = pipeline("Qwen/Qwen2.5-1.5B-Instruct",
                backend_config=TurbomindEngineConfig(cache_max_entry_count=0.5))
print(pipe(["What is a KV cache?", "Explain paged attention in 2 lines."]))
```
Look for the log line that names the engine. Then repeat with
`from lmdeploy import PytorchEngineConfig` and `backend_config=PytorchEngineConfig()` and note
whether the PyTorch engine starts on sm75 (this answers an **unverified** row in section 5).

**Step 3: server + OpenAI client (20 min)**
```bash
nohup lmdeploy serve api_server Qwen/Qwen2.5-1.5B-Instruct --server-port 23333 \
  --cache-max-entry-count 0.5 > server.log 2>&1 &
sleep 90
curl -s localhost:23333/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"model":"Qwen/Qwen2.5-1.5B-Instruct","messages":[{"role":"user","content":"Hi"}],"stream":true}'
curl -s localhost:23333/metrics | head -30
```

**Step 4: throughput benchmark, FP16 vs int8 KV vs int4 KV (60 min)**
```bash
git clone --depth 1 https://github.com/InternLM/lmdeploy.git lmd-src
wget -q https://huggingface.co/datasets/anon8231489123/ShareGPT_Vicuna_unfiltered/resolve/main/ShareGPT_V3_unfiltered_cleaned_split.json
for q in 0 8 4; do
  python lmd-src/benchmark/profile_throughput.py ShareGPT_V3_unfiltered_cleaned_split.json \
    Qwen/Qwen2.5-1.5B-Instruct --backend turbomind --quant-policy $q \
    --cache-max-entry-count 0.5 --num-prompts 500 | tee bench_q$q.txt
done
```
(Check `python lmd-src/benchmark/profile_throughput.py -h` first; flag names may differ by
version.) Record req/s, output tok/s and TTFT. Expect int8/int4 to help most when KV is the limit.

**Step 5: AWQ weights (60 min)**
```bash
lmdeploy lite auto_awq Qwen/Qwen2.5-1.5B-Instruct --work-dir qwen2.5-1.5b-awq \
  --calib-samples 64 --calib-seqlen 1024
python lmd-src/benchmark/profile_throughput.py ShareGPT_V3_unfiltered_cleaned_split.json \
  ./qwen2.5-1.5b-awq --backend turbomind --model-format awq --num-prompts 500
```
Compare memory (`nvidia-smi`) and tok/s with step 4.

**Step 6: read the code (60 min, can be done on the CPU laptop)**
1. `src/turbomind/engine/README.md` (the contract), all of it.
2. `src/turbomind/engine/scheduler.cc:1018-1217` (`Schedule`, `RunRequiredAdmission`).
3. `src/turbomind/engine/engine.cc` around lines 463 and 794 (resources and batch limit).
4. `src/turbomind/kernels/attention/arch.h` and `registry.cu` (kernel choice per arch).
5. Write a half-page note: "what ULIE's `Scheduler::step()` does differently".

## 11. Quiz
1. What are LMDeploy's two engines, and how does it pick one?
<details><summary>Answer</summary>TurboMind (C++/CUDA) and the PyTorch engine (Python + Triton). `autoget_backend()` uses TurboMind if it is built and supports the model, otherwise it falls back to PyTorch.</details>

2. What does "persistent batch" mean?
<details><summary>Answer</summary>Continuous batching: a batch of slots lives for the whole server life; requests join free slots and leave when done, step by step.</details>

3. Why is LMDeploy interesting for a T4 owner?
<details><summary>Answer</summary>TurboMind builds real tensor-core kernels for sm75 (`impl_1688.h`, `attention_sm75_*.cu`), and its AWQ 4-bit weights and int8/int4 KV run on sm70+, while many engines' fast paths need sm80+.</details>

4. In TurboMind, which thread may change scheduler state, and which runs CUDA work?
<details><summary>Answer</summary>Only the engine thread mutates scheduler state. The model executor thread owns the CUDA context and runs kPrepare / kForward / kUnprep. A separate Gateway signal thread runs user callbacks.</details>

5. How much more KV fits with int8 and int4 KV versus FP16, and what is the cost?
<details><summary>Answer</summary>2x (int8) and 4x (int4) more blocks. Vendor claim: int8 is almost lossless; int4 has slight accuracy loss. A little extra dequantize work in attention.</details>

6. One idea ULIE copies and one it does differently?
<details><summary>Answer</summary>Copy: engine/executor threads with reusable batch slots, or "scheduler owns cache lifetime, modules own bytes", or reuse only proven-produced blocks. Differently: one C++ engine (not two), C++ server (not Python), HIP-portable kernels.</details>

## 12. Sources
All checked 2026-11-26.
- Repo and README: https://github.com/InternLM/lmdeploy
- Source at commit f3e6252: https://github.com/InternLM/lmdeploy/tree/f3e625205470ceee1d24effd3b74d220ff7a18e5
  (`src/turbomind/engine/{README.md,scheduler.cc,engine.cc,engine_config.h,block.h}`,
  `src/turbomind/kernels/{attention,gemm}/`, `lmdeploy/archs.py`, `lmdeploy/cli/utils.py`,
  `lmdeploy/pytorch/{engine,paging,kernels/cuda,backends/cuda}/`, `lmdeploy/serve/`, `CMakeLists.txt`)
- Releases: https://github.com/InternLM/lmdeploy/releases
- PyPI: https://pypi.org/project/lmdeploy/
- TurboMind architecture doc (partly stale): https://github.com/InternLM/lmdeploy/blob/main/docs/en/inference/turbomind.md
- PyTorch engine doc: https://github.com/InternLM/lmdeploy/blob/main/docs/en/inference/pytorch.md
- Installation: https://github.com/InternLM/lmdeploy/blob/main/docs/en/get_started/installation.md
- W4A16: https://github.com/InternLM/lmdeploy/blob/main/docs/en/quantization/w4a16.md
- KV quant: https://github.com/InternLM/lmdeploy/blob/main/docs/en/quantization/kv_quant.md
- Supported models: https://github.com/InternLM/lmdeploy/blob/main/docs/en/supported_models/supported_models.md
- Prefix caching: https://github.com/InternLM/lmdeploy/blob/main/docs/en/advance/prefix_caching.md
- A100 benchmark (v0.2.0): https://github.com/InternLM/lmdeploy/blob/main/docs/en/benchmark/a100_fp16.md
- TurboMind paper, arXiv 2508.15601: https://arxiv.org/abs/2508.15601 and https://arxiv.org/html/2508.15601v1
- BentoML benchmark (June 2024; original not reachable, DNS error): https://www.bentoml.com/blog/benchmarking-llm-inference-backends
- Secondary summary of the BentoML benchmark: https://soy-tuber.github.io/localllama-insights/05_benchmarking_llm_inference_backends_vllm_lmdeploy_mlc_llm_te.html
