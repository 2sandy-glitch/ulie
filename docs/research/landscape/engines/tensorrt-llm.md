# Engine deep-dive: NVIDIA TensorRT-LLM

**Status:** researched 2026-11-25 (draft for owner review). Builds on the earlier teardown
[../../engines/tensorrt-llm.md](../../engines/tensorrt-llm.md) (24 Nov 2026) and goes deeper into
source layout, scheduler policies, speculative decoding, disaggregated serving and hands-on work.
Nothing was run on a GPU for this note. The source tree facts come from a sparse clone of `main`
at commit `7f8c5a6` (25 Nov 2026, `__version__ = "1.4.0rc5"`) [S2] (checked 2026-11-25).

## 1. Plain-English summary
- **It is NVIDIA's own LLM serving engine.** It aims at the highest possible speed on NVIDIA
  datacenter GPUs (Hopper, Blackwell, now Rubin preview) [S3], [S4] (checked 2026-11-25).
- **The name is now history.** Since 1.3.0 (20 Nov 2026) the TensorRT engine-compile path is gone.
  Models are plain PyTorch modules; "PyTorch is the only backend" [S3], [S5] (checked 2026-11-25).
- **Python drives, C++/CUDA does the heavy work.** The step loop, server and model code are Python.
  The block allocator, capacity and micro-batch schedulers and all kernels are C++/CUDA, called
  through bindings [S6], [S2] (checked 2026-11-25).
- **Its speed comes from kernels and tricks that hide Python.** Hundreds of hand-tuned kernels
  (some for one model, one GPU and one TP size), CUDA graphs, an overlap scheduler, FP8/FP4
  quantization, and every kind of parallelism [S2], [S10], [S11], [S12] (checked 2026-11-25).
- **The runtime ideas are clean and copyable.** Generation-first in-flight batching under a token
  budget, a "never evict" admission policy, a paged KV cache with a radix tree, priority LRU,
  host offload and a tenant salt [S7], [S8], [S9] (checked 2026-11-25).
- **It is NVIDIA-only and Linux-only, Ampere and newer.** The free Kaggle T4 (Turing) is not
  supported. A useful run needs a rented L4/L40S or better [S4], [S12] (checked 2026-11-25).
- **For ULIE it is a pattern book and a speed ceiling, not a dependency.** Copy the scheduler and
  KV ideas and the attention-backend seam; measure against it once on a rented GPU (D20).

**Everyday analogy.** TensorRT-LLM is a Formula 1 pit crew built by the tyre maker. Every tool is
made for one car and one track, and it is brilliant there. It will not service your scooter (T4),
and it will not touch a car with someone else's tyres (AMD). But you can watch how the crew moves
and copy the choreography for your own garage.

## 2. Facts
| Item | Value | Source |
|---|---|---|
| Maker | NVIDIA | [S1] (checked 2026-11-25) |
| Licence | Apache-2.0 for NVIDIA code; LICENSE also bundles MIT/BSD-3 parts and the LTX-2 Community License for one visual-gen model folder; wheel metadata says "NVIDIA Software License Agreement, Apache License 2.0, and others" | [S1], [S18] (checked 2026-11-24 in teardown; badge re-checked 2026-11-25) |
| Languages | Python (orchestration, models, server); C++/CUDA (kernels, batch_manager, nanobind bindings); some CuTe-DSL and Triton kernels (`_torch/cute_dsl_kernels`, `triton_kernels/`). GitHub byte split: **unverified** (the language bar did not render, the API returned 403) | [S1], [S2] (checked 2026-11-25) |
| Latest stable | **v1.3.0**, 20 Nov 2026 | [S3] (checked 2026-11-25) |
| Latest pre-release | v1.4.0rc4 published 18 Nov 2026; `main` already says 1.4.0rc5 | [S3], [S2] (checked 2026-11-25) |
| Stars / forks | ~15.1k / ~3.0k; 11,660 commits on `main`; ~750 open issues, ~1.3k open PRs | [S1] (checked 2026-11-25) |
| Activity | Very high: rc builds every 1-3 weeks (1.4.0rc2 28 Oct, rc3 6 Nov, rc4 18 Nov) | [S3] (checked 2026-11-25) |
| Toolchain | CUDA Toolkit 13.4, PyTorch 2.14.0, Python 3.10/3.12, tested on Ubuntu 24.04 | [S3], [S13] (checked 2026-11-25) |
| Main use case | Highest-throughput / lowest-latency LLM serving on NVIDIA datacenter GPUs, incl. multi-node MoE and disaggregated serving | [S4], [S15] (checked 2026-11-25) |

## 3. Architecture

### 3.1 Layers
```
 Clients (openai SDK, curl, Anthropic SDK, gRPC prototype)
        |
 +------v---------------------------------------------------------------+
 | Serving: trtllm-serve  (tensorrt_llm/serve/openai_server.py,         |
 |   anthropic_adapter.py, router.py, openai_disagg_server.py)          |
 |   tokenize / chat template / tool + reasoning parsers                |
 +------+---------------------------------------------------------------+
        |  LLM API  (tensorrt_llm/llmapi, _torch/llm.py, async_llm.py)
 +------v---------------------------------------------------------------+
 | PyExecutor worker, one per GPU rank (MPI or Ray)                     |
 |  _torch/pyexecutor/py_executor.py  (14,308 lines on main)            |
 |   loop: fetch -> _schedule -> prepare resources -> _forward_step     |
 |         -> _sample_async -> _update_requests / _process_previous_batch|
 |   +--------------------+  +-------------------+  +----------------+  |
 |   | Scheduler          |  | KVCacheManager    |  | Sampler        |  |
 |   | Python iface;      |  | V1: C++ (batch_   |  | TorchSampler   |  |
 |   | C++ Capacity +     |  | manager/kvCache   |  | (FlashInfer    |  |
 |   | MicroBatch (nano-  |  | Manager.cpp)      |  |  sampling ops) |  |
 |   | bind); scheduler_v2|  | V2: kv_cache/     |  +----------------+  |
 |   +--------------------+  +-------------------+                      |
 |   ModelEngine (model_engine.py): PyTorch model, CUDA graphs,         |
 |   torch.compile, attention backend chosen per model                  |
 +------+---------------------------------------------------------------+
        |
 +------v---------------------------------------------------------------+
 | Kernels: cpp/tensorrt_llm/kernels (38 sub-dirs), CUTLASS, DeepGEMM,  |
 | FlashMLA, Marlin, FlashInfer, CuTe-DSL; comms: NCCL, DeepEP, custom  |
 | all-reduce, userbuffers, NIXL/UCX for KV transfer                    |
 +----------------------------------------------------------------------+
```
Sources: directory listings from [S2]; process model from [S6] (checked 2026-11-25).

### 3.2 Request lifecycle, step by step
1. **Arrive.** `POST /v1/chat/completions` hits `trtllm-serve` (FastAPI). The chat template is
   applied and the prompt tokenized in the front-end process [S14], [S6] (checked 2026-11-25).
2. **Enqueue.** The LLM API hands the request to the PyExecutor of each rank
   (`executor_request_queue.py`, `waiting_queue.py`) [S2] (checked 2026-11-25).
3. **Prefix lookup.** The KV manager walks the radix tree of filled blocks. Matched blocks are
   reused instead of recomputed; partial-block reuse is on by default [S7] (checked 2026-11-25).
4. **Admit (capacity scheduler).** The default policy `GUARANTEED_NO_EVICT` admits a request only
   if KV for its whole output can be reserved, so it is never paused later [S2], [S9] (checked 2026-11-25).
5. **Build the step (micro-batch scheduler).** Generation requests go first, then context
   (prefill) chunks, until `max_batch_size` or `max_num_tokens` (default 8192) is hit. Inputs are
   packed with no padding; context tokens come first in the tensor [S8] (checked 2026-11-25).
6. **Prepare metadata.** Block tables and sequence lengths are written once per step into fixed
   buffers (`AttentionMetadata.prepare`) so CUDA graphs stay valid [S2], [S10] (checked 2026-11-25).
7. **Forward.** Pure-decode steps replay a captured CUDA graph per batch size; mixed steps use a
   "piecewise" graph with attention run eagerly [S10] (checked 2026-11-24, teardown).
8. **Sample.** `TorchSampler` samples on the GPU (FlashInfer ops) and copies tokens back
   asynchronously (`_sample_async`) [S2], [S3] (checked 2026-11-25).
9. **Overlap.** With the overlap scheduler (default on) the GPU already starts step n+1 while the
   CPU checks stop conditions and builds responses for step n. Cost: "one extra decoding step" [S9]
   (checked 2026-11-25).
10. **Stream and finish.** Detokenized pieces stream back as SSE. On finish, filled blocks stay in
    the radix tree for reuse until evicted by priority LRU or offloaded to host memory [S7]
    (checked 2026-11-25).

## 4. Key techniques and how TensorRT-LLM implements them
Paths are on `main` at commit `7f8c5a6` [S2] (checked 2026-11-25). Note: on `main`, attention
backends moved from `_torch/attention_backend/` (1.3.0 docs path) to `_torch/attention/backends/`;
the old path is now a shim that says "DO NOT ADD ANYTHING TO THIS FILE".

| Technique | How TRT-LLM does it | Where to read |
|---|---|---|
| Paged KV cache | Pool of fixed blocks; tokens/block a power of two > 1; several layers share one block; one pool per (window, KV-head count) [S7] | `cpp/tensorrt_llm/batch_manager/kvCacheManager.cpp`, `blockKey.cpp`; V2 in `batch_manager/kv_cache_manager_v2/` and `_torch/pyexecutor/kv_cache/kv_cache_manager_v2.py`, `page_table.py` |
| Prefix reuse (KV reuse) | Filled blocks enter a radix search tree; 256-bit cryptographic block hash; `cache_salt` per request isolates tenants; `copy_on_partial_reuse` option [S7] | `blockKey.cpp`, `kvCacheManager.cpp`; prefix-aware scheduling in `scheduler/prefix_wait_planner.py` |
| Eviction | Priority 0-100 (default 35), LRU within a priority; blocks below `secondary_offload_min_priority` are dropped, not offloaded [S7] | `batch_manager/evictionPolicy.cpp` (273 lines; `kMinPriority`, `kDefaultPriority`) |
| Host offload | `host_cache_size` bytes (default 0 = off); evicted blocks copied to pinned host and back on reuse [S7] | `kvCacheTransferManager.cpp`, `_torch/pyexecutor/kv_cache/host_memory.py` |
| In-flight (continuous) batching | Iteration-level; generation first; packed inputs; two budgets (`max_batch_size`, `max_num_tokens`) [S8] | `batch_manager/microBatchScheduler.cpp` (539 lines); Python mirror `PyMicroBatchScheduler` in `_torch/pyexecutor/scheduler/scheduler.py` |
| Admission policies | `GuaranteedNoEvictScheduler` (default), `MaxUtilizationScheduler` (may pause), `MaxRequestsScheduler`, `StaticBatchScheduler` [S2] | `batch_manager/capacityScheduler.cpp` (811 lines) |
| Chunked prefill | Every chunk except the last is a multiple of the block size; policies `EQUAL_PROGRESS`, `FIRST_COME_FIRST_SERVED`, `FORCE_CHUNK` [S8], [S2] | `scheduler/scheduler.py` (`ChunkingPolicy`) |
| Preemption | `MaxUtilization` can pause generation requests; new files suggest a v2 path | `scheduler/gen_preemption.py`, `scheduler/scheduler_v2.py` (contents not read: **unverified**) |
| Attention backends | `AttentionBackend.forward(...)` per layer + `AttentionMetadata.prepare()` per step; `TrtllmAttention` (default), `FlashInferAttention`, `VanillaAttention` (reference, "not recommended for production"), plus Triton prefill and sparse backends [S2], [S16] | `_torch/attention/backends/interface.py` (1,506 lines), `trtllm.py`, `flashinfer.py`, `vanilla.py`, `triton_prefill.py`, `ATTENTION_DEVELOPER_GUIDE.md` |
| Decode attention kernels | XQA (MQA/GQA decode), masked MHA, context FMHA, trtllm-gen kernels for Blackwell | `cpp/tensorrt_llm/kernels/xqaDispatcher.cpp`, `decoderMaskedMultiheadAttention/`, `contextFusedMultiHeadAttention/`, `trtllmGenKernels/`, `fmhaDispatcher.cpp` |
| CUDA graphs | One graph per decode batch size; piecewise graphs for mixed steps; a "breakable" variant [S10] | `_torch/pyexecutor/cuda_graph_runner.py` (3,614 lines), `breakable_cuda_graph_runner.py`, `_torch/compilation/` |
| Overlap scheduler | Launch step n+1 before CPU post-processing of step n; on by default; `disable_overlap_scheduler: true` turns it off [S9] | `py_executor.py`: `_executor_loop_overlap` vs `_executor_loop`, `_process_previous_batch` |
| Quantization | ModelOpt pre-quantized checkpoints; FP8 (tensor/block/rowwise), NVFP4, MXFP4, W4A16/W4A8 AWQ/GPTQ, FP8/NVFP4 KV [S12] | `kernels/quantization.cu`, `cutlass_kernels/`, `marlin/`, `fp8PerTokenQuant/`, `rmsNormFp4QuantKernels.cu` |
| Speculative decoding | `decoding_type`: `MTP`, `Eagle3`, `NGram`, `DraftTarget`, `PARD`, `DFlash`, `SA` (suffix automaton) [S17] | `_torch/speculative/` (42 files: `eagle3.py`, `mtp.py`, `ngram.py`, `draft_target.py`, `suffix_automaton.py`, `spec_tree_manager.py`); kernels in `kernels/speculativeDecoding/` |
| Parallelism | TP, PP, EP, DP-attention, CP, Wide-EP; rule `moe_tp × moe_ep = tp` [S11] | `_torch/distributed/`, `_torch/moe/`, `kernels/communicationKernels/`, `customAllReduceKernels.cu` |
| Disaggregated prefill/decode | Context servers + generation servers + an orchestrator; KV moved by NIXL over UCX (or Libfabric), RDMA/NVLink; layout converted when TP/PP differ [S15] | `serve/openai_disagg_server.py`, `serve/router.py`, `batch_manager/cacheTransceiver.cpp`, `cacheFormatter.cpp`, `_torch/disaggregation/` |
| Structured output | xgrammar / llguidance [S18] | `_torch/pyexecutor/guided_decoder.py`, `grammar_matcher.py`, `kernels/logitsBitmask.cu` |
| Reliability | Hang detector, error classification, GPU keep-alive | `_torch/pyexecutor/hang_detector.py`, `error_classification.py`, `gpu_keepalive.py` (contents **unverified**) |

**A detail worth noticing.** 1.4.0rc4 deprecates KV cache manager V1 and the C++ cache
transceiver [S3] (checked 2026-11-25). So NVIDIA is moving even more of the KV plumbing towards
the V2 manager, which has both a C++ and a Python backend [S7] (checked 2026-11-25).

## 5. Support matrix

### 5.1 Hardware and OS
| Item | Status | Source |
|---|---|---|
| Officially listed GPUs | Blackwell (B200, GB200, B300, GB300, DGX Spark), Hopper (H100, H200, GH200), Ada (L20, L40/L40S), Ampere (A100) | [S4] (checked 2026-11-25) |
| Rubin (sm107) | Preview in 1.3.0 | [S3] (checked 2026-11-25) |
| L4, RTX 4090, A10 | Not listed on the hardware page; same architectures as listed parts, so "probably works, not supported" (**unverified**) | [S4] (checked 2026-11-25) |
| Turing (T4) | Not listed; no quantization column for it | [S4], [S12] (checked 2026-11-25) |
| AMD / Intel / CPU | None | [S4] (checked 2026-11-25) |
| OS | Linux x86_64 and aarch64; "Tested on Ubuntu 24.04"; Windows deprecated since 0.18 | [S13], [S19] (checked 2026-11-25 / 2026-11-24) |

### 5.2 Models
46 architecture rows in the 1.3.0 supported-models page [S20] (checked 2026-11-24, teardown). The
`_torch/models/` folder on `main` has ~80 `modeling_*.py` files, incl. Llama, Qwen3/3.5/Next,
DeepSeek-V3/V4, GPT-OSS, Gemma 3/4, Mistral, Mixtral, Nemotron-H (hybrid Mamba), Phi, BART, BERT
and vision/audio encoders [S2] (checked 2026-11-25). Disaggregated serving: "only decoder-only
models are supported" [S15] (checked 2026-11-25).

### 5.3 Formats and quantization
- **Input format:** Hugging Face checkpoints (safetensors) and NVIDIA ModelOpt pre-quantized
  checkpoints, e.g. `nvidia/Llama-3.1-8B-Instruct-FP8`. No TensorRT engines any more; no GGUF [S12], [S5] (checked 2026-11-25).

| GPU | NVFP4 | MXFP4 | FP8 tensor | FP8 block | FP8 KV | NVFP4 KV | W4A16 AWQ/GPTQ | W4A8 AWQ/GPTQ |
|---|---|---|---|---|---|---|---|---|
| Blackwell sm100/103 | Y | Y | Y | Y | Y | Y | Y | Y |
| Rubin sm107 | Y | Y | Y | Y | Y | . | Y | Y |
| Blackwell sm120 | Y | Y | Y | . | Y | . | . | . |
| Hopper | . | . | Y | Y | Y | . | Y | Y |
| Ada | . | . | Y | . | Y | . | Y | Y |
| Ampere | . | . | . | . | Y | . | Y | . |
Source: [S12] (checked 2026-11-25). INT8 SmoothQuant and INT8 weight-only do not appear on the
current page (they belonged to the removed TensorRT path).

### 5.4 Parallelism
TP, PP, EP, DP-attention, CP, hybrid ETP, Wide-EP (tuned for GB200 NVL72), multi-node via Slurm +
`trtllm-llmapi-launch` [S11], [S14] (checked 2026-11-24, teardown).

## 6. API and deployment surface
| Surface | What | Source |
|---|---|---|
| Python | `from tensorrt_llm import LLM; LLM(model=...).generate(...)` | [S12] (checked 2026-11-25) |
| Server | `trtllm-serve <model> --config cfg.yaml`; `/v1/completions`, `/v1/chat/completions`, `/v1/responses`, `/v1/models`, `/health`, `/metrics` (beta, each stat returned once), `/version`, `/v1/embeddings` (encoder mode) | [S14] (checked 2026-11-25) |
| Anthropic Messages | New in 1.3.0 (`serve/anthropic_adapter.py`) | [S3], [S2] (checked 2026-11-25) |
| gRPC | Prototype `--grpc`, `--grpc-protocol smg|openengine` | [S14] (checked 2026-11-25) |
| Config | YAML via `--config` (alias `--extra_llm_api_options`); CLI flags win | [S14] (checked 2026-11-25) |
| Bench | `trtllm-bench prepare-dataset` + `throughput` / `latency` | [S21] (checked 2026-11-25) |
| Disagg | `trtllm-serve disaggregated -c disagg_config.yaml`; router type `kv_cache_aware` | [S15] (checked 2026-11-25) |
| Deploy | NGC container `nvcr.io/nvidia/tensorrt-llm/release:1.3.0`; pip wheel (needs CUDA 13.4, `libopenmpi-dev`); Triton Inference Server backend (`triton_backend/` folder); NVIDIA Dynamo as the datacenter orchestrator | [S13], [S15], [S1] (checked 2026-11-25) |

## 7. Performance

### 7.1 Published numbers (vendor claims)
All from NVIDIA's own performance overview: offline throughput, `trtllm-bench`, synthetic
1000-in/1000-out tokens unless noted, NVIDIA's ModelOpt checkpoints, mostly default settings.
NVIDIA says they "should not be considered as the peak performance" [S21] (checked 2026-11-25).

| Model | Precision | GPU | Parallel | ISL/OSL | Output tok/s/GPU (vendor claim) |
|---|---|---|---|---|---|
| Llama 3.3 70B | FP8 | H200 | TP2 | 1000/1000 | 2,587 |
| Llama 3.3 70B | FP8 | H100 | TP2 | 1000/1000 | 2,209 |
| Llama 3.3 70B | FP8 | H200 | TP2 | 8192/1024 | 537 |
| GPT-OSS 20B | FP8 | H100 | TP1 | 1000/1000 | 11,557 |
| Qwen3 30B-A3B | FP4 | B200 | TP1 | 1000/1000 | 26,971 |
| DeepSeek R1 0528 | FP4 | B200 | DEP4 | 1000/1000 | 6,463 |

How to read them: offline max throughput, not latency under a request rate. No small-GPU (L4,
A10) or 8B numbers are published, so there is no vendor number to compare a T4/L4 run against.
Independent same-hardware comparisons with vLLM/SGLang for 1.3.0: **not found** (unverified).

### 7.2 Known weaknesses
- **Lag of one step** from the overlap scheduler; spec-decoding examples turn it off [S9], [S17] (checked 2026-11-25).
- **Static pool split** for mixed attention windows, which the docs call "not optimal" [S7] (checked 2026-11-24, teardown).
- **Rough edges in rc builds**, e.g. 1.4.0rc4 lists incorrect output for DeepSeek-R1 FP4
  disaggregated serving on B300 with CUDA graphs, and startup failures for some GLM-5.2 and Kimi K3
  configs [S3] (checked 2026-11-25).
- **Cold-start KV transfer** in disagg mode is slower until connections warm up [S15] (checked 2026-11-25).
- **Heavy install**: ~60 pinned Python deps, CUDA 13.4, MPI [S13], [S18] (checked 2026-11-25 / 2026-11-24).
- **Fast churn**: long breaking-change lists per minor release (1.3.0 removed whole APIs; 1.4.0rc4
  changes checkpoint enums) [S3] (checked 2026-11-25).

## 8. Strengths, weaknesses, when to choose it
| Strengths | Weaknesses |
|---|---|
| Best-in-class NVIDIA kernels, FP8/FP4 first | NVIDIA-only, Linux-only, Ampere+ |
| Very complete KV cache (radix reuse, priorities, offload, salt) | Huge, fast-moving codebase (one 14k-line executor file) |
| Clean seams: attention backends, scheduler policies, spec-dec methods | Datacenter focus; consumer GPUs unlisted |
| Disaggregated serving and Wide-EP built in, Dynamo integration | Python control loop needs CUDA graphs + overlap to hide its cost |
| Day-0 support for many NVIDIA-partner models | Mixed licences, one prebuilt kernel archive (`internal_cutlass_kernels`) |

| Choose TensorRT-LLM when... | Choose something else when... |
|---|---|
| You run Hopper/Blackwell and want the last 10-30% of throughput (size of gap: **unverified**, depends on model) | You need AMD, Intel, CPU or Apple: vLLM, SGLang, llama.cpp |
| You serve big MoE models multi-node, FP4 on Blackwell | You run on a T4 or a laptop: llama.cpp, Ollama, vLLM |
| You already use NVIDIA Dynamo / Triton Inference Server | You want the broadest model zoo and community: vLLM |
| | You want agentic prefix-heavy workloads with easy hacking: SGLang |

## 9. What ULIE should take
| TRT-LLM idea | ULIE action | Kind | Maps to |
|---|---|---|---|
| Hot data structures in C++, control in Python | ULIE goes further: everything C++, one binary. Keep TRT-LLM's lesson that the *per-step* data structures must be fast | Do differently | D9, ADR-0003 |
| `AttentionBackend.forward` + `AttentionMetadata.prepare` once per step; buffers fixed after warm-up | Copy exactly for the ops registry: reference backend (like `VanillaAttention`) + own paged decode + FlashInfer | Copy the idea | D10, ADR-0004, ADR-0005 |
| `GUARANTEED_NO_EVICT` admission | Already planned as the "no-evict" mode; make it a named policy next to a max-utilisation policy | Copy the idea | ADR-0017 |
| Generation-first, `max_num_tokens` budget, chunk = multiple of block size | Same token-budget scheduler; adopt the block-aligned chunk rule (simplifies KV writes) | Copy the idea | ADR-0017 |
| Three chunking policies (equal progress, FCFS, force chunk) | Start with FCFS; keep `EQUAL_PROGRESS` as a later `Policy` | Copy later | ADR-0017 |
| Radix tree of blocks | ULIE picked a hash chain; TRT-LLM also hashes block keys, so a hash chain + optional tree is reasonable. Now M4 Should (FR-K20, D22) | Do differently | ADR-0016 |
| 256-bit cryptographic block hash + `cache_salt` | ADR-0016 uses a 64-bit hash plus a token compare on every hit; a cryptographic hash only if multi-tenant | Copy the idea | ADR-0016, ADR-0020 |
| Priority LRU (0-100, default 35) + offload threshold | Plain LRU in v1; leave a priority field in the block header for Phase 5 | Copy later | ADR-0016 |
| Host offload (`host_cache_size`) | Matches ULIE's Phase 5 pinned-host tier; copy the "minimum priority to offload" knob | Copy later | ADR-0016 |
| `free_gpu_memory_fraction` (0.9) and `max_tokens`, smaller wins | Same two knobs, same rule | Copy the idea | ADR-0016, D18 |
| Per-batch-size decode CUDA graphs; piecewise graphs for mixed steps | Decode graphs at end of Phase 2; piecewise only if profiling says so | Copy later | architecture 4.3 |
| Overlap scheduler | Now M4 Should in ULIE (FR-S21, D22); a C++ loop has less CPU time to hide, so measure first | Copy later | ADR-0017 |
| Speculative decoding: NGram / suffix automaton first, EAGLE later | Agrees with ULIE plan (n-gram first); suffix automaton is a cheap model-free extra | Copy later | ADR-0017 |
| Disaggregated serving (NIXL, cache formatter) | Skip in v1; keep only a KV export/import hook | Skip | architecture 4.3 |
| FlashInfer as a dependency | Reuse as the NVIDIA fast path if spike S1 passes; TRT-LLM depends on it too | Reuse | D10 |
| `trtllm-bench` / `trtllm-serve` | One "NVIDIA ceiling" run on a rented L4/L40S | Reuse (tool) | D20, ADR-0021 |
| Hang detector, error classification | Watchdog + error classes already planned | Copy the idea | architecture 4.3, ADR-0019 |
| Per-model, per-GPU, per-TP kernels, FP4, Wide-EP | Never | Skip | D12, D13 |
| `/metrics` that returns each stat to one caller | Do not copy: ULIE uses normal Prometheus counters | Do differently | ADR-0019 |

## 10. Hands-on study plan
TensorRT-LLM itself will not run on the Kaggle T4 (Turing, unlisted; CUDA 13.4 toolchain) [S4],
[S13] (checked 2026-11-25). So exercises 1-3 are CPU-only source and logic work, exercise 4 uses
the T4 for a FlashInfer kernel (the library TRT-LLM depends on), and exercise 5 is one paid run.

**Exercise 1 (CPU, 20 min): code tour of the step loop.**
```bash
mkdir -p ~/study && cd ~/study
git clone --depth 1 --filter=blob:none --sparse https://github.com/NVIDIA/TensorRT-LLM.git trtllm
cd trtllm && git sparse-checkout set tensorrt_llm/_torch/pyexecutor tensorrt_llm/_torch/attention \
  cpp/tensorrt_llm/batch_manager tensorrt_llm/serve
grep -n "def _executor_loop\b\|def _executor_loop_overlap\|def _schedule\b\|def _forward_step\b\|def _sample_async" \
  tensorrt_llm/_torch/pyexecutor/py_executor.py
grep -n "class .*Scheduler" cpp/tensorrt_llm/batch_manager/capacityScheduler.cpp
```
Write down, in 10 lines, what `_executor_loop_overlap` does differently from `_executor_loop`.

**Exercise 2 (CPU, 15 min): KV budget like `free_gpu_memory_fraction`.**
```bash
python3 - <<'EOF'
# bytes/token = 2 (K,V) * layers * kv_heads * head_dim * bytes_per_elem
models = {"Qwen3-0.6B": (28, 8, 128), "Llama-3.1-8B": (32, 8, 128)}  # from HF config.json; verify
for gpu, mem_gb, weights_gb in [("T4", 15, 1.2), ("L4", 24, 16)]:
    for name, (L, H, D) in models.items():
        per_tok = 2 * L * H * D * 2  # fp16
        free = (mem_gb - weights_gb) * 0.9 * 2**30  # TRT-LLM default fraction 0.9
        print(f"{gpu} {name}: {per_tok/1024:.0f} KiB/token, ~{free/per_tok:,.0f} tokens, "
              f"{free/per_tok/32:,.0f} blocks of 32")
EOF
```
(Weight sizes are rough; 8B on a T4 does not fit, which is the point.) Then redo it with FP8 KV.

**Exercise 3 (CPU, 1-2 h): a tiny priority-LRU block cache.** Read
`cpp/tensorrt_llm/batch_manager/evictionPolicy.cpp`, then write `prio_lru.py` (~80 lines): blocks
keyed by `sha256(parent_hash || tokens || salt)`, priority 0-100 (default 35), evict lowest priority
then oldest, only leaf blocks evictable. Test it:
```bash
python3 -m pytest -q prio_lru_test.py   # cases: reuse hit, salt miss, priority beats LRU, leaf-only eviction
```

**Exercise 4 (Kaggle T4, 1 h): FlashInfer paged decode vs a PyTorch reference.** FlashInfer claims
SM75 support [S22] (checked 2026-11-24, teardown); which kernels run on SM75 is **unverified**, which
is exactly what this tests (and it feeds ULIE spike S1).
```bash
pip install flashinfer-python   # pick a wheel matching Kaggle's torch/CUDA; check its docs first
python - <<'EOF'
import torch, flashinfer
print(torch.__version__, torch.cuda.get_device_name(0), flashinfer.__version__)
# Build a paged KV cache (page_size 16), run flashinfer.BatchDecodeWithPagedKVCacheWrapper
# (plan + run), compare with softmax(q @ k.T / sqrt(d)) @ v in fp32; report max abs error and ms.
EOF
```

**Exercise 5 (rented L4, ~2 h, ~$1-2): ceiling run and overlap on/off.** RunPod L4 is $0.44/h
community, $0.69/h secure [S23] (checked 2026-11-25). L4 is not on the official list, so treat
failure as a finding.
```bash
docker run --rm -it --ipc host --gpus all --ulimit memlock=-1 --ulimit stack=67108864 -p 8000:8000 \
  nvcr.io/nvidia/tensorrt-llm/release:1.3.0
# inside the container:
M=Qwen/Qwen2.5-1.5B-Instruct
trtllm-bench --model $M prepare-dataset --output data.jsonl token-norm-dist \
  --num-requests=500 --input-mean=512 --output-mean=256 --input-stdev=0 --output-stdev=0
echo "disable_overlap_scheduler: false" > on.yaml; echo "disable_overlap_scheduler: true" > off.yaml
trtllm-bench --model $M throughput --dataset data.jsonl --backend pytorch --config on.yaml
trtllm-bench --model $M throughput --dataset data.jsonl --backend pytorch --config off.yaml
trtllm-serve $M --port 8000 &   # then hit it with the same client ULIE will use (ADR-0021)
```
Record tokens/s for both configs, GPU, driver and container tag in the benchmark log.

## 11. Quiz
1. Why is "TensorRT-LLM" a misleading name in late 2026?
2. What does `GUARANTEED_NO_EVICT` promise, and what does it cost?
3. Why must every prefill chunk except the last be a multiple of the KV block size?
4. What does the overlap scheduler buy, and what is its price?
5. Why must `AttentionMetadata` buffers not be reallocated after warm-up?
6. Name two ways TRT-LLM keeps one tenant's cached prefix from serving another, or from being wrong.

<details>
<summary>Answers</summary>

1. Since 1.3.0 the TensorRT engine-build path is removed; models are PyTorch and TensorRT is not a dependency [S5].
2. Each admitted request has KV reserved for its full output, so it is never paused or evicted. Cost: fewer requests run at once, so lower peak throughput than `MaxUtilization` [S2].
3. So each chunk fills whole blocks; the next chunk starts on a fresh block, which keeps block tables and reuse simple [S8].
4. The GPU starts step n+1 while the CPU post-processes step n, hiding Python/CPU time and raising throughput. Price: one extra decoding step of latency/lag, and some features (some spec-dec examples) turn it off [S9], [S17].
5. CUDA graphs record fixed memory addresses; a new buffer would make replay read stale memory [S10].
6. A per-request `cache_salt` limits reuse to the same salt, and block keys use a 256-bit cryptographic hash so collisions are practically impossible [S7].
</details>

## 12. Sources
All checked 2026-11-25 unless marked otherwise.

| # | Source |
|---|---|
| S1 | [GitHub: NVIDIA/TensorRT-LLM](https://github.com/NVIDIA/TensorRT-LLM) (stars, forks, commits, licence badge, folders) |
| S2 | Source tree on `main`, commit `7f8c5a6` (sparse clone): [`_torch/pyexecutor`](https://github.com/NVIDIA/TensorRT-LLM/tree/main/tensorrt_llm/_torch/pyexecutor), [`_torch/attention/backends`](https://github.com/NVIDIA/TensorRT-LLM/tree/main/tensorrt_llm/_torch/attention/backends), [`_torch/speculative`](https://github.com/NVIDIA/TensorRT-LLM/tree/main/tensorrt_llm/_torch/speculative), [`cpp/tensorrt_llm/batch_manager`](https://github.com/NVIDIA/TensorRT-LLM/tree/main/cpp/tensorrt_llm/batch_manager), [`cpp/tensorrt_llm/kernels`](https://github.com/NVIDIA/TensorRT-LLM/tree/main/cpp/tensorrt_llm/kernels), [`serve`](https://github.com/NVIDIA/TensorRT-LLM/tree/main/tensorrt_llm/serve) |
| S3 | [Releases](https://github.com/NVIDIA/TensorRT-LLM/releases) (v1.3.0 and 1.4.0rc2-rc4 notes) |
| S4 | [Supported hardware (1.3.0)](https://nvidia.github.io/TensorRT-LLM/1.3.0/supported-hardware.html) |
| S5 | [TensorRT backend removal guide](https://github.com/NVIDIA/TensorRT-LLM/blob/main/docs/source/legacy/tensorrt-backend-removal.md) (checked 2026-11-24) |
| S6 | [Architecture overview](https://nvidia.github.io/TensorRT-LLM/developer-guide/overview.html) (checked 2026-11-24) |
| S7 | [KV cache system (1.3.0)](https://nvidia.github.io/TensorRT-LLM/1.3.0/features/kvcache.html) |
| S8 | [Paged attention, IFB and scheduler (1.3.0)](https://nvidia.github.io/TensorRT-LLM/1.3.0/features/paged-attention-ifb-scheduler.html) |
| S9 | [Overlap scheduler (1.3.0)](https://nvidia.github.io/TensorRT-LLM/1.3.0/features/overlap-scheduler.html) |
| S10 | [Torch compile and piecewise CUDA graph (1.3.0)](https://nvidia.github.io/TensorRT-LLM/1.3.0/features/torch_compile_and_piecewise_cuda_graph.html) (checked 2026-11-24) |
| S11 | [Parallelism (1.3.0)](https://nvidia.github.io/TensorRT-LLM/1.3.0/features/parallel-strategy.html) (checked 2026-11-24) |
| S12 | [Quantization (1.3.0)](https://nvidia.github.io/TensorRT-LLM/1.3.0/features/quantization.html) |
| S13 | [Installation guide (1.3.0)](https://nvidia.github.io/TensorRT-LLM/1.3.0/installation/installation-guide.html) |
| S14 | [trtllm-serve (1.3.0)](https://nvidia.github.io/TensorRT-LLM/1.3.0/commands/trtllm-serve/trtllm-serve.html) |
| S15 | [Disaggregated serving (1.3.0)](https://nvidia.github.io/TensorRT-LLM/1.3.0/features/disagg-serving.html) |
| S16 | [Attention (1.3.0)](https://nvidia.github.io/TensorRT-LLM/1.3.0/features/attention.html) (checked 2026-11-24) |
| S17 | [Speculative decoding (1.3.0)](https://nvidia.github.io/TensorRT-LLM/1.3.0/features/speculative-decoding.html) |
| S18 | [PyPI tensorrt-llm metadata](https://pypi.org/pypi/tensorrt-llm/json), [LICENSE](https://raw.githubusercontent.com/NVIDIA/TensorRT-LLM/main/LICENSE) (checked 2026-11-24) |
| S19 | [Release notes 0.17-0.21](https://nvidia.github.io/TensorRT-LLM/0.21.0/release-notes.html) (Windows deprecation; checked 2026-11-24) |
| S20 | [Supported models (1.3.0)](https://nvidia.github.io/TensorRT-LLM/1.3.0/models/supported-models.html) (checked 2026-11-24) |
| S21 | [Performance overview (1.3.0)](https://nvidia.github.io/TensorRT-LLM/1.3.0/developer-guide/perf-overview.html) (vendor numbers) |
| S22 | [FlashInfer repo](https://github.com/flashinfer-ai/flashinfer) / [PyPI](https://pypi.org/project/flashinfer-python/) (SM75 claim; checked 2026-11-24) |
| S23 | [RunPod pricing](https://www.runpod.io/pricing) |
| - | Earlier teardown: [../../engines/tensorrt-llm.md](../../engines/tensorrt-llm.md); ULIE context: [../../recommended-stack.md](../../recommended-stack.md), [../../../decisions.md](../../../decisions.md), [../../../architecture.md](../../../design-history/architecture.md) |
