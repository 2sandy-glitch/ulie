# Engine teardown: vLLM

**Status:** ✅ researched 2026-11-24 (draft, awaiting owner review) · **Study:** PagedAttention, continuous batching, KV cache, scheduling (V1 engine), model execution, distributed inference · **Reference for:** High-throughput LLM serving · **Settles (input to):** R1, R2, R4, R5
Deeper source read: [../landscape/engines/vllm.md](../landscape/engines/vllm.md).

## Plain-English summary
- vLLM is the reference open-source LLM server (Apache-2.0, about 97k GitHub stars). Its control logic is **Python on top of PyTorch**; the speed comes from **reused GPU kernels** (FlashAttention, FlashInfer, CUTLASS, Triton) plus its own CUDA kernels for the small pieces.
- Its big idea, **PagedAttention**, stores the KV cache in fixed-size blocks like OS memory pages. That stops memory waste and lets many more requests share one GPU. This idea is cheap to copy and is the heart of any serious engine. We should copy it.
- Its **scheduler** is simple to describe: every step it hands out a token budget, as a map `{request_id: tokens_this_step}`. Prefill, decode, chunked prefill and prefix caching all fit that one rule. We should copy this too.
- vLLM had to be **rewritten twice** (V1 engine in 2025, "Model Runner V2" in 2026) mainly because **Python CPU overhead** and feature tangles became the bottleneck. Lesson: keep the hot loop lean from day one, whatever the language.
- The mature fast attention kernels **do not run on a T4** (the free Kaggle/Colab GPU): FlashAttention-2 and FlashInfer need Ampere (8.0) or newer. vLLM falls back to a Triton kernel there. *(Correction 2026-11-27, from the cross-check: the CC ≥ 8.0 limit is **vLLM's own FlashInfer backend limit**, not the library's. FlashInfer itself lists "SM75 (Turing) and later" and names the T4 ([repo](https://github.com/flashinfer-ai/flashinfer)); which kernels work on sm75 from plain C++ is unverified and is spike S1. FlashAttention-2 does need Ampere. See [recommended-stack.md](../recommended-stack.md) C1 and decision D10.)* So on the hardware we can afford, writing our own attention kernel is a real need, not only a learning exercise.
- vLLM is **Linux only** (no native Windows). AMD is in-tree but needs its own kernel library and builds; Intel GPU is "basic"; TPU, Gaudi, Ascend and Apple GPU live in **separate plugin repos maintained by vendors**. Even vLLM does not support every platform equally.
- What we should copy as ideas: block KV manager with hashing prefix cache, token-budget scheduler, separate API process from engine core, a "platform" interface, CUDA graphs for decode. What we should do differently: a small C++ core with no PyTorch dependency, honest tiered platform support, and a smaller feature set.
- Recommendations in brief: R1 hybrid leaning C++ core (medium), R2 own LLM-specific kernels plus reused GEMM, with a slot for reused attention on newer GPUs (medium), R4 CUDA first but HIP-portable code (medium-high), R5 NVIDIA + CPU for v1, AMD next, others only as an interface (medium).

---

## Questions
1. How is vLLM built today (V1 engine, late 2026): processes, main classes, how a request flows?
2. How do PagedAttention, the KV cache manager and prefix caching work, and what is the minimum we need?
3. How does the scheduler do continuous batching, chunked prefill and preemption?
4. How does the model runner execute: persistent batch, CUDA graphs, torch.compile?
5. How does vLLM support AMD, Intel, CPU, TPU and others (the platform plugin system)? How equal is that support?
6. How does it do distributed inference (TP, PP, DP, EP, disaggregated prefill)?
7. What are its limits, especially against our six goals and our constraints (one developer, T4 GPUs, Windows)?
8. What should we **reuse**, **copy as an idea**, or **do differently**? What does this say about R1, R2, R4, R5?

## Sources
All checked 2026-11-24.

| # | Source | Type |
|---|---|---|
| S1 | Kwon et al., *Efficient Memory Management for LLM Serving with PagedAttention*, SOSP 2023, [arXiv:2309.06180](https://arxiv.org/abs/2309.06180) ([HTML](https://arxiv.org/html/2309.06180)) | Paper |
| S2 | [vLLM repo](https://github.com/vllm-project/vllm), [releases](https://github.com/vllm-project/vllm/releases), [`csrc/`](https://github.com/vllm-project/vllm/tree/main/csrc), [`vllm/v1/`](https://github.com/vllm-project/vllm/tree/main/vllm/v1) | Source code |
| S3 | [Architecture overview](https://docs.vllm.ai/en/latest/design/arch_overview.html) | Official docs |
| S4 | [vLLM V1 alpha blog](https://vllm.ai/blog/2025-01-27-v1-alpha-release) (27 Jan 2025) | Official blog |
| S5 | [Automatic prefix caching design](https://docs.vllm.ai/en/latest/design/prefix_caching.html) | Official docs |
| S6 | [Hybrid KV cache manager](https://docs.vllm.ai/en/latest/design/hybrid_kv_cache_manager.html) | Official docs |
| S7 | [CUDA graphs design](https://docs.vllm.ai/en/latest/design/cuda_graphs.html), [torch.compile design](https://docs.vllm.ai/en/latest/design/torch_compile.html) | Official docs |
| S8 | [Model Runner V2 design](https://docs.vllm.ai/en/latest/design/model_runner_v2/), [MRV2 blog](https://vllm.ai/blog/2026-03-24-mrv2) (24 Mar 2026) | Official docs/blog |
| S9 | [Plugin system](https://docs.vllm.ai/en/latest/design/plugin_system.html), [hardware plugin blog (Ascend)](https://vllm.ai/blog/2025-05-12-hardware-plugin) | Official docs/blog |
| S10 | [GPU install](https://docs.vllm.ai/en/latest/getting_started/installation/gpu.html), [CPU install](https://docs.vllm.ai/en/latest/getting_started/installation/cpu.html), [install index](https://docs.vllm.ai/en/latest/getting_started/installation/) | Official docs |
| S11 | [Attention backends](https://docs.vllm.ai/en/latest/design/attention_backends.html) | Official docs |
| S12 | [Optimization and tuning](https://docs.vllm.ai/en/latest/configuration/optimization.html) (preemption, chunked prefill, parallelism) | Official docs |
| S13 | [Parallelism and scaling](https://docs.vllm.ai/en/latest/serving/parallelism_scaling.html), [disaggregated prefill](https://docs.vllm.ai/en/latest/features/disagg_prefill.html) | Official docs |
| S14 | [Adding a model](https://docs.vllm.ai/en/latest/contributing/model/basic.html) | Official docs |
| S15 | [Fault tolerance API](https://docs.vllm.ai/en/latest/api/vllm/v1/fault_tolerance/), [forum: "V1 engine child process dies unnoticed"](https://discuss.vllm.ai/t/v1-engine-child-process-dies-unnoticed-check-health-is-a-no-op/856) | API docs / community |
| S16 | [v0.11.0 release notes mirror](https://newreleases.io/project/pypi/vllm/release/0.11.0) (V0 removal) | Secondary mirror |

---

## Findings

### Facts
| Item | Value | Source |
|---|---|---|
| Licence | Apache-2.0 | [S2](https://github.com/vllm-project/vllm) (checked 2026-11-24) |
| Popularity | ~97.4k GitHub stars | [S2](https://github.com/vllm-project/vllm) (checked 2026-11-24) |
| Latest release | v0.34.0, 16 Nov (year shown without a year on the page; 2026 inferred). v0.33.0 on 2 Nov, v0.32.0 on 18 Oct | [S2 releases](https://github.com/vllm-project/vllm/releases) (checked 2026-11-24) |
| Language split | Python control plane; C++/CUDA in `csrc/` (attention, cache, layernorm, RoPE, sampler, custom all-reduce, MoE, quantization, ROCm, CPU). Exact percentages: **unverified** (GitHub page did not return them) | [S2 csrc](https://github.com/vllm-project/vllm/tree/main/csrc) (checked 2026-11-24) |
| Engine | V1 is the only engine. V0 removal completed in v0.11.0 | [S16](https://newreleases.io/project/pypi/vllm/release/0.11.0) (secondary mirror; official page not reached) (checked 2026-11-24) |
| Model runner | v0.34.0 notes say Model Runner V2 is now the only GPU runner and V1 runner removed. The MRV2 design doc still calls it a "developer preview", so docs lag the code | [S2 releases](https://github.com/vllm-project/vllm/releases), [S8](https://docs.vllm.ai/en/latest/design/model_runner_v2/) (checked 2026-11-24) |
| Default KV block size | 64 tokens in v0.34.0 (was 16; paper also used 16) | [S2 releases](https://github.com/vllm-project/vllm/releases), [S1](https://arxiv.org/html/2309.06180) (checked 2026-11-24) |
| OS | Linux only. "vLLM does not support Windows natively" (WSL suggested) | [S10 GPU](https://docs.vllm.ai/en/latest/getting_started/installation/gpu.html) (checked 2026-11-24) |
| Python | 3.11 to 3.14; ROCm and XPU wheels for 3.14 only | [S10 GPU](https://docs.vllm.ai/en/latest/getting_started/installation/gpu.html) (checked 2026-11-24) |
| CUDA build | CUDA 13.0 binaries by default; v0.32.0 last with CUDA 12.9 | [S10 GPU](https://docs.vllm.ai/en/latest/getting_started/installation/gpu.html) (checked 2026-11-24) |
| NVIDIA minimum | Compute capability 7.5 (T4, RTX 20xx) or higher | [S10 GPU](https://docs.vllm.ai/en/latest/getting_started/installation/gpu.html) (checked 2026-11-24) |

### Architecture: processes and request flow
vLLM V1 is **multi-process** ([S3](https://docs.vllm.ai/en/latest/design/arch_overview.html), checked 2026-11-24):

```
 HTTP client
     │
 API server process(es)      tokenize, multimodal loading, detokenize, stream (OpenAI API)
     │  ZeroMQ IPC
 EngineCore process          scheduler + KV cache manager; one per data-parallel rank
     │  (executor: multiprocessing single node, Ray optional multi node)
 Worker process ×N           one per GPU: model runner, weights, forward pass, CUDA graphs
     │
 Model (torch.nn.Module) → attention backend (FlashAttention / FlashInfer / Triton / ROCm / CPU)
```

- Process count = API servers + DP engine cores + N workers (+1 DP coordinator if DP > 1). Example: `-tp=4` gives 6 processes ([S3](https://docs.vllm.ai/en/latest/design/arch_overview.html)).
- **Why separate processes:** as GPUs got faster, CPU work (scheduling, input prep, detokenizing, streaming) became the bottleneck. Putting the busy loop in its own process lets CPU work overlap GPU work ([S4](https://vllm.ai/blog/2025-01-27-v1-alpha-release)).
- **Symmetric workers:** in V0 the scheduler lived in worker 0. V1 caches request state in workers and sends only diffs each step, so all workers look the same for 1 or many GPUs ([S4](https://vllm.ai/blog/2025-01-27-v1-alpha-release)).
- One request: API server tokenizes → EngineCore queues it → scheduler gives it tokens and KV blocks each step → workers run the forward pass and sample → token IDs return over ZMQ → API server detokenizes and streams.
- V1 claimed **up to 1.7× throughput over V0**, mostly from less CPU overhead, with nearly the same kernels ([S4](https://vllm.ai/blog/2025-01-27-v1-alpha-release)). This is the key evidence that the host-side loop, not only kernels, decides speed.

### PagedAttention and the KV cache manager
- **Problem (paper):** older systems reserved one contiguous KV region per request at its maximum length. Only **20.4%–38.2%** of KV memory held real token states ([S1](https://arxiv.org/html/2309.06180)).
- **Idea:** split each sequence's KV cache into fixed-size blocks; a **block table** maps logical blocks to physical blocks, like OS page tables. Waste is only the last, partly filled block, so "near-zero waste". Blocks can be **shared** between requests, with **copy-on-write** when parallel samples or beams diverge ([S1](https://arxiv.org/html/2309.06180)).
- **Result:** 2–4× throughput over FasterTransformer and Orca at the same latency ([S1](https://arxiv.org/abs/2309.06180)).
- **Today's manager** ([S5](https://docs.vllm.ai/en/latest/design/prefix_caching.html), [S6](https://docs.vllm.ai/en/latest/design/hybrid_kv_cache_manager.html), checked 2026-11-24):
  - One big pre-allocated pool, split into equal-size blocks. Each `KVCacheBlock` has `block_id`, `block_hash`, `ref_cnt`, and prev/next pointers for the free list.
  - v0.34.0 sizes the pool from memory free after warm-up ("extensible KV cache", on by default), so `gpu_memory_utilization` is no longer the usual knob ([S2 releases](https://github.com/vllm-project/vllm/releases)).
  - **Hybrid models** (sliding window + full attention, Mamba + attention, Llama 4 chunked attention) use "KV cache groups" that share one pool with one page size. Limits: only one page size; prefix-cache only for full attention plus one other type; the doc calls the feature "early stage".
- **Attention kernels** that read block tables are **not vLLM's own** on NVIDIA today: FlashAttention 2/3/4, FlashInfer, Triton and FlexAttention backends, picked automatically by priority ([S11](https://docs.vllm.ai/en/latest/design/attention_backends.html)).

### Automatic prefix caching
([S5](https://docs.vllm.ai/en/latest/design/prefix_caching.html), checked 2026-11-24)
- Each **full** block is hashed from (parent block hash, its tokens, extras such as LoRA ID, multimodal hash, cache salt). A chain of hashes = a prefix. Default hash `sha256` (since v0.11); `xxhash` is optional but has collision risk in multi-tenant use.
- Freed blocks keep their hash and go into an **LRU free queue** (doubly linked list, O(1) moves). Blocks of a finished request are appended in reverse order, because the tail block is least likely to be reused.
- On a new request: hash the prompt → look up matching blocks → bump `ref_cnt`, take them off the free queue → allocate the rest from the queue head (evicting old cached blocks).
- V1 says this costs "near-zero" even at 0% hit rate, so it is **on by default** ([S4](https://vllm.ai/blog/2025-01-27-v1-alpha-release)).
- Compared with SGLang's radix tree (see [sglang.md](sglang.md)): a hash table over block chains is simpler to build and fits the block allocator directly.

### Scheduler: continuous batching, chunked prefill, preemption
- **One rule:** no separate prefill and decode phases. A step's plan is a dict `{request_id: num_tokens}` under a token budget (`max_num_batched_tokens`) and a sequence cap (`max_num_seqs`). Chunked prefill, prefix caching and speculative decoding all fit this ([S4](https://vllm.ai/blog/2025-01-27-v1-alpha-release)).
- **Continuous batching:** requests join and leave the batch every step (the Orca idea, credited in [S1](https://arxiv.org/abs/2309.06180)).
- **Chunked prefill:** on by default "whenever possible". The scheduler first schedules all running decodes, then fills the remaining budget with prefill chunks. A smaller budget favours inter-token latency; a larger one favours TTFT and throughput ([S12](https://docs.vllm.ai/en/latest/configuration/optimization.html)).
- **Preemption:** when blocks run out, a request is pushed back and later **recomputed** (V1 default is `RECOMPUTE`, not `SWAP`) ([S12](https://docs.vllm.ai/en/latest/configuration/optimization.html)). Recompute is simpler: no CPU swap space, and prefix caching often makes the recompute cheap.
- **Async scheduling:** an async scheduler exists that schedules one step ahead to overlap CPU and GPU work ([API page](https://docs.vllm.ai/en/v0.22.0/api/vllm/v1/core/sched/async_scheduler/)). Whether it is the upstream default in v0.34: **unverified**.

### Model executor, model runner, CUDA graphs, torch.compile
- **Model interface:** every model is a `torch.nn.Module` with a uniform keyword-only constructor `(vllm_config, prefix)`. Models use vLLM's own layers (`QKVParallelLinear`, `RowParallelLinear`, `VocabParallelEmbedding`, `Attention`) so tensor-parallel sharding and quantization happen at load time, and implement `load_weights` from Hugging Face checkpoints ([S3](https://docs.vllm.ai/en/latest/design/arch_overview.html), [S14](https://docs.vllm.ai/en/latest/contributing/model/basic.html)). Inputs are **flattened**: all tokens of all requests in one 1-D batch with positions; no padding.
- **Persistent batch (V1):** keep input tensors across steps and apply diffs; use NumPy instead of Python loops ([S4](https://vllm.ai/blog/2025-01-27-v1-alpha-release)).
- **Model Runner V2 (2026):** the V1 runner had "fundamental design mistakes" and a file over 6,700 lines; MRV2's largest file is under 1,300 lines ([MRV2 blog](https://vllm.ai/blog/2026-03-24-mrv2)). Changes: each request owns a fixed row of state; per-step inputs are gathered from it; inputs (`input_ids`, positions, `seq_lens`) and most sampling are built **on the GPU with Triton**; block-table updates are staged diffs applied by one kernel; no CPU sync in the loop ([S8](https://docs.vllm.ai/en/latest/design/model_runner_v2/)).
- **CUDA graphs:** modes NONE, PIECEWISE, FULL, FULL_DECODE_ONLY, FULL_AND_PIECEWISE (default with piecewise compile). Graphs are captured for a set of batch sizes; a batch uses the smallest graph that fits, else runs eagerly. Each attention backend declares how much graph capture it supports ([S7](https://docs.vllm.ai/en/latest/design/cuda_graphs.html)).
- **torch.compile:** on by default. Dynamo captures the whole model; attention is a custom op where the graph is split ("piecewise"); Inductor compiles the pieces; results cached in `~/.cache/vllm/torch_compile_cache`. Everything is compiled before serving starts. Autotuning is off by default because it takes seconds to minutes ([S7](https://docs.vllm.ai/en/latest/design/torch_compile.html)).
- **Lesson:** a large part of vLLM's speed engineering is about **removing per-step host overhead** (graphs, GPU-side input prep, no syncs). For small models on a T4, GPU steps are short, so this overhead matters even more for us.

### Platform plugin system (AMD, Intel, TPU, CPU, others)
([S9](https://docs.vllm.ai/en/latest/design/plugin_system.html), [S10](https://docs.vllm.ai/en/latest/getting_started/installation/), checked 2026-11-24)
- Plugins load via Python `entry_points`. Groups: `vllm.platform_plugins`, `vllm.general_plugins` (out-of-tree models), `vllm.io_processor_plugins`, `vllm.stat_logger_plugins`, `vllm.endpoint_plugins`.
- A **platform** subclasses `Platform` and provides: `device_type`, `check_and_update_config` (sets the worker class), `get_attn_backend_cls`, `get_device_communicator_cls`.
- A **worker** subclasses `WorkerBase` and must provide: `init_device`, `load_model`, `determine_available_memory`, `initialize_cache`, `get_kv_cache_layer_configs`, `initialize_from_config`, `execute_model`. Optional: graph warm-up, speculative decoding, LoRA, DP dummy batch.
- So the real "backend interface" in vLLM is about **five things**: device, memory probe, KV cache allocation, attention backend, collective communicator. This is a good, small checklist for our backend interface.

| Platform | Status in vLLM | Source (checked 2026-11-24) |
|---|---|---|
| NVIDIA CUDA | In-tree, first class; CC ≥ 7.5 | [S10 GPU](https://docs.vllm.ai/en/latest/getting_started/installation/gpu.html) |
| AMD ROCm | In-tree; ROCm ≥ 6.3; MI200/MI300/MI350, Radeon RX 7900/9000, Ryzen AI MAX; own attention backends (ROCM_AITER_FA etc.); v0.34 builds target ROCm 10.0 | [S10 GPU](https://docs.vllm.ai/en/latest/getting_started/installation/gpu.html), [S11](https://docs.vllm.ai/en/latest/design/attention_backends.html), [S2 releases](https://github.com/vllm-project/vllm/releases) |
| Intel GPU (XPU) | In-tree, "basic model inference and serving"; Data Center GPU and Arc; needs separate `vllm-xpu-kernels` | [S10 GPU](https://docs.vllm.ai/en/latest/getting_started/installation/gpu.html) |
| x86 CPU | Linux; AVX-512 recommended, AVX2 "limited features"; FP32/FP16/BF16 | [S10 CPU](https://docs.vllm.ai/en/latest/getting_started/installation/cpu.html) |
| ARM CPU | Linux; NEON required; "basic" | [S10 CPU](https://docs.vllm.ai/en/latest/getting_started/installation/cpu.html) |
| Apple silicon | CPU experimental, build from source; GPU via separate `vllm-metal` (MLX) plugin | [S10 CPU](https://docs.vllm.ai/en/latest/getting_started/installation/cpu.html) |
| Google TPU | Out-of-tree `tpu-inference` plugin (JAX + PyTorch) | [TPU docs](https://docs.vllm.ai/projects/tpu) |
| Intel Gaudi, Huawei Ascend, IBM Spyre, others | Out-of-tree plugins maintained by vendors/community | [Gaudi docs](https://docs.vllm.ai/projects/gaudi/), [Ascend docs](https://docs.vllm.ai/projects/ascend/en/v0.18.0/index.html) |
| Windows | Not supported natively | [S10 GPU](https://docs.vllm.ai/en/latest/getting_started/installation/gpu.html) |

**Key observation:** vLLM, with hundreds of contributors per release, still keeps most non-NVIDIA/AMD hardware **outside** its repo, maintained by the hardware vendors. Intel GPU and CPU are "basic". Platform breadth costs a lot even for them.

### Distributed inference
([S12](https://docs.vllm.ai/en/latest/configuration/optimization.html), [S13](https://docs.vllm.ai/en/latest/serving/parallelism_scaling.html), checked 2026-11-24)
- TP (Megatron-LM style), PP, DP, EP for MoE; context parallelism mentioned for prefill.
- Single node uses Python multiprocessing; multi node defaults to Ray (optional) or plain multiprocessing with `--nnodes`/`--headless`.
- Communication: NCCL (via PyTorch), plus own `custom_all_reduce.cu` in `csrc/` ([S2](https://github.com/vllm-project/vllm/tree/main/csrc)). Inter-node traffic is unencrypted.
- **Disaggregated prefill** (separate prefill and decode instances) through a **KV connector** with a scheduler-side and worker-side half; connectors: NIXL, LMCache, Mooncake, CPU offloading, others. Marked **experimental**, and "DOES NOT improve throughput", only latency control ([S13](https://docs.vllm.ai/en/latest/features/disagg_prefill.html)).
- For us: multi-GPU is out of reach on free T4s except Kaggle's 2×T4 (availability **unverified** here; see domain 8). Copy the TP layer idea (parallel linear layers), not the machinery.

### Reliability (goal 5)
- A `vllm/v1/fault_tolerance` module with an `EngineCoreSentinel` and `engine_recovery_timeout_sec` now exists ([S15](https://docs.vllm.ai/en/latest/api/vllm/v1/fault_tolerance/)). How complete it is: **unverified** (no user guide found).
- A community thread reported that a dead EngineCore child could go unnoticed with `check_health()` a no-op ([S15 forum](https://discuss.vllm.ai/t/v1-engine-child-process-dies-unnoticed-check-health-is-a-no-op/856)); it may predate the new module.
- Lesson: the multi-process split gives a natural **isolation boundary** (API process survives engine crash), relevant to R9. Supervision and restart must be designed in, not added later.

### What it does well / its limits
| Does well | Limits (against our goals) |
|---|---|
| Throughput: PagedAttention + continuous batching + chunked prefill + prefix caching, all on by default | Linux only; no native Windows (goal 3) |
| Broad model support (hundreds of architectures) via a uniform model interface | Heavy dependency stack: PyTorch, Triton, FlashInfer, CUDA-version-pinned wheels; large images |
| Reuses best kernels per GPU generation and picks them automatically | Feature-heavy and fast-moving: two big rewrites in ~2 years; docs lag code (MRV2 "preview" vs "only runner") |
| Clean platform plugin interface; vendors maintain their own backends | Non-NVIDIA platforms uneven: Intel/CPU "basic", others out-of-tree |
| Multi-process design overlaps CPU and GPU work | Startup is slow-ish (compile + graph capture); autotune takes minutes |
| Huge community; a reference to benchmark against | Hard to read as a learner: abstractions grown for scale, not clarity |

### Hands-on
Not run yet (no GPU in this research step). Plan, to follow the [benchmark protocol](../../design-history/benchmarking.md):
- Kaggle or Colab T4, vLLM v0.34.x, Qwen2.5-0.5B-Instruct and 1.5B in **FP16** (T4 has no fast BF16).
- Expect the `TRITON_ATTN` backend on T4 (FlashAttention needs CC ≥ 8.0). This is an **inference from the backend table, unverified**; confirm in the startup log ([S11](https://docs.vllm.ai/en/latest/design/attention_backends.html)).
- Measure TTFT, ITL, throughput at 1/8/32 concurrent; KV blocks available; startup time with and without compile cache. These numbers become our baseline for R13.

---

## Options
For each decision, the options this teardown supports. Effort is for one developer.

### R1. Core language
| Option | Effort | Performance | Portability | Learning value | Evidence from vLLM |
|---|---|---|---|---|---|
| A. Python + PyTorch (vLLM style) | Low | High with reused kernels, but host overhead needs lots of work (V1, MRV2 rewrites) | Linux in practice; PyTorch on Windows works but kernel libs (Triton, FlashInfer) do not | Medium: mostly glue | Proves Python control plane can be state of the art, at the cost of years of overhead fighting |
| B. All C++, no Python at runtime (D6) | High (2–3×) | Low host overhead by default | Best: one binary, Windows, ARM | Very high | vLLM's hard problems (host overhead, CPU/GPU overlap) disappear or shrink; but cannot reuse PyTorch-based kernels or model code directly |
| C. C++ core library + Python bindings / optional Python API layer | Medium-high | Same as B in the hot loop | Good: core is portable; Python layer optional | High | Matches vLLM's lesson (keep the loop lean) and the brief's "Python API server first" |

### R2. GPU kernels
| Option | Effort | Performance | Works on T4? | Learning value |
|---|---|---|---|---|
| A. Reuse everything (FlashAttention/FlashInfer + cuBLAS) | Low-medium (C++ integration of FlashInfer/FA without PyTorch is work; FlashInfer C++ header API availability **unverified**) | Best on Ampere+ | **No**: FA2 needs CC ≥ 8.0, FlashInfer native 8.x–9.x ([S11](https://docs.vllm.ai/en/latest/design/attention_backends.html)) | Low |
| B. Own everything incl. GEMM | Very high | Poor GEMM for months | Yes | Highest, but GEMM is a project of its own |
| C. Vendor GEMM (cuBLAS/hipBLAS, D7) + own LLM-specific kernels (attention, norms, RoPE, KV write, sampling) + slot for reused attention later | Medium | Good on T4; behind FA/FlashInfer on newer GPUs until optimised | Yes | High, and the core technique of modern engines |

vLLM itself is option C+A: it reuses attention and GEMM but still writes its own norms, RoPE, KV-cache, sampler and all-reduce kernels in `csrc/` ([S2](https://github.com/vllm-project/vllm/tree/main/csrc)).

### R4. GPU backends at start
| Option | Effort | Risk | Evidence |
|---|---|---|---|
| A. NVIDIA + AMD from day one (HIP single source) | High: two toolchains, rented AMD GPU for every test | Slows the first milestone; no free AMD GPU | vLLM's AMD path needs its own attention backends (AITER), its own builds and images ([S10](https://docs.vllm.ai/en/latest/getting_started/installation/gpu.html), [S11](https://docs.vllm.ai/en/latest/design/attention_backends.html)) |
| B. CUDA only, AMD in "phase 4" | Low now | AMD may need rework if code is CUDA-specific | Brief's plan |
| C. CUDA first, but HIP-portable code and a backend interface from day one; AMD validated at a later milestone | Low-medium | Small | vLLM's platform interface shows the seams to design for |

### R5. Platform scope
| Option | Effort | Evidence |
|---|---|---|
| A. Everything in the brief (Intel GPU/OpenVINO, Metal/MLX, ARM, Qualcomm NPU) | Impossible for one person | vLLM itself pushes TPU/Gaudi/Ascend/Metal out-of-tree; Intel GPU is "basic" |
| B. NVIDIA + AMD + CPU; Metal later; no Intel/NPU (earlier decision) | Medium | Plausible |
| C. Tiered: Tier 1 NVIDIA + CPU (x86, ARM); Tier 2 AMD; Tier 3 "interface-ready" (Intel, Metal, NPU, built only if time or a contributor appears) | Medium | Mirrors vLLM's in-tree vs plugin split, scaled down |

---

## Recommendation

### Decisions
| # | Recommendation | Confidence | Why (from this teardown) |
|---|---|---|---|
| **R1** | **Option C: C++ core (engine loop, scheduler, KV manager, backend interface, kernels) as a library; Python allowed for bindings, tools and, if wanted, an early API layer; no Python required at runtime.** Keeps D6's core; softens "no Python at all" toward the brief | **Medium** (this is one input; domains 1, 9, 10 must confirm) | vLLM's two rewrites were driven by Python host overhead; a C++ loop avoids that by default and fits Windows (vLLM has none). But vLLM proves Python glue is fine at the edges (API, tokenization in a separate process), so banning it everywhere has no evidence behind it |
| **R2** | **Option C: vendor GEMM (cuBLAS/hipBLAS) + own LLM-specific kernels; keep an attention-backend interface so FlashInfer/FlashAttention can be plugged in on Ampere+ later and benchmarked against ours** | **Medium** | The mature attention kernels do not run on a T4 ([S11](https://docs.vllm.ai/en/latest/design/attention_backends.html)), our main GPU, so we need our own anyway. vLLM still writes its own small kernels too. The brief's "reuse" advice holds for GEMM and comms, where there is no compelling reason to build |
| **R4** | **Option C: CUDA first; write kernels HIP-portable (hipify-friendly, no CUDA-only libraries in core paths); AMD validated in a later milestone on a rented GPU** | **Medium-high** | Close to the brief. vLLM's AMD support needed its own kernels and builds: not free even with one HIP source. No free AMD GPU exists for daily work (cloud price: see domain 1; **unverified** here) |
| **R5** | **Option C: Tier 1 NVIDIA + CPU (x86, ARM Linux); Tier 2 AMD; Tier 3 interface-only for Intel GPU/OpenVINO, Metal, NPUs** | **Medium** | vLLM, with a large team, keeps most platforms out-of-tree and calls Intel/CPU support "basic". The brief's wide list is right as a *design target* for the interface, wrong as a v1 build target |

### Reuse / abstract / build
"Reuse" = use the library. "Abstract" = define our own interface, with a reused or own implementation behind it. "Build" = write it ourselves. "Copy idea" = build ourselves, following vLLM's design.

| Component | Choice | What and why |
|---|---|---|
| KV cache block manager (PagedAttention memory) | **Build (copy idea)** | Block pool, block tables, ref counts, free list. Core learning; small code; no reusable C++ library exists outside engines |
| Prefix cache | **Build (copy idea)** | vLLM's chained block hashes + LRU free queue; simpler than a radix tree |
| Scheduler | **Build (copy idea)** | Token budget `{request: tokens}`, decode-first then prefill chunks, recompute preemption |
| Hybrid KV groups (sliding window, Mamba) | **Defer** | vLLM calls it early stage; needed only with R6 model scope |
| Process split (API vs engine core) | **Abstract** | Keep engine as a library behind a queue interface, so it can run in-process first and in a separate process later (R9) |
| Model runner / persistent batch | **Build (copy idea from MRV2)** | Fixed row of state per request; flattened token batch; GPU-side input prep; no sync in loop |
| CUDA graphs for decode | **Build (later)** | Capture for a few batch sizes; copy vLLM's "smallest graph that fits" dispatch |
| torch.compile-style fusion | **Skip** | Needs PyTorch; hand-fuse a few kernels instead |
| GEMM | **Reuse** | cuBLAS(Lt) / hipBLAS(Lt); CPU via an established BLAS/oneDNN (domain 1) |
| Attention kernel | **Abstract** | Own paged-attention kernel (needed on T4); slot for FlashInfer/FA on Ampere+ |
| Norm, RoPE, KV write, sampling kernels | **Build** | Small, LLM-specific, high learning value; vLLM writes these too |
| Backend / platform interface | **Abstract** | Copy vLLM's checklist: device init, memory probe, KV allocation, attention backend, communicator |
| Model definitions | **Build** (few) | Uniform model interface; parallel-linear layer types for later TP |
| Distributed comms | **Reuse (later)** | NCCL/RCCL; no own all-reduce |
| Disaggregated prefill / KV connectors | **Skip** for v1 | Experimental even in vLLM; no throughput gain |
| Platform plugins for Intel/Metal/NPU | **Defer** | Interface-ready only (R5) |
| vLLM itself | **Reuse as baseline** | Benchmark target and correctness reference (R13) |

### What to do differently from vLLM
1. **No PyTorch dependency in the core.** Smaller install, Windows possible, and our own memory planning.
2. **Design the hot loop for zero host overhead from day one** (vLLM learned this in V1 and MRV2).
3. **Readable over feature-complete.** Fewer, well-tested features; each one benchmarked.
4. **Honest tiers** instead of a long hardware list.
5. **Supervision built in** (health, restart of engine process), not bolted on.

## Impact on the PRD
- **Add:** KV cache manager requirement: paged blocks, block tables, ref counts, LRU free list, configurable block size (vLLM moved 16 → 64; pick by benchmark).
- **Add:** scheduler requirement: token budget per step, decode-first policy, chunked prefill, recompute preemption, `max_num_seqs` and `max_batched_tokens` limits.
- **Add:** prefix caching via chained block hashes (Phase 2 or 3, not Phase 5 as in the brief: it is cheap once blocks exist).
- **Add:** backend interface with the five vLLM-derived methods; attention backend selection by capability (fall back to own kernel).
- **Add:** T4 (CC 7.5) as a named Tier 1 GPU target; FP16 as the T4 default dtype; note that FlashAttention-2 cannot be used there (FlashInfer on sm75: see the correction above and spike S1).
- **Add:** a performance requirement on host overhead per step (e.g. measure CPU time per decode step), since it dominates for small models.
- **Change:** R1 to "C++ core, Python optional"; R4 to "CUDA first, HIP-portable"; R5 to the tier table above (pending owner review and domains 1, 9, 10).
- **Drop for v1:** disaggregated prefill, torch.compile-style graph compilation, hybrid KV groups, multi-node.
- **Risks:** own attention kernel slower than FA on Ampere+ (mitigate with the backend slot); CUDA graph capture complexity; vLLM moves fast, so benchmark numbers must record exact versions.
- **Open questions:** see the structured list returned with this note (FlashInfer C++ usage without PyTorch; Kaggle 2×T4 for TP; async scheduling default; how much of `fault_tolerance` works).
