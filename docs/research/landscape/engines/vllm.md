# Engine deep dive: vLLM

**Status:** researched 2026-11-26 (draft, awaiting owner review) · **Builds on:** the earlier
teardown [../../engines/vllm.md](../../engines/vllm.md) (24 Nov 2026), which holds the R1-R5
evidence (process split, plugin system, platform table, options). This note does not repeat it.
It goes into the source: how the scheduler, block pool, engine loop and Model Runner V2 are
written, what changed since 24 Nov, and how to study vLLM hands-on.

Source code was read from a sparse shallow clone of `main` at commit
[`b7186d1`](https://github.com/vllm-project/vllm/commit/b7186d137addf271d4dd24c8d73c9985437baddc)
(committed 2026-11-25), called "@b7186d1" below. File paths are relative to the repo root;
line numbers are at that commit. "Own reading" means I read the code myself; nobody else has
confirmed my reading. "Vendor claim" means the number comes from the vLLM team or a company
selling something, with no independent check.

## 1. Plain-English summary
- **What it is.** The most-used open-source LLM server. A Python control plane (scheduler, KV
  manager, API server) on top of PyTorch, with speed coming from reused kernels (FlashAttention,
  FlashInfer, Triton, CUTLASS) and its own small CUDA kernels.
- **Three processes.** An API server (HTTP, tokenize, detokenize), an `EngineCore` (scheduler +
  KV cache manager, one busy loop) and one worker per GPU (model runner). They talk over ZeroMQ
  with msgpack.
- **The scheduler has no "prefill phase".** Each request just has "tokens computed so far" and
  "tokens known so far". Each step, the scheduler hands out tokens to close that gap under one
  budget. Chunked prefill, prefix caching and speculative decoding all fall out of this one rule.
- **The KV cache is a pool of fixed blocks.** Block 0 is a reserved "null block". Free blocks sit
  in a hand-written doubly linked list that is also the LRU eviction order for the prefix cache.
- **Model Runner V2 (MRV2) is now the only GPU runner** (v0.34.0, 16 Nov 2026). It builds step
  inputs on the GPU with Triton kernels and never waits on the GPU inside the loop.
- **Async scheduling is on by default.** The engine schedules step n+1 while step n runs on the
  GPU (depth 2). This removes the GPU idle gaps that Python overhead used to cause.
- **On a T4 it falls back.** FlashAttention needs sm80+. FlashInfer is gated to sm80+ in vLLM
  right now because of a T4 shared-memory bug. So on a T4 vLLM uses its Triton attention kernel.
  vLLM's original hand-written CUDA PagedAttention kernel no longer exists for NVIDIA.
- **For ULIE:** port the scheduler rule and the block pool almost line for line into C++; copy
  MRV2's "state rows + GPU-side input prep + no sync" model runner; copy async scheduling later;
  skip torch.compile, the plugin machinery and the long admin API.

**Everyday analogy.** vLLM is a **busy restaurant kitchen with a head chef and a ticket rail**.
Waiters (API server) take orders and carry plates; they never cook. The head chef (EngineCore)
looks at the rail every few seconds and decides how many bites of each order to cook this round
(the token budget). Cooks (GPU workers) only cook what the chef says. Pans (KV blocks) are
numbered and shared; a pan that held today's soup base stays on the shelf, labelled, in case the
next order needs the same base (prefix cache). If the kitchen runs out of pans, the newest order
is scraped and started again later (recompute preemption). The 2026 trick: the chef writes the
next round's tickets while the cooks are still cooking this round (async scheduling).

## 2. Facts
| Item | Value | Source |
|---|---|---|
| Maker | vLLM project (started at UC Berkeley Sky Lab); now a large community project; README says "over 2000 contributors" | [repo](https://github.com/vllm-project/vllm) (checked 2026-11-26) |
| Licence | Apache-2.0; SPDX headers in every file | [repo](https://github.com/vllm-project/vllm), `vllm/version.py` @b7186d1 (checked 2026-11-26) |
| Languages | Python (control plane, models, Triton kernels); C++/CUDA in `csrc/` (norms, RoPE, cache writes, sampler, all-reduce, MoE, quantization, CPU kernels, ROCm attention). GitHub language split: not shown, **unverified** | repo tree @b7186d1 |
| Latest version | **v0.34.0, 16 Nov 2026** (marked Latest). Tag `v0.34.1rc0` exists, no final v0.34.1 yet. Cadence: v0.32.0 18 Oct, v0.33.0 2 Nov, v0.34.0 16 Nov, so a release about every two weeks | [releases](https://github.com/vllm-project/vllm/releases), `git ls-remote --tags` (checked 2026-11-26). The releases page shows no year; 2026 is inferred from tags and commit dates |
| Activity | 97.6k stars, 25.3k forks, 26,276 commits, about 3k open issues and 5k+ open PRs | [repo](https://github.com/vllm-project/vllm) (checked 2026-11-26) |
| Runtime needs | Linux only; Python 3.11-3.14; PyTorch 2.14 (v0.33+); CUDA 13.0 wheels (CUDA 12.9 wheels dropped in v0.33.0) | [releases](https://github.com/vllm-project/vllm/releases), [GPU install](https://docs.vllm.ai/en/latest/getting_started/installation/gpu.html) (checked 2026-11-26) |
| Main use | High-throughput multi-user serving on data-centre GPUs; also offline batch (`LLM` class) and RL rollouts (weight-update routes) | [arch overview](https://docs.vllm.ai/en/latest/design/arch_overview.html), routes in `vllm/entrypoints/` @b7186d1 |

**Changed since the 24 Nov teardown.** No new release. Stars 97.4k → 97.6k. New from reading
source: FlashInfer is gated off on sm75 (section 4.6); async scheduling is on by default
(section 4.3); the legacy NVIDIA PagedAttention CUDA kernel is gone (section 4.6).

## 3. Architecture

```
 clients (openai SDK, anthropic SDK, curl, gRPC)
        │  HTTP/1.1 + SSE  (or gRPC with `vllm serve --grpc`)
 ┌──────▼──────────────────────────────────────────────────────────────────────┐
 │ API server process ×A   vllm/entrypoints/openai/api_server.py (FastAPI)     │
 │  chat template + tokenize (InputProcessor) · AsyncLLM · OutputProcessor     │
 │  incremental detokenize · stop strings · logprobs · SSE stream              │
 └──────┬───────────────────────────────▲──────────────────────────────────────┘
        │ ZMQ ROUTER  (msgpack,          │ ZMQ PULL  (EngineCoreOutputs,
        │ EngineCoreRequest)             │ token ids only)
 ┌──────▼───────────────────────────────┴──────────────────────────────────────┐
 │ EngineCore process ×DP   vllm/v1/engine/core.py  run_busy_loop()             │
 │  ┌─────────────────────┐   ┌──────────────────────────────────────────────┐  │
 │  │ Scheduler           │──▶│ KVCacheManager → KVCacheCoordinator          │  │
 │  │ sched/scheduler.py  │   │ → SingleTypeKVCacheManager (per layer group) │  │
 │  │ waiting / running   │   │ → BlockPool (free list, hash→block map)      │  │
 │  └────────┬────────────┘   └──────────────────────────────────────────────┘  │
 │           │ SchedulerOutput (new reqs in full, running reqs as diffs)        │
 │  Executor (multiprocessing, or Ray)                                          │
 └───────────┼──────────────────────────────────────────────────────────────────┘
             │ shared-memory broadcast to all workers
 ┌───────────▼──────────────────────────────────────────────────────────────────┐
 │ Worker process ×(TP×PP×DP)   v1/worker/gpu/model_runner.py (MRV2)            │
 │  request state rows · Triton input prep · BlockTables (staged writes)        │
 │  CUDA graphs (FULL / PIECEWISE) · torch.compile'd nn.Module                  │
 │  attention backend: FLASH_ATTN | FLASHINFER | TRITON_ATTN | ROCm | CPU …     │
 │  sampler (Triton, Gumbel-max) → sampled ids copied to host on a side stream  │
 └──────────────────────────────────────────────────────────────────────────────┘
```

Process count is `A + DP + N` (+1 DP coordinator if DP > 1). `vllm serve -tp=4` gives 6
processes; `-tp=2 -dp=4` gives 17 ([arch overview](https://docs.vllm.ai/en/latest/design/arch_overview.html), checked 2026-11-26).
The ZMQ socket types and msgpack encoder are in `vllm/v1/engine/core_client.py` (lines 691-768
@b7186d1, own reading).

**Life of one request** (own reading of @b7186d1):

| # | Where | What happens |
|---|---|---|
| 1 | API server | FastAPI route parses JSON, applies the chat template, tokenizes (`v1/engine/input_processor.py`), builds an `EngineCoreRequest` |
| 2 | `core_client.py` | msgpack-encodes it and sends it over ZMQ to an engine core (least-loaded if several) |
| 3 | `core.py` `_process_input_queue` | Engine core drains its input queue, calls `scheduler.add_request` → request goes into `waiting` |
| 4 | `scheduler.py` `schedule()` (line 727) | Running requests first, then waiting ones. For a new request: look up prefix-cache hits, allocate blocks, assign `num_new_tokens` (maybe a chunk) |
| 5 | `core.py` `step()` (line 709) | `execute_model(scheduler_output, non_block=True)`; with async scheduling the next `schedule()` runs before this result is read |
| 6 | Worker, `model_runner.py` | `add_requests` / `update_requests` apply the diff to state rows; `prepare_inputs` builds `input_ids`, positions, `seq_lens`, slot mappings on the GPU; forward pass (graph replay if the batch fits a captured size); `sample_tokens` |
| 7 | `scheduler.py` `update_from_output` (line 2387) | Append sampled ids, check stop/length, free blocks of finished requests, cache newly full blocks |
| 8 | API server `OutputProcessor` | Detokenize incrementally, check stop strings, emit an SSE chunk; on finish, send `[DONE]` |

## 4. Key techniques and how vLLM implements them

### 4.1 The scheduler: one rule, two queues
- **The rule**, in the code's own comment (`v1/core/sched/scheduler.py` lines 729-738): "There's no
  'decoding phase' nor 'prefill phase' in the scheduler. Each request just has the
  num_computed_tokens and num_tokens_with_spec." The scheduler assigns tokens so each request
  catches up.
- **Order** (own reading, lines 805 and 1064): first the `running` list, then the `waiting` queue.
  Both draw from `token_budget` (= `max_num_batched_tokens`) and the `max_num_seqs` cap.
- **Long prefill cap.** `long_prefill_token_threshold` stops one long prompt from eating the
  budget. New detail: the cap is **switched off when only one request exists**, "there is nobody
  to starve" (lines 785-798).
- **Default budgets depend on the GPU** (`vllm/engine/arg_utils.py` lines 3007-3042): for GPUs under
  70 GB (so T4, L4, A100) the server default is **2,048 batched tokens and 256 sequences**; H100/H200
  get 8,192; GPUs with 160 GB+ get 16,384. A comment says a larger budget *reduced* A100
  throughput (PR #17885). Lesson: the budget is a tuning knob, not "bigger is better".
- **Queues** (`sched/request_queue.py`): an abstract `RequestQueue` with `FCFSRequestQueue` (a
  `deque`) and a priority queue. `SchedulingPolicy` is `FCFS` or `PRIORITY`.
- **New in 2026: cache-aware admission** (opt-in, v0.34.0). Within a window of the waiting queue,
  requests whose prefix is already cached are admitted first, but only once the KV cache is at
  least 50% full (`config/scheduler.py`, `cache_aware_admission_threshold`). Below that it would
  change order "for no benefit".

### 4.2 Preemption: recompute, newest first
- When `allocate_slots` fails for a running request, the scheduler preempts **the last request in
  `running`** under FCFS, or the lowest priority (then latest arrival) under PRIORITY (lines
  928-985).
- `_preempt_request` (line 1867) frees all its blocks, sets `num_computed_tokens = 0`, marks it
  `PREEMPTED` and **prepends** it to `waiting`, so it is first in line again.
- There is no swap to CPU. Recompute is cheap when the prefix cache still holds its blocks:
  freed blocks keep their hash until something else reuses them.
- Async scheduling adds a wrinkle: tokens already "in flight" for a preempted request are marked
  stale and must not change its counters (lines 1895-1906). **For ULIE:** if we add overlap
  scheduling, preemption and cancellation must handle in-flight steps. Plan for it in ADR-0017.

### 4.3 The engine loop and async scheduling
- `EngineCoreProc.run_busy_loop` (`v1/engine/core.py` line 1832) is three lines: poll input queue,
  step, publish counts. `step()` is schedule → execute (non-blocking) → wait → `update_from_output`.
- **Async scheduling is on by default** unless the model is a pooling model, the executor cannot
  do it, or one ROCm DeepEP combination is used (`config/vllm.py` lines 1794-1821). Depth is 2: one
  step on the GPU, one scheduled ahead (`async_scheduling_depth`, `config/scheduler.py` line 280).
  The docstring says it "helps to avoid gaps in GPU utilization".
- `stream_interval` (default 1) lets the server batch several tokens per SSE message to cut host
  work at high load.
- This answers the 24 Nov open question ("is async scheduling the default?"): **yes**, own
  reading of @b7186d1.

### 4.4 The block pool and prefix cache
- `BlockPool` (`v1/core/block_pool.py`, 961 lines) owns every `KVCacheBlock`: `block_id`,
  `ref_cnt`, `block_hash` (only when the block is full and cached), prev/next free pointers.
- **Null block.** At start-up the first free block is popped and marked `is_null`; its ref count is
  never kept (lines 162-165). Padding slots and skipped sliding-window blocks point to it, so the
  kernels never see an invalid id. **ULIE should copy this**: one reserved block makes padding and
  CUDA-graph dummy runs safe.
- **Free list** = `FreeKVCacheBlockQueue` in `kv_cache_utils.py` (line 248): a hand-made doubly
  linked list "to support removing a block in the middle of the queue in O(1) time". It is also the
  LRU order: a cached block that gets a hit is unlinked from the middle.
- **Allocate** (`get_new_blocks`, line 681): pop n from the head; if a popped block still has a
  hash, evict that hash from the map first (`_maybe_evict_cached_block`).
- **Free** (`free_blocks`, line 812): decrement `ref_cnt`; at zero, blocks without a hash go to the
  **front** (evict first), hashed blocks to the **back** (keep longer). The caller passes blocks
  tail-first, because the tail of a sequence is the least likely to be shared.
- **Hash** (`hash_block_tokens`, `kv_cache_utils.py` line 747): `hash((parent_hash, tuple(tokens),
  extra_keys))`; `extra_keys` carry LoRA id, multimodal hashes and cache salt. Default algorithm
  is `sha256` over pickled data (`config/cache.py` line 273).
- **Partial blocks** can now be cached too (`cache_partial_block`, line 459): new since the
  paper, which only shared full blocks. Own reading; I did not trace when it is used.
- **Layer groups.** `KVCacheCoordinator` → `SingleTypeKVCacheManager` (3,374 lines) handles full
  attention, sliding window, chunked local attention and Mamba state as separate groups over one
  pool. This is the "hybrid KV cache manager" from the 24 Nov note, and it is big.
- **Default block size is 64** (`CacheConfig.DEFAULT_BLOCK_SIZE`, `config/cache.py` line 185); the
  Triton backend accepts any multiple of 16.

### 4.5 Model Runner V2 (the worker)
- `v1/worker/gpu/` has about 10.5k lines in total; `model_runner.py` is 2,681 lines. The MRV2 blog
  claimed the largest file was under 1,300 lines in March; it has doubled since as features
  returned ([MRV2 blog](https://vllm.ai/blog/2026-03-24-mrv2), checked 2026-11-26; line counts own measurement).
- **State rows.** "Each live request gets a stable row in a fixed-size state table for its active
  lifetime" ([MRV2 blog](https://vllm.ai/blog/2026-03-24-mrv2)). `add_requests` fills a row,
  `update_requests` applies diffs, `gather_batch_req_state` picks this step's rows.
- **GPU-side input prep.** `input_batch.py` holds Triton kernels such as
  `_prepare_prefill_inputs_kernel`, `_prepare_pos_seq_lens_kernel`,
  `_combine_sampled_and_draft_tokens_kernel` and `_post_update_kernel`. The CPU sends small diffs;
  the GPU builds the big tensors.
- **Block tables** (`block_table.py`) use `StagedWriteTensor` / `FusedStagedWriter`: block-table
  changes are queued on the host and applied by one fused kernel. Slot mappings are padded so each
  row starts 128-byte aligned.
- **CUDA graphs** (`cudagraph_utils.py`, 1,183 lines): captured per batch size at start-up;
  `capture_model` at line 1172. v0.33.0 notes claim MRV2 decode-only full graphs give **2.6×
  over eager** (vendor claim, model and GPU not stated in the notes).
- **Sampler**: Triton, Gumbel-max sampling that skips an explicit softmax ([MRV2 blog](https://vllm.ai/blog/2026-03-24-mrv2)).

### 4.6 Attention backends and what happens on a T4
- Backends live in `v1/attention/backends/` (about 30 files: `flash_attn.py`, `flashinfer.py`,
  `triton_attn.py`, `flex_attention.py`, `cpu_attn.py`, many `rocm_*`, MLA and Mamba variants).
- `CudaPlatform._get_backend_priorities` (`platforms/cuda.py` line 82) orders them by GPU
  generation. Each backend declares `supports_compute_capability` and its block sizes.
- `FLASH_ATTN` requires sm80+ (`flash_attn.py` line 551). `TRITON_ATTN` accepts any capability
  (`triton_attn.py` line 405).
- **FlashInfer is gated off on sm75.** `flashinfer.py` lines 835-843 say FlashInfer "supports SM75+,
  but is currently broken on SM75 (Turing)", pointing to
  [flashinfer#3620](https://github.com/flashinfer-ai/flashinfer/issues/3620), so vLLM raised the
  floor to sm80 "until that fix lands". The linked fix PR
  [#3621](https://github.com/flashinfer-ai/flashinfer/pull/3621) was **closed unmerged on 11 Sep
  2026**; the maintainer said #3526 "should have" fixed it. The bug: batch prefill with a paged KV
  cache over-sized its shared-memory tile and failed on the T4's 64 KB per-block limit (checked
  2026-11-26). **Whether current FlashInfer works on a T4 is unverified**; this is exactly what
  spike S1 must test.
- **The original PagedAttention CUDA kernel is gone for NVIDIA.** No `paged_attention_v1/v2` in
  `csrc/` except under `csrc/rocm/` (own grep @b7186d1). On NVIDIA, paged decode is done by
  FlashAttention, FlashInfer or the Triton "unified attention" kernel
  (`v1/attention/ops/triton_unified_attention.py`). So **on a T4 vLLM runs a Triton kernel** we
  can read as a reference for our own CUDA kernel.
- The log line that tells you which backend won: `"Using %s attention backend out of potential
  backends: %s."` (`platforms/cuda.py` line 551).

### 4.7 Plugins and platforms (only what is new)
- Five entry-point groups in `vllm/plugins/__init__.py` (lines 18-30): `general_plugins`,
  `io_processor_plugins`, `platform_plugins`, `stat_logger_plugins`, `endpoint_plugins`.
- In-tree platforms now: `cuda.py`, `rocm.py`, `xpu.py`, `cpu.py`, `zen_cpu.py` (AMD Zen CPU),
  `tpu.py` (`vllm/platforms/` @b7186d1). The `Platform` base class has **111 methods**
  (`platforms/interface.py`, own count). The 24 Nov note's "five things" checklist is the core; the
  rest is accumulated special cases. A warning for ULIE's `Device` interface (ADR-0005): keep it small.

## 5. Support matrix
| Area | Support | Source (checked 2026-11-26) |
|---|---|---|
| NVIDIA | sm75 (T4) and newer; best kernels on sm80+; NVFP4 KV on sm8x/sm90/sm12x | [GPU install](https://docs.vllm.ai/en/latest/getting_started/installation/gpu.html), [releases](https://github.com/vllm-project/vllm/releases) |
| AMD | In-tree; MI300X/MI355X, Radeon; ROCm 10.0 images (7.2 dropped in v0.34.0); own Octave/AITER kernels in `csrc/attention/octave_*` | [releases](https://github.com/vllm-project/vllm/releases), `csrc/` @b7186d1 |
| Intel GPU | In-tree XPU, basic | [GPU install](https://docs.vllm.ai/en/latest/getting_started/installation/gpu.html) |
| CPU | x86 (AVX-512 recommended, **AVX2 "limited features"**), ARM, PowerPC, RISC-V and s390x kernels in `csrc/cpu/`; FP32/FP16/BF16; Linux only | [CPU install](https://docs.vllm.ai/en/latest/getting_started/installation/cpu.html), `csrc/cpu/` @b7186d1 |
| Out-of-tree | TPU, Gaudi, Spyre, Ascend, Rebellions, Apple Silicon, MetaX, Iluvatar | [repo README](https://github.com/vllm-project/vllm) |
| OS | Linux only (WSL on Windows) | [GPU install](https://docs.vllm.ai/en/latest/getting_started/installation/gpu.html) |
| Models | 200+ Hugging Face architectures: dense, MoE, MLA, hybrid Mamba/linear attention, multimodal, embedding/pooling | [repo README](https://github.com/vllm-project/vllm) |
| Formats | Hugging Face safetensors (main), GGUF (listed as quantization) | [quantization docs](https://docs.vllm.ai/en/latest/features/quantization/) |
| Quantization on **Turing (T4)** | AWQ, GPTQ, Marlin (GPTQ/AWQ/FP8/FP4 weight-only), INT8 W8A8, bitsandbytes, GGUF. No FP8 W8A8 (needs sm89+) | [quantization docs](https://docs.vllm.ai/en/latest/features/quantization/) |
| Quantization on x86 CPU | AWQ, GPTQ, INT8 W8A8 | [quantization docs](https://docs.vllm.ai/en/latest/features/quantization/) |
| KV cache dtypes | FP16/BF16, FP8; NVFP4 and 4-bit ROCm caches new in v0.32 | [releases](https://github.com/vllm-project/vllm/releases) |
| Parallelism | TP, PP, DP, EP, context parallelism (prefill and decode); elastic EP; Ray or multiprocessing | [repo README](https://github.com/vllm-project/vllm), [releases](https://github.com/vllm-project/vllm/releases) |
| Speculative decoding | n-gram, suffix, EAGLE/EAGLE3, MTP, DFlash. Medusa and MLP speculator removed in v0.33.0 | [repo README](https://github.com/vllm-project/vllm), [releases](https://github.com/vllm-project/vllm/releases) |

## 6. API and deployment
- **Entry points:** `vllm serve <model>` (server), `LLM` class (offline batch), `vllm bench
  {serve,latency,throughput,startup,sweep}` (benchmarks), `vllm run-batch` (`entrypoints/cli/` @b7186d1).
- **Public routes** (own grep of `vllm/entrypoints/` @b7186d1): `/v1/chat/completions`,
  `/v1/completions`, `/v1/embeddings`, `/v1/responses`, `/v1/models`, Anthropic `/v1/messages`
  and `/v1/messages/count_tokens`, `/classify`, `/tokenize`, `/detokenize`, `/health`, `/ping`,
  `/load`, `/version`, `/metrics`. gRPC via `vllm serve --grpc`.
- **Admin routes** (`/sleep`, `/wake_up`, `/collective_rpc`, `/reset_prefix_cache`, weight updates)
  are registered only when `VLLM_SERVER_DEV_MODE` is set (`entrypoints/launchers/api_server/routers.py`
  line 46). That is a good pattern; ULIE's ADR-0020 already wants a separate admin key.
- **Pause semantics:** since v0.33.0, requests sent while generation is paused get HTTP 503
  ([releases](https://github.com/vllm-project/vllm/releases)).
- **Config:** every engine arg is a CLI flag (`engine/arg_utils.py`), plus a `--config` YAML file
  and many `VLLM_*` env vars. Same shape as ADR-0013.
- **Deployment:** official Docker images `vllm/vllm-openai` (GPU) and
  `vllm/vllm-openai-cpu:latest-x86_64` (CPU); Kubernetes via the separate
  production-stack/llm-d projects (not studied here) ([CPU install](https://docs.vllm.ai/en/latest/getting_started/installation/cpu.html), checked 2026-11-26).
- **Metrics:** Prometheus at `/metrics`, e.g. `vllm:num_preemptions`, `vllm:prefix_cache_hits`,
  `vllm:prefix_cache_queries` (`v1/metrics/loggers.py` @b7186d1). ULIE copies these names (ADR-0019).

## 7. Performance and weaknesses

### Published numbers (all with their conditions)
| Claim | Conditions | Type | Source (checked 2026-11-26) |
|---|---|---|---|
| 2-4× throughput vs FasterTransformer and Orca at the same latency | OPT and LLaMA models, A100, 2023 code | Peer-reviewed paper (authors are vLLM's makers) | [SOSP 2023](https://arxiv.org/abs/2309.06180) |
| V1 engine up to 1.7× throughput vs V0 | Jan 2025, H100 class, mostly from less CPU overhead | Vendor claim | [V1 blog](https://vllm.ai/blog/2025-01-27-v1-alpha-release) |
| MRV2: 25k vs 16k output tok/s (+56%) | 1× GB200, Qwen3-0.6B; batch and load not stated | Vendor claim | [MRV2 blog](https://vllm.ai/blog/2026-03-24-mrv2) |
| MRV2 decode-only full CUDA graphs 2.6× over eager | Model/GPU not stated in notes | Vendor claim | [v0.33.0 notes](https://github.com/vllm-project/vllm/releases) |
| Extensible KV cache: more KV tokens (433k → 672k on MiniMax-M3, H200) but **TPOT up 6-18%** on some H200 models at concurrency 128 | v0.34.0 | Vendor, states its own regression | [v0.34.0 notes](https://github.com/vllm-project/vllm/releases) |
| `--api-server-count > 1` least-loaded routing: 43-85% more req/s on short requests | v0.32.0 PR benchmark | Vendor claim | [v0.32.0 notes](https://github.com/vllm-project/vllm/releases) |
| Llama 3.3 70B FP8, H100: TensorRT-LLM 2,100, SGLang 1,920, vLLM 1,850 tok/s; TRT-LLM 8-13% ahead at 1-50 concurrent; cold start TRT-LLM ~28 min vs ~1 min vLLM | 50-request test, 2026 | **Vendor** (Spheron rents H100s) | [Spheron](https://www.spheron.network/blog/vllm-vs-tensorrt-llm-vs-sglang-benchmarks) |
| Offline batch: vLLM behind SGLang and LMDeploy even with FlashInfer | H100 80GB on RunPod, updated Jan 2026 | Independent-leaning blog, **unverified** | [AIMultiple](https://aimultiple.com/inference-engines) |
| vLLM throughput keeps rising with users while llama.cpp's stays flat | see sibling note | Third-party | [llama-cpp.md](llama-cpp.md) section 7 |

**No T4 numbers from a primary source were found.** Our own baseline (exercise 2 below) fills
that gap and feeds D20.

### Weaknesses (against ULIE's goals)
| Weakness | Evidence |
|---|---|
| Fast churn, breaking changes every release (block size 16→64, `gpu_memory_utilization` default 1.0, Python 3.10 dropped, Medusa removed, CUDA 12.9 dropped) | [releases](https://github.com/vllm-project/vllm/releases) |
| CUDA 13 wheels need NVIDIA driver ≥ 580.65.06 (per a third-party guide, **unverified**); old Kaggle/Colab drivers may need v0.32.x, the last CUDA 12.9 build | [discuss.vllm.ai](https://discuss.vllm.ai/t/how-can-we-use-latest-vllm-if-we-are-using-older-drivers-which-only-support-cuda-12/2665), [Qovery checklist](https://www.qovery.com/blog/vllm-cuda-13-migration-checklist-kubernetes-gpu-nodes) |
| Weakest on the hardware we can afford: on T4 no FlashAttention, FlashInfer gated off, no FP8, FP16 only (no fast BF16) | section 4.6 |
| AVX2 CPU path "limited"; FP16 on torch CPU "unstable" | [CPU install](https://docs.vllm.ai/en/latest/getting_started/installation/cpu.html) |
| Size and complexity: `scheduler.py` 4,113 lines, `core.py` 3,201, `single_type_kv_cache_manager.py` 3,374, `Platform` with 111 methods | own count @b7186d1 |
| Slow start: torch.compile + graph capture at boot (compile cache helps) | [torch.compile design](https://docs.vllm.ai/en/latest/design/torch_compile.html) |
| Linux only | [GPU install](https://docs.vllm.ai/en/latest/getting_started/installation/gpu.html) |

## 8. Strengths, weaknesses, when to choose it
| Strengths | Weaknesses |
|---|---|
| Best-known design for multi-user throughput: paged KV, token-budget scheduler, prefix cache, async scheduling, all on by default | Heavy stack (PyTorch, Triton, FlashInfer, CUDA-pinned wheels) |
| Widest model coverage of any open server (200+ architectures) | Breaking changes every two weeks; numbers must record exact versions |
| Picks the best kernel per GPU automatically | Weak on old/small GPUs and AVX2 CPUs |
| OpenAI + Anthropic + gRPC APIs, Prometheus metrics, benchmark CLI in the box | Code is large and hard to learn from top to bottom |
| Huge community; the industry reference point | Linux only |

**Choose vLLM** for serving many users on sm80+ NVIDIA or MI300-class AMD, for new model
architectures on day one, or as the reference baseline. **Choose something else** for a laptop,
Windows, one user, or very old GPUs (llama.cpp), for the last 10% on NVIDIA (TensorRT-LLM), or for
heavy prefix sharing and offline batch (SGLang; see [../../engines/sglang.md](../../engines/sglang.md)).

## 9. What ULIE should take
| vLLM piece | ULIE choice | Notes | ADR |
|---|---|---|---|
| `schedule()` rule (`num_computed_tokens` catches up to `num_tokens`; running first, then waiting) | **Copy idea (port)** | Already chosen. Port the comment too, credit vLLM (Apache-2.0) | [0017](../../../adr/0017-token-budget-step-scheduler.md) |
| Long-prefill cap off when only one request | **Copy idea** | Tiny change, avoids slowing single-user TTFT on the CPU path | [0017](../../../adr/0017-token-budget-step-scheduler.md) |
| Budget defaults by device (2,048 tokens for <70 GB GPUs) | **Copy idea** | Start T4 at 2,048 / 256 seqs; measure; CPU needs its own smaller default | [0017](../../../adr/0017-token-budget-step-scheduler.md) |
| Preempt newest, recompute, prepend to waiting | **Copy idea** | Matches ADR. Add the "stale in-flight tokens" rule once overlap scheduling lands | [0017](../../../adr/0017-token-budget-step-scheduler.md) |
| `BlockPool` + intrusive LRU free list + hash map | **Copy idea** | In C++ the intrusive list is natural (no Python-object cost). Keep free+used=total invariant | [0016](../../../adr/0016-paged-kv-cache-and-prefix-index.md) |
| Reserved null block | **Copy idea (new)** | Add to ADR-0016: block 0 is never allocated; padding and dummy runs point to it | [0016](../../../adr/0016-paged-kv-cache-and-prefix-index.md) |
| Free order: unhashed blocks evicted first, sequence tail first | **Copy idea** | Cheap, raises hit rate | [0016](../../../adr/0016-paged-kv-cache-and-prefix-index.md) |
| sha256 over pickled tuples | **Do differently** | Hash token bytes directly (e.g. xxh3/sha256 of a packed buffer) plus token compare on hit, as ADR-0016 says. No pickle | [0016](../../../adr/0016-paged-kv-cache-and-prefix-index.md) |
| Hybrid KV coordinator (3,374-line single-type manager) | **Do differently** | ULIE's per-layer cache spec, but build only PagedKV + SlidingKV in v1 | [0009](../../../adr/0009-model-architecture-registry-and-scope.md), [0016](../../../adr/0016-paged-kv-cache-and-prefix-index.md) |
| MRV2 state rows, GPU-side input prep, staged block-table writes, no sync | **Copy idea** | Write the input-prep kernels in CUDA instead of Triton; same shapes | architecture 4.3 (no ADR yet) |
| Async scheduling, depth 2 | **Copy idea, later** | Default-on in vLLM, so it matters. Keep "Defer until profiled" but design `StepPlan` so step n+1 can be planned before n's tokens return | [0017](../../../adr/0017-token-budget-step-scheduler.md) |
| ZMQ + msgpack between API and engine | **Do differently** | v0.x: in-process `EngineChannel`; v1.0: own framing over a Unix socket or shared memory. No ZMQ needed for 1 engine | [0012](../../../adr/0012-staged-process-model.md) |
| Attention backend priority list + `supports_compute_capability` | **Copy idea** | Own kernel always available; FlashInfer only if S1 passes on sm75, and gate it by capability like vLLM does | [0004](../../../adr/0004-kernel-strategy-split-hybrid.md), [0005](../../../adr/0005-backend-abstraction.md) |
| Triton unified attention kernel | **Reuse as reference** | Read it as the T4 baseline to beat with our CUDA paged-decode kernel | [0004](../../../adr/0004-kernel-strategy-split-hybrid.md) |
| `Platform` (111 methods) and plugin groups | **Do differently** | Keep `Device`/`Backend` under ~15 methods; no runtime plugins in v1 | [0005](../../../adr/0005-backend-abstraction.md) |
| Admin routes only in dev mode | **Copy idea** | ULIE: admin routes need the admin key and a config switch | [0020](../../../adr/0020-security-model.md) |
| Metric names (`vllm:num_preemptions`, `vllm:prefix_cache_hits`) | **Reuse names** | Already decided | [0019](../../../adr/0019-observability-metrics-and-profiling-markers.md) |
| `vllm bench serve` | **Reuse** | Single load generator for all engines | [0021](../../../adr/0021-testing-and-benchmarking-approach.md) |
| torch.compile, Ray, elastic EP, weight-update routes | **Skip** | Not needed for one GPU and one developer | - |

**Proposed ADR updates (for owner review, not made here):** ADR-0016 add the null block and the
free-order rule; ADR-0017 add "long-prefill cap off with one request" and note that async
scheduling is a vLLM default, so overlap scheduling is a likely Phase 4 item.

## 10. Hands-on study plan
Record versions, driver and every number in `docs/benchmarking.md` format. Report failures as
they are.

**Exercise 1 - Read the scheduler with a pencil (laptop, no GPU, about 90 min)**
```bash
git clone --depth 1 https://github.com/vllm-project/vllm.git ~/src/vllm && cd ~/src/vllm
git log -1 --format='%H %cd'                       # record the commit
sed -n 727,800p vllm/v1/core/sched/scheduler.py    # the rule and the budget set-up
sed -n 1867,1915p vllm/v1/core/sched/scheduler.py  # _preempt_request
sed -n 681,860p vllm/v1/core/block_pool.py         # allocate and free
```
Draw on paper: 3 requests (prompt 300, 40, 5,000 tokens), budget 2,048, block size 64, 100 free
blocks. Write the `{request: tokens}` plan for the first 4 steps. Then compare with ULIE's
`spikes/s3-paged-scheduler/` when it exists.

**Exercise 2 - T4 baseline (Kaggle, GPU T4 x2, about 60 min)**
```bash
!nvidia-smi --query-gpu=name,driver_version,compute_cap --format=csv
!pip install -q "vllm==0.34.0"        # if the driver is < 580: pip install "vllm==0.32.0" (CUDA 12.9)
!nohup vllm serve Qwen/Qwen2.5-0.5B-Instruct --dtype float16 --max-model-len 4096 > serve.log 2>&1 &
!sleep 120; grep -E "attention backend|KV cache|blocks|graph" serve.log
!for c in 1 8 32; do vllm bench serve --model Qwen/Qwen2.5-0.5B-Instruct --dataset-name random \
   --random-input-len 512 --random-output-len 128 --num-prompts 200 --max-concurrency $c; done
```
Expect `TRITON_ATTN` in the log (section 4.6). Record TTFT, ITL, output tok/s per concurrency.

**Exercise 3 - Prefix cache on/off (same Kaggle session, about 30 min)**
```bash
vllm bench serve --model Qwen/Qwen2.5-0.5B-Instruct --dataset-name prefix_repetition \
  --prefix-repetition-prefix-len 1024 --prefix-repetition-suffix-len 64 \
  --prefix-repetition-num-prefixes 4 --prefix-repetition-output-len 64 \
  --num-prompts 200 --max-concurrency 16
curl -s localhost:8000/metrics | grep -E "prefix_cache_(hits|queries)"
# restart the server with --no-enable-prefix-caching and run the same bench again
```
Compare mean TTFT. Hit rate = hits / queries.

**Exercise 4 - Force preemption, then CUDA graphs vs eager (Kaggle, about 45 min)**
```bash
vllm serve Qwen/Qwen2.5-0.5B-Instruct --dtype float16 --num-gpu-blocks-override 64 &
vllm bench serve --model Qwen/Qwen2.5-0.5B-Instruct --dataset-name random \
  --random-input-len 1024 --random-output-len 256 --num-prompts 64 --max-concurrency 32
curl -s localhost:8000/metrics | grep num_preemptions
# then: restart with --enforce-eager (default blocks) and repeat the --max-concurrency 1 run from exercise 2
```
64 blocks × 64 tokens = 4,096 KV tokens, too few for 32 × 1,280, so preemption must happen.
Eager vs graphs at concurrency 1 shows host overhead per step on a small model.

**Exercise 5 - CPU on the laptop (6-core AVX2, about 45 min, may fail)**
```bash
uv venv ~/venvs/vllm-cpu --python 3.12 && source ~/venvs/vllm-cpu/bin/activate
uv pip install vllm --extra-index-url https://wheels.vllm.ai/nightly/cpu \
  --index-strategy first-index --torch-backend cpu
vllm serve Qwen/Qwen3-0.6B --dtype bfloat16 --max-model-len 2048 --kv-cache-memory-bytes 2G
vllm bench serve --model Qwen/Qwen3-0.6B --dataset-name random --random-input-len 256 \
  --random-output-len 64 --num-prompts 20 --max-concurrency 4
```
AVX2 is "limited features" upstream; if it fails, record the error. This is the vLLM CPU number
next to llama.cpp's for D20. Commands follow the official CPU page; whether the wheel runs on
AVX2 without AVX-512 is **unverified**. The doc also says to add Intel OpenMP to `LD_PRELOAD`
for wheel installs.

## 11. Quiz
1. Why does vLLM's scheduler have no separate "prefill phase"?
2. Which running request does vLLM preempt under FCFS, and where does it go afterwards?
3. What is the null block for?
4. When a request finishes, why are its blocks freed tail-first, and why do unhashed blocks go to
   the front of the free list?
5. What does async scheduling overlap, and what new problem does it create for preemption?
6. Which attention backend does vLLM pick on a T4, and why not FlashAttention or FlashInfer?

<details><summary>Answers</summary>

1. Each request only tracks `num_computed_tokens` vs the tokens it knows. Every step the
   scheduler gives tokens to close the gap under one budget. A prompt chunk, one decode token and
   draft tokens are all "tokens to compute", so chunked prefill, prefix caching and speculative
   decoding need no special phase.
2. The last one in `running` (the newest). Its blocks are freed, `num_computed_tokens` goes to 0,
   and it is prepended to `waiting`, so it is first to be re-admitted (and recomputed, often
   cheaply from cached blocks).
3. A reserved block (popped at start-up, never ref-counted) that padding slots and skipped
   blocks point to, so kernels always see a valid id.
4. The tail of a sequence is the least likely to be shared, so it should be evicted first.
   Unhashed (partial or uncached) blocks cannot give a prefix hit, so they are evicted before
   cached ones.
5. It overlaps the CPU work for step n+1 (scheduling, input prep, output processing) with step n
   on the GPU. Tokens of step n are still "in flight" when n+1 is planned, so a request preempted
   meanwhile has stale tokens that must not change its counters.
6. `TRITON_ATTN`. FlashAttention needs sm80+. FlashInfer is gated to sm80+ in vLLM because of a
   T4 shared-memory bug in its paged prefill (flashinfer#3620).
</details>

## 12. Sources
All checked 2026-11-26.

| # | Source | Type |
|---|---|---|
| 1 | vLLM source at [`b7186d1`](https://github.com/vllm-project/vllm/tree/b7186d137addf271d4dd24c8d73c9985437baddc): `vllm/v1/core/sched/scheduler.py`, `vllm/v1/core/block_pool.py`, `vllm/v1/core/kv_cache_utils.py`, `vllm/v1/engine/core.py`, `vllm/v1/engine/core_client.py`, `vllm/v1/worker/gpu/`, `vllm/v1/attention/backends/`, `vllm/platforms/`, `vllm/plugins/__init__.py`, `vllm/config/{scheduler,cache,vllm}.py`, `vllm/engine/arg_utils.py`, `vllm/entrypoints/`, `vllm/benchmarks/`, `csrc/` | Source code (own reading) |
| 2 | [vLLM repo and README](https://github.com/vllm-project/vllm) | Official |
| 3 | [Releases v0.32.0-v0.34.0](https://github.com/vllm-project/vllm/releases) | Official release notes |
| 4 | [Architecture overview](https://docs.vllm.ai/en/latest/design/arch_overview.html) | Official docs |
| 5 | [Model Runner V2 blog](https://vllm.ai/blog/2026-03-24-mrv2) (24 Mar 2026) | Official blog (vendor claims) |
| 6 | [V1 alpha blog](https://vllm.ai/blog/2025-01-27-v1-alpha-release) (27 Jan 2025) | Official blog (vendor claims) |
| 7 | Kwon et al., PagedAttention, SOSP 2023, [arXiv:2309.06180](https://arxiv.org/abs/2309.06180) | Paper |
| 8 | [Quantization support table](https://docs.vllm.ai/en/latest/features/quantization/) | Official docs |
| 9 | [CPU install](https://docs.vllm.ai/en/latest/getting_started/installation/cpu.html), [GPU install](https://docs.vllm.ai/en/latest/getting_started/installation/gpu.html) | Official docs |
| 10 | [torch.compile design](https://docs.vllm.ai/en/latest/design/torch_compile.html) | Official docs |
| 11 | [flashinfer#3620](https://github.com/flashinfer-ai/flashinfer/issues/3620), [flashinfer PR #3621](https://github.com/flashinfer-ai/flashinfer/pull/3621) | Upstream issue/PR |
| 12 | [Spheron benchmark](https://www.spheron.network/blog/vllm-vs-tensorrt-llm-vs-sglang-benchmarks) | Vendor blog |
| 13 | [AIMultiple inference engines](https://aimultiple.com/inference-engines) | Third-party blog, unverified |
| 14 | [discuss.vllm.ai: older drivers](https://discuss.vllm.ai/t/how-can-we-use-latest-vllm-if-we-are-using-older-drivers-which-only-support-cuda-12/2665), [Qovery CUDA 13 checklist](https://www.qovery.com/blog/vllm-cuda-13-migration-checklist-kubernetes-gpu-nodes) | Community / vendor blog |
| 15 | Earlier teardown [../../engines/vllm.md](../../engines/vllm.md); sibling [llama-cpp.md](llama-cpp.md) | Project notes |
