# Engine deep dive: SGLang

**Status:** researched 2026-11-26 (draft, awaiting owner review) · **Builds on:** the earlier
teardown [../../engines/sglang.md](../../engines/sglang.md) (24 Nov 2026). That note holds the
R2 and R8 evidence (kernel reuse, HTTP vs gRPC), the RadixAttention vs hashed-block table, the
HiCache and router summaries, and the reuse/abstract/build list. This note does not repeat them.
It goes into the source: how the radix tree, the scheduler loops, admission and retraction,
the overlap "future map" and the grammar hook are written, what changed since 24 Nov, and how to
study SGLang hands-on.

Source code was read from a sparse shallow clone of `main` at commit
[`a3f0bff`](https://github.com/sgl-project/sglang/commit/a3f0bff5babfe18d3862e134449cd8fd11fcb84a)
(committed 2026-11-25), called "@a3f0bff" below. Paths are relative to `python/sglang/srt/`
unless they start with `rust/`, `sgl-router/` or `test/`. Line numbers are at that commit and
will drift. "Own reading" means I read the code myself and nobody else has confirmed my reading.
"Vendor claim" means the number comes from the SGLang/LMSYS team or a hardware vendor, with no
independent check.

## 1. Plain-English summary
- **What it is.** A large, fast-moving, Apache-2.0 LLM server from the LMSYS / sgl-project
  community. Python control plane on PyTorch, kernels mostly reused (FlashInfer, FlashAttention,
  TRT-LLM kernels, AMD AITER) plus its own. Its home ground is big models on big clusters:
  DeepSeek-style MoE, prefill/decode split across nodes, agent workloads with long shared
  prefixes.
- **Three kinds of process.** HTTP server + tokenizer manager, one scheduler per GPU rank (which
  also drives the model), and a detokenizer. They talk over ZeroMQ. A Rust front end and a Rust
  radix-tree core are replacing Python pieces one by one.
- **The radix tree is the KV index.** Every finished or running sequence leaves its KV in a
  token-keyed tree. A new request walks the tree and skips prefill for the longest match. Nodes
  have a `lock_ref` count; only unlocked leaves are evicted, cheapest-first by a pluggable
  policy (LRU by default).
- **A step is either a prefill batch or a decode batch.** Unlike vLLM's single "close the gap"
  rule, SGLang's scheduler first tries to build a new prefill ("extend") batch, and only if it
  can't, runs one decode step for everyone. Mixing is an opt-in flag.
- **Admission is optimistic.** It assumes each running request will need only a fraction of its
  `max_tokens` (starts at 0.7, decays to about 0.1). If memory runs out mid-decode it
  **retracts** requests (frees their KV, puts them back in the queue) and raises the fraction.
- **Overlap scheduler, on by default.** The CPU builds batch N+1 while the GPU runs batch N.
  Next-step input tokens are read on the GPU from a "future map" buffer, so the CPU never waits.
  Sampling of batch N+1 is launched only after batch N's results are processed, because grammar
  masks depend on them.
- **On a T4.** Current releases need a CUDA 13 driver (R580+). The default attention backend
  FlashInfer claims sm75 support; the documented fallback is `--attention-backend triton
  --sampling-backend pytorch`. Untested by us.
- **For ULIE:** keep the hash-chain prefix index for v1 (ADR-0016) but copy three SGLang ideas
  exactly: "lock up the path" ref counts, leaf-heap eviction with a pluggable cost, and the
  `extra_key` namespace (our tenant salt). Copy the grammar-object interface. Copy the
  "future map" design when overlap scheduling arrives. Keep vLLM's unified token-budget step
  (ADR-0017) instead of SGLang's prefill-or-decode switch.

**Everyday analogy.** SGLang is a **library with a very good card catalogue**. Every book anyone
has ever started reading stays on the shelf, filed by its first pages, in a tree: "Chapter 1 →
Chapter 2 → ...". A new reader who wants the same opening chapters is handed the copies already
on the desk and starts reading from where they differ. Books someone is reading now are
"checked out" (locked) and can't be thrown away. When shelves are full, the librarian throws out
the least recently touched loose ends first. The reading room runs in two shifts: first fill
seats with new readers (prefill), and if no one new can sit, let everyone seated read one more
page (decode).

## 2. Facts
| Item | Value | Source (checked 2026-11-26) |
|---|---|---|
| Maker | sgl-project / LMSYS community; founders from the SGLang paper (Zheng et al., 2023-24) | [S1], [S3] |
| Licence | Apache-2.0 | [S1] |
| Languages | Mostly Python. At @a3f0bff: ~9,500 `.py`, ~450 `.rs`, ~390 `.cu`/`.cuh` files out of ~12,900 (own count of file names, not lines) | own reading |
| Rust parts | `rust/` workspace (`sglang-radix-tree`, `sglang-grpc`, `sglang-processor`, `sglang-mm`, ...), `sgl-router/` | own reading |
| Size | "nearly 300k lines of Python" (team, Dec 2025) | [S6] |
| Latest version | **v0.5.23, 2 Nov 2026** (tag commit 28 Oct). Router `router-v0.1.0` tagged 17 Nov 2026 | [S2], own reading of tags |
| Cadence | v0.5.20 18 Sep, v0.5.21 2 Oct, v0.5.22 19 Oct, v0.5.23 2 Nov: about every 2 weeks | [S2] |
| Activity | 39.1k stars, 10.9k forks, 23,299 commits on `main` | [S1] |
| Runtime needs | Python ≥ 3.11, **CUDA 13** (last CUDA 12 build: v0.5.19, image `lmsysorg/sglang:v0.5.19-cu129`), Linux | [S10] |
| Main use | High-throughput serving of large and MoE models; agent/multi-turn workloads; PD disaggregation and large expert parallelism; RL rollouts | [S1], [S21], [S22] |
| Teaching version | Mini-SGLang (~5k lines of Python, Linux + CUDA only, 5.6k stars) | [S6], [S23] |

## 3. Architecture

```
 client ── HTTP/SSE (OpenAI, Anthropic, Ollama-style, native /generate) ──┐
                                                                          ▼
 ┌─────────────────────── main process ─────────────────────────────────────────┐
 │ http_server.py (FastAPI/uvicorn)  →  TokenizerManager (chat template, tokenize)│
 │  [newer: optional Rust server/processor in front]                              │
 └───────────────────────────────┬──────────────────────────────────────────────┘
                                 │ ZMQ (one socket per direction)
                                 ▼
 ┌──────────── scheduler process, one per TP/PP rank (managers/scheduler.py) ────┐
 │ event_loop_overlap():                                                          │
 │   ingest_requests → GrammarManager (compile grammar, async)                    │
 │   get_next_batch_to_run:  prefill batch?  (SchedulePolicy + PrefillAdder,      │
 │                           radix match_prefix, allocate KV)                     │
 │                       else decode batch (check mem → retract if needed)        │
 │   run_batch → TpModelWorker → ModelRunner → AttentionBackend (FlashInfer,      │
 │               Triton, FA3, TRT-LLM, AITER, ...) on a forward CUDA stream       │
 │   process_batch_result(previous batch) → radix insert, stop checks, outputs    │
 │   launch sampling for current batch (grammar mask applied)                     │
 │ Memory: ReqToTokenPool (req → token slots) · TokenToKVPool (KV bytes)          │
 │         RadixCache / UnifiedRadixCache (Rust core) · HiCache host/L3 tiers     │
 └───────────────────────────────┬──────────────────────────────────────────────┘
                                 │ ZMQ (token ids)
                                 ▼
 detokenizer process (managers/detokenizer_manager.py) → text deltas → main → SSE
```

Optional pieces around it: `sgl-router` (Rust) in front of many engines; prefill and decode
engines moving KV over Mooncake/NIXL/Mori for PD disaggregation (`disaggregation/`).

**Request lifecycle (own reading @a3f0bff, matches [S20])**
| # | Where | What happens |
|---|---|---|
| 1 | `entrypoints/http_server.py` | `/v1/chat/completions` parsed; chat template applied |
| 2 | `managers/tokenizer_manager.py` | Tokenize; send `TokenizedGenerateReqInput` to the scheduler over ZMQ |
| 3 | `managers/scheduler.py` `process_input_requests` (l.2396) | Build a `Req`; if it has a grammar, queue it in `GrammarManager` until compiled |
| 4 | `managers/schedule_policy.py` `calc_priority` | Order the waiting queue (FCFS default; LPM, DFS-weight, HRRN, ...) |
| 5 | `PrefillAdder` + `mem_cache/radix_cache.py` `match_prefix` (l.369) | Find cached prefix; lock its path; admit while token and memory budgets allow |
| 6 | `schedule_batch.py` `prepare_for_extend` (l.2407) | Allocate KV slots for the uncached part; write `req_to_token` rows |
| 7 | `run_batch` (l.5429) → model runner | Prefill forward; logits |
| 8 | `launch_batch_sample_if_needed` (l.5902) | Grammar mask, sample first token into the future map |
| 9 | next loop turns | Decode batches: `update_running_batch` (l.5236) checks memory, retracts if short |
| 10 | `process_batch_result` | Append token, check stops, stream ids to the detokenizer; on finish insert KV into the tree and unlock |
| 11 | detokenizer → main | Incremental detokenize; SSE chunk; final usage + `[DONE]` |

## 4. Key techniques and how SGLang implements them

### 4.1 The radix tree (`mem_cache/radix_cache.py`)
- **Node** (`TreeNode`, l.251): `children` dict, `key` (a `RadixKey` of token ids plus an
  optional `extra_key`), `value` (a tensor of KV slot indices, one per token), `lock_ref`,
  `last_access_time`, `hit_count`, `priority`, and per-page hashes for KV events.
- **Child key** is the first page of tokens (`child_key(page_size)`), so lookup at each level is
  one dict probe. All keys are cut to a multiple of `page_size` first (`page_aligned`).
- **Match** (`_match_prefix_helper`, l.658): walk down; if the match ends inside a node, **split
  the node** (`_split_node`, l.684) so the boundary is exact. Touch `last_access_time` on the way.
- **Insert** (`_insert_helper`, l.712): walk the same way; split where needed; add one new leaf
  for the unmatched tail; take the max `priority` along the path.
- **Lock** (`inc_lock_ref`, l.589): walk from the node **up to the root**, +1 on each node. A
  node going 0→1 moves its tokens from "evictable" to "protected". `dec_lock_ref` reverses it.
  Running requests hold a lock on their last matched node, so their whole path is safe.
- **Evict** (`evict`, l.559): heap of evictable leaves keyed by the eviction strategy; pop, free
  its KV slots, delete it; if the parent becomes an unlocked leaf, push the parent. Stop when
  enough tokens are freed.
- **Eviction strategies** (`mem_cache/evict_policy.py`): LRU (default), LFU, FIFO, MRU, FILO,
  priority, SLRU, T-LRU (tail-latency aware, arXiv:2510.15152), state-cost for hybrid models.
- **`extra_key` namespace:** keys with different `extra_key` never share nodes. Used for LoRA
  ids, cache salts and similar. This is exactly ULIE's "tenant salt" idea.
- **Rust core:** the Unified Radix Cache (full attention + sliding window + Mamba state in one
  tree) uses `rust/sglang-radix-tree` by default on Linux, with a Python fallback
  (`SGLANG_UNIFIED_RADIX_TREE_CORE_BACKEND=python`) [S24]. The plain `RadixCache` above is still
  the readable reference.

### 4.2 The scheduler loop (`managers/scheduler.py`)
- `event_loop_normal` (l.2220): receive → `get_next_batch_to_run` → `run_batch` →
  `process_batch_result`. Easy to read first.
- `get_next_batch_to_run` (l.4360), own reading: first finish any chunked prefill; merge last
  step's prefill batch into the running batch; **try `get_new_batch_prefill`**; only if that
  returns nothing, call `update_running_batch` and run one **decode** step. So a step is
  prefill-only or decode-only. `--enable-mixed-chunk` (off by default) mixes them;
  `--prefill-decode-interval` can force N decode rounds between prefills.
- **Chunked prefill:** one request at a time can be the `chunked_req`; it gets a chunk of up to
  `--chunked-prefill-size` tokens per step (default chosen per GPU when unset).
- **Policies** (`schedule_policy.py` l.186): cache-aware `lpm`, `dfs-weight`, `hrrn` (highest
  response ratio next: aging), `shortest-prefill-first`, `uniboost`; cache-agnostic `fcfs`,
  `lof`, `random`, `routing-key`; plus `priority`. **Default is `fcfs`** at @a3f0bff (own
  reading of `arg_groups/fields/schedule.py`). LPM and HRRN quietly fall back to FCFS when more
  than 128 requests are waiting (`WAITING_QUEUE_PREFIX_MATCH_MAX`, l.143), because matching every
  waiting request against the tree costs CPU time.

### 4.3 Optimistic admission and retraction
- **New-token ratio** (`scheduler_components/new_token_ratio_tracker.py`): when admitting, the
  scheduler reserves `ratio × max_new_tokens` of KV per running request, not the full amount.
  Defaults (`environ.py` l.717-720): start 0.7 × `--schedule-conservativeness` (1.0), decay
  linearly over 600 steps to 0.14 × start (≈0.1).
- **Retraction** (`schedule_batch.py` `retract_decode`, l.3028): if the next decode step can't fit
  (`check_decode_mem`), sort running requests by (tokens generated, −prompt length) and pop from
  the end: the request with the **fewest generated tokens** (ties: longest prompt) goes first.
  Always keep at least one. Its KV is freed **without** inserting into the tree ("we need the
  space instantly"). The ratio then jumps to (decoded + 20 × n) / Σmax_new_tokens.
- **Contrast with vLLM:** vLLM reserves nothing ahead and preempts the newest request; SGLang
  reserves a decaying guess and retracts the least-progressed one. Both recompute.

### 4.4 Overlap ("zero-overhead") scheduling (`event_loop_overlap`, l.2255; `managers/overlap_utils.py`)
- Loop order (own reading): receive → build batch N+1 → **launch** N+1 on the GPU → **then**
  process results of batch N (stop checks, radix insert, streaming) → **then** launch sampling
  for N+1. Sampling waits for N's results because the grammar state and stop logic depend on
  N's token.
- **`FutureMap`** (l.309): GPU buffers indexed by request-pool row (`output_tokens_buf`,
  `new_seq_lens_buf`). The forward of N writes the sampled token into the row; the forward of N+1
  gathers its input ids from the same row on the GPU (`resolve_forward_inputs`, l.127). The CPU
  never needs the token value to launch the next step. Row 0 is a padding row so CUDA-graph
  padding is harmless.
- `--disable-overlap-schedule` turns it off; `test/manual/scheduler/test_no_overlap_scheduler.py`
  checks both loops agree.
- Vendor claim: no GPU idle gap in Nsight over five decode steps; 1.1× over v0.3 [S5].

### 4.5 Memory pools (`mem_cache/`)
- Two-level indirection: `ReqToTokenPool` (memory_pool.py l.382) maps (request row, position) →
  KV slot; `TokenToKVPool` holds KV per layer at those slots. Attention kernels get page tables
  built from `req_to_token`.
- Allocators in `mem_cache/allocator/` (`token.py`, `paged.py`, `swa.py`, `mamba.py`).
- `mem_cache/README.md` [S25] lays out the stack: allocation policy → hybrid router (layer →
  pool) → allocator → device pool (L1) → host pool (L2) → storage (L3: file, NIXL, 3FS, Mooncake).
  `--enable-unified-memory` puts full KV, sliding-window KV and recurrent state in one byte
  arena with one rule worth copying: **"freeing is logical at once; physical reuse is not"**:
  a freed page is not reused until the forward that might still read it has finished.

### 4.6 Structured output (`constrained/`)
- `BaseGrammarObject` (base_grammar_backend.py l.59): `accept_token`, `rollback(k)`,
  `try_accept_tokens`, `is_terminated`, `allocate_vocab_mask`, `fill_vocab_mask`,
  `apply_vocab_mask`, `copy`. Backends: XGrammar (default when available), llguidance, Outlines,
  plus reasoning-aware wrappers.
- `GrammarManager` compiles grammars off the critical path and holds requests until ready;
  compiled grammars are cached by key with a byte limit.
- The mask is a bitmask over the vocabulary (`xgrammar_backend.py` l.66-78), filled on CPU and
  applied to logits right before sampling. `rollback(k)` exists for speculative decoding.

### 4.7 Attention backends (`layers/attention/`)
- ~60 files at @a3f0bff. `base_attn_backend.py` defines `init_forward_metadata(forward_batch)`
  once per batch, `forward_extend` and `forward_decode` per layer, and CUDA-graph hooks
  (`init_cuda_graph_state`, in-graph/out-of-graph metadata).
- Default on non-Hopper NVIDIA is FlashInfer (`flashinfer_backend.py`, `forward_extend` l.1520,
  `forward_decode` l.1718); Triton (`triton_backend.py`) is the portable fallback; also FA3/FA4,
  TRT-LLM MHA/MLA, FlashMLA, AITER (AMD), Intel AMX, torch native/flex.
- FlashInfer pinned at `flashinfer_python[cu13]==0.7.4` in `python/pyproject.toml`.

### 4.8 PD disaggregation and the router
- `disaggregation/prefill.py` and `decode.py`, transports in `mooncake/`, `nixl/`, `mori/`,
  `ascend/`. Roles can switch at runtime (`/pd_role_switch` route).
- `sgl-router/` (Rust, back in the main repo, `router-v0.1.0` 17 Nov 2026): routes by live load,
  global KV prefix matches (`sgl-kv-indexer`) or session affinity; supports P/D groups and
  Kubernetes EndpointSlice discovery [S26]. The larger gateway SMG lives in LightSeek [S14].

## 5. Support matrix (checked 2026-11-26)
| Area | Status | Notes / source |
|---|---|---|
| OS | Linux only | Mini-SGLang and docs: Windows via WSL2/Docker [S10], [S23] |
| NVIDIA datacenter (A100 → GB300) | Main target | CUDA 13 [S10] |
| NVIDIA T4 (sm75) | Claimed via FlashInfer; Triton fallback documented | Needs driver R580+ for CUDA 13 [S10], [S27]. **Unverified by us**; vLLM gates FlashInfer to sm80+ for a T4 bug, see [vllm.md](vllm.md) §4.6 |
| AMD Instinct MI300X/MI325X/MI35x | Supported, Docker; AITER kernels | v0.5.23 adds MI350X monokernel decode [S2], [S11] |
| Intel Xeon CPU | AMX path (4th gen Xeon+) | Not useful on an AVX2 laptop [S11] |
| Intel Arc GPU, Ascend NPU, TPU (v6e, v7, TPU7x), Apple (PyTorch/MLX) | Plugins / partial | [S2], [S11] |
| Models | Llama/Qwen/Mistral families, DeepSeek V3/V4.x, Kimi, GLM, gpt-oss, MiniMax, hybrid Mamba/linear-attention, VLMs, embeddings, diffusion LMs | [S1], [S2] |
| Quantization | FP8, NVFP4/MXFP4, AWQ/GPTQ, INT4, FP8 KV | [S1]; details **unverified** this session |
| Features | Radix cache, HiCache, chunked prefill, overlap, CUDA graphs, spec decoding (EAGLE family, n-gram), LoRA (incl. on quantized MoE), structured output, TP/PP/DP/EP, PD | [S1], [S2] |

## 6. API and deployment
- **Endpoints** (own reading of `entrypoints/http_server.py`): OpenAI `/v1/chat/completions`,
  `/v1/completions`, `/v1/responses`, `/v1/models`, `/v1/audio/transcriptions`; Anthropic-style
  `/v1/messages`; native `/generate`, `/v1/score`, `/classify`, `/encode`; ops `/health`,
  `/health_generate`, `/ready`, `/metrics`, `/flush_cache`, `/abort_request`, profiling and
  weight-update routes. `/flush_cache` is useful in benchmarks to empty the radix tree.
- **gRPC** only between a gateway and engines (`--grpc-mode`, `entrypoints/grpc_bridge.py`,
  `proto/sglang`) [S13], [S14].
- **Launch:** `sglang serve MODEL --port 30000` or `python -m sglang.launch_server --model-path
  MODEL` [S10]. Docker `lmsysorg/sglang:v0.5.23`; Kubernetes via router EndpointSlices.
- **Offline engine:** `sglang.Engine(...)` in Python (`entrypoints/engine.py`) launches the same
  scheduler/detokenizer subprocesses without HTTP.
- **Benchmarks:** `python -m sglang.bench_serving` (now a deprecated alias of
  `sglang.benchmark.serving`) with datasets `random`, `sharegpt`, `generated-shared-prefix`
  (`--gsp-*` flags), `agentic-trace`, `mooncake` (own reading).

## 7. Performance and weaknesses

### Published numbers (all with their conditions)
| Claim | Conditions | Type |
|---|---|---|
| Up to 6.4× throughput vs Guidance, vLLM, LMQL (2024) | Paper; agentic/few-shot/multi-turn workloads; Llama-7B to 70B; A10G/A100; 2024 baselines without prefix caching | Vendor claim (authors) [S3] |
| Overlap scheduler: 1.1× over v0.3, 1.3× over other baselines | v0.4 blog, Dec 2024; biggest for small models and large TP | Vendor claim [S5] |
| Cache-aware router: 1.9× throughput, 3.8× hit rate | Multi-worker, multi-prefix workload | Vendor claim [S5] |
| XGrammar: up to 10× faster JSON decoding | v0.4 vs earlier grammar backend | Vendor claim [S5] |
| 52.3k input / 22.3k output tok/s **per node** | DeepSeek-V3, 96 H100 (12 nodes), PD + large EP, 2,000-token inputs, May 2025 | Vendor claim [S21] |
| 26,156 input / 13,386 output tok/s **per GPU** (3.8× / 4.8× vs H100) | DeepSeek, GB200 NVL72, PD + large EP, 2,000-token inputs, Sep 2025 | Vendor claim (LMSYS + NVIDIA) [S22] |
| SGLang chosen as default engine for DeepSeek in InferenceMAX | SemiAnalysis benchmark, NVIDIA and AMD, Oct 2025 | Third-party selection, reported by LMSYS [S28] |
| Up to 1.5× prefill throughput; up to 44% faster single-user decode (GB300), 75% (MI350X) | DeepSeek-V4.1(-Flash), v0.5.23 release notes | Vendor claim [S2] |
| gRPC vs HTTP gateway link: ≈0 at c=1, +8% at c=256 | H100, SMG project | Vendor claim [S14] |

No independent small-GPU numbers were found. **T4 numbers do not exist for us yet**; section 10
produces them.

### Weaknesses (against ULIE's goals)
| Weakness | Why it matters |
|---|---|
| Linux + CUDA 13 only; CUDA 12 dropped after v0.5.19 | Kaggle/Colab driver must be R580+; Windows has no path |
| Very large and fast-changing (≈300k lines, a release every 2 weeks, ~23k commits) | Hard to read end to end; line numbers rot within days |
| Prefill-or-decode steps (unless mixed chunk) | A big prefill pauses every decode for a step; inter-token latency spikes. Chunked prefill limits it |
| Optimistic admission | Good throughput, but retraction throws KV away and redoes work; bursty when `max_tokens` is far from real length |
| LPM costly at long queues | Falls back to FCFS above 128 waiting: cache-aware ordering vanishes exactly under load |
| Page-aligned matching | With `page_size > 1`, prefixes shorter than one page are never shared (same as vLLM blocks) |
| CPU path needs Intel AMX | No useful CPU baseline on the owner's laptop |
| Multi-process Python + ZMQ | Moving parts to start and kill; much of it exists to escape the GIL |

## 8. Strengths, weaknesses, when to choose it
| Strengths | Weaknesses |
|---|---|
| Best-known prefix reuse (radix tree, HiCache L1-L3, cache-aware router) | Linux/CUDA 13 only; heavy install |
| Low CPU overhead (overlap loop, Rust front end and tree core) | Huge, fast-moving code base |
| First-day support for big MoE models, PD, large EP, many GPU vendors | Large-scale features need many GPUs and RDMA |
| Clean grammar and attention-backend interfaces | Prefill-or-decode step can hurt tail ITL |
| Readable teaching twin (Mini-SGLang) | Optimistic admission → retraction churn under pressure |

**Choose SGLang when** the workload has heavy shared prefixes (agents, multi-turn chat, few-shot,
RAG with fixed system prompts), when serving DeepSeek-class MoE at scale, or when you need PD
disaggregation today. **Choose vLLM** for the widest model/hardware coverage and the most
conservative defaults. **Choose llama.cpp** for CPU, Windows or single-user local use. For ULIE,
SGLang is the reference for the prefix cache and for overlap scheduling, not for the step rule.

## 9. What ULIE should take
| Idea | Take how | Where in ULIE |
|---|---|---|
| Radix tree as prefix index | **Do differently (for now):** v1 keeps the hash chain; a `RadixTreeIndex` behind `PrefixIndex` is a measured later step | [ADR-0016](../../../adr/0016-paged-kv-cache-and-prefix-index.md) |
| `lock_ref` walked up to the root; evictable vs protected counters | **Copy idea.** Gives O(1) "how much can I free?" and cheap admission checks | ADR-0016 block pool |
| Evict via a heap of unlocked leaves, parent pushed when it becomes a leaf; pluggable cost (LRU, LFU, priority) | **Copy idea** as an `EvictionPolicy` interface; LRU first | ADR-0016 eviction |
| `extra_key` namespace that never shares nodes | **Copy idea:** same as our tenant salt; also use for LoRA id later | ADR-0016, [ADR-0020](../../../adr/0020-security-model.md) |
| Insert generated tokens on finish, not only prompts | **Copy idea** (multi-turn chat hits on the previous answer) | ADR-0016 |
| Prefill-or-decode steps | **Do differently:** keep vLLM's unified token-budget step | [ADR-0017](../../../adr/0017-token-budget-step-scheduler.md) |
| Policies incl. LPM and HRRN (aging), FCFS default, FCFS fallback above a queue cap | **Copy idea** for the `Policy` interface; HRRN is the aging rule we wanted for priority | ADR-0017 |
| Optimistic admission with a decaying new-token ratio + retraction | **Do differently:** v1 uses vLLM-style "no reservation + recompute preemption" and a no-evict mode. Keep SGLang's ratio as an A/B experiment | ADR-0017 |
| Retract least-progressed request first | **Consider:** compare with vLLM's "newest first" in the scheduler test harness | ADR-0017, [ADR-0021](../../../adr/0021-testing-and-benchmarking-approach.md) |
| Overlap loop with GPU-side `FutureMap` rows; sample after processing the previous result | **Copy idea later** (deferred in ADR-0017); design token buffers per request row now | ADR-0017, [architecture](../../../design-history/architecture.md) |
| "Freeing is logical at once; physical reuse is not" | **Copy idea** now: matters as soon as the loop overlaps | ADR-0016 |
| `BaseGrammarObject` (accept, rollback, fill mask, apply mask) + async compile + cache | **Copy interface**, **reuse** XGrammar behind it | [recommended-stack](../../recommended-stack.md) structured outputs |
| Attention backend: per-batch `init_forward_metadata`, per-layer extend/decode, graph hooks | **Copy idea** for our `AttentionBackend` | [ADR-0004](../../../adr/0004-kernel-strategy-split-hybrid.md), [ADR-0005](../../../adr/0005-backend-abstraction.md) |
| Multi-process Python + ZMQ | **Do differently:** one C++ process, engine thread + channel | [ADR-0012](../../../adr/0012-staged-process-model.md) |
| Public API: OpenAI HTTP + SSE; gRPC only gateway↔engine | **Same choice** | [ADR-0011](../../../adr/0011-openai-compatible-http-api.md) |
| `generated-shared-prefix` benchmark dataset; `/flush_cache` | **Reuse** the dataset idea in `ulie-bench`; add a cache-flush admin call for fair A/B | ADR-0021, [ADR-0019](../../../adr/0019-observability-metrics-and-profiling-markers.md) |
| PD disaggregation, HiCache L2/L3, router | **Skip in v1**; keep KV export/import on the cache manager | [disaggregated-prefill-decode](../techniques/disaggregated-prefill-decode.md) |

## 10. Hands-on study plan
Record versions, driver and every number in [benchmarking.md](../../../design-history/benchmarking.md) format.
Report failures as they are.

**Exercise 1 - Read the radix tree with a pencil (laptop, no GPU, about 90 min)**
```bash
git clone --depth 1 --filter=blob:none --sparse https://github.com/sgl-project/sglang.git ~/src/sglang
cd ~/src/sglang && git sparse-checkout set python/sglang/srt/mem_cache python/sglang/srt/managers
git log -1 --format='%H %cd'                                   # record the commit
sed -n 251,300p python/sglang/srt/mem_cache/radix_cache.py     # TreeNode
sed -n 559,625p python/sglang/srt/mem_cache/radix_cache.py     # evict, lock/unlock
sed -n 658,770p python/sglang/srt/mem_cache/radix_cache.py     # match, split, insert
```
On paper, page size 1: insert "ABCD", then "ABXY", then match "ABCZ". Draw the tree after each
step, the `lock_ref` of every node while "ABCZ" runs, and which leaf is evicted first if 2 tokens
must be freed. Repeat with page size 2 and see what is no longer shared.

**Exercise 2 - Read the loops (laptop, about 60 min)**
```bash
sed -n 2220,2330p python/sglang/srt/managers/scheduler.py      # normal vs overlap loop
sed -n 309,345p python/sglang/srt/managers/overlap_utils.py    # FutureMap
sed -n 3028,3160p python/sglang/srt/managers/schedule_batch.py # retract_decode + order
```
Write in five lines why sampling of batch N+1 is launched after `process_batch_result(N)`. Then
read Mini-SGLang (`git clone https://github.com/sgl-project/mini-sglang`) for the same ideas in
~5k lines.

**Exercise 3 - T4 baseline (Kaggle, GPU T4 x2, about 60 min)**
```bash
!nvidia-smi --query-gpu=name,driver_version,compute_cap --format=csv
# driver >= 580: current release; else last CUDA 12 build
!pip install -q uv && uv pip install --system --prerelease=allow "sglang==0.5.23"   # or "sglang==0.5.19"
!nohup python -m sglang.launch_server --model-path Qwen/Qwen2.5-0.5B-Instruct --dtype float16 \
   --port 30000 --mem-fraction-static 0.8 > serve.log 2>&1 &
!sleep 150; grep -iE "attention|backend|KV|max_total_num_tokens|error" serve.log | head -30
!for c in 1 8 32; do python -m sglang.bench_serving --backend sglang --port 30000 \
   --dataset-name random --random-input-len 512 --random-output-len 128 \
   --num-prompts 200 --max-concurrency $c; done
```
If FlashInfer fails, restart with `--attention-backend triton --sampling-backend pytorch` and
record that. Record TTFT, ITL, output tok/s per concurrency. Whether the 0.5.19 PyPI wheel is the
cu129 build is **unverified**; check `pip show torch` after install.

**Exercise 4 - Radix cache on/off (same session, about 30 min)**
```bash
!python -m sglang.bench_serving --backend sglang --port 30000 --dataset-name generated-shared-prefix \
   --gsp-num-groups 4 --gsp-prompts-per-group 50 --gsp-system-prompt-len 1024 \
   --gsp-question-len 64 --gsp-output-len 64 --max-concurrency 16
!curl -s localhost:30000/metrics | grep -iE "cache_hit|hit_rate"
# restart with --disable-radix-cache and run the same bench; compare mean TTFT
```
This is the reference for ULIE NFR "cached 1,000-token prefix TTFT ≤ 20% of uncached".

**Exercise 5 - Policy and overlap ablation (same session, about 45 min)**
```bash
# restart three times, same bench as exercise 4 each time:
#   (a) default (fcfs, overlap on)  (b) --schedule-policy lpm  (c) --disable-overlap-schedule
# then force retraction:
#   --max-total-tokens 4096 with --random-input-len 1024 --random-output-len 512 --max-concurrency 32
!grep -i "retract" serve.log | head
```
At concurrency 1 on a 0.5B model, (c) vs (a) shows how much CPU time overlap hides.

**Exercise 6 - Structured output (same session, about 20 min)**
```python
from openai import OpenAI
c = OpenAI(base_url="http://localhost:30000/v1", api_key="x")
schema = {"type": "object", "properties": {"city": {"type": "string"}, "pop": {"type": "integer"}},
          "required": ["city", "pop"]}
r = c.chat.completions.create(model="Qwen/Qwen2.5-0.5B-Instruct",
      messages=[{"role": "user", "content": "Largest city in Japan, as JSON"}],
      response_format={"type": "json_schema", "json_schema": {"name": "c", "schema": schema}})
print(r.choices[0].message.content)
```
Time 50 such calls with and without `response_format`. No CPU exercise: SGLang's CPU path needs
Intel AMX, which the laptop lacks.

## 11. Quiz
1. What does `inc_lock_ref` do, and why does it walk all the way up to the root?
2. In one SGLang step, can a prefill and a decode run together by default? What does that mean
   for inter-token latency?
3. What is the "new-token ratio", and what happens to it after a retraction?
4. Which request does SGLang retract first, and what happens to its KV? How does vLLM differ?
5. In the overlap loop, how does batch N+1 get its input tokens without the CPU waiting for
   batch N?
6. Why does `--schedule-policy lpm` sometimes behave exactly like FCFS?

<details><summary>Answers</summary>

1. It adds 1 to `lock_ref` on the node and every ancestor. A node going from 0 to 1 moves its
   tokens from evictable to protected. A request needs its whole prefix path, not just the last
   node, so every ancestor must be safe from eviction.
2. No. `get_next_batch_to_run` builds a prefill batch if it can, else one decode step. Mixing
   needs `--enable-mixed-chunk`. So a large prefill delays every running stream by one step;
   chunked prefill keeps that step short.
3. The fraction of `max_new_tokens` the scheduler reserves for each running request when it
   admits new ones. It starts at 0.7 and decays over 600 steps to about 0.1. After a retraction it
   is reset upward to (decoded tokens + 20 per request) / total `max_new_tokens`.
4. The one with the fewest generated tokens (ties: the longest prompt). Its KV is freed right
   away and not inserted into the radix tree; it goes back to the waiting queue and is recomputed.
   vLLM preempts the newest running request and also recomputes, but its full blocks may still
   be in the prefix cache.
5. Through `FutureMap`: the forward of batch N writes its sampled token into a GPU buffer row for
   that request; batch N+1 gathers its input ids from those rows on the GPU.
6. When more than 128 requests are waiting, prefix-matching every one costs too much CPU, so the
   policy falls back to FCFS for that round.
</details>

## 12. Sources
All checked 2026-11-26 unless noted.

| # | Source | Used for |
|---|---|---|
| S1 | [github.com/sgl-project/sglang](https://github.com/sgl-project/sglang) | Licence, stars, forks, commits, scope |
| S2 | [SGLang release v0.5.23](https://github.com/sgl-project/sglang/releases/tag/v0.5.23) and [releases](https://github.com/sgl-project/sglang/releases) | Version, date, highlights, vendor numbers |
| S3 | Zheng et al., [SGLang: Efficient Execution of Structured Language Model Programs, arXiv:2312.07104](https://arxiv.org/abs/2312.07104) (checked 2026-11-24) | RadixAttention, 6.4× claim |
| S5 | [LMSYS blog: SGLang v0.4, 4 Dec 2024](https://lmsys.org/blog/2024-12-04-sglang-v0-4/) (checked 2026-11-24) | Overlap, router, XGrammar claims |
| S6 | [LMSYS blog: Mini-SGLang, 17 Dec 2025](https://lmsys.org/blog/2025-12-17-minisgl) (checked 2026-11-24) | Size, teaching version |
| S10 | [Docs: install](https://docs.sglang.io/docs/get-started/install.md) | CUDA 13, Python, T4 fallback flags, commands |
| S11 | Docs: [CPU server](https://docs.sglang.io/docs/hardware-platforms/cpu_server.md), [AMD](https://docs.sglang.io/docs/hardware-platforms/amd_gpu.md), [Intel XPU](https://docs.sglang.io/docs/hardware-platforms/xpu.md) (checked 2026-11-24) | Hardware |
| S13 | [Docs: model gateway](https://docs.sglang.io/docs/advanced_features/sgl_model_gateway.md) (checked 2026-11-24) | gRPC mode |
| S14 | [PyTorch blog: SMG](https://pytorch.org/blog/lightseek-smg/) (checked 2026-11-24) | Gateway, gRPC numbers |
| S20 | [DeepWiki: multi-process architecture](https://deepwiki.com/sgl-project/sglang/3.1-multi-process-architecture-and-ipc) (secondary, checked 2026-11-24) | Process layout cross-check |
| S21 | [LMSYS blog: DeepSeek with PD and large-scale EP on 96 H100s, 5 May 2025](https://lmsys.org/blog/2025-05-05-large-scale-ep/) | Per-node throughput |
| S22 | [LMSYS blog: DeepSeek on GB200 NVL72, Part II, 25 Sep 2025](https://lmsys.org/blog/2025-09-25-gb200-part-2) | Per-GPU throughput |
| S23 | [github.com/sgl-project/mini-sglang](https://github.com/sgl-project/mini-sglang) | Teaching version, Linux-only, commands |
| S24 | [`rust/sglang-radix-tree/README.md` @a3f0bff](https://github.com/sgl-project/sglang/blob/a3f0bff5babfe18d3862e134449cd8fd11fcb84a/rust/sglang-radix-tree/README.md) | Rust tree core and fallback rules |
| S25 | [`python/sglang/srt/mem_cache/README.md` @a3f0bff](https://github.com/sgl-project/sglang/blob/a3f0bff5babfe18d3862e134449cd8fd11fcb84a/python/sglang/srt/mem_cache/README.md) | Memory stack, unified memory rules |
| S26 | [`sgl-router/README.md` @a3f0bff](https://github.com/sgl-project/sglang/blob/a3f0bff5babfe18d3862e134449cd8fd11fcb84a/sgl-router/README.md) | Router policies, P/D, discovery |
| S27 | [Google Cloud: install GPU drivers](https://docs.cloud.google.com/compute/docs/gpus/install-drivers-gpu) and [CUDA 13.0 release notes](https://docs.nvidia.com/cuda/archive/13.0.0/cuda-toolkit-release-notes/) | T4 needs R580+; CUDA 13 driver floor 580.65.06 |
| S28 | [LMSYS blog: SGLang and NVIDIA on InferenceMAX and GB200, 14 Oct 2025](https://www.lmsys.org/blog/2025-10-14-sa-inference-max) | Default engine for DeepSeek in InferenceMAX |
| Code | [sglang @a3f0bff](https://github.com/sgl-project/sglang/tree/a3f0bff5babfe18d3862e134449cd8fd11fcb84a/python/sglang/srt): `mem_cache/radix_cache.py`, `mem_cache/evict_policy.py`, `managers/scheduler.py`, `managers/schedule_policy.py`, `managers/schedule_batch.py`, `managers/overlap_utils.py`, `managers/scheduler_components/new_token_ratio_tracker.py`, `constrained/base_grammar_backend.py`, `constrained/xgrammar_backend.py`, `layers/attention/base_attn_backend.py`, `entrypoints/http_server.py`, `arg_groups/fields/*.py`, `environ.py` | Own reading |

**Not verified this session:** Kaggle's current T4 driver version; SGLang actually running on a
T4 with FlashInfer; whether `sglang==0.5.19` from PyPI is the cu129 build; exact quantization
list; metric names for cache hits in `/metrics` (exercise 4 greps loosely on purpose). The
`--gsp-*` flags and the `sglang.bench_serving` alias were checked in the v0.5.19 and v0.5.23
tags (own reading).
