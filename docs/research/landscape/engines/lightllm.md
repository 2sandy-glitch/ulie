# Engine deep dive: LightLLM

**Status:** researched 2026-11-26 (draft, awaiting owner review). First LightLLM note in this
repo; there is no earlier teardown in [../../engines/](../../engines/).

Source code was read from a shallow clone of `main` at commit
[`4279451`](https://github.com/ModelTC/LightLLM/commit/42794515361a9aae5f64f3a5eac7f5db48ad0306)
(committed 2026-11-24), called "@4279451" below. File paths are relative to the repo root; line
numbers are at that commit. "Own reading" means I read the code myself and nobody else has
confirmed my reading. "Vendor claim" means the number comes from the LightLLM team (ModelTC /
SenseTime) with no independent check. Comments in the source are mostly in Chinese; my
translations are marked "(translated)".

## 1. Plain-English summary
- **What it is.** A pure-Python LLM server from the ModelTC group. Python control plane, GPU
  kernels written in OpenAI Triton, plus borrowed fast kernels (FlashInfer, FA3 via
  `sglang-kernel`, some vLLM quant kernels). No C++ or CUDA source in the repo at all.
- **Famous for "TokenAttention".** The KV cache is managed per token, not per block: every token
  of every request has its own slot number in one big pool. A table `req_to_token_indexs[request,
  position] -> slot` replaces vLLM's block table. Since 2026 the page size is a flag
  (`--page_size`, default **1**), so "token-level" is just "page size 1".
- **Famous for the "Efficient Router".** Before a new request joins the batch, the router
  computes the **peak** KV memory the whole batch will need in the future (not just now). If the
  peak fits, the request is admitted. Under light load it guesses output lengths from history
  (an EMA); under heavy load it assumes the worst case (`max_new_tokens`). This is the
  "Past-Future scheduler" paper (ASPLOS 2025).
- **Many processes, glued by ZeroMQ and shared memory.** HTTP server, router, detokenizer,
  metrics, one inference process per GPU. Request objects live in shared memory; ZMQ only passes
  indexes. Since v1.1 the router no longer drives each forward step: it drops new batches into a
  shared-memory buffer and the inference process runs its own loop.
- **Research favourite.** Small and hackable; papers such as S-LoRA, VTC, LoongServe and
  ParrotServe were built on it, and vLLM and SGLang reuse some of its Triton kernels (README).
- **On a T4.** Docs list T4 (sm75) as supported. In practice: use `--data_type fp16` (no bf16 on
  T4), force Triton attention, and the current wheels need CUDA 13 (driver 580+). Unverified on
  Kaggle.
- **For ULIE:** copy the router's peak-memory admission test (it is ten lines and very
  teachable); copy the idea "page size is a setting, 1 is legal"; keep ULIE's block pool and
  ADR-0016 hash-chain prefix index rather than LightLLM's token-level radix tree; skip the
  multi-process ZMQ design for v0.x.

**Everyday analogy.** LightLLM is a **theatre box office that sells single seats, not rows**.
vLLM sells seats in rows of 16 (blocks); a party of 17 must buy two rows. LightLLM sells exactly
17 seats, wherever they are, and the seating chart (`req_to_token_indexs`) records which seat
each person got. The box office manager (router) does not just check "are there seats now?".
She looks at every party already inside, asks "how long will each stay and how many friends
will still join them?", and works out the moment the theatre will be **fullest**. Only if that
peak fits does she sell to the next party. When the theatre is quiet she guesses stays from
yesterday's average; when it is nearly full she assumes everyone stays until closing.

## 2. Facts
| Item | Value | Source |
|---|---|---|
| Maker | ModelTC (model toolchain group linked to SenseTime and Beihang University; paper authors list both). Contact via Discord | [repo](https://github.com/ModelTC/LightLLM), [ASPLOS'25 paper](https://arxiv.org/abs/2507.10150) (checked 2026-11-26) |
| Licence | Apache-2.0 | `LICENSE` @4279451, [repo](https://github.com/ModelTC/LightLLM) (checked 2026-11-26) |
| Languages | Python only: about 246k lines of `.py`, 0 lines of `.cu`/`.cpp`/`.c`/`.h` in the repo (own count with `find … | wc -l`). Kernels are Triton (Python DSL). Native code comes from dependencies: PyTorch 2.11, FlashInfer 0.6.18, `sglang-kernel` 0.4.5, vLLM 0.22.1 (Docker) | `requirements.txt`, `docker/Dockerfile` @4279451 |
| Latest version | **v1.2.0, 10 Aug 2026** (tag commit date). Earlier: v1.1.0 (3 Sep 2025), v1.0.1 (3 Mar 2025), v1.0.0 (18 Feb 2025). About two releases a year; most users run `main` or the `ghcr.io/modeltc/lightllm:main` image | [releases](https://github.com/ModelTC/LightLLM/releases), `git ls-remote --tags` (checked 2026-11-26). The releases page shows no year; years inferred from tag commit dates and the README news list |
| Activity | 4.4k stars, 389 forks, 1,088 commits, 100 open issues, 79 open PRs. Last commit on `main` 24 Nov 2026, so active | [repo](https://github.com/ModelTC/LightLLM) (checked 2026-11-26) |
| Runtime needs | Linux; Python 3.10; CUDA 13.0 wheels (`cu130`); GPU compute capability 7.0+; Moore Threads MUSA as a second platform. No CPU, ROCm or Windows path (`device_utils.py` asserts "Only support cuda and musa now") | [installation](https://lightllm-en.readthedocs.io/en/latest/getting_started/installation.html) (checked 2026-11-26), `lightllm/utils/device_utils.py` @4279451 |
| Main use | Multi-user serving on NVIDIA data-centre GPUs, recently tuned for DeepSeek-V3/R1, Qwen3/3.5 MoE and multimodal models; also a base for serving research and RL rollouts (verl) | README, v1.2.0 release notes |

## 3. Architecture

```
 clients (openai SDK, anthropic SDK, curl, TGI-style /generate)
        │ HTTP/1.1 + SSE
 ┌──────▼─────────────────────────────────────────────────────────────────┐
 │ HTTP server  lightllm/server/api_http.py (FastAPI on hypercorn)         │
 │  HttpServerManager (httpserver/manager.py): chat template, tokenize,    │
 │  writes the Req object into SHARED MEMORY (core/objs/shm_req_manager)   │
 └──────┬──────────────────────────────────────────────▲──────────────────┘
        │ ZMQ PUSH: GroupReqIndexes (only shm indexes)   │ ZMQ: decoded text
 ┌──────▼────────────────────────────┐       ┌──────────┴─────────────────┐
 │ Router process                    │       │ Detokenization process     │
 │ router/manager.py loop_for_fwd    │       │ detokenization/manager.py  │
 │  every 5 ms: recv reqs, run       │       │  reads new token ids from  │
 │  ReqQueue.generate_new_batch()    │       │  shm, incremental detok,   │
 │  (peak-memory admission test)     │       │  stop strings              │
 └──────┬────────────────────────────┘       └──────────▲─────────────────┘
        │ shm_reqs_io_buffer (shared memory)             │ token ids in shm
 ┌──────▼────────────────────────────────────────────────┴─────────────────┐
 │ Inference process ×TP (one per GPU)   router/model_infer/               │
 │  ChunkedPrefillBackend.infer_loop (mode_backend/chunked_prefill/impl.py)│
 │   ├ _try_read_new_reqs → InferReq objects                               │
 │   ├ _get_classed_reqs: split prefill/decode, KV budget, pause victims   │
 │   ├ ControlState.select_run_way: PREFILL or DECODE this step            │
 │   └ model.forward (basemodel.py) on an overlap stream, 2 threads        │
 │  KV pool: FullAttKVAllocator (free-page stack) + ReqManager             │
 │  (req_to_token_indexs [max_req+1, max_len] int32 on GPU) + RadixCache   │
 └─────────────────────────────────────────────────────────────────────────┘
 side processes: metrics manager, req-id generator, embed cache (multimodal),
 visual/audio encoders, multi-level KV cache (CPU/disk), PD master (disaggregation)
```

Processes are started in `lightllm/server/api_start.py:425-505` (`process_manager.
start_submodule_processes`; router and detokenizer together at about line 502).

**Life of one chat request (own reading @4279451).**
1. `POST /v1/chat/completions` (`api_http.py:392`) → `api_openai.py` applies the chat template.
2. `HttpServerManager` tokenizes, allocates a shared-memory `Req` slot, and pushes the slot
   index to the router over ZMQ (`httpserver/manager.py:61`, `send_to_router`).
3. Router `_recv_new_reqs_and_schedule` (`router/manager.py:456`) drains up to 64-256 messages,
   puts them in the waiting list, and calls `generate_new_batch`
   (`req_queue/chunked_prefill/impl.py:47`), which admits requests in FCFS order while the
   peak-memory test passes (section 4.2).
4. Router `_add_batch` (`manager.py:311`) writes the new batch into `shm_reqs_io_buffer`. It does
   not wait for the forward pass. The router sleeps `--schedule_time_interval` (5 ms) and loops.
5. Inference process `infer_loop` (`chunked_prefill/impl.py:52`) reads the buffer, matches the
   prompt against the radix cache, allocates KV slots, and picks PREFILL or DECODE for this step.
6. Prefill: chunked by `--batch_max_tokens`; Triton/FA3/FlashInfer prefill kernel writes K/V to
   the slots named in `req_to_token_indexs`. Decode: one token per running request.
7. Sampled token ids are written to shared memory; the detokenizer turns them into text; the HTTP
   process streams SSE chunks.
8. On finish, the request's slots are inserted into the radix tree (prefix cache) or returned to
   the free stack (`infer_batch.py:153`, `free_a_req_mem`).

## 4. Key techniques and how LightLLM implements them

### 4.1 TokenAttention: the token-level KV pool
- **Pool.** `FullAttKVAllocator` (`lightllm/common/attention_state/allocators/
  full_att_kv_allocator.py:15-106`). One flat KV tensor of `size` token slots, allocated at
  start-up from `--mem_fraction` (default 0.8) or `--max_total_token_num`.
- **Free list = a stack of page starts**, held in a pinned CPU int32 tensor `_mem_state`. Slots
  `[_mark_start, _mark_end)` are free. `alloc(n)` takes the next `n/page_size` entries and moves
  `_mark_start` up (lines 46-64). `free(idx)` writes the page starts back just below
  `_mark_start` and moves it down (lines 66-87). Both are O(n) slices with no search. Freed slots
  are reused first (LIFO).
- **One extra "hold" page** after the pool (line 42) is what padding rows point to; same role as
  vLLM's null block.
- **Per-request table.** `ReqManager` (`lightllm/common/req_manager/base.py:39-55`) keeps
  `req_to_token_indexs`, a GPU int32 tensor of shape `[max_request_num + 1, max_seq_len]`. Row
  `r`, column `p` = the pool slot holding token `p` of request `r`. The extra row is the padding
  request. This table **is** the "block table", just one entry per token.
- **Kernel side.** The classic decode kernel `token_attention_nopad_att1.py` (`lightllm/common/
  attention/kernels/gqa/bf16/decode/`) loads `k_loc = Req_to_tokens[req, n]` for a tile of
  positions `n`, then gathers K rows from those slots, computes `q·k`, and writes scores. Stage 2
  (`token_attention_softmax_and_reducev.py`) does softmax and the weighted sum of V. Newer
  default paths use `gqa_flash_decoding*.py` (split-K "flash decoding" in Triton) with the same
  per-token index.
- **Page size is now a flag.** `--page_size` (default 1, `api_cli.py:551`). Values above 1 make
  each request reserve page-aligned slots so FlashInfer/FA3 paged kernels and the cache work on
  whole pages.
- **Docs are out of date (own reading).** The [TokenAttention page](https://lightllm-en.readthedocs.io/en/latest/framework/token_attention.html)
  still shows a GPU boolean `mem_state` plus `cumsum` allocator and says it "tends to allocate
  contiguous" memory. The code @4279451 uses the CPU free-page stack above, with no preference
  for contiguity. Trust the code.

**Why it matters.** Waste is at most `page_size - 1` slots per request, so 0 at page size 1. The
cost: the index table is 16x larger than a 16-token block table, and every K/V load in attention
is an indirect gather. Fast kernels (FlashInfer, FA3) prefer pages, which is why LightLLM grew a
page size.

### 4.2 The Efficient Router: peak-memory admission ("Past-Future")
- **The rule** (`lightllm/server/router/req_queue/chunked_prefill/impl.py:20-44`). For every
  request in the running batch plus the candidate, form `(a, b)` = (tokens already in KV, tokens
  still to come). Sort by `b` descending. Then

  `peak = max over i of ( b_i × (i+1) + sum_{j≤i} a_j )`

  Admit the candidate only if `peak < max_total_tokens` and the request count is under
  `--running_max_req_size` (default 256). Reason: the batch is fullest just before some request
  finishes; with requests sorted by remaining length, those moments are exactly the `i` above.
  The [router doc](https://lightllm-en.readthedocs.io/en/latest/framework/router.html) explains
  it with a picture.
- **Where "past" comes in** (`lightllm/server/core/objs/req.py:532-551`). `b` uses the full
  `max_new_tokens` when the server is **busy**, but `min(max_new_tokens, max(1.1 × generated so
  far, EMA of past output lengths))` when it is not. Busy means KV used ≥ `router_token_ratio`
  (auto 0.85, `api_start.py:107-112`; check in `base_queue.py:101-107`). The EMA starts at 2048
  and adapts (`router/stats.py:10-21`). `b` also adds a safety margin: one page, two steps of MTP
  tokens, plus 16 tokens.
- **Result.** Optimistic packing when quiet, worst-case packing when nearly full. The paper
  reports up to 2-3x goodput over other schedulers under heavy load (vendor claim,
  [arXiv:2507.10150](https://arxiv.org/abs/2507.10150), checked 2026-11-26).

### 4.3 Pause instead of crash (preemption)
Because the estimate can be optimistic, the inference process checks real capacity every step
(`base_backend.py:699-890`, `_get_classed_reqs`, own reading):
- It walks the ready requests, subtracting each decode's and prefill chunk's KV need from
  `can_alloc_token_num`.
- A request that does not fit is marked `wait_pause`, **at most 2 per step**
  (`pause_max_req_num = 2`, line 759), so a squeeze does not stop everyone at once.
- `pause_reqs` (`infer_batch.py:354-371`) frees the request's KV (inserting its prefix into the
  radix tree first, so recompute is often cheap) and marks it `paused`.
- Every 100 steps (`control_state.py:53-54`) `recover_paused_reqs` (`infer_batch.py:373-394`)
  resumes paused requests, in order, if their whole current length fits.

So LightLLM's preemption is **recompute**, like vLLM, but the victim is "the first requests that
didn't fit this step", not "the newest running request".

### 4.4 Prefill vs decode choice and chunked prefill
- One step is either PREFILL or DECODE (not mixed, unless `--enable_prefill_decode_mixed`).
  `ControlState.select_run_way` (`mode_backend/chunked_prefill/control_state.py:17-51`):
  "aggressive" mode (default) runs prefill whenever there is one; normal mode runs
  `router_max_wait_tokens` decode steps between prefills.
- Chunked prefill is on by default; prefill tokens per step are capped by `--batch_max_tokens`
  (`base_backend.py`, `prefill_tokens + token_num > self.batch_max_tokens`).
- Compare vLLM: one token budget, decode and prefill chunks in the **same** step. LightLLM keeps
  them in separate steps, which is simpler but can stall decodes during long prefills.

### 4.5 Prefix cache: token-level radix tree
`RadixCache` (`lightllm/server/router/dynamic_prompt/radix_cache.py`, 594 lines), on by default
(`--disable_dynamic_prompt_cache` turns it off). Nodes hold token-id keys and slot-index values;
ref counts guard nodes in use. `evict` (lines 373-393) pops least-recently-used **leaf** nodes
with ref count 0 from a sorted set and returns their slots. Same design family as SGLang's
RadixAttention, at token granularity. A separate `hybrid_att_radix_cache.py` handles models that
mix full and linear attention (Qwen3.5, Qwen3-Next) with big and small state pages (v1.2.0).

### 4.6 CPU/GPU overlap ("unified folding", v1.1)
The router is fully decoupled from the forward pass (section 3). Inside the inference process two
threads alternate: while one launches step n on the GPU, the other finishes post-processing of
step n-1 and prepares step n+1 (`overlap_events.py`, `OverlapEventPack` in `infer_loop`). Vendor
description: [v1.1.0 blog](https://www.light-ai.top/lightllm-blog/2025/09/03/lightllm.html)
(checked 2026-11-26). Same goal as vLLM's async scheduling.

### 4.7 Attention backend choice
`lightllm/common/basemodel/attention/create_utils.py:58-102`. Flags `--llm_prefill_att_backend`
and `--llm_decode_att_backend` take `auto|triton|fa3|flashinfer`. Auto priority: prefill
`fa3 > flashinfer > triton`; decode `flashinfer > fa3 > triton`. Each candidate is validated at
start-up and Triton is the always-present fallback. On a T4 FA3 (Hopper only) drops out; whether
FlashInfer passes validation on sm75 is **unverified** (vLLM gates it off on sm75 because of
[flashinfer#3620](https://github.com/flashinfer-ai/flashinfer/issues/3620)), so force `triton`.

### 4.8 Other features (brief)
| Feature | How | Pointer |
|---|---|---|
| KV quantization | `--llm_kv_type int8kv / int4kv / fp8kv_*`; own Triton int8/int4 decode kernels | `api_cli.py:578`, `kernels/gqa/int8kv/`, `int4kv/` |
| Weight quantization | `--quant_type` w8a8, fp8 variants (Triton or vLLM kernels), AWQ / AWQ-Marlin (vLLM) | `api_cli.py:759` |
| Speculative decoding | MTP / EAGLE / EAGLE-3 via `--mtp_mode`; DeepSeek and Qwen MTP heads | `api_cli.py:865`, `model_infer/mtp_speculative/` |
| Structured output | XGrammar; plus the team's Pre³ pushdown-automata work (ACL 2025) | `model_infer/structured_output/state_factory.py` |
| Parallelism | TP, DP attention with balanced DP scheduler, EP (DeepEP), multi-node | `--tp`, `--dp`, `router/req_queue/dp_balancer/` |
| PD disaggregation | `--run_mode prefill/decode/pd_master`, NIXL KV transfer | `api_cli.py:9` |
| Multi-level KV cache | GPU → CPU → disk tiers | `server/multi_level_kv_cache/` |
| CUDA graphs | Decode graphs on by default up to `--graph_max_batch_size` 256 | `common/basemodel/cuda_graph.py` |
| Triton autotune | Kernel configs tuned at start-up (v1.1) | `common/all_kernel_configs/` |

## 5. Support matrix
| Area | Support @4279451 | Notes |
|---|---|---|
| OS | Linux only | Docs |
| NVIDIA | sm70+ in docs (V100, T4, A100, L4, H100); FA3 paths Hopper only; sm100 build flag | CUDA 13 wheels need driver 580+ (**unverified on Kaggle**) |
| AMD ROCm | **No** | `device_utils.py` asserts cuda or musa |
| Other | Moore Threads MUSA | `generate_requirements_musa.sh` |
| CPU | **No** | Allocates on `"cuda"` directly (`req_manager/base.py:50`) |
| Dtypes | fp16, bf16, fp32 weights (`--data_type`); fp8/int8/int4 quant | T4: fp16 only |
| Model families | 57 model directories: Llama, Qwen 1-3.5 (+MoE, VL, Omni), DeepSeek V2/V3/V3.2/V4, Mixtral, Mistral, Gemma 2-4, GLM-4/5, gpt-oss, InternLM/InternVL, Phi-3, MiniCPM, StarCoder, Whisper, reward models | `lightllm/models/` |
| Weight formats | Hugging Face safetensors (`--load_way HF`); no GGUF | `api_cli.py` |
| Multi-GPU | TP, DP, EP, PD split, multi-node | - |

## 6. API and deployment
- **Endpoints** (`lightllm/server/api_http.py`): `/v1/chat/completions` (392), `/v1/completions`
  (412), `/v1/models` (490), `/v1/responses` (467), Anthropic `/v1/messages` (432), TGI-style
  `/generate` and `/generate_stream` (314, 336), `/health`, `/healthz`, `/liveness`,
  `/readiness`, `/metrics` (541, Prometheus), `/token_load` (291), `/tokens`, profiler routes.
- **Launch:** `python -m lightllm.server.api_server --model_dir <path> --tp 1` (default port
  8000). About 159 CLI flags in `api_cli.py`; no config file.
- **Docker:** `ghcr.io/modeltc/lightllm:main`, base `nvidia/cuda:13.0.0-cudnn-devel-ubuntu22.04`.
  Needs a large `/dev/shm` (2 GB+ for text, 16 GB for multimodal) because requests live in
  shared memory.
- **Metrics:** names prefixed `lightllm_` (for example `lightllm_batch_pause_size`,
  `lightllm_queue_size`).

## 7. Performance and weaknesses

### 7.1 Published numbers
| Claim | Conditions | Type |
|---|---|---|
| "Fastest DeepSeek-R1 serving on a single H200 machine" (v1.0.0) | 8×H200; numbers only in blog charts | Vendor claim, [README](https://github.com/ModelTC/LightLLM) (checked 2026-11-26) |
| Beats sglang 0.5.2rc0 and vllm 0.10.1.1 | DeepSeek-671B FP8, TP8, H200, in/out 1k/1k, 4k/1k, 8k/1k, 200 requests at 100 QPS; values only in charts | Vendor claim, [v1.1.0 blog](https://www.light-ai.top/lightllm-blog/2025/09/03/lightllm.html) (checked 2026-11-26) |
| Up to 2-3x goodput vs other schedulers under heavy load | Paper set-up (SLA goodput); deployed "on a cluster with thousands of GPUs" | Vendor/academic claim, [arXiv:2507.10150](https://arxiv.org/abs/2507.10150) (checked 2026-11-26) |
| Old LLaMA-7B ShareGPT benchmark vs vLLM | `benchmark.md` gives commands only, no numbers, and an old vLLM API | Repo |

**No independent benchmark found.** A web search (2026-11-26) for third-party LightLLM vs
vLLM/SGLang numbers returned only vLLM/SGLang/LMDeploy comparisons. All numbers above are
**unverified** by anyone outside the project. Nothing on T4 or small models is published.

### 7.2 Weaknesses (own reading unless linked)
- Python everywhere, so CPU overhead per step needs the overlap threads and CUDA graphs to hide.
- Many processes plus big shared memory: hard to run in small containers; `/dev/shm` errors are
  a common start-up failure (docs warn about it).
- Separate prefill and decode steps (default) can add inter-token latency spikes during long
  prompts; mixed mode is opt-in.
- Docs lag the code (TokenAttention page, `benchmark.md`); comments mainly in Chinese.
- NVIDIA (and MUSA) only; no CPU or AMD path.
- Small community (4.4k stars vs vLLM 97.6k); slow formal releases (v1.2.0 is 3.5 months old).
- Token-level index table costs memory: `(max_req+1) × max_len × 4` bytes (256 requests ×
  32k tokens ≈ 32 MiB), and gathers are uncoalesced at page size 1.

## 8. Strengths, weaknesses, when to choose
| Strengths | Weaknesses |
|---|---|
| Very readable scheduler; admission rule is ten lines of numpy | Python control plane; many processes |
| Zero KV waste at page size 1; page size is tunable | Indirect per-token gathers; big index table |
| Peak-memory admission avoids most preemptions | Docs out of date; mostly Chinese comments |
| Strong on DeepSeek/Qwen MoE at scale (vendor) | Linux + NVIDIA/MUSA only |
| Good research base (many papers built on it) | Small community, few releases |

**Choose LightLLM when** you research scheduling or KV management and want to change Python, or
you serve DeepSeek/Qwen MoE on Hopper and its benchmarks hold for your workload. **Choose vLLM**
for broad hardware, models and community. **Choose SGLang** for heavy prefix sharing and
agentic workloads. **Choose llama.cpp** for CPU and laptops.

## 9. What ULIE should take
| LightLLM item | Verdict | How in ULIE | ADR |
|---|---|---|---|
| Peak-memory admission test (`chunked_prefill/impl.py:20-44`) | **Copy idea** | Add as the admission check in front of the token-budget scheduler: compute peak KV over the batch's future, admit only if it fits. Pure C++, unit-testable with the fake runner. Cuts preemptions; vLLM has no equivalent | [0017](../../../adr/0017-token-budget-step-scheduler.md) |
| Busy/quiet switch + EMA of output length | **Copy idea, later** | `Policy` option: optimistic estimate below 85% KV use, worst case above. Measure preemptions with and without | [0017](../../../adr/0017-token-budget-step-scheduler.md) |
| Page size as a setting, 1 allowed | **Copy idea** | ADR-0016 already makes block size a setting; allow 1 in tests to compare waste vs gather cost on T4 | [0016](../../../adr/0016-paged-kv-cache-and-prefix-index.md) |
| Free-page stack with two marks | **Copy idea** | Simplest correct free list; O(1) per page. ULIE still needs vLLM-style LRU order for prefix-cache eviction, so use the stack only when the prefix cache is off | [0016](../../../adr/0016-paged-kv-cache-and-prefix-index.md) |
| "Hold" page for padding rows | **Copy idea** | Same as vLLM's null block, already planned | [0016](../../../adr/0016-paged-kv-cache-and-prefix-index.md) |
| Pause at most 2 requests per step, recover every N steps | **Copy idea** | Bound preemptions per step; good for tail latency. Test with trace replay | [0017](../../../adr/0017-token-budget-step-scheduler.md) |
| Token-level radix tree | **Do differently** | Keep ADR-0016 hash chain per full block; radix tree only if measured | [0016](../../../adr/0016-paged-kv-cache-and-prefix-index.md) |
| Separate prefill/decode steps | **Do differently** | ULIE mixes them under one token budget (vLLM style) | [0017](../../../adr/0017-token-budget-step-scheduler.md) |
| Router ↔ worker via shm buffer + ZMQ, many processes | **Do differently** | v0.x one process with `EngineChannel`; v1.0 two processes | [0012](../../../adr/0012-staged-process-model.md) |
| Triton token-attention / flash-decoding kernels | **Reuse as reference** | Read `token_attention_nopad_att1.py` and `gqa_flash_decoding_stage1.py` as the simplest paged-decode designs before writing ULIE's CUDA kernel | [0004](../../../adr/0004-kernel-strategy-split-hybrid.md) |
| Backend priority list with start-up validation | **Copy idea** | Matches the ops registry: validate each candidate kernel at load, fall back to own kernel | [0005](../../../adr/0005-backend-abstraction.md) |
| `/token_load`, `lightllm_batch_pause_size` metric | **Copy idea** | Add a "paused/preempted requests" gauge next to the vLLM names | [0019](../../../adr/0019-observability-metrics-and-profiling-markers.md) |
| 159 flags, no config file | **Do differently** | YAML + env + flags with one key set | [0013](../../../adr/0013-configuration-flags-env-yaml.md) |
| LightLLM as a D20 benchmark target | **Skip** | Not in D20; optional one-off only if the admission rule is copied, to compare preemption counts | [0021](../../../adr/0021-testing-and-benchmarking-approach.md) |

**Proposed ADR update (for owner review, not made here):** ADR-0017 add "peak-memory admission
check (LightLLM router) as an optional `Policy` feature, after the base scheduler works".

## 10. Hands-on study plan
Record versions, driver and every number. Report failures as they are.

**Exercise 1 - The admission rule by hand (laptop, no GPU, 30 min)**
```bash
python3 - <<'EOF'
import numpy as np
def peak(reqs):                       # reqs = [(tokens_in_kv, tokens_still_to_come)]
    r = sorted(reqs, key=lambda x: -x[1])
    b = np.array([x[1] for x in r]); a = np.cumsum([x[0] for x in r])
    return int((b * np.arange(1, len(r)+1) + a).max())
batch = [(500, 100), (40, 300), (1200, 20)]
print(peak(batch), peak(batch + [(300, 200)]))   # admit the new one if < pool size
EOF
```
Then check by simulation: step the batch one token at a time and print the true maximum. They
must match.

**Exercise 2 - Read the allocator and the router (laptop, 60 min)**
```bash
git clone --depth 1 https://github.com/ModelTC/LightLLM.git ~/src/lightllm && cd ~/src/lightllm
git log -1 --format='%H %cd'
sed -n 15,106p lightllm/common/attention_state/allocators/full_att_kv_allocator.py
sed -n 20,44p  lightllm/server/router/req_queue/chunked_prefill/impl.py
sed -n 532,551p lightllm/server/core/objs/req.py
sed -n 750,870p lightllm/server/router/model_infer/mode_backend/base_backend.py
```
Write in your own words: when is a request paused, and when does it come back?

**Exercise 3 - Serve on a Kaggle T4 (GPU T4 x2, 60 min, may fail)**
```bash
!nvidia-smi --query-gpu=name,driver_version,compute_cap --format=csv   # need driver >= 580 for cu130
!git clone --depth 1 https://github.com/ModelTC/LightLLM.git && cd LightLLM && \
  pip install -q -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cu130 && \
  pip install -q -e .
!nohup python -m lightllm.server.api_server --model_dir Qwen/Qwen2.5-0.5B-Instruct \
   --data_type fp16 --llm_prefill_att_backend triton --llm_decode_att_backend triton \
   --mem_fraction 0.7 --running_max_req_size 64 --port 8000 > serve.log 2>&1 &
!sleep 180; tail -30 serve.log; df -h /dev/shm
!curl -s localhost:8000/v1/chat/completions -H 'content-type: application/json' \
   -d '{"model":"x","messages":[{"role":"user","content":"Say hi"}],"max_tokens":20}'
```
If `--model_dir` needs a local path, run `huggingface-cli download Qwen/Qwen2.5-0.5B-Instruct
--local-dir /kaggle/working/qwen` first. If the driver is too old or a dependency has no sm75
build, record the error; that is a useful finding for ULIE's T4 story. Whether `requirements.txt`
installs cleanly on Kaggle is **unverified**.

**Exercise 4 - Load test and watch pauses (same session, 30 min)**
```bash
pip install -q "vllm==0.34.0" --no-deps   # only for the bench client; or use ULIE's tools/ load generator
vllm bench serve --backend openai-chat --base-url http://localhost:8000 \
  --endpoint /v1/chat/completions --model Qwen/Qwen2.5-0.5B-Instruct --dataset-name random \
  --random-input-len 512 --random-output-len 256 --num-prompts 200 --max-concurrency 32
curl -s localhost:8000/metrics | grep -E "lightllm_(batch_pause_size|queue_size|batch_current_size)"
curl -s localhost:8000/token_load
```
Then restart with `--max_total_token_num 8000` to squeeze the pool, repeat, and compare pauses.
`vllm bench` without its dependencies may not import; fall back to any OpenAI load generator.

**Exercise 5 - Page size 1 vs 16 (same session, 30 min)**
Restart with `--page_size 16`, rerun exercise 4 at concurrency 32, and compare output tok/s and
mean ITL. This is the token-level vs block-level trade-off measured on a real T4.

## 11. Quiz
1. What does `req_to_token_indexs[r, p]` hold, and what is its vLLM equivalent?
2. Why is the batch's peak KV use always at one of the moments in the sorted formula?
3. When does the router use `max_new_tokens` and when an EMA guess for the remaining length?
4. What happens when a running request no longer fits in KV memory?
5. Name one cost of page size 1 compared with 16.
6. Why can't LightLLM run on the owner's laptop CPU?

<details><summary>Answers</summary>

1. The KV pool slot that stores token `p` of request `r`. It is a block table with one entry per
   token (vLLM's block table maps a 16-token block to a block id).
2. Total use only grows until some request finishes and frees its slots. With requests sorted by
   remaining length (longest first), the i-th finish happens after `b_i` more steps, when the
   first i requests have each added `b_i` tokens; just before that is a local maximum. So the
   global peak is the max over i.
3. Worst case (`max_new_tokens`) when KV use is at or above `router_token_ratio` (0.85) or the
   request sets `ignore_eos`; otherwise `min(max_new_tokens, max(1.1 × generated, EMA))`.
4. The inference process marks it `wait_pause` (at most 2 per step), frees its KV (keeping the
   prefix in the radix tree), marks it paused, and every 100 steps tries to resume paused
   requests that fully fit. Work is recomputed, mostly from the cached prefix.
5. A 16x larger index table and indirect, uncoalesced per-token gathers in attention; fast paged
   kernels (FlashInfer, FA3) want pages.
6. It supports only CUDA and MUSA platforms (`device_utils.py` assert) and allocates tensors on
   `"cuda"` directly; there is no CPU backend.
</details>

## 12. Sources
All checked 2026-11-26.

| # | Source | Type |
|---|---|---|
| 1 | LightLLM source at [`4279451`](https://github.com/ModelTC/LightLLM/tree/42794515361a9aae5f64f3a5eac7f5db48ad0306): `lightllm/common/attention_state/allocators/full_att_kv_allocator.py`, `lightllm/common/req_manager/base.py`, `lightllm/server/router/{manager.py,stats.py}`, `lightllm/server/router/req_queue/{base_queue.py,chunked_prefill/impl.py}`, `lightllm/server/core/objs/req.py`, `lightllm/server/router/model_infer/{infer_batch.py,mode_backend/base_backend.py,mode_backend/chunked_prefill/}`, `lightllm/server/router/dynamic_prompt/radix_cache.py`, `lightllm/common/basemodel/attention/create_utils.py`, `lightllm/common/attention/kernels/gqa/`, `lightllm/server/{api_cli.py,api_start.py,api_http.py}`, `lightllm/utils/device_utils.py`, `requirements.txt`, `docker/Dockerfile` | Source code (own reading) |
| 2 | [LightLLM repo and README](https://github.com/ModelTC/LightLLM) | Official |
| 3 | [Releases v1.0.0-v1.2.0](https://github.com/ModelTC/LightLLM/releases) | Official release notes |
| 4 | [Docs: installation](https://lightllm-en.readthedocs.io/en/latest/getting_started/installation.html), [TokenAttention](https://lightllm-en.readthedocs.io/en/latest/framework/token_attention.html), [Efficient Router](https://lightllm-en.readthedocs.io/en/latest/framework/router.html) (also in `docs/EN/source/` @4279451) | Official docs (partly stale) |
| 5 | [v1.1.0 blog](https://www.light-ai.top/lightllm-blog/2025/09/03/lightllm.html) | Official blog (vendor claims) |
| 6 | Gong et al., Past-Future Scheduler, ASPLOS 2025, [arXiv:2507.10150](https://arxiv.org/abs/2507.10150), [ACM](https://dl.acm.org/doi/10.1145/3676641.3716011) | Paper (authors are the makers) |
| 7 | Chen et al., Pre³, ACL 2025, [arXiv:2506.03887](https://arxiv.org/pdf/2506.03887) | Paper (authors are the makers) |
| 8 | [flashinfer#3620](https://github.com/flashinfer-ai/flashinfer/issues/3620) | Upstream issue (T4 shared-memory bug) |
| 9 | Web search for independent LightLLM benchmarks (none found), e.g. [AIMultiple inference engines](https://aimultiple.com/inference-engines) | Third-party, no LightLLM data |
| 10 | Sibling notes [vllm.md](vllm.md), [llama-cpp.md](llama-cpp.md); technique notes [../techniques/paged-attention.md](../techniques/paged-attention.md), [../techniques/prefix-caching.md](../techniques/prefix-caching.md), [../techniques/continuous-batching.md](../techniques/continuous-batching.md) | Project notes |
