# Engine deep dive: NVIDIA Dynamo

**Status:** researched 2026-11-26 (draft, awaiting owner review) · **Scope:** Dynamo is not an
engine. It is the layer **above** engines (vLLM, SGLang, TensorRT-LLM) that turns many GPUs into
one service. This note explains what it does, how its router and KV-transfer path are written,
and what ULIE (a single-node engine) should learn from it.

Source code was read from a sparse shallow clone of `main` at commit
[`bde9d89`](https://github.com/ai-dynamo/dynamo/commit/bde9d89f89bcedf25acae551bbdcc270a1fa27be)
(committed 2026-11-25), called "@bde9d89" below. NIXL headers were read at
[`f12d98b`](https://github.com/ai-dynamo/nixl/commit/f12d98b) (2026-11-25), called "@f12d98b".
Paths are relative to each repo root; line numbers are at those commits. "Own reading" means I
read the code myself and nobody has confirmed my reading. "Vendor claim" means the number comes
from NVIDIA or a partner, with no independent check. Nothing in section 10 has been run yet.

## 1. Plain-English summary
- **What it is.** An open-source "datacenter-scale" serving stack from NVIDIA. It does not run
  the model itself. It sits in front of vLLM, SGLang or TensorRT-LLM workers and decides **which
  GPU gets which request, and which GPU does which half of the work** ([README](https://github.com/ai-dynamo/dynamo), checked 2026-11-26).
- **Four big ideas.**
  1. **Disaggregated serving:** prefill (read the prompt) and decode (write the answer) run on
     different GPU pools. The KV cache is copied from the prefill GPU to the decode GPU.
  2. **KV-aware router:** before sending a request, it checks which worker already holds the
     longest matching prompt prefix in its KV cache, and balances that against load.
  3. **NIXL:** a separate C++ library that moves KV blocks GPU-to-GPU (NVLink, InfiniBand/UCX,
     PCIe), without blocking the engines.
  4. **Planner:** an autoscaler that adds or removes prefill and decode workers to meet latency
     targets (TTFT, ITL) at the lowest GPU cost.
- **The fifth idea is gone.** The "KV Block Manager" (KVBM, multi-tier KV offload to CPU/SSD)
  was a headline feature at launch. It was **deprecated in v1.5.0 and is removed on `main` for
  v1.8.0**. Dynamo now tells users to use the engine's own offloading, LMCache, FlexKV or SGLang
  HiCache ([deprecations](https://github.com/ai-dynamo/dynamo/blob/main/docs/fern/pages/reference/general/releases/deprecations.mdx), checked 2026-11-26).
- **Built in Rust, extended in Python.** Frontend (HTTP, tokenizer, router) and runtime are Rust;
  engine adapters and the planner are Python.
- **Its own README says:** "If you're running a single model on a single GPU, your inference
  engine alone is probably sufficient." That is ULIE's whole v1 world.
- **For ULIE:** nothing to reuse at run time. Several ideas to copy: the hash-chain block hash
  (it matches ADR-0016 almost exactly), a **KV event stream** (block stored / removed) so a
  router could front ULIE later, a "load metrics" endpoint, and the mocker engine idea for
  testing the scheduler without a GPU.

**Everyday analogy.** Dynamo is **an air-traffic control tower for a group of kitchens**.
Each kitchen (a vLLM or SGLang worker) still cooks. The tower does not cook. It knows which
kitchen already has the right soup base on the stove (KV-aware routing). It can let one kitchen
do all the chopping and another do all the frying, passing the chopped food over a fast
conveyor belt (disaggregation over NIXL). And a manager (Planner) watches the queues and opens or
closes kitchens during the day. With only one kitchen, you do not need a tower.

## 2. Facts
| Item | Value | Source |
|---|---|---|
| Maker | NVIDIA, open-source project `ai-dynamo`; README badge says "community contributors 160+" | [repo](https://github.com/ai-dynamo/dynamo) (checked 2026-11-26) |
| Announced | 18 Mar 2025 at GTC; 1.0 on 12 Mar 2026 | [NVIDIA blog](https://developer.nvidia.com/blog/introducing-nvidia-dynamo-a-low-latency-distributed-inference-framework-for-scaling-reasoning-ai-models/), [releases table](https://github.com/ai-dynamo/dynamo/blob/main/docs/fern/pages/reference/general/releases-machine-readable.mdx) (checked 2026-11-26) |
| Licence | Apache-2.0 (`Cargo.toml` and `pyproject.toml` @bde9d89). Some test data is MIT. NIXL is Apache-2.0, but its Python wheels bundle NVIDIA modules under the "NVIDIA Proprietary License" | `LICENSE` @bde9d89; [NIXL README](https://github.com/ai-dynamo/nixl) (checked 2026-11-26) |
| Languages | Rust (runtime, frontend, router, indexer, tokens, NIXL bindings) and Python (engine adapters, planner, profiler). GitHub language split not shown, **unverified**. NIXL itself is C++20 | repo tree @bde9d89; [NIXL README](https://github.com/ai-dynamo/nixl) |
| Latest version | **v1.7.0**, 23 Nov 2026 per the deprecations ledger (GitHub release page shows 24 Nov, marked Latest). `main` is already `1.8.0`. Before that: v1.6.0 22 Oct, v1.6.1 27 Oct, v1.6.2 5 Nov. A minor release about every 4-5 weeks, plus many per-model "dev" tags | [releases](https://github.com/ai-dynamo/dynamo/releases), `deprecations.mdx` @bde9d89 (checked 2026-11-26) |
| Engine pins in v1.7.0 | SGLang 0.5.23, TensorRT-LLM 1.4.0rc2, vLLM 0.33.0; NIXL 1.5.2 (SGLang, TRT) / 1.5.0 (vLLM); UCX 1.22.x; CUDA 13.0/13.1; driver 580+ | `compatibility.mdx` @bde9d89 |
| Activity | 8.6k stars, 1.9k forks, 8,893 commits, 987 open issues, 1.2k open PRs. v1.6.0 alone: 654 PRs, 148 contributors, 41 breaking changes | [repo](https://github.com/ai-dynamo/dynamo), `release-history.mdx` @bde9d89 (checked 2026-11-26) |
| Main use | Multi-GPU, multi-node serving of large models (DeepSeek-R1, Kimi, Qwen3-Coder 480B) on Kubernetes, especially NVL72 racks | [README](https://github.com/ai-dynamo/dynamo) |

**Why the version churn matters.** 41-51 breaking changes per minor release (v1.4.0 to v1.6.0) is
a lot. Anything ULIE copies should be an idea, not an interface.

## 3. Architecture
```
                         clients (OpenAI SDK, curl)
                                   │ HTTP + SSE
                                   ▼
 ┌───────────────────────── Frontend (Rust, one process) ─────────────────────────┐
 │  HTTP server ─► preprocessor (chat template, tokenize) ─► Router                │
 │                                                          │  ├ KvIndexer         │
 │                                                          │  │ (global radix tree│
 │                                                          │  │  of block hashes) │
 │                                                          │  ├ slot tracker      │
 │                                                          │  │ (active load)     │
 │                                                          │  └ PrefillRouter     │
 │  ◄── detokenize, tool/reasoning parsers ◄── token stream ┘    (disagg hop)      │
 └───────┬──────────────────────────────────────────▲─────────────────────────────┘
   request plane (TCP, msgpack)              event plane (ZMQ or NATS):
         │                                    KV stored/removed events, load
         ▼                                           │
 ┌─ Prefill pool ───────────────┐   NIXL    ┌─ Decode pool ───────────────┐
 │ vLLM / SGLang / TRT-LLM      │ ════════► │ vLLM / SGLang / TRT-LLM     │
 │ worker + Dynamo adapter      │ GPU→GPU   │ worker + Dynamo adapter     │
 │ (computes prompt KV)         │ KV blocks │ (generates tokens)          │
 └──────────────▲───────────────┘           └──────────────▲──────────────┘
                │        scale up/down (via K8s Operator)  │
                └──────────────── Planner ─────────────────┘
                     reads Prometheus + forward-pass metrics
 Discovery plane: Kubernetes CRDs/EndpointSlices, or etcd, or a local file (dev)
```
The runtime has four levels: `DistributedRuntime` → `Namespace` (one deployment) → `Component`
(one role, such as "decode") → `Endpoint` (such as `generate`, `clear_kv_blocks`,
`load_metrics`). Each process has its own runtime; clients address `namespace.component.endpoint`
([architecture](https://github.com/ai-dynamo/dynamo/blob/main/docs/fern/pages/developer-guide/knowledge-base/concepts/system-architecture/architecture.md), checked 2026-11-26).

Three separate "planes", each with its own transport:

| Plane | Carries | Default transport | Dev option |
|---|---|---|---|
| Discovery | who is alive, which endpoints | Kubernetes resources; etcd on bare metal | `--discovery-backend file` |
| Request | RPC calls (requests, token streams) | TCP pooled connections, msgpack | `DYN_REQUEST_PLANE=nats` |
| Event | KV cache events, telemetry | ZMQ (publishers found via discovery) | NATS |

**Request lifecycle (disaggregated mode, steps S1-S9 from the docs):**
1. **S1 Request.** Client sends `/v1/chat/completions` to the Frontend (port 8000).
2. **S2 Preprocess.** Frontend applies the chat template, tokenizes, validates.
3. **S3 Route to prefill.** `PrefillRouter` asks the KV router for the cheapest prefill worker
   (prefix overlap + load), or uses plain load balancing.
4. **S4 Prefill.** That worker runs the prompt and keeps the KV in its GPU memory.
5. **S5 Return metadata.** It returns `disaggregated_params`: block IDs for vLLM, bootstrap
   host/port/room for SGLang, an opaque blob for TRT-LLM.
6. **S6 Route to decode.** `PrefillRouter` puts that metadata into a decode request and picks a
   decode worker.
7. **S7 KV transfer.** The decode worker pulls the KV blocks from the prefill worker with NIXL.
   The transfer is non-blocking: both GPUs keep serving other requests meanwhile.
8. **S8 Decode.** The decode worker generates tokens.
9. **S9 Response.** Tokens stream back; the Frontend detokenizes and parses tool calls.

In aggregated mode, steps 3-7 collapse to "pick one worker by the same cost function".
For vLLM and TRT-LLM, decode waits for prefill to finish; SGLang can start decode while the
transfer is still going ([disaggregated serving](https://github.com/ai-dynamo/dynamo/blob/main/docs/fern/pages/developer-guide/knowledge-base/concepts/system-architecture/disaggregated-serving.md), checked 2026-11-26).

## 4. Key techniques and how Dynamo implements them

### 4.1 Block hashing: an xxh3 hash chain (Rust)
- `lib/tokens/src/lib.rs:52` `compute_hash_v2` = `xxh3_64_with_seed(data, seed)`.
- `lib/tokens/src/lib.rs:148-160`: a block hash is xxh3 over the raw bytes of the block's token
  ids, seeded by a "salt hash". A sequence hash chains parent + child block hash with the fixed
  seed `CHAIN_XXH3_SEED = 1337` (`lib.rs:61`).
- `lib/kv-hashing/src/salt.rs:17-19`: the LoRA adapter name and a per-request salt change the
  seed, so blocks from different adapters or tenants never match.
- Multimodal: image placeholder tokens are replaced by the image's hash before hashing, so two
  prompts with different images do not collide.
- **Own reading:** this is the same design as ULIE's ADR-0016 (fast 64-bit hash chain, salt in
  the first block). Difference: Dynamo's router only **predicts** hits, so a collision costs a
  bad routing choice, never wrong output. ULIE's index decides what KV is reused, so ULIE still
  needs the token compare on hit that ADR-0016 requires.

### 4.2 The KV indexer: a global radix tree fed by events
- Each worker emits **KV events**: "block stored" (with hashes) and "block removed". vLLM already
  produces them (`enable_kv_cache_events`); Dynamo relays them over the event plane.
- `lib/router/kv-indexer/src/radix_tree.rs:86` `struct RadixTree` (1,579 lines). Each node stores
  the set of workers holding that block. `find_matches` (`:275`) walks the request's block
  hashes and returns "matched blocks per worker". `apply_event` (`:279`) inserts or removes.
- Default backend is `ConcurrentRadixTreeCompressed` with 4 event threads; reads run in parallel
  with writes (`--router-event-threads`). A single-threaded tree is the fallback.
- **Event ids are monotonic per worker.** If the router sees a gap, it asks the worker's own
  local indexer to replay the missing events, or to dump its whole tree. On router restart it
  rebuilds by dumping every worker ([router design](https://github.com/ai-dynamo/dynamo/blob/main/docs/fern/pages/developer-guide/knowledge-base/modular-components/router/router-design.md), checked 2026-11-26).
- **No events?** `--no-router-kv-events` makes the router *guess* each worker's cache from its own
  past routing decisions, with TTL or LRU expiry (`kv-indexer/src/approximate_lru.rs`).

### 4.3 The router's cost function
From the docs ([routing concepts](https://github.com/ai-dynamo/dynamo/blob/main/docs/fern/pages/developer-guide/knowledge-base/modular-components/router/routing-concepts.md), checked 2026-11-26), all in units of KV blocks:
```text
raw_prefill_blocks      = active_prefill_blocks + incoming_prompt_blocks
adjusted_prefill_blocks = max(0, raw_prefill_blocks - overlap_credit_blocks)
potential_decode_blocks = active_decode_blocks + incoming_active_blocks
active_request_blocks   = decode_active_request_weight * active_requests   # default weight 0
cost = prefill_load_scale * adjusted_prefill_blocks + potential_decode_blocks + active_request_blocks
```
- Lowest cost wins. With `router_temperature > 0` it samples with softmax over normalised costs
  instead, to spread load.
- Code: `lib/router/scheduler/src/selector/reference.rs:205` `worker_logit` and `:347`
  `worker_cost`; active load in `lib/router/slot-tracker/src/multi_worker.rs` (4,211 lines).
- Before scoring, hard filters: allow-lists, pinned worker, DP-rank bounds, taints, "busy
  threshold".
- **Why it matters (plain English):** a cache hit is a discount on prefill work, not a rule.
  A worker with a hot cache but a long queue can still lose. This avoids the classic "prefix
  affinity creates one hot server" failure.

### 4.4 Disaggregation: PrefillRouter + engine connectors
- `lib/llm/src/kv_router/prefill_router/mod.rs` (1,843 lines) orchestrates the two hops.
- Dynamo does **not** write the KV transfer itself for vLLM. It configures vLLM's own
  `NixlConnector` (`components/src/dynamo/vllm/args.py:395`:
  `{"kv_connector":"NixlConnector","kv_role":"kv_producer"}`, and `:760-786` for nested
  connectors). SGLang and TRT-LLM likewise use their own NIXL/UCX paths.
- Worker counts are "xPyD" (x prefill, y decode) and can change at run time: a new worker
  registers its KV capacity in discovery; a leaving worker drains first.
- The docs are honest about the trade-off: at low concurrency an aggregated worker is often
  better; separate pools win when long prompts disturb decode under sustained load; and taking
  GPUs for prefill can **lower** total capacity when decode KV space is the bottleneck.

### 4.5 NIXL: the transfer library
- Separate repo [ai-dynamo/nixl](https://github.com/ai-dynamo/nixl), C++20, latest v1.5.2 (29 Oct;
  year not shown on the page, 2026 inferred from Dynamo's pins). Linux only.
- Backends are plugins: UCX (also the path for AMD GPU memory), GPUDirect Storage, libfabric,
  Mooncake, POSIX, object stores and more ([README](https://github.com/ai-dynamo/nixl), checked 2026-11-26).
- API (`src/api/cpp/nixl.h` @f12d98b): one `nixlAgent` per process. `registerMem` (`:118`) pins
  buffers; `getLocalMD` (`:512`) / `loadRemoteMD` (`:543`) swap metadata through a side channel
  (etcd or the engine's own); `prepXferDlist` (`:184`) + `makeXferReq` (`:257`) or
  `createXferReq` (`:306`) build a transfer of many non-contiguous blocks; `postXferReq` (`:345`)
  starts it; `getXferStatus` (`:355`) is polled; `genNotif` / `getNotifs` (`:500`, `:484`) send
  a small "done" message to the other side.
- **Plain English:** register memory once, exchange "where my memory is" once, then each
  transfer is "copy these 37 blocks from there to here, tell me when done". No CPU copies.

### 4.6 Planner
- Python, `components/src/dynamo/planner/`. A pipeline per tick: OBSERVE → PREDICT → PROPOSE →
  RECONCILE/CONSTRAIN → EXECUTE ([planner design](https://github.com/ai-dynamo/dynamo/blob/main/docs/fern/pages/developer-guide/knowledge-base/modular-components/planner/planner-design.md), checked 2026-11-26).
- Two loops: a slow **throughput** loop (predict request rate, input and output length from
  Prometheus, use a profiled performance model, set a floor of workers) and a fast **load**
  loop (+/-1 worker from live forward-pass metrics). The fast loop can only scale above the floor.
- Needs pre-deployment profiling (the "profiler" / AISimulate tools) to know how fast one worker
  is at each batch size.

### 4.7 Mocker: an engine with no GPU
- `python -m dynamo.mocker` (`components/src/dynamo/mocker/`, Rust core in `lib/mocker`)
  simulates a vLLM, SGLang or TRT-LLM worker: a real scheduler loop, a fake KV pool (16,384 blocks
  by default, block size 64 for vLLM style), real KV events, fake timing. Flags include
  `--num-workers`, `--speedup-ratio`, `--disaggregation-mode agg|prefill|decode`,
  `--enable-prefix-caching` (`mocker/args.py:279-772` @bde9d89).
- This is how Dynamo tests its router and planner in CI without GPUs, and it is how the owner
  can study Dynamo on a CPU (section 10).

### 4.8 What was removed: KVBM
- KVBM managed KV blocks across GPU → pinned CPU → SSD → remote tiers, with its own Rust crates
  (`kvbm-logical`, `kvbm-physical`, `kvbm-kernels`). Deprecated 18 Sep 2026 (v1.5.0); removed on
  `main` for v1.8.0, with vLLM worker start-up now failing if `DynamoConnector` is configured.
- **Lesson (own reading):** even NVIDIA decided multi-tier KV belongs inside or next to the
  engine (engine-native offload, LMCache, FlexKV, HiCache), not in the orchestration layer.

## 5. Support matrix
| Area | Supported | Not supported / limits | Source |
|---|---|---|---|
| Engines | vLLM (broadest features), SGLang, TensorRT-LLM; mocker for testing. Repo also has `tokenspeed` and `triton` component folders (**unverified** status) | Not llama.cpp, Ollama, ONNX Runtime. LoRA: vLLM only (sidecar) | [compatibility](https://github.com/ai-dynamo/dynamo/blob/main/docs/fern/pages/reference/general/compatibility.mdx), [sidecar](https://github.com/ai-dynamo/dynamo/blob/main/docs/fern/pages/developer-guide/knowledge-base/concepts/system-architecture/sidecar-backends.md) |
| NVIDIA GPUs | Ampere, Ada Lovelace, Hopper, Blackwell | **Turing (T4) is not listed.** Driver 580+ for v1.7.0 containers | [install](https://github.com/ai-dynamo/dynamo/blob/main/docs/fern/pages/cli/installation/install-dynamo.mdx) |
| AMD GPUs | No official support. NIXL's UCX plugin handles AMD GPU memory; v1.3.0 fixed ROCm *import* errors | Not tested by Dynamo; **unverified** end to end | [NIXL README](https://github.com/ai-dynamo/nixl), `dynamo-v1-3-0.mdx` |
| OS / CPU | Linux: Ubuntu 24.04 (x86_64, ARM64), Ubuntu 22.04 (x86_64, wheels only), Amazon Linux 2023. Wheels are manylinux_2_28, Python >= 3.11 | No Windows, no macOS | `compatibility.mdx` @bde9d89, [PyPI](https://pypi.org/project/ai-dynamo-runtime/) |
| Interconnect (NIXL) | NVLink, InfiniBand/RoCE via UCX, libfabric (EFA), PCIe, TCP fallback | Fast disaggregation needs RDMA or NVLink | [NIXL README](https://github.com/ai-dynamo/nixl) |
| Deployment | Kubernetes (Operator, CRDs `DynamoGraphDeployment`, Grove gang scheduling), local processes, containers on NGC | Mixed versions supported only within N-2 releases | `compatibility.mdx` @bde9d89 |
| Modalities | Text, image, video, audio (engine-dependent), embeddings (not via sidecar), diffusion/video generation | Feature mix differs per engine | `compatibility.mdx` @bde9d89 |

## 6. API and deployment
- **Client API:** OpenAI-compatible (`/v1/chat/completions`, `/v1/completions`, embeddings,
  responses, Batch API and audio transcription new in v1.7.0), plus an Anthropic-style route
  (`lib/llm/src/http/service/anthropic.rs`). OpenAPI spec at `/openapi.json`. Prometheus
  metrics such as `dynamo_frontend_active_requests`, `dynamo_component_router_kv_hit_rate`.
- **Per-request hints:** `nvext.agent_hints` (priority, expected output length `osl`, session
  ids) feed the router and scheduler.
- **Local run (from the README, v1.7.0):**
  ```bash
  docker run --gpus all --network host --rm -it nvcr.io/nvidia/ai-dynamo/vllm-runtime:1.7.0
  python3 -m dynamo.frontend --http-port 8000 --discovery-backend file &
  python3 -m dynamo.vllm --model Qwen/Qwen3-0.6B --discovery-backend file &
  ```
  KV routing: add `--router-mode kv` to the frontend (other modes: round-robin, random,
  least-loaded, power-of-two, direct). vLLM workers need `PYTHONHASHSEED=0` so hashes agree.
- **Kubernetes:** install the Dynamo Platform (Operator), then apply a
  `DynamoGraphDeploymentRequest` with model, backend and SLA (`ttft: 200`, `itl: 20` ms);
  the profiler/AISimulate picks a topology and the Planner scales it. A Gateway API Inference
  Extension plugin (EPP) puts KV-aware routing inside a standard K8s gateway.
- **Install sizes:** containers per engine from NGC; or `uv pip install "ai-dynamo[vllm]"`.
  The core runtime wheel `ai-dynamo-runtime` is Rust (abi3, x86_64 and aarch64).

## 7. Performance and weaknesses

### Published numbers (all with their conditions)
| Claim | Conditions | Kind |
|---|---|---|
| Up to **30x** more requests served | DeepSeek-R1, GB200 NVL72, TRT-LLM FP4, ISL/OSL 32K/8K; disagg (context EP4DP16, generation EP64DP3) vs in-flight batching TEP16PP4DP4. Footnote: "Projected performance subject to change" | Vendor claim, projected ([NVIDIA blog](https://developer.nvidia.com/blog/introducing-nvidia-dynamo-a-low-latency-distributed-inference-framework-for-scaling-reasoning-ai-models/), 18 Mar 2025) |
| **More than 2x** throughput | Llama 70B, Hopper, vLLM FP8, ISL/OSL 3K/50; disagg (context TP2DP4, generation TP8) vs aggregated TP8DP2 | Vendor claim (same blog) |
| **7x** throughput per GPU | DeepSeek-R1, GB200 NVL72 with Dynamo vs B200 without | Vendor, citing SemiAnalysis InferenceX; hardware also differs, so not a Dynamo-only effect ([README](https://github.com/ai-dynamo/dynamo)) |
| **50%** lower average TTFT, **34%** lower TPOT; 61% more requests/s | Baseten, Qwen3-Coder 480B A35B, 4 replicas, ~50k-token inputs, ~1k outputs, 89% cache hit rate; KV-aware vs **random** routing. GPU type, concurrency not stated; the page mixes two model names | Partner claim ([Baseten](https://www.baseten.co/blog/how-baseten-achieved-2x-faster-inference-with-nvidia-dynamo/), checked 2026-11-26) |
| 80% fewer SLA breaches at 5% lower TCO | Planner autoscaling, Alibaba talk | Partner claim, video only, **unverified** |

**No independent head-to-head of Dynamo vs plain vLLM was found** (web search, 2026-11-26). The
baselines in vendor numbers change from claim to claim (other hardware, random routing, a
different parallel layout). vLLM's own docs say disaggregated prefill does **not** raise
throughput; it mainly controls TTFT and ITL separately ([vLLM docs](https://docs.vllm.ai/en/latest/features/disagg_prefill.html), checked 2026-11-26).

### Weaknesses
- **Many moving parts:** frontend, router, workers, discovery, event plane, planner, operator.
  Each new plane is a new way to fail.
- **Fast churn:** 41-51 breaking changes per minor release; a removed headline feature (KVBM).
- **Gains need scale:** two or more workers for routing, RDMA/NVLink for disaggregation, a
  profiled perf model for the planner. On one GPU it adds overhead and nothing else.
- **NVIDIA-centric:** no T4, no AMD support claim, no Windows.
- **Hash agreement is fragile:** all workers need the same engine version, block size and (for
  vLLM) `PYTHONHASHSEED=0`, or the router silently sees zero overlap.

## 8. Strengths, weaknesses, when to choose it
| Strengths | Weaknesses |
|---|---|
| Engine-agnostic: one router and API over vLLM, SGLang, TRT-LLM | Not useful for one GPU (its own README says so) |
| KV-aware routing with load in the same cost, plus recovery of lost events | Many services and planes to run and debug |
| Disaggregation with a real transfer library (NIXL) and run-time xPyD | Needs fast interconnect; can lower capacity if mis-sized |
| SLA-driven autoscaling, simulators (mocker, AISimulate) | Fast-moving APIs; heavy breaking-change rate |
| Rust hot path, good metrics, Kubernetes native | Linux + recent NVIDIA only |

**Choose Dynamo when** you serve one big model on many GPUs or nodes, prompts share long
prefixes (agents, chat with system prompts, coding), and you have Kubernetes and RDMA.
**Do not choose it** for one GPU, a laptop, Windows, AMD-first, or a learning engine. For ULIE
it is a **reference and a possible future front-end**, never a dependency.

## 9. What ULIE should take
| Dynamo piece | ULIE choice | Notes | ADR |
|---|---|---|---|
| xxh3 hash chain, salt/LoRA in the seed | **Copy idea (confirms ADR)** | Same as ADR-0016. Keep ULIE's token compare on hit, because ULIE reuses KV, not just predicts | [0016](../../../adr/0016-paged-kv-cache-and-prefix-index.md) |
| KV events (block stored / removed) with monotonic event ids and "replay from id" | **Copy idea (new, cheap)** | Emit them from the block pool behind the existing KV export/import hook, off by default. Makes ULIE routable by Dynamo or any KV-aware router later, and is a great debug log for prefix-cache tests | [0016](../../../adr/0016-paged-kv-cache-and-prefix-index.md), [0019](../../../adr/0019-observability-metrics-and-profiling-markers.md) |
| `load_metrics` endpoint (active blocks, waiting, running) | **Copy idea** | Expose as Prometheus gauges ULIE already plans; same numbers a router needs | [0019](../../../adr/0019-observability-metrics-and-profiling-markers.md) |
| Cost = uncached prefill blocks + active decode blocks | **Copy idea, later** | Only matters with 2+ ULIE replicas. Useful as the admission "cost" of a request in ULIE's own scheduler too | [0017](../../../adr/0017-token-budget-step-scheduler.md) |
| Disaggregated prefill/decode + NIXL | **Skip in v1 (confirms)** | Needs 2+ GPUs and RDMA. Keep the KV export/import hook shaped like NIXL: a list of (block id, address, length) descriptors, async, with a completion notice | [0016](../../../adr/0016-paged-kv-cache-and-prefix-index.md), architecture 4.4 |
| Mocker engine (real scheduler, fake forward pass) | **Copy idea** | Add a `fake` backend to ULIE: same scheduler and block pool, a forward pass that sleeps by a cost model. Lets scheduler tests and load tests run on the CPU in CI | [0005](../../../adr/0005-backend-abstraction.md), [0021](../../../adr/0021-testing-and-benchmarking-approach.md) |
| Three planes, etcd/NATS/ZMQ, msgpack RPC | **Do differently** | ULIE v1 is one process, then front + worker over a local socket. No discovery service | [0012](../../../adr/0012-staged-process-model.md) |
| Planner, Operator, CRDs, Grove | **Skip** | Cluster problems ULIE does not have. D19 / ADR-0014 already say no Helm or operator in v1 | [0014](../../../adr/0014-deployment-and-hosting.md) |
| OpenAI API + `/openapi.json` + per-request hints (`nvext`) | **Copy idea (partly)** | Publish an OpenAPI file for ULIE's routes. Any ULIE extension fields go in one vendor object, like `nvext`, so the OpenAI shape stays clean | [0011](../../../adr/0011-openai-compatible-http-api.md) |
| KVBM multi-tier offload | **Learn from its removal** | Do not build a separate KV tier manager. If CPU offload ever comes, put it inside the block pool | [0016](../../../adr/0016-paged-kv-cache-and-prefix-index.md) |
| AIPerf / mocker-based benchmarks | **Reuse as a tool (optional)** | ADR-0021 picks `vllm bench serve`; AIPerf is an alternative if a test needs agent-style traces | [0021](../../../adr/0021-testing-and-benchmarking-approach.md) |

**Proposed ADR updates (for owner review, not made here):** ADR-0016 add an optional KV event
stream (stored/removed, per-worker monotonic id) and shape the export/import hook as async
descriptor lists; ADR-0021 add a `fake` timing backend for CPU-only scheduler and load tests.

## 10. Hands-on study plan
Record versions and every number. Report failures as they are. Kaggle notebooks give a working
`pip` and `curl`; the owner's laptop currently has neither, so Kaggle (CPU session is enough)
is the default. **None of these commands has been run yet.** The T4 is not on Dynamo's GPU list
and Kaggle's driver may be below 580 (**unverified**), so the real-GPU path is optional.

**Exercise 1 - Read the router with a pencil (laptop, no GPU, about 90 min)**
```bash
git clone --depth 1 --filter=blob:none --sparse https://github.com/ai-dynamo/dynamo.git ~/src/dynamo
cd ~/src/dynamo && git sparse-checkout set lib docs components/src && git log -1 --format='%H %cd'
sed -n 40,70p   lib/tokens/src/lib.rs                       # xxh3 chain, seed 1337
sed -n 80,300p  lib/router/kv-indexer/src/radix_tree.rs     # RadixTree, find_matches, apply_event
sed -n 200,360p lib/router/scheduler/src/selector/reference.rs   # worker_logit / worker_cost
```
On paper: 2 workers, block size 64. Worker A holds 30 blocks of a prompt, worker B holds 0. A has
20 active prefill blocks, B has 0. New prompt = 32 blocks. Compute both costs with
`prefill_load_scale = 1` and no decode load. Which wins? At what active load does A lose?

**Exercise 2 - Dynamo on a CPU with the mocker (Kaggle CPU notebook, about 45 min)**
```bash
!pip install -q "ai-dynamo==1.7.0"
!nohup python -m dynamo.frontend --http-port 8000 --router-mode kv --discovery-backend file > fe.log 2>&1 &
!nohup python -m dynamo.mocker --model-path Qwen/Qwen3-0.6B --num-workers 2 \
    --enable-prefix-caching --speedup-ratio 10 --discovery-backend file > mock.log 2>&1 &
!sleep 60; curl -s localhost:8000/v1/models
!curl -s localhost:8000/v1/chat/completions -H 'Content-Type: application/json' \
   -d '{"model":"Qwen/Qwen3-0.6B","messages":[{"role":"user","content":"hello"}],"max_tokens":16}'
```
The output text is random tokens; that is expected. If the frontend does not see the workers,
read `fe.log` first; if routing never shows overlap, retry the frontend with `--no-router-kv-events`
and note it.

**Exercise 3 - Watch KV-aware routing work (same notebook, about 30 min)**
```python
import concurrent.futures as cf, json, urllib.request, re
prefix = "You are a careful assistant. " * 400          # about 2,400 tokens, shared
def ask(i):
    body = {"model": "Qwen/Qwen3-0.6B", "max_tokens": 32,
            "messages": [{"role": "user", "content": prefix + f"Question {i}"}]}
    req = urllib.request.Request("http://localhost:8000/v1/chat/completions",
          data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    return urllib.request.urlopen(req).status
with cf.ThreadPoolExecutor(8) as ex: print(list(ex.map(ask, range(64))))
m = urllib.request.urlopen("http://localhost:8000/metrics").read().decode()
print("\n".join(l for l in m.splitlines() if re.search(r"kv_hit_rate|cached_tokens|non_max_overlap", l)))
```
Then restart the frontend with `--router-mode round-robin` and repeat. Write down the hit rate
for both. Expected (own guess): KV mode near the share of prefix blocks, round-robin about half.

**Exercise 4 - Disaggregation on paper and in the mocker (about 45 min)**
Start one mocker with `--disaggregation-mode prefill` and one with `--disaggregation-mode decode`
(both `--discovery-backend file`), send the same 64 requests, and compare end-to-end latency with
Exercise 3. Then answer in writing: on a single T4, which of the two "GPUs" would be wasted, and
why does vLLM say disaggregation does not raise throughput?

**Exercise 5 (optional, rented Ampere/Ada GPU, about 1 hour, a few dollars)**
Run the README's container quick start with `vllm-runtime:1.7.0` on an L4 or A10, 2 workers with
`--router-mode kv`, and repeat Exercise 3 with real tokens. Record GPU type, driver, TTFT.

## 11. Quiz
1. Dynamo runs no model kernels itself. What does it control instead?
<details><summary>Answer</summary>Which worker gets each request (KV-aware routing), whether
prefill and decode run on separate GPU pools (disaggregation, with KV moved by NIXL), and how many
workers of each kind run (Planner). The engines (vLLM, SGLang, TRT-LLM) still do the math.</details>

2. Worker A has a long prefix match but a big queue; worker B has no match and is idle. Which
one does the router pick?
<details><summary>Answer</summary>It depends on the cost. The prefix match is a credit that
lowers A's uncached prefill blocks, but A's active prefill and decode blocks are added. If A's
total cost is higher, B wins. Cache hits are a discount, not a rule.</details>

3. Why can Dynamo's router use a 64-bit hash without comparing tokens, while ULIE's prefix cache
must compare tokens on a hit?
<details><summary>Answer</summary>The router only predicts where KV lives; a collision gives a
worse placement, never wrong output. ULIE's index decides which KV is actually reused, so a
collision would give wrong text unless tokens are checked.</details>

4. What does the router do if it misses some KV events from a worker?
<details><summary>Answer</summary>Event ids are monotonic per worker. On a gap, it asks that
worker's local indexer to replay from the missing id, or to dump its whole tree if the buffer no
longer has it.</details>

5. Name two cases where disaggregated serving makes things worse.
<details><summary>Answer</summary>Low concurrency (transfer and split-pool overhead with no
interference to remove), and when decode KV space is the bottleneck (GPUs given to prefill
reduce total capacity). Also without NVLink/RDMA the transfer is slow.</details>

6. KVBM was removed. What does that suggest for ULIE's design?
<details><summary>Answer</summary>Multi-tier KV handling belongs inside or right next to the
engine's own block pool, not in a separate layer. ULIE should keep any future CPU offload inside
its block pool and expose only events and an export/import hook.</details>

## 12. Sources
All checked 2026-11-26.
- Dynamo repo and README: https://github.com/ai-dynamo/dynamo (source read at commit `bde9d89`)
- Releases: https://github.com/ai-dynamo/dynamo/releases
- Architecture: https://github.com/ai-dynamo/dynamo/blob/main/docs/fern/pages/developer-guide/knowledge-base/concepts/system-architecture/architecture.md
- Disaggregated serving: https://github.com/ai-dynamo/dynamo/blob/main/docs/fern/pages/developer-guide/knowledge-base/concepts/system-architecture/disaggregated-serving.md
- KV-aware routing concept: https://github.com/ai-dynamo/dynamo/blob/main/docs/fern/pages/developer-guide/knowledge-base/concepts/system-architecture/kv-aware-routing.md
- Routing concepts (cost formula): https://github.com/ai-dynamo/dynamo/blob/main/docs/fern/pages/developer-guide/knowledge-base/modular-components/router/routing-concepts.md
- Router design (indexer, events): https://github.com/ai-dynamo/dynamo/blob/main/docs/fern/pages/developer-guide/knowledge-base/modular-components/router/router-design.md
- Planner design: https://github.com/ai-dynamo/dynamo/blob/main/docs/fern/pages/developer-guide/knowledge-base/modular-components/planner/planner-design.md
- Compatibility (pins, platforms): https://github.com/ai-dynamo/dynamo/blob/main/docs/fern/pages/reference/general/compatibility.mdx
- Install requirements: https://github.com/ai-dynamo/dynamo/blob/main/docs/fern/pages/cli/installation/install-dynamo.mdx
- Deprecations (KVBM removal): https://github.com/ai-dynamo/dynamo/blob/main/docs/fern/pages/reference/general/releases/deprecations.mdx
- Sidecar backends: https://github.com/ai-dynamo/dynamo/blob/main/docs/fern/pages/developer-guide/knowledge-base/concepts/system-architecture/sidecar-backends.md
- Mocker README: https://github.com/ai-dynamo/dynamo/blob/main/components/src/dynamo/mocker/README.md
- NIXL repo and core concepts: https://github.com/ai-dynamo/nixl, https://github.com/ai-dynamo/nixl/blob/main/docs/nixl.md (headers read at `f12d98b`)
- NIXL releases: https://github.com/ai-dynamo/nixl/releases
- Launch blog (vendor numbers): https://developer.nvidia.com/blog/introducing-nvidia-dynamo-a-low-latency-distributed-inference-framework-for-scaling-reasoning-ai-models/
- Baseten case study (partner numbers): https://www.baseten.co/blog/how-baseten-achieved-2x-faster-inference-with-nvidia-dynamo/
- vLLM disaggregated prefill docs: https://docs.vllm.ai/en/latest/features/disagg_prefill.html
- PyPI runtime wheel: https://pypi.org/project/ai-dynamo-runtime/
- Related ULIE notes: [vLLM deep dive](vllm.md), [TensorRT-LLM deep dive](tensorrt-llm.md), [recommended stack](../../recommended-stack.md), [architecture](../../../design-history/architecture.md)
