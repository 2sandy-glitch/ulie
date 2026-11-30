# Disaggregated prefill/decode (P/D disaggregation)

> Research note for ULIE. Written 2026-11-25. Every claim with a link was checked on 2026-11-25
> unless it says **(unverified)**. Numbers worked out in this note are our own arithmetic and are
> marked "our maths".

## 1. Plain-English summary

- An LLM request has two phases. **Prefill** reads the whole prompt at once. **Decode** writes the
  answer one token at a time.
- Prefill is **compute-bound** (big matrix multiplies). Decode is **memory-bound** (it re-reads all
  the weights and the KV cache for every token).
- When both run on the same GPU, a big prefill **stalls** every user who is in the middle of
  decoding. Their next token comes late (bad inter-token latency, ITL / TPOT).
- **Disaggregation** puts prefill on one set of GPUs and decode on another. After prefill, the
  **KV cache is copied** over the network to the decode GPU.
- The win is **predictable latency** and **separate tuning** (different parallelism, different
  GPU counts, even different GPU types per phase). The cost is the **KV transfer** and a lot of
  engineering.
- It needs **2+ GPUs and a fast link** (NVLink or RDMA). vLLM's docs say plainly: "Disaggregated
  prefill DOES NOT improve throughput" ([vLLM docs](https://docs.vllm.ai/en/latest/features/disagg_prefill.html), checked 2026-11-25).
- Big wins show up at **large scale** (dozens of GPUs, MoE models, strict SLOs). On one GPU, or with
  short prompts, **chunked prefill** is the simpler and better tool.
- For ULIE: **Won't in v1**. Keep a clean **KV export/import seam** now so it can be added later.

**Analogy.** A restaurant kitchen. Prefill is the prep cook who chops everything for a dish in one
burst. Decode is the line cook who plates one small item every few seconds for many tables. If the
same cook does both, every big prep job makes all tables wait for their next plate. So you hire a
prep cook and a line cook, and pass the chopped ingredients (the KV cache) across the counter. That
pays off only if the counter is short (fast network) and the kitchen is busy enough to keep two cooks working.

## 2. The problem it solves

### 2.1 Two phases with opposite shapes

| | Prefill | Decode |
|---|---|---|
| Tokens per request per step | Whole prompt (100s to 100,000s) | 1 (or k with speculative decoding) |
| Bottleneck | Compute (FLOPs) | Memory bandwidth (bytes read) |
| Main latency metric | TTFT (time to first token) | TPOT / ITL (time per output token) |
| Best parallelism | More TP to cut TTFT | Large batch, DP / EP to raise tokens/s |
| Best batch size | Small: a single long prompt already fills the GPU | Large: amortise weight reads |

### 2.2 Interference, with numbers (Llama-3.1-8B on one H100, our maths)

- Weights: 8.03 B params x 2 bytes = ~16 GB. H100 SXM HBM3 ~3.35 TB/s.
  A decode step must read all weights: 16 / 3350 = **~4.8 ms minimum** per step.
- A 4,096-token prompt costs about 2 x 8.03e9 x 4,096 = **~66 TFLOP** (plus ~4 TFLOP attention).
  At 50% of 989 dense BF16 TFLOPS that is **~140 ms**.
- If that prefill lands in the same step as 100 decoding users, **all 100 users wait ~140 ms**
  for one token instead of ~5-10 ms. That is a **15-30x ITL spike**.
- Chunked prefill (chunk 512) cuts the spike to ~18 ms per step but stretches it over 8 steps, and
  picking the chunk size is a trade-off. vLLM's docs give exactly this reason for disaggregation:
  it controls tail ITL "more reliably" than tuning a chunk size ([vLLM docs](https://docs.vllm.ai/en/latest/features/disagg_prefill.html), checked 2026-11-25).
- The DistServe team's retrospective cites one large prefill inflating TPOT by **2-30x even with
  chunked prefill** ([Hao AI Lab, Nov 2025](https://haoailab.com/blogs/distserve-retro/), checked 2026-11-25).

### 2.3 Over-provisioning

With one shared pool you must size it for the worst TTFT *and* the worst TPOT at the same time.
DistServe's argument: this wastes GPUs; split pools let you buy each SLO separately
([DistServe, OSDI 2024](https://arxiv.org/abs/2401.09670), checked 2026-11-25).

### 2.4 Memory

Decode GPUs hold many long-lived KV caches; prefill GPUs hold KV only until it is shipped. So a
decode node can give almost all spare HBM to KV, and a prefill node can use a smaller, cheaper GPU or
fewer KV blocks. Splitwise exploits this with different GPU generations per phase
([Splitwise](https://arxiv.org/abs/2311.18677), checked 2026-11-25).

## 3. How it works, step by step

```
            client
              |
        +-----v------+     1. route (pick P and D, maybe by prefix-cache hit)
        |  router /  |
        |   proxy    |
        +--+------+--+
           |      | 4. decode request (+ KV handle)
 2. prefill|      +-------------------------------+
  (max_tokens=1)                                  |
   +-------v--------+   3. KV blocks (RDMA/NVLink) +--v-------------+
   | PREFILL worker |=============================>| DECODE worker  |
   | big TP, small  |   layer-by-layer or after   | big batch, DP/ |
   | batch          |   prefill (push or pull)    | EP, many KVs   |
   +----------------+                             +-------+--------+
                                                          | 5. stream tokens
                                                          v
                                                        client
```

1. **Route.** A router picks a prefill (P) instance and a decode (D) instance. Smart routers also
   look at which P already has the prompt prefix cached (Mooncake's "Conductor", Dynamo's KV-aware router).
2. **Prefill.** P runs the prompt and produces the first token. In vLLM's NIXL flow the proxy sends
   the request to P with `max_tokens=1`-style settings, then to D (see the toy proxy in section 10).
3. **Allocate on D.** D reserves KV blocks for the prompt length (SGLang has a flag for *when*:
   `--disaggregation-decode-allocation-policy early|prefill_complete`, [SGLang docs](https://docs.sglang.io/advanced_features/pd_disaggregation.html), checked 2026-11-25).
4. **Transfer KV.** Two styles:
   - **Push, layer by layer** (Mooncake, DistServe): P sends layer `l` while computing layer `l+1`,
     so transfer hides inside prefill.
   - **Pull after prefill** (vLLM `NixlConnector`): D reads P's blocks over RDMA once P finishes.
     Simpler, but the transfer adds to TTFT ([vLLM NIXL usage](https://docs.vllm.ai/en/latest/features/nixl_connector_usage.html), checked 2026-11-25).
5. **Free on P.** P frees its blocks only after the transfer is acknowledged (vLLM's
   `request_finished` can say "free later, asynchronously", see section 5).
6. **Decode.** D continues as if it had done the prefill itself. It streams tokens to the client.

### 3.1 Key formulas

**KV bytes per token** (standard GQA layout):

```
kv_bytes_per_token = 2 (K and V) x L (layers) x H_kv (KV heads) x d_head x b (bytes per element)
```

**Transfer time** for a prompt of N tokens over a link of bandwidth B:

```
t_xfer = N x kv_bytes_per_token / B        (+ per-message latency x number of messages)
```

**Prefill time** (dense model, P params, achieved FLOP rate F):

```
t_prefill ~= 2 x P x N / F                  (ignores the N^2 attention term)
```

**Break-even bandwidth** (transfer no slower than prefill; both grow with N, so N cancels):

```
B_min = kv_bytes_per_token x (F / (2 x P)) = kv_bytes_per_token x prefill_tokens_per_second
```

With layer-wise streaming you want `B >> B_min` so `t_xfer` hides inside `t_prefill`.

### 3.2 Worked example (our maths)

| Quantity | Llama-3.1-8B | Qwen2.5-1.5B |
|---|---|---|
| L, H_kv, d_head, dtype | 32, 8, 128, BF16 | 28, 2, 128, BF16 ([config](https://huggingface.co/Qwen/Qwen2.5-1.5B/raw/main/config.json), checked 2026-11-25) |
| kv_bytes_per_token | 2x32x8x128x2 = **131,072 B (128 KiB)** | 2x28x2x128x2 = **28,672 B (28 KiB)** |
| KV for a 4,096-token prompt | **512 MiB** | **112 MiB** |
| Prefill rate at F = 495 TFLOPS (H100, 50%) | 495e12 / (2 x 8.03e9) = ~30,800 tok/s | 495e12 / (2 x 1.54e9) = ~160,000 tok/s |
| B_min | 30,800 x 128 KiB = **~4.0 GB/s** | 160,000 x 28 KiB = **~4.6 GB/s** |

Transfer time for the 512 MiB Llama-3.1-8B prompt (0.537 GB), against ~140 ms of prefill:

| Link | Approx. usable bandwidth | t_xfer | Verdict |
|---|---|---|---|
| 10 GbE TCP | 1.25 GB/s | ~430 ms | Worse than prefill. Disaggregation loses. |
| 25 GbE | ~3 GB/s | ~180 ms | Below B_min. Loses. |
| 100 Gb/s RDMA (IB/RoCE) | ~12.5 GB/s | ~43 ms | OK if streamed per layer. |
| PCIe 4.0 x16 (same box, no NVLink) | ~25 GB/s | ~21 ms | OK. |
| 400 Gb/s RDMA | ~50 GB/s | ~11 ms | Good. |
| NVLink (H100, ~450 GB/s per direction) | ~450 GB/s | ~1.2 ms | Nearly free. |

Lesson: small models with few KV heads (Qwen2.5-1.5B) move little KV but prefill so fast that the
break-even bandwidth is about the same. **You always need RDMA-class links.** MLA models
(DeepSeek-V3) and FP8/int8 KV shrink `kv_bytes_per_token` and make disaggregation easier.

### 3.3 Goodput (DistServe's metric)

```
goodput = highest request rate at which >= X% of requests meet BOTH the TTFT SLO and the TPOT SLO
per-GPU goodput = goodput / number of GPUs
```

DistServe searches over (prefill TP/PP, decode TP/PP, number of instances of each) to maximise
per-GPU goodput for a given workload and network ([DistServe](https://arxiv.org/abs/2401.09670), checked 2026-11-25).

## 4. Key papers and history

| Year | Work | Idea |
|---|---|---|
| 2023 (Nov) | **Splitwise** (Patel et al., Microsoft; ISCA 2024 **(venue unverified)**) | Split prompt and token phases onto different machines, even different GPU generations; "1.4x higher throughput at 20% lower cost" or "2.35x more throughput with the same cost and power budgets" ([arXiv 2311.18677](https://arxiv.org/abs/2311.18677), checked 2026-11-25) |
| 2024 (Jan) | **DistServe** (Zhong et al., OSDI 2024) | Goodput metric; per-phase parallelism search; "7.4x more requests or 12.6x tighter SLO" ([arXiv 2401.09670](https://arxiv.org/abs/2401.09670), checked 2026-11-25) |
| 2024 (Jan) | **TetriInfer** (Hu et al.) | Disaggregate plus chunk prompts and predict lengths; TTFT -97%, JCT -47%, ~38% fewer resources ([arXiv 2401.11181](https://arxiv.org/abs/2401.11181), checked 2026-11-25) |
| 2024 (Mar) | **Sarathi-Serve** (Agrawal et al.) | The *alternative*: chunked prefill + stall-free batching on the same GPU; 2.6x (Mistral-7B, 1xA100) to 5.6x capacity vs vLLM ([arXiv 2403.02310](https://arxiv.org/abs/2403.02310), checked 2026-11-25) |
| 2024 (Jun) | **Mooncake** (Qin et al., Moonshot AI / Tsinghua; FAST 2025 best paper) | KV-cache-centric design: a distributed KV pool over CPU DRAM/SSD/RDMA, layer-wise transfer, early rejection; Kimi handles 75% more requests ([arXiv 2407.00079](https://arxiv.org/abs/2407.00079), [USENIX FAST'25](https://usenix.org/conference/fast25/presentation/qin), checked 2026-11-25) |
| 2025 (Mar) | **NVIDIA Dynamo + NIXL** | Open-source orchestration layer and transfer library for disaggregated serving across vLLM, SGLang, TRT-LLM ([NIXL](https://github.com/ai-dynamo/nixl), checked 2026-11-25) |
| 2025 (May) | **SGLang large-scale EP** (LMSYS) | P/D + expert parallelism for DeepSeek-V3 on 96 H100s ([LMSYS blog](https://lmsys.org/blog/2025-05-05-large-scale-ep/), checked 2026-11-25) |
| 2025 (Nov) | **"Disaggregated Inference: 18 Months Later"** | Retrospective: adopted by Dynamo, llm-d, Ray Serve, SGLang, vLLM, TRT-LLM, many in-house stacks; next step is attention-FFN disaggregation ([Hao AI Lab](https://haoailab.com/blogs/distserve-retro/), checked 2026-11-25) |

## 5. How engines implement it

| Engine | Status | How to turn it on | Transfer layer | Source pointer |
|---|---|---|---|---|
| **vLLM** | Experimental | `--kv-transfer-config '{"kv_connector":"NixlConnector","kv_role":"kv_producer"}'` on P, `kv_consumer` on D, plus a proxy | Pluggable **KV connectors**: NIXL, Mooncake, LMCache, MoRIIO (ROCm), Offloading (CPU), FlexKV, Multi, Example | `vllm/distributed/kv_transfer/kv_connector/v1/` (`base.py`, `nixl/`, `mooncake/`, `offloading_connector.py`, ...) |
| **SGLang** | Production use at scale | `--disaggregation-mode prefill` / `decode`; `--disaggregation-transfer-backend` (`mooncake` default, `nixl`, `ascend`); `sgl-router --worker-urls P D` | Mooncake Transfer Engine, NIXL, Ascend memfabric | `python/sglang/srt/disaggregation/` (`prefill.py`, `decode.py`, `mooncake/`, `nixl/`, `fake/`) |
| **TensorRT-LLM** | Supported | Context servers + generation servers + `trtllm-serve disaggregated -c disagg_config.yaml`; or via Dynamo | `cache_transceiver_config.backend`: UCX, NIXL, MPI (UCX/NIXL recommended); default transfer timeout 60,000 ms | [TRT-LLM docs](https://nvidia.github.io/TensorRT-LLM/latest/features/disagg-serving.html) |
| **LMDeploy** | Experimental, PyTorch engine | `lmdeploy serve proxy --serving-strategy DistServe`; workers with `--role Prefill/Decode --migration-backend Mooncake` (or DLSlime) | Mooncake, DLSlime | `lmdeploy/pytorch/disagg/` (`backend/`, `conn/`, `messages.py`) |
| **llama.cpp** | **No native P/D** found | Closest: slot KV save/restore (`--slot-save-path`) | Files on disk | `tools/server/README.md` |
| **NVIDIA Dynamo** | Orchestrator | Separate prefill and decode worker pools behind a frontend/router | NIXL (UCX etc.); needs etcd + NATS for coordination | [Dynamo docs](https://docs.nvidia.com/dynamo/zh-CN/v1.3.0/user-guides/disaggregated-serving) |
| **llm-d, Ray Serve LLM** | Orchestrators | Wrap vLLM's connectors | NIXL via vLLM | [Ray Serve P/D guide](https://docs.ray.io/en/latest/serve/llm/user-guides/prefill-decode.html) **(not opened)** |

Sources for the table: [vLLM disagg](https://docs.vllm.ai/en/latest/features/disagg_prefill.html),
[vLLM connector dir](https://github.com/vllm-project/vllm/tree/main/vllm/distributed/kv_transfer/kv_connector/v1),
[SGLang PD docs](https://docs.sglang.io/advanced_features/pd_disaggregation.html),
[SGLang source dir](https://github.com/sgl-project/sglang/tree/main/python/sglang/srt/disaggregation),
[LMDeploy proxy docs](https://lmdeploy.readthedocs.io/en/stable/llm/proxy_server.html),
[LMDeploy disagg dir](https://github.com/InternLM/lmdeploy/tree/main/lmdeploy/pytorch/disagg),
[llama.cpp server README](https://github.com/ggml-org/llama.cpp/blob/master/tools/server/README.md),
all checked 2026-11-25. LMDeploy's `--role` / `--migration-backend` flags come from a third-party
guide ([aionw](https://aionw.github.io/getting_started/examples/lmdeploy-integration-v0.9.html)), **not the official docs (unverified)**.

### 5.1 The interface worth copying: vLLM's `KVConnectorBase_V1`

vLLM splits each connector into a **scheduler side** and a **worker side**
([base.py](https://raw.githubusercontent.com/vllm-project/vllm/main/vllm/distributed/kv_transfer/kv_connector/v1/base.py), checked 2026-11-25):

| Side | Method | What it does |
|---|---|---|
| Scheduler | `get_num_new_matched_tokens` | How many extra prompt tokens can be loaded from outside (no side effects) |
| Scheduler | `update_state_after_alloc` | Told which blocks were allocated for the incoming KV |
| Scheduler | `build_connector_meta` | Per-step metadata sent to workers with the step plan |
| Scheduler | `request_finished` | Decide: free blocks now, or later after an async send |
| Worker | `start_load_kv` / `wait_for_layer_load` | Begin loading; block until layer `l` is ready |
| Worker | `save_kv_layer` / `wait_for_save` | Send layer `l` after it is computed; sync at step end |
| Worker | `get_transfer_results` | Finished sends/receives and failures |

The same interface also serves **CPU offload** and **external prefix caches** (LMCache). That is
the main lesson: disaggregation is just "KV comes from somewhere else".

### 5.2 Differences that matter

- **Push vs pull, per-layer vs whole-request.** Mooncake streams per layer; vLLM NIXL pulls after prefill.
- **Heterogeneous TP.** P at TP=4 and D at TP=1 means KV head shards must be regrouped. SGLang has a
  staging buffer for this (`SGLANG_DISAGG_STAGING_BUFFER=1`); vLLM points to a compatibility matrix.
- **Who allocates when.** Reserve on D early (risk: idle reservations) or only after prefill (risk: no room, wasted prefill).
- **Failure policy.** vLLM's `kv_load_failure_policy` defaults to `fail`; docs advise against `recompute` in production.

### 5.3 NIXL in one paragraph

NIXL (NVIDIA Inference Xfer Library) is a C++20 library (Apache-2.0, Linux only, Meson build,
Python and Rust bindings). Each process creates an **agent**, **registers** memory (GPU, CPU, file,
object storage), exports **metadata** (`getLocalMD`) and loads peers' metadata (`loadRemoteMD`,
optionally through etcd). A transfer is a **descriptor list** pair plus a READ or WRITE op:
`createXferReq` -> `postXferReq` -> poll `checkXferState`, with an optional **notification** to the peer.
Backends are plug-ins: UCX, GDS, Mooncake, LIBFABRIC, POSIX, object stores, UCCL
([NIXL README](https://github.com/ai-dynamo/nixl), [nixl.md](https://raw.githubusercontent.com/ai-dynamo/nixl/main/docs/nixl.md), checked 2026-11-25).

## 6. Hardware and model requirements / limits

| Requirement | Why | Typical |
|---|---|---|
| >= 2 GPUs (1P + 1D minimum) | Two separate instances | Real gains at xPyD with x, y >= 2 |
| Fast KV link: B >> kv_bytes_per_token x prefill tok/s | Section 3.2 | NVLink, or 100-400 Gb/s RDMA (IB, RoCE, EFA) |
| GPUDirect RDMA or GPU IPC | Avoid bouncing through host RAM | `mlx5_*` NICs; `UCX_NET_DEVICES`; CUDA IPC within one box |
| Same model, same KV layout/dtype on P and D | KV bytes must mean the same thing | Same weights, block size, KV dtype; layout permute options exist |
| Coordination service | Metadata exchange, discovery | etcd / NATS (Dynamo), bootstrap port (SGLang), side-channel port (vLLM) |
| Enough load to keep both pools busy | Idle pool = wasted GPU | Steady traffic, many concurrent users |

Model-side limits:
- **GQA/MQA/MLA models** move far less KV than old MHA models. MHA (e.g. Llama-2-7B, 32 KV heads) is 4x worse than Llama-3-8B.
- **Hybrid / state-space models** need the recurrent state shipped too (vLLM has `ssm_conv_transfer_utils.py` for this).
- **Sliding-window layers** can ship only the window.
- **MoE** is where it shines most: prefill and decode want different expert-parallel communication modes (DeepEP normal vs low-latency) ([LMSYS](https://lmsys.org/blog/2025-05-05-large-scale-ep/), checked 2026-11-25).

## 7. Measured gains and when it does NOT help

| Claim | Conditions | Source |
|---|---|---|
| 7.4x more requests or 12.6x tighter SLO | vs vLLM/DeepSpeed-MII at the time; OPT-family models, A100 cluster with per-phase placement search | [DistServe](https://arxiv.org/abs/2401.09670) |
| 1.4x throughput at 20% lower cost; 2.35x throughput at same cost/power | Simulated clusters from Azure traces; mixed GPU generations | [Splitwise](https://arxiv.org/abs/2311.18677) |
| +75% requests (real); up to +525% throughput (simulated) | Kimi production, long-context, KV pool over DRAM/SSD | [Mooncake](https://arxiv.org/abs/2407.00079) |
| 52.3k input tok/s and 22.3k output tok/s **per node** | DeepSeek-V3, 12 nodes x 8 H100, P/D + large EP; ~5x over plain TP16 for decode | [LMSYS](https://lmsys.org/blog/2025-05-05-large-scale-ep/) |
| "over 30x" tokens per GPU | DeepSeek-R1 on GB200 NVL72; NVIDIA's own launch claim, baseline not fully specified; later posts say 6x (simulated) and 2.5x | [NVIDIA news](https://nvidianews.nvidia.com/news/nvidia-dynamo-open-source-library-accelerates-and-scales-ai-reasoning-models) **(vendor claim, treat with care)** |

All checked 2026-11-25.

**When it does NOT help:**

- **One GPU.** There is nothing to split. Use chunked prefill (Sarathi-Serve).
- **Slow network.** Below B_min (about 4 GB/s for Llama-3.1-8B on H100), transfer costs more than it saves. 10/25 GbE loses.
- **Short prompts, long outputs** (chat with tiny prompts): prefill is cheap, interference is small.
- **Low concurrency.** Few decode users means few people hurt by a stall; idle P or D GPUs waste money.
- **Throughput is the goal.** vLLM: "Disaggregated prefill DOES NOT improve throughput". Gains are in tail latency and goodput under SLOs.
- **Small models / small fleets.** Dynamo's docs say aggregated serving may be simpler "for small models, short prompts, low concurrency, or clusters without fast KV transfer" ([Dynamo docs](https://docs.nvidia.com/dynamo/zh-CN/v1.3.0/user-guides/disaggregated-serving), checked 2026-11-25).
- **High prefix-cache hit rates.** If most of the prompt is cached on D already, there is little to prefill remotely. Dynamo-style "conditional disaggregation" prefills short or cached prompts locally **(behaviour not confirmed in the page we read; unverified)**.

## 8. Pitfalls and common bugs

| Pitfall | Symptom | Fix |
|---|---|---|
| Freeing P's blocks before D has read them | Garbage output on D, rare and load-dependent | Ref-count blocks until transfer ack; async free (vLLM `request_finished`) |
| KV layout mismatch (block size, head order, dtype, TP shard) | Plausible but wrong text | Version and hash the layout in metadata; refuse mismatches; golden test vs single-instance output |
| Different RoPE scaling / model revision on P and D | Drift after a few tokens | Compare model + config hash at handshake |
| Off-by-one on the first token | Duplicated or missing first token | Decide who samples token 1 (usually P) and pass it explicitly |
| Sampling state not carried (seed, penalties, logprobs, stop state) | Non-reproducible results vs aggregated mode | Ship request state with the KV handle |
| D runs out of blocks after P finished | Wasted prefill, retries, timeouts | Reserve on D first, or admission control on D capacity |
| Transfer timeout / stuck requests | Leaked blocks on both sides | Timeouts (TRT-LLM default 60 s), heartbeats (SGLang), cleanup paths |
| Silent fallback to TCP / host bounce | Disagg slower than aggregated | Log the chosen transport; set `UCX_TLS`, `UCX_NET_DEVICES`; benchmark raw link first |
| Many tiny messages (one per block per layer) | Low bandwidth use | Coalesce (TRT-LLM `kv_cache_bounce_size_mb`, SGLang batch indices) |
| Prefix cache on P not shared with D | D recomputes or re-receives shared prefixes | KV-aware routing; shared KV pool (Mooncake, LMCache) |
| Port collisions with several instances on one host | Handshake hangs | Unique side-channel / bootstrap ports per instance |
| Measuring only mean latency | Gains invisible | Report P50/P99 TTFT and ITL, and goodput at an SLO |

## 9. How ULIE should do it

### 9.1 What the decisions already say

- [recommended-stack.md](../../recommended-stack.md): disaggregation is **"Won't in v1; KV export/import hook only"**,
  because it "needs 2+ GPUs and RDMA" and vLLM says it does not raise throughput.
- [architecture.md](../../../design-history/architecture.md) "Designed for, not built in v1": seam = **KV export/import hook**.
- [ADR-0016](../../../adr/0016-paged-kv-cache-and-prefix-index.md) (paged KV + prefix index): the
  scheduler only calls `can_allocate / allocate_slots / free / prefix_hit` and an `export/import blocks`
  hook is kept ([scheduling-and-batching](../../domains/scheduling-and-batching.md)).
- [ADR-0017](../../../adr/0017-token-budget-step-scheduler.md): serialisable `StepPlan` + `Executor` (AR-10).
- [D17 / ADR-0012](../../../adr/0012-staged-process-model.md): front-end and engine talk over `EngineChannel` messages;
  a P/D router is just another front-end talking to two engines.
- D9 (C++ core, one binary) and [ADR-0022](../../../adr/0022-licence-and-dependency-licence-policy.md):
  NIXL is C++20 and Apache-2.0, so it fits, but it is Linux-only with heavy deps (UCX, etcd) and
  must be an **optional build flag**, like OpenTelemetry in D21.
- D20: benchmark against vLLM; for P/D, compare against vLLM `NixlConnector` 1P1D.

This note agrees with all of that. It only adds a concrete shape for the hook.

### 9.2 Design sketch (proposal, not decided)

```cpp
// Scheduler side (engine thread, AR-08: no locks)
class KvConnector {
 public:
  // tokens beyond local prefix hit that can be imported (0 = none). No side effects.
  virtual int external_hit(const Request&, int num_local_computed) = 0;
  virtual void on_blocks_allocated(RequestId, std::span<const BlockId>) = 0;
  virtual ConnectorMeta build_step_meta(const StepPlan&) = 0;   // rides inside StepPlan
  virtual FreePolicy on_finished(RequestId) = 0;                // Now | AfterSendAck
};
// Worker side (inside Executor, per layer)
class KvTransport {        // NullTransport (v1), FileTransport/ShmTransport (tests),
 public:                   // TcpTransport (CPU learning), NixlTransport (optional, Linux+CUDA)
  virtual void start_load(const ConnectorMeta&) = 0;
  virtual void wait_layer_loaded(int layer) = 0;
  virtual void save_layer(int layer, KvLayerView) = 0;   // async; never allocates (AR-09)
  virtual TransferResults poll() = 0;
};
struct KvLayoutId { ModelHash model; int block_size, layers, kv_heads, head_dim; DType dtype; int tp_rank, tp; };
```

Rules:
- Every import checks `KvLayoutId` and refuses mismatches (AR-05 spirit: no silent changes).
- P samples token 1 and sends it with the request state; D starts at `num_computed = N`.
- Import counts as a **prefix hit** in the scheduler: the same code path as the prefix cache. This
  is why the hook pays for itself even without disaggregation (host offload, a shared prefix pool).

```
ulie --role prefill  --kv-transport tcp --peer d0:7100      (engine A)
ulie --role decode   --kv-transport tcp --listen :7100       (engine B)
ulie router --prefill a:8000 --decode b:8001                  (front-end, D16 HTTP)
```

### 9.3 Milestones (proposal)

| When | What | Hardware |
|---|---|---|
| Phase 2 (with ADR-0016) | `KvConnector` + `NullTransport` interfaces exist; `export_blocks` / `import_blocks` on the block pool; unit test: export -> import in the same process gives identical logits | CPU |
| Phase 4 | `FileTransport` used for **KV offload to host / disk** and a CPU **1P1D loopback test** (two `ulie` processes, greedy output must match single process bit-for-bit on CPU) | CPU, 14 GB RAM |
| After v1 (Phase 5+) | `TcpTransport` + router; 1P1D on Kaggle 2x T4 (PCIe, no RDMA); measure ITL P99 vs chunked prefill | Kaggle 2x T4 |
| Later, optional | `NixlTransport` behind a build flag; layer-wise push; heterogeneous TP; rented 2x H100 with NVLink, compared with vLLM NIXL | Rented |

Honest expectation: on Kaggle 2x T4 over PCIe, ULIE's P/D will probably **not** beat chunked
prefill on throughput. The goal is learning and a correct, tested seam.

## 10. Hands-on exercises

**E1. KV size and break-even calculator (CPU, 5 min).**

```python
# kv_calc.py  -- run: python3 kv_calc.py
models = {"Llama-3.1-8B": (32, 8, 128, 8.03e9), "Qwen2.5-1.5B": (28, 2, 128, 1.54e9),
          "Llama-2-7B (MHA)": (32, 32, 128, 6.74e9)}
links = {"10GbE": 1.25e9, "100G RDMA": 12.5e9, "PCIe4 x16": 25e9, "NVLink H100": 450e9}
F = 495e12   # achieved FLOP/s; try 30e12 for a T4 in FP16
for name, (L, H, d, P) in models.items():
    per_tok = 2 * L * H * d * 2
    rate = F / (2 * P)
    print(f"{name}: {per_tok/1024:.0f} KiB/token, B_min={per_tok*rate/1e9:.1f} GB/s")
    for N in (512, 4096, 32768):
        t_pre = N / rate
        row = ", ".join(f"{k}={N*per_tok/v*1e3:.1f}ms" for k, v in links.items())
        print(f"  N={N}: prefill {t_pre*1e3:.0f} ms | xfer {row}")
```
Question to answer: at which N and link does transfer exceed prefill?

**E2. See interference on CPU with llama.cpp (CPU, 20 min).**

```bash
llama-server -m qwen2.5-1.5b-instruct-q4_k_m.gguf -c 16384 -np 2 -t 6 --port 8080
```
Client A streams a long answer (`"stream": true`, `max_tokens: 400`) and logs the time of each
chunk. After ~2 s, client B sends a ~3,000-token prompt with `max_tokens: 1`. Plot A's inter-token
gaps: you will see one huge gap while B's prompt is processed. Repeat with a smaller `-ub`
(micro-batch, e.g. `-ub 128`) and compare: that is the chunked-prefill trade-off.

**E3. Toy disaggregation with transformers (CPU, 30 min).**

Outline (`Qwen/Qwen2.5-0.5B-Instruct`, fits in 14 GB RAM):
1. Process P: `out = model(input_ids, use_cache=True)`; take `out.past_key_values`; take greedy token 1.
2. Serialise each layer's K and V tensors (`torch.save` of a list of `(k, v)` pairs) plus token 1
   and `len(input_ids)`. Print the byte size and compare with the formula (24 layers, 2 KV heads,
   head_dim 64 for the 0.5B model, **check its config.json**).
3. Process Q: rebuild a `DynamicCache` from the tensors (the cache API changes between transformers
   versions, so check your version's docs), then greedy-decode 50 tokens.
4. Check: Q's tokens equal a single-process `model.generate(..., do_sample=False)`.
5. Break it on purpose: drop the last layer's KV, or shift positions by one. Watch the output change.

**E4. KV export/import between two llama.cpp servers (CPU, 20 min).**

```bash
mkdir -p /tmp/slots
llama-server -m model.gguf -np 1 --port 8080 --slot-save-path /tmp/slots &
llama-server -m model.gguf -np 1 --port 8081 --slot-save-path /tmp/slots &
# prefill on A, then save slot 0's KV
curl -s localhost:8080/completion -d '{"prompt":"<long prompt>","n_predict":1,"id_slot":0,"cache_prompt":true}'
curl -s -X POST 'localhost:8080/slots/0?action=save' -d '{"filename":"p.bin"}'
# import on B and decode
curl -s -X POST 'localhost:8081/slots/0?action=restore' -d '{"filename":"p.bin"}'
curl -s localhost:8081/completion -d '{"prompt":"<same long prompt>","n_predict":64,"id_slot":0,"cache_prompt":true}'
```
Compare B's `timings.prompt_n` with and without the restore. The save/restore endpoints and the
`id_slot` field are **unverified in this check** (we confirmed only `--slot-save-path`); read the
server README for your build. This is "disaggregation through a file", the same idea as vLLM's `ExampleConnector`.

**E5. Real 1P1D with vLLM NIXL on Kaggle 2x T4 (Kaggle, 1 h).**

Commands from the [vLLM NIXL guide](https://docs.vllm.ai/en/latest/features/nixl_connector_usage.html) (checked 2026-11-25):
```bash
pip install vllm nixl
CUDA_VISIBLE_DEVICES=0 UCX_NET_DEVICES=all VLLM_NIXL_SIDE_CHANNEL_PORT=5600 \
  vllm serve Qwen/Qwen3-0.6B --port 8100 --enforce-eager --dtype half \
  --kv-transfer-config '{"kv_connector":"NixlConnector","kv_role":"kv_producer"}' &
CUDA_VISIBLE_DEVICES=1 UCX_NET_DEVICES=all VLLM_NIXL_SIDE_CHANNEL_PORT=5601 \
  vllm serve Qwen/Qwen3-0.6B --port 8200 --enforce-eager --dtype half \
  --kv-transfer-config '{"kv_connector":"NixlConnector","kv_role":"kv_consumer"}' &
python tests/v1/kv_connector/nixl_integration/toy_proxy_server.py --port 8192 \
  --prefiller-hosts localhost --prefiller-ports 8100 --decoder-hosts localhost --decoder-ports 8200
```
Then run `vllm bench serve` against port 8192 and against one aggregated instance on one T4.
Compare P99 TTFT and ITL. **Whether NIXL/UCX and vLLM's current build run on T4 (sm75) on Kaggle is
unverified.** If it fails, use `ExampleConnector` (shared storage) instead and note the reason.

## 11. Quiz

1. Why is prefill compute-bound and decode memory-bound?
2. Compute KV bytes per token for Llama-3.1-8B in BF16.
3. Does disaggregation raise throughput on its own? What does it improve?
4. Your link is 25 GbE and your model is Llama-3.1-8B on H100. Should you disaggregate?
5. Name two ways to hide or reduce KV transfer time.
6. What single ULIE seam makes disaggregation, host KV offload and a shared prefix pool all possible?

<details>
<summary>Answers</summary>

1. Prefill multiplies many prompt tokens by the same weights (high arithmetic intensity). Decode
   handles one new token per request, so each weight byte read is used for very few FLOPs.
2. 2 x 32 layers x 8 KV heads x 128 x 2 bytes = 131,072 bytes = 128 KiB.
3. No (vLLM: "DOES NOT improve throughput"). It improves tail ITL, TTFT/TPOT control, and goodput
   under SLOs, and lets each phase use its own parallelism and hardware.
4. Probably not. 25 GbE is about 3 GB/s, below B_min of about 4 GB/s, so moving the KV takes longer
   than the prefill itself. Use chunked prefill.
5. Stream KV layer by layer during prefill; use RDMA/NVLink; quantise KV (FP8/int8) or use a
   GQA/MLA model; coalesce blocks into bigger messages; reuse prefix-cached KV so less is sent.
6. A KV export/import hook on the paged block pool (a `KvConnector`/`KvTransport` pair) that the
   scheduler treats like a prefix-cache hit.
</details>

## 12. Sources

All checked 2026-11-25 unless marked.

- vLLM disaggregated prefill: https://docs.vllm.ai/en/latest/features/disagg_prefill.html
- vLLM NIXL connector usage: https://docs.vllm.ai/en/latest/features/nixl_connector_usage.html
- vLLM connector source: https://github.com/vllm-project/vllm/tree/main/vllm/distributed/kv_transfer/kv_connector/v1
- vLLM `KVConnectorBase_V1`: https://raw.githubusercontent.com/vllm-project/vllm/main/vllm/distributed/kv_transfer/kv_connector/v1/base.py
- SGLang PD disaggregation: https://docs.sglang.io/advanced_features/pd_disaggregation.html
- SGLang source: https://github.com/sgl-project/sglang/tree/main/python/sglang/srt/disaggregation
- SGLang large-scale EP blog: https://lmsys.org/blog/2025-05-05-large-scale-ep/
- TensorRT-LLM disaggregated serving: https://nvidia.github.io/TensorRT-LLM/latest/features/disagg-serving.html (read via search summary)
- LMDeploy proxy / serving strategies: https://lmdeploy.readthedocs.io/en/stable/llm/proxy_server.html
- LMDeploy disagg source: https://github.com/InternLM/lmdeploy/tree/main/lmdeploy/pytorch/disagg
- LMDeploy + Mooncake guide (third party): https://aionw.github.io/getting_started/examples/lmdeploy-integration-v0.9.html
- llama.cpp server README: https://github.com/ggml-org/llama.cpp/blob/master/tools/server/README.md
- NIXL: https://github.com/ai-dynamo/nixl and https://raw.githubusercontent.com/ai-dynamo/nixl/main/docs/nixl.md
- NVIDIA Dynamo disaggregated serving: https://docs.nvidia.com/dynamo/zh-CN/v1.3.0/user-guides/disaggregated-serving
- NVIDIA Dynamo launch (30x claim): https://nvidianews.nvidia.com/news/nvidia-dynamo-open-source-library-accelerates-and-scales-ai-reasoning-models
- Ray Serve P/D guide: https://docs.ray.io/en/latest/serve/llm/user-guides/prefill-decode.html (not opened)
- DistServe: https://arxiv.org/abs/2401.09670
- Splitwise: https://arxiv.org/abs/2311.18677
- TetriInfer: https://arxiv.org/abs/2401.11181
- Sarathi-Serve: https://arxiv.org/abs/2403.02310
- Mooncake: https://arxiv.org/abs/2407.00079 and https://usenix.org/conference/fast25/presentation/qin
- Disaggregated Inference: 18 Months Later: https://haoailab.com/blogs/distserve-retro/
- Qwen2.5-1.5B config: https://huggingface.co/Qwen/Qwen2.5-1.5B/raw/main/config.json
- ULIE: [recommended-stack](../../recommended-stack.md), [decisions](../../../decisions.md),
  [architecture](../../../design-history/architecture.md), [scheduling-and-batching](../../domains/scheduling-and-batching.md)
