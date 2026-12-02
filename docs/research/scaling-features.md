# ULIE: Offloading, Multi-GPU, Disaggregation and Long Context

**Owner:** Santhosh · **Status:** research · **Last updated:** 2026-12-02

## 1. In one paragraph

ULIE's December plan mostly holds. Four changes would make it better without new risk:
- **YaRN RoPE scaling (v0.2).** Without it, Qwen3 stops at about 40k tokens in ULIE.
- **CPU-expert offload for MoE as a real v0.5 task.** Today it is only a note on T63. It is the item that lets Qwen3-30B-A3B run on the A4000 and the 3050.
- **A CPU stage in T58 layer split.** This gives a llama.cpp-style `--gpu-layers` knob.
- **Swap int4 KV ahead of FP8 KV in v0.3.** int4 KV can be tested on Ampere cards. FP8 KV cannot.

Everything else that is worth doing goes into **v1.x**: the CPU KV tier (level 2 of the prefix cache), KV events for routers, the remote layer-split stage between PC-1 and PC-2, a custom all-reduce, and the hybrid local/global KV manager. December should only reserve cheap seams for them: a KV export/import interface with a no-op implementation, block lifecycle callbacks, `kv_loads`/`kv_stores` and connector slots in StepPlan, an EVICTING block state, a "waiting for remote KV" request state, and a placement map that treats the CPU as a device.

Keep these out of scope: disaggregated prefill/decode, expert parallel, context parallel, cross-node TP, distributed KV stores and per-step weight streaming. The evidence says they lose, or cannot be measured, on PCIe consumer cards and home Ethernet. Two v0.4 changes free time for the items above: protect FlashAttention-style prefill from the cut list (it decides time to first token at 32k-128k), and move the radix index to v1.x.

## 2. Master table

| Technique | ULIE today | Recommendation | Effort | Testable at home | Reason |
|---|---|---|---|---|---|
| Chunked prefill | v0.1 (T30) | keep v0.1; 32k invariance test in v0.2 | S | Yes | Already the single-GPU answer to "long prompts stall decode" |
| Budget calibration + TPOT guard | not planned | **v0.2** (or v0.4) | S | Yes | Most of the latency benefit of P/D, on one GPU |
| Split-KV decode (Flash-Decoding) | listed in kernels.md | **v0.1**, do not defer | S-M | Yes | Without it, batch-1 decode at 128k uses only a few SMs |
| YaRN / linear RoPE scaling + override | llama3 only (T08) | **v0.2** | S | Yes | Hard blocker: Qwen3 cannot go past about 40k |
| LongRoPE | not planned | v1.x | S | Yes | Phi family only |
| Dynamic NTK | not planned | skip | S | Yes | Breaks prefix reuse and HF equality |
| int8 KV (KIVI-style scales) | v0.2 (ST2) | **v0.2** + needle gate | M | Yes | Doubles context on owned cards |
| int4 KV | not planned | **v0.3**, experimental | M | Yes | 4x capacity; testable on Ampere |
| FP8 KV | v0.3 (T51) | v0.3 after int4; cut first | S-M | Partly | No capacity gain over int8 on Ampere |
| FA-style prefill / FlashInfer | v0.4, 3rd on cut list | **v0.4, protect from cuts** | L | Yes | Decides TTFT at 32k+ |
| Hash prefix cache | v0.1 (T31) | v0.1; add dtype/RoPE salt in v0.2 | S | Yes | Biggest long-document TTFT win |
| Radix prefix index | v0.4 | **move to v1.x** | M | Yes | Little gain over block-aligned hash for ULIE |
| Memory-fit report + admission | partly (T18/T40) | **v0.1 log, v0.2 admission** | S | Yes | Prevents livelock on oversize requests |
| SWA mask + real-window golden | v0.2 (T37/T39) | **v0.2; change the gate model** | S | Yes | Mistral-7B v0.3 has `sliding_window: null` |
| Hybrid local/global KV manager | not planned | v1.x | M-L | Yes | 6-18x less KV, but needs Gemma 4 / gpt-oss |
| Learned sinks (gpt-oss) | not planned | v1.x with gpt-oss | S | Yes | Needed only for that model family |
| StreamingLLM eviction | not planned | skip | M | Yes | Not real long-context recall; breaks goldens |
| Quest / DuoAttention | not planned | later (v2) / skip | M-L / L | Yes | Approximate output; a second correctness standard |
| NSA / DSA | not planned | skip | XL | No | No model under 16 GB uses it |
| Context parallel (ring, Ulysses, DCP) | not planned | skip | XL | No | Needs fast fabric |
| CPU-expert MoE offload | note on T63 only | **v0.5, new task** | M | Yes | Runs 30B-A3B on PC-1 and PC-2 |
| Dense CPU layer offload (`--gpu-layers`) | not planned | **v0.5 stretch on T58** | S-M | Yes | Cheap given layer split |
| MoE prefill weight streaming | not planned | v1.x | M | Yes | Next complaint after CPU experts |
| Expert deferral / AMX kernels | not planned | later / skip | L-XL | Probably no | Changes numerics; no AMX on consumer CPUs (unverified) |
| Per-step weight streaming (ZeRO, FlexGen) | not planned | skip | M-L | Yes | Offline batch only |
| CPU KV tier (L2 prefix cache) | v1.x "memory tiers" | **v1.0, first memory item**; seams now | M-L | Yes | 2-22x TTFT in vLLM; reload 10-50x cheaper than recompute (estimate) |
| Load-vs-recompute model + bandwidth probe | not planned | probe in v0.x diagnostics; model v1.0 | S | Yes | Documents PCIe speed; feeds auto-fit |
| Async copy API (`copy_blocks_async`) | streams designed | stub now, implement v1.0 | S-M | Yes | Shared by tier, offload and transfer |
| Admission/eviction policies (threshold, priority) | LRU v0.1 | v1.0 with tier; ARC skip | S | Yes | Cuts PCIe for one-off prompts |
| Reload-on-preempt | recompute (ADR-0017) | v1.0, comes free with tier | S | Yes | No separate swap path needed |
| NVMe KV tier | not planned | later (v2) | L | If NVMe (unverified) | CPU tier captures most of the value |
| Layer-wise KV load overlap | not planned | later (v2) | M-L | Yes | Small win; conflicts with graphs |
| Distributed KV store (Mooncake, 3FS) | not planned | skip | XL | No | Multi-node (NG-02) |
| Data parallel replicas | v0.1 (external LB) | keep | – | Yes | Already works |
| KV events + vLLM-compatible metrics | not planned | callbacks now; publisher v1.x | S now, M later | Yes | Makes ULIE routable by llm-d and Dynamo |
| Layer split, in-node, uneven | v0.5 (T58) | **v0.5, single process** | M | CPU fake devices, Kaggle | Cheapest multi-GPU mode |
| TP=2 | v0.5 (T59/T60) | **v0.5, single-process NCCL**; first to cut | L | Kaggle only | Learning value; result may lose to layer split |
| Custom all-reduce (one-shot, fused) | not planned | v1.x | M | Only if T4 P2P works (unverified) | Pays only after TP numbers exist |
| Remote layer-split stage (PC-1 ↔ PC-2) | not planned (NG-02) | **v1.x, first multi-GPU item** | M-L | Yes (only real home 2-GPU test) | Pools 22 GB of VRAM; decode will be slower |
| Micro-batched PP | not planned | later (v2) | L | Kaggle | Throughput only at high concurrency |
| Expert parallel | not planned | skip | XL | No | Needs NVLink or RDMA |
| Multi-node TP / Ray / MPI | not planned | skip | L-XL | No | Latency-bound on Ethernet; Ray breaks D6 |
| Full disaggregated P/D | not planned | skip | XL | Functional only | No throughput gain; needs RDMA |
| KV export/import API (FR-K14) | seam mentioned | **interface + no-op in v0.1/v0.2** | S | Yes | Base for tier, sessions and P/D |
| Remote-KV wait state + prefill-only mode | not planned | reserve state now; build v1.x | S now, M later | Yes | Keeps the Dynamo/llm-d worker role open |
| KV transport (own TCP / NIXL) | not planned | own TCP v1.x; NIXL v2 | M / L | TCP yes, RDMA no | No RDMA at home |
| Intra-node P/D on 2 GPUs | not planned | later (v2) experiment | M | Kaggle | Learning only |
| Cross-PC P/D demo | not planned | v1.x acceptance test | S | Yes, functional only | Proves the hooks; never a speed claim |
| POD-Attention | not planned | v1.x evaluation | M-L | Yes | Needs v0.4 kernels first |
| SM partitioning (Nexus, DuetServe) | not planned | skip | L-XL | Partly | Breaks D28 and HIP portability |
| Priority scheduling + aging | not in v0.1 | **v0.6** (cut first) | S-M | Yes | Cheap latency control |

## 3. What fits into December without breaking the timeline

D37 already calls December about 3x over-scoped, and development ends on 2026-12-17. So every addition below is either **S**, a **replacement** for something cheaper to cut, or a **stretch** item placed at the front of the existing cut order. The task numbers T74+ are suggestions. Check them against tasks.md before using them.

### Additions

| ID | Version | Title | Done-check | Depends on |
|---|---|---|---|---|
| T74 | v0.1 | KV seams: `export_blocks`/`import_blocks` interface + no-op/CPU-memcpy implementation; `KvLayoutDesc` | CPU round-trip test gives identical tokens; import rejects a mismatched descriptor | T12, D30 `kv_layout()` |
| T75 | v0.1 | Block lifecycle callbacks (stored/removed/cleared) on PrefixIndex/BlockPool, plus an EVICTING block state | Fuzz invariant: free + used + cached + evicting = total; the callback log matches pool state | T31 |
| T76 | v0.1 | Reserve StepPlan fields `kv_loads`, `kv_stores`, `connector_meta` and request state `WAITING_REMOTE_KV` (all unused) | StepPlan serialise/deserialise round-trip; scheduler fake-runner tests unchanged | T30, ADR-0025 |
| T77 | v0.1 | Split-KV decode heuristic + start-up workspace + LSE merge, CPU twin for seq 1..131072 | Golden vs CPU twin; batch-1 speedup at 32k measured on the A4000 | T24 |
| T78 | v0.1/0.2 | Memory-fit report (KV bytes/token, max tokens per user and per pool) + reject requests larger than the pool | Log line plus `/metrics` gauge; an oversize request gets a clear error, no livelock | T18, T40 |
| T79 | v0.2 | YaRN + linear RoPE table builders, `--rope-scaling` JSON override, logged and added to the prefix-hash salt; refuse dynamic/longrope | Golden vs HF with YaRN on tiny-random; needle test at 64k on Qwen3-8B INT4 + int8 KV | T08, RK-18 |
| T80 | v0.2 | Real-window SWA golden on Mistral-7B-v0.1 (window 4096); per-layer window from `layer_types` | Token equality with HF past 4096 tokens | T37, T39 |
| T81 | v0.2 | int8 KV with per-channel K / per-token V scales + needle/RULER-lite gate at 32k and 128k (YaRN) | Needle pass rate within an agreed margin of FP16; KV dtype in the prefix-hash salt | ST2, T79 |
| T82 | v0.2 | Token-budget calibration at warm-up + optional TPOT guard | P99 ITL lower with the guard on a mixed long/short benchmark on the A4000 | T30 |
| T83 | v0.3 | int4 KV (experimental), mixed K/V dtypes; FP8 KV (T51) moves behind it | Needle gate reported; 3050 fits Qwen3-4B at about 58k (estimate to confirm) | T81 |
| T84 | v0.5 | CPU-expert MoE offload: tensor placement map (regex → device), CPU expert GEMV, auto-fit | Qwen3-30B-A3B Q4 output equals the all-CPU run; tok/s on the A4000 and 3050 published | T61, CPU Q4 kernels (unverified by v0.3) |
| T85 | v0.5 stretch | CPU as a stage in T58 layer split (`--gpu-layers`) | Golden equals the all-CPU run; dense 14B-32B runs on the 3050 + CPU | T58 |
| T86 | v0.x diag | Pinned H2D/D2H bandwidth probe (64 MiB), shown in doctor-style output | Numbers for the A4000, 3050 and T4 recorded | GpuDevice copy stream |

### Re-ordering

- **Protect FA prefill / FlashInfer (v0.4).** Take it off third place in the cut list.
- **Move the radix index from v0.4 to v1.x.** Its time pays for T79-T81.
- **Build T58/T59 as single-process modes.** One engine thread drives several Device handles, with `ncclCommInitAll` and group calls. libnccl is loaded lazily with dlopen. This cuts the IPC and launcher work, and TP=2 stays first in the D37 cut list.
- **Priority + aging (v0.6)** only if Track C has spare days.

### Must NOT go into December

| Item | Why not |
|---|---|
| CPU KV tier (full) | M-L. It pays off only after the prefix cache, chunked prefill and graphs are stable. Only the seams (T74-T76) go in now. It could ship experimental in v0.6 if v0.4 lands early. |
| Remote stage PC-1 ↔ PC-2 | Needs IPC, a launcher, auth and a stage protocol. D37 marks multi-node as Won't. |
| Custom all-reduce | No TP numbers yet; T4 P2P is unverified. |
| KV event publisher (ZMQ/msgpack) | M work plus licence review (ADR-0022). The callbacks are enough for now. |
| Hybrid group KV manager, Gemma 4 / gpt-oss | Needs new model support (ADR-0009 puts gpt-oss after v1). |
| Disaggregation, EP, CP, micro-batched PP, NVMe tier | Out of scope or unmeasurable at home. |

**Risk:** T84 is the only M-sized addition. It depends on CPU Q4 kernels existing by v0.5, which is unverified. If v0.5 slips, D37's slip rule moves T84 to v0.7 and it ships off by default. T79 and T81 are the only items that block the "128k on the A4000" story.

## 4. Design changes to make now (cheap seams)

| Seam | What changes | Where to record | Suggested decision |
|---|---|---|---|
| KV block export/import | `export_blocks(span<BlockId>, KvLayoutDesc&, Sink&)`, `import_blocks(KvLayoutDesc, Source&) -> vector<BlockId>`, async with completion polled by the engine thread. KvLayoutDesc = {model fingerprint, dtype, block_size, layers, kv_heads, head_dim, layout enum, hash_version}. | kv-cache.md, FR-K14, ADR-0016 | **D38: KV export/import is a two-call async interface, no-op in v0.1** |
| Host layout ≠ GPU layout | GPU blocks stay layer-first (kernel-friendly). Host blocks are page-first (all layers contiguous) and filled by a gather/scatter copy. This avoids the unverified FlashInfer "all-layer contiguous" question. | ADR-0016 amendment | **D39: host-tier block layout is page-first; GPU layout unchanged** |
| Async copy API | `Device::copy_blocks_async(direction, list<(src,dst)>)` driven by `kv_layout()`. DMA memcpy by default, copy kernel behind a flag. Copies stay outside captured graphs. | backend-cuda-hip.md | part of D39 |
| Block lifecycle + EVICTING state | Callbacks for stored/removed/cleared; a block is not reused while its D2H copy is in flight. The callbacks feed both the host tier and the KV events. | kv-cache.md | **D40: block lifecycle events and the EVICTING state** |
| StepPlan slots | `kv_loads`, `kv_stores`, `connector_meta`; per-layer-group page tables (CSR per group) so hybrid models need no rewrite | engine-loop.md, scheduler.md, ADR-0025 | **D41: StepPlan carries KV moves and per-group block tables** |
| Request state | `WAITING_REMOTE_KV` (like vLLM's `get_num_new_matched_tokens` → async flag); a failed load falls back to recompute | scheduler.md, ADR-0017 | part of D41 |
| Hash namespace | Prefix-hash salt includes KV dtype, RoPE-scaling identity, model fingerprint and layout version. Leave room for an optional vLLM-compatible `hash_version` (sha256_cbor_64bit, reported by vendor guides, unverified in llm-d code). | D30 amendment | **D42: hash salt covers KV dtype, RoPE scaling and layout** |
| Placement map | Tensor-name regex → device, where a device may be the CPU. Auto-fit fills the GPU after the KV reservation. Shared by T58, T84 and T85. | ADR-0025, loader docs | **D43: one placement map for layer split, CPU layers and CPU experts** |
| Heterogeneous layer split | Uneven split (proportional to free memory or user-set, like `-ts`); usable blocks = minimum over devices; single process inside a node, process-per-rank across nodes; stage protocol is transport-neutral (StepPlan + hidden rows) | ADR-0025, RFC T57 | **D44: in-node layer split is single-process; cross-node uses a stage protocol** |
| NG-02 wording | Allow "remote pipeline stage over a private LAN" and "single-machine NVMe KV tier" as possible later items; keep cross-node TP, EP, CP and P/D excluded | scope.md | **D45: NG-02 refined** |
| Communicator | Null / CPU-threads / NCCL now; a custom all-reduce slot later, chosen by a P2P probe | ADR-0025 | part of D44 |

## 5. Home-lab test plan

| Hardware | Test |
|---|---|
| **Laptop CPU (14 GB)** | KV export/import round trip; lifecycle-callback fuzz; host-tier logic with a fake host-to-host device; layer split with two simulated CPU devices; TP=2 == TP=1 with a CPU-threads Communicator; YaRN goldens on tiny-random models; scheduler fake-runner tests (TPOT guard, priority, WAITING_REMOTE_KV, oversize admission); KV-event decoding |
| **A4000 16 GB (PC-1)** | 32k chunked == unchunked; split-KV decode at 32k-128k; needle at 64k/128k with Qwen3-8B INT4 + int8 KV (estimated fit: about 124k); int4 KV; Mistral-7B-v0.1 SWA golden; FA prefill TTFT; Qwen3-30B-A3B with CPU experts (30-60 tok/s is an estimate to confirm); bandwidth probe; later the CPU KV tier with a small `--kv-blocks` and multi-turn traces |
| **RTX 3050 6 GB (PC-2)** | Second PCIe bandwidth point (desktop card is x8, board generation unverified); Qwen3-4B INT4 + int8/int4 KV at 29k/58k (estimates); 30B-A3B with mostly CPU experts (15-25 tok/s estimate); `--gpu-layers` for 14B |
| **PC-1 + PC-2 over LAN** | Measure the link with iperf3 first. v1.x: remote layer-split stage (baseline: llama.cpp `--rpc` on the same PCs); two replicas behind the SGLang router or llm-d using KV events; functional-only P/D demo with a small model. Expect decode to be slower than one card (10 GbE public data: 72B decode 11.1 → 5.9 tok/s). |
| **Kaggle 2x T4 (sm_75, Gen3)** | Layer split vs TP=2 vs two replicas; T4 P2P probe; intra-node P/D experiment later. A published T4 TP=2 number would be new (none found). |
| **Rentals (when needed)** | FP8 KV math (Ada/Hopper); custom all-reduce if the T4s lack P2P; anything that needs NVLink or RDMA (not planned) |

Unknowns to record first: PCIe generation and RAM size/speed on PC-1 and PC-2, whether PC-1 has an NVMe drive, and LAN speed.

## 6. Per-topic sections

### 6.1 Offloading (GPU → CPU → NVMe)

**Evidence**
- vLLM's OffloadingConnector reports 2-22x lower single-request TTFT and up to 9x throughput on an H100 with Llama-3.1-8B. The gain grows with the CPU hit rate.
- The same post reports about 10x connector throughput after switching to one contiguous block per copy (32 KB-2 MB).
- DMA `cudaMemcpyAsync` beat a copy kernel while compute ran at the same time (83.4 vs 68.5 GB/s bidirectional at 2 MB blocks). A copy kernel was about 6% worse than no offload at 0% hit rate.
- SGLang HiCache claims up to 6x throughput and 80% lower TTFT (cluster setups; hardware not stated for the data-plane claims).
- TensorRT-LLM offloads to host only when a block's priority is at least `secondary_offload_min_priority` (35).

**Cost of reload vs recompute (my estimates, not measured)**
- Qwen3-4B/8B FP16 KV is 144 KiB/token, so a 4K prefix is about 576 MiB.
- Reload: about 24 ms on Gen4 x16, about 48 ms on x8, about 85 ms from a Gen4 NVMe.
- Recompute: about 1 s on the A4000.

**When it does not help:** unique or short prompts, pools that never evict, the CPU backend, and hybrid/linear-attention models (vLLM says not yet optimised).

**CPU-expert MoE offload**
- llama.cpp exposes `--cpu-moe`, `--n-cpu-moe N` and `-ot exps=CPU`. For prompt batches of 32 or more tokens it copies CPU-held weights to the GPU (`GGML_OP_OFFLOAD_MIN_BATCH`).
- Community reports, not controlled: about 17 → 34 tok/s for a 35B-A3B on a 12 GB card after tuning.
- KTransformers (SOSP'25) adds AMX/AVX-512 kernels and expert deferral. Its reported speedups come from a reprint (unverified).

**ULIE sketch**
- `HostBlockPool` (page-first) + a `BlockHash → host slot` map.
- `PrefixIndex::on_evict` enqueues a store; the block stays EVICTING until the D2H event fires.
- `match()` returns GPU hits plus a host-hit tail.
- The scheduler adds `kv_loads`; the request runs next step once the load event has fired, so D28 stays non-blocking.
- Recompute preemption (ADR-0017) gains reload for free, because the victim's hashed blocks go to the tier.
- For MoE: route on the GPU, copy small activations and top-k ids over PCIe, compute expert GEMV on the CPU thread pool, combine on the GPU. Decode graphs are split or disabled while CPU experts are active.

### 6.2 Multi-GPU

**Evidence**
- llama.cpp's docs say layer split "can tolerate slow interconnect speeds", while TP is "much more bottlenecked by the GPU interconnect speed".
- vLLM's docs advise PP over TP on GPUs without NVLink.
- Field data is mixed: dual 5090 P2P vs SHM gave +2-5%; a 3090 report found NVLink about +50% for TP=2.
- The Ember report shows llama.cpp layer split at 1.01x speedup, which confirms it adds capacity, not speed.
- Cross-machine split, llama.cpp RPC over 10 GbE (single machine vs split):

| Model | Prefill tok/s | Decode tok/s |
|---|---|---|
| 7B | 76.1 → 317.7 | 91.8 → 52.7 |
| 72B | 28.2 → 29.5 | 11.1 → 5.9 |

- The RPC README calls the backend "fragile and insecure".

**How engines do it**
- vLLM/SGLang: process per rank, NCCL + Gloo.
- TRT-LLM: MPI.
- LMDeploy TurboMind: its own C++ comm layer, the closest match to ULIE.
- llama.cpp: experimental `--split-mode tensor` (b8738) through a meta device. RCCL is off by default.
- mistral.rs: NCCL plus a TCP ring.

**ULIE sketch**
- **Layer split.** One process drives several devices. Each device has a physical KV pool for its own layers, under one shared set of logical block ids. KvManager and the scheduler do not change. Hidden rows move by peer copy or a pinned host bounce.
- **TP=2.** Single process, `ncclGroupStart/End`, KV split by kv_heads/TP. Sampling runs on rank 0 after a logits all-gather.
- **Remote stage (v1.x).** A worker receives {StepPlan, block-table diffs, hidden rows} with one round trip per step. It binds to a private interface and uses an allowlist (ADR-0020).
- **DP.** Emit vLLM-style BlockStored/BlockRemoved events and metric aliases. No router in December; until ours exists, use the SGLang router or llm-d. Santhosh (2026-12-02) chose a ULIE Rust router for v1.x, modelled on the TGI and SGLang routers ([roadmap](../plan/roadmap.md#4-after-v10-v1x)). Vendor figures for prefix-aware routing (Dynamo 20x TTFT vs round-robin; llm-d 57x) are upper bounds on prefix-heavy traces.

### 6.3 Disaggregated prefill and decode

**Evidence**
- Gains reported in the papers:

| System | Reported gain |
|---|---|
| DistServe | up to 4.48x more requests |
| Splitwise | 1.4x throughput at 20% lower cost |
| Mooncake | +75% requests (107-115% in the ToS version) |
| TetriInfer | 38% less resources, 97% lower average TTFT |

- vLLM's docs say disaggregated prefill "DOES NOT improve throughput".
- Dynamo's docs say aggregated serving is simpler and often faster for small models, short prompts, low concurrency or no fast KV link.
- arXiv 2601.08833 found TTFT gets worse without fast interconnects. GreenLLM found it feasible only with high bandwidth.
- Transfer math (mine): Llama-3.1-8B, 4k prompt = 512 MiB, about 4.6 s on 1 GbE. That is longer than the prefill itself (about 1 s, rough estimate).

**Single-GPU alternative:** Sarathi-Serve gives 2.6x serving capacity for Mistral-7B on one A100. That is ULIE v0.1 plus T82.

**ULIE sketch:** become a possible worker, not a system. The pieces are the export/import seam, `WAITING_REMOTE_KV`, and prefill-only mode with a pinned-block lease (v1.x, own TCP). NIXL (C++20, Apache-2.0, ROCm via UCX) would be an optional backend in v2. Dynamo custom-engine events need only chained 64-bit hashes and token ids, which D30 already provides.

### 6.4 Long context

**Evidence**
- Qwen3: 32,768 tokens native, 131,072 with YaRN factor 4. The shipped config has `max_position_embeddings` 40960 and no `rope_scaling`.
- Flash-Decoding: up to 8x faster decode attention at long sequences, batch 1.
- LMDeploy: about +11.9% average throughput with int8 KV; int4 up to 1.39x.
- vLLM FP8 KV: needle accuracy fell 91% → 13% before an accumulation fix. Gate quantized KV on needle tests, not perplexity.
- vLLM's TurboQuant study: sub-8-bit KV loses accuracy on reasoning and long-context tasks.

**KV memory and fit (computed from configs; fits are estimates)**

| Setup | FP16 KV | int8 KV | int4 KV |
|---|---|---|---|
| A4000, Qwen3-8B INT4 | ~62k | ~124k | ~248k |
| A4000, Qwen3-14B INT4 | ~33k | ~66k | ~131k |
| 3050, Qwen3-4B INT4 | ~14k | ~29k | ~58k |

- Hybrid models need far less: gpt-oss-20b about 24 KiB/token and Gemma-4-12B about 16 KiB/token (8 KiB if K=V is stored once, unverified), against 144 KiB for Qwen3-8B.
- Qwen3-8B at 128k with int8 KV reads about 9 GiB per decode step, about 30 tok/s at most on the A4000 (estimate).
- Prefill estimate: about 20 s TTFT at 32k and about 3 min at 128k, even with a good kernel.

**ULIE sketch**
- YaRN in the config normaliser; the kernel is unchanged.
- int8 KV through the D30 layout (scales inside the block; block = KIVI group).
- Split-KV with workspace reserved at start-up so CUDA graphs keep working.
- A hybrid group KV manager in v1.x following vLLM's design: one shared pool, a page table per group, out-of-window blocks freed.

## 7. What to learn from whom

| Source | Learn |
|---|---|
| vLLM KV offloading blog + CPUOffloadingManager | Tier manager/policy split, store threshold, contiguous-block fix, DMA vs copy kernel |
| SGLang HiCache | Page-first host vs layer-first GPU layout; write policies; radix over tiers |
| TensorRT-LLM KV cache docs | Priority-gated host offload |
| LMCache paper | KV layer outside the engine; batched, pipelined IO |
| llama.cpp multi-gpu.md, RPC README, MoE offload guide | Layer vs tensor split, `-ts`, P2P caveats, `--n-cpu-moe`, the cross-PC baseline |
| LMDeploy TurboMind comm + KV quant docs | Pure C++ communicator; online int8/int4 KV |
| mistral.rs distributed guides | Single-binary NCCL/TCP-ring bootstrap |
| vLLM custom_all_reduce.py | When a custom all-reduce is used, and the P2P probe |
| vLLM KVConnectorBase_V1 + kv_events.py | Connector contract; event wire format |
| Dynamo custom-engine KV events, conditional disaggregation | Minimal routing integration; when to stay aggregated |
| vLLM hybrid KV cache manager | Per-group block tables for SWA/hybrid models |
| KIVI, Flash-Decoding, Qwen3 model card | KV scales; split-KV + LSE; YaRN parameters |
| Sarathi-Serve, POD-Attention | Single-node P/D interference fixes |
| KTransformers, FlexGen, Mooncake | Where offload goes later, and what NG-02 excludes |

## 8. Disagreements and unverified items

- **TP vs PP on PCIe.** vLLM's docs prefer PP; forum data is mixed. ULIE's T4 measurement would settle it for that setup.
- **Disaggregation.** Papers report large gains; vLLM's docs and arXiv 2601.08833 report no throughput gain or worse TTFT without fast links. Interconnect explains the difference.
- **Mooncake.** 75% (README) vs 107-115% (ToS version). The gap is unexplained.
- **POD-Attention.** v1 abstract says up to 75%; v2 says up to 59%.
- **Unverified claims.**
  - HiCache 3x/2x data-plane gains (hardware not stated).
  - KTransformers speedup ranges (taken from a reprint).
  - llm-d's sha256_cbor_64bit requirement (vendor guides only).
  - FlashInfer support for gpt-oss sinks on sm_86.
  - Gemma 4 K=V storage saving.
  - Kaggle T4 P2P.
  - Whether ULIE's CPU backend has Q4 kernels by v0.3.
- **Owner hardware unknowns:** PCIe generation, RAM size and speed, NVMe presence, LAN speed.
- **All tok/s, TTFT and fit numbers for the owner's cards are estimates** from configs and spec sheets. The CPU-expert tok/s figures are extrapolated from community reports. None are measurements.
- **Vendor routing gains** (Dynamo 20x, llm-d 57x) come from vendor-chosen, prefix-heavy traces.

## 9. Sources

- https://vllm.ai/blog/2026-01-08-kv-offloading-connector
- https://docs.vllm.ai/en/latest/api/vllm/v1/kv_offload/cpu/manager/
- https://lmsys.org/blog/2025-09-10-sglang-hicache
- https://nvidia.github.io/TensorRT-LLM/1.2.0/features/kvcache.html
- https://nvidia.github.io/TensorRT-LLM/examples/llm_kv_cache_offloading.html
- https://arxiv.org/abs/2510.09665
- https://arxiv.org/html/2312.05516v3
- https://arxiv.org/html/2403.19708v3
- https://arxiv.org/pdf/2604.16395
- https://docs.vllm.ai/en/latest/api/vllm/config/offload/
- https://arxiv.org/pdf/2309.06180
- https://arxiv.org/pdf/2611.20106
- https://arxiv.org/pdf/2610.21249
- https://github.com/sgl-project/sglang/issues/21880
- https://arxiv.org/pdf/2609.11744
- https://arxiv.org/abs/2303.06865
- https://usenix.org/conference/fast25/presentation/qin
- https://arxiv.org/abs/2407.00079
- https://huggingface.co/blog/Doctor-Shotgun/llamacpp-moe-offload-guide
- https://llmhardware.io/guides/moe-hybrid-gpu-cpu-offloading-guide
- https://aiweekly.co/alerts/qwen3-moe-cpu-expert-offload-doubles-decode-speed-on-12gb-vram
- https://jeanfbrito.github.io/posts/running-qwen3.6-35b-moe-rtx3060-ncmoe/
- https://madsys.cs.tsinghua.edu.cn/publication/ktransformers-unleashing-the-full-potential-of-cpu/gpu-hybrid-inference-for-moe-models/
- https://madsys.cs.tsinghua.edu.cn/publication/ktransformers-unleashing-the-full-potential-of-cpu/gpu-hybrid-inference-for-moe-models/SOSP25-chen.pdf
- https://lmsys.org/blog/2025-10-22-KTransformers
- https://www.deepspeed.ai/2022/09/09/zero-inference.html
- https://arxiv.org/pdf/2207.00032
- https://raw.githubusercontent.com/ggml-org/llama.cpp/HEAD/docs/multi-gpu.md
- https://raw.githubusercontent.com/ggml-org/llama.cpp/HEAD/tools/rpc/README.md
- https://ericlbuehler.github.io/mistral.rs/guides/perf/multi-gpu-tensor-parallel/
- https://ericlbuehler.github.io/mistral.rs/guides/perf/multi-node-nccl/
- https://ericlbuehler.github.io/mistral.rs/guides/perf/multi-machine-ring/
- https://ericlbuehler.github.io/mistral.rs/guides/perf/distributed-inference/
- https://arxiv.org/html/2504.08791v2
- https://zenodo.org/records/18477269
- https://repositum.tuwien.at/bitstream/20.500.12708/227225/1/Kitzberger%20Gabriel%20-%202026%20-%20Optimizing%20Distributed%20LLM%20Inference%20for..pdf
- https://arxiv.org/abs/1909.08053
- https://docs.vllm.ai/en/latest/serving/parallelism_scaling.html
- https://ai-tldr.dev/releases/llama-cpp-b8738-tensor-parallelism/index.md
- https://discuss.vllm.ai/t/dual-rtx-5090-tp-2-shm-vs-patched-bar1-p2p-cumem-single-pass-2-7-mean-point-estimate/2870
- https://wz-it.com/en/knowledge/ki/multi-gpu-llm-inference/
- https://github.com/InternLM/lmdeploy/tree/main/src/turbomind/comm
- https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/usage/cudagraph.html
- https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/env.html
- https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/usage/communicators.html
- https://raw.githubusercontent.com/vllm-project/vllm/main/vllm/distributed/device_communicators/custom_all_reduce.py
- https://rocm.blogs.amd.com/artificial-intelligence/quick-reduce/README.html
- https://arxiv.org/html/2511.09557v2
- https://arxiv.org/pdf/2505.11329
- https://github.com/kjaiswal/llama-cpp-distributed-benchmarks
- https://lttlabs.com/articles/2026/07/24/amd-ryzen-ai-halo-cluster
- https://github.com/exo-explore/exo
- https://github.com/b4rtaz/distributed-llama
- https://github.com/vllm-project/vllm/issues/11945
- https://discuss.vllm.ai/t/question-about-schedule-with-v1-pipeline-parallelsim/1105
- https://lmsys.org/blog/2026-01-15-chunked-pipeline
- https://docs.sglang.io/advanced_features/pipeline_parallelism.html
- https://github.com/deepseek-ai/DeepEP
- https://arxiv.org/html/2603.13606
- https://arxiv.org/html/2512.19849v2
- https://discuss.vllm.ai/t/expert-parallelism-all-to-all-communication-without-nvlink-and-deepep/2421
- https://blog.aks.azure.com/2026/03/16/dynamo-on-aks-part-3
- https://llm-d.ai/blog/kvcache-wins-you-can-see
- https://bentoml.com/llm/inference-optimization/prefix-aware-routing
- https://developers.redhat.com/articles/2025/10/07/master-kv-cache-aware-routing-llm-d-efficient-ai-inference
- https://docs.vllm.ai/en/latest/serving/data_parallel_deployment.html
- https://arxiv.org/html/2401.09670v3
- https://arxiv.org/abs/2311.18677v2
- https://arxiv.org/abs/2401.11181
- https://docs.vllm.ai/en/latest/features/disagg_prefill.html
- https://docs.vllm.ai/en/latest/features/nixl_connector_usage/
- https://docs.vllm.ai/en/latest/design/nixl_kv_cache_lease/
- https://lmsys.org/blog/2025-05-05-large-scale-ep/
- https://nvidia.github.io/TensorRT-LLM/latest/features/disagg-serving.html
- https://docs.nvidia.com/dynamo/v-0-8-1/design-docs/disaggregated-serving
- https://docs.nvidia.com/dynamo/v1.5.0/knowledge-base/concepts/system-architecture/disaggregated-serving
- https://docs.nvidia.com/dynamo/v1.3.0/integrations/kv-cache-integrations/kv-events-for-custom-engines
- https://docs.nvidia.com/dynamo/latest/backends/trtllm/kv-cache-transfer.html
- https://llm-d.ai/docs/well-lit-paths/pd-disaggregation
- https://llm-d.ai/docs/guides/precise-prefix-cache-aware
- https://help.aliyun.com/en/ack/ack-managed-and-ack-dedicated/user-guide/kv-cache-aware-load-balancing-using-intelligent-inference-routing
- https://haoailab.com/blogs/distserve-retro
- https://arxiv.org/html/2601.08833v1
- https://arxiv.org/pdf/2412.20322
- https://arxiv.org/pdf/2604.15039
- https://raw.githubusercontent.com/vllm-project/vllm/main/vllm/distributed/kv_transfer/kv_connector/v1/base.py
- https://raw.githubusercontent.com/vllm-project/vllm/main/vllm/distributed/kv_events.py
- https://github.com/ai-dynamo/nixl
- https://docs.nvidia.com/nixl/user-guide/backend-selection
- https://arxiv.org/abs/2403.02310
- https://arxiv.org/abs/2410.18038
- https://www.microsoft.com/en-us/research/?p=1133945
- https://arxiv.org/html/2507.06608v5
- https://arxiv.org/abs/2511.04791v2
- https://docs.vllm.ai/en/latest/configuration/optimization/
- https://docs.sglang.ai/advanced_features/server_arguments.html
- https://crfm.stanford.edu/2023/10/12/flashdecoding.html
- https://pytorch.org/blog/flash-decoding/
- https://export.arxiv.org/pdf/2405.10480
- https://homes.cs.washington.edu/~arvind/papers/flashinfer.pdf
- https://arxiv.org/abs/2402.02750
- https://lmdeploy.readthedocs.io/en/latest/quantization/kv_quant.html
- https://arxiv.org/pdf/2508.15601
- https://vllm.ai/blog/2026-04-22-fp8-kvcache
- https://vllm.ai/blog/2026-05-11-turboquant
- https://localbench.substack.com/p/kv-cache-quantization-benchmark
- https://sanmai.github.io/slop/2026/06/10/kv-quant-recall-report.html
- https://docs.vllm.ai/en/stable/design/hybrid_kv_cache_manager/
- https://docs.vllm.ai/en/latest/design/prefix_caching/
- https://lmsys.org/blog/2024-01-17-sglang/
- https://huggingface.co/Qwen/Qwen3-8B
- https://huggingface.co/Qwen/Qwen3-8B/raw/main/config.json
- https://docs.vllm.ai/en/latest/features/context_extension/
- https://github.com/turboderp-org/exllamav3/issues/29
- https://arxiv.org/abs/2309.00071
- https://vllm.ai/blog/2025-08-05-gpt-oss
- https://unsloth.ai/docs/models/gpt-oss-how-to-run-and-fine-tune/long-context-gpt-oss-training
- https://cdn04132025.gitlink.org.cn/replica/llama.cpp/commit/e298d2fbd082a52c0f6ed02729f94e9bf630cf17
- https://github.com/ikawrakow/ik_llama.cpp/issues/1607
- https://arxiv.org/pdf/2611.23035
- https://huggingface.co/google/gemma-4-12B-it
- https://huggingface.co/openai/gpt-oss-20b
- https://arxiv.org/abs/2309.17453
- https://hanlab.mit.edu/projects/streamingllm
- https://arxiv.org/abs/2406.10774
- https://hanlab.mit.edu/projects/quest
- https://github.com/mit-han-lab/quest
- https://proceedings.mlr.press/v235/tang24l.html
- https://arxiv.org/abs/2410.10819
- https://arxiv.org/abs/2502.11089
- https://vllm.ai/blog/deepseek-v3-2
- https://docs.vllm.ai/en/stable/serving/context_parallel_deployment/
- https://docs.vllm.ai/projects/ascend/en/latest/user_guide/feature_guide/context_parallel.html
