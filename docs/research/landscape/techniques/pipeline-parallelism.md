# Pipeline parallelism (PP) for LLM inference

| Field | Value |
|---|---|
| Topic | Pipeline parallelism: stages, micro-batches, bubbles, PP vs TP |
| Date | 2026-11-25 |
| Audience | ULIE owner (learning inference engineering) |
| Related ULIE docs | [distributed-inference](../../domains/distributed-inference.md), [architecture](../../../design-history/architecture.md) (AR-10, `ParallelConfig`), [ADR-0017](../../../adr/0017-token-budget-step-scheduler.md), [ADR-0016](../../../adr/0016-paged-kv-cache-and-prefix-index.md), [decisions](../../../decisions.md) (D12, D17) |
| Status | Research note. Numbers marked **estimate** are my arithmetic, not measurements |

---

## 1. Plain-English summary

- PP cuts a model **by layers**. GPU 0 runs layers 0-15, GPU 1 runs layers 16-31, and so on. Each group is a **stage**.
- Between stages only one thing travels: the hidden state of each token (a few KiB per token). That is **one point-to-point send per stage boundary**, not a collective after every layer like tensor parallelism (TP).
- This makes PP good on **slow links**: PCIe-only GPUs (Kaggle 2x T4, L40S) and **between machines**.
- PP does **not** make one request faster. A token still walks through every layer, one stage after another. PP adds memory, and adds throughput only if several **micro-batches** are in flight.
- When a stage has nothing to do, it sits idle. That idle time is the **pipeline bubble**. Fewer bubbles = more throughput.
- In decoding, a sequence cannot start token *t+1* until token *t* leaves the last stage. So the engine must split running requests into **at least `pp` micro-batches** to keep every stage busy.
- Production rule (vLLM, TensorRT-LLM, SGLang docs): **TP inside a node, PP across nodes**; PP instead of TP when GPUs lack NVLink or layers do not split evenly.
- For ULIE: keep the seams now (`ParallelConfig.pp`, layer ranges, async `Executor`), build PP **after TP**, as a Phase 5 "Could".

**Everyday analogy: a car-wash tunnel.** Station 1 soaps, station 2 brushes, station 3 rinses, station 4 dries. One car still takes the time of all four stations (latency unchanged). But with four cars in the tunnel at once, a clean car comes out every station-time (throughput x4). If only one car arrives, three stations stand idle (bubble). If the brushing station is slow, everyone waits for it (imbalance).

```
            stage 0        stage 1        stage 2        stage 3
            layers 0-7     layers 8-15    layers 16-23   layers 24-31
 tokens -> [ GPU 0 ] --h--> [ GPU 1 ] --h--> [ GPU 2 ] --h--> [ GPU 3 ] -> logits
                      send           send           send
            h = hidden state, hidden_size x 2 bytes per token (BF16/FP16)
```

---

## 2. The problem it solves

**Problem A: the model does not fit on one device.**

| Model | Weights BF16 | One T4 (16 GB, ~15 GB usable) | One L4 (24 GB) | One H100 (80 GB) |
|---|---|---|---|---|
| Qwen2.5-1.5B | ~3.1 GB | fits | fits | fits |
| Llama-3.1-8B | ~16.1 GB | **no** | fits, little KV room | fits |
| Qwen2.5-7B | ~15.2 GB | **no** (no KV room) | fits | fits |
| Llama-3.3-70B | ~141 GB | no | no | **no**: needs >= 2 |

(Weights = parameter count x 2 bytes; the 70B figure is from [distributed-inference](../../domains/distributed-inference.md).)

Split across `p` stages, each GPU holds ~1/p of the weights **and** ~1/p of the KV cache (only its own layers' KV).

**Problem B: the link between GPUs is slow.** TP needs 2 all-reduces per layer. PP needs 1 send per stage boundary. Worked comparison for Llama-3.1-8B on 2 GPUs, decode batch of 64 tokens (**estimate**, my arithmetic):

| | TP=2 | PP=2 |
|---|---|---|
| Messages per step | 2 x 32 layers = 64 all-reduces | 1 send (stage 0 -> 1) |
| Bytes per message | 64 tok x 4096 x 2 B = 512 KiB | 64 x 4096 x 2 B x 2 (hidden + residual, as vLLM sends) = 1 MiB |
| Total bytes per step | ~32 MiB (ring, 2 GPUs: each sends ~1x payload) | ~1 MiB |
| On PCIe Gen3 x16 (~12 GB/s real) | ~2.8 ms + 64 x launch latency | ~0.09 ms |
| On NVLink H100 (900 GB/s) | microseconds | microseconds |

On T4 PCIe, TP comm may cost ~10-15% of a ~25 ms decode step; PP comm is negligible. This is why vLLM tells you to "leverage pipeline parallelism instead of tensor parallelism for higher throughput" on GPUs without NVLink, naming L40S ([vLLM docs](https://docs.vllm.ai/en/latest/serving/parallelism_scaling.html), checked 2026-11-25).

**Problem C: very long prompts across many nodes.** TP across nodes is bandwidth bound. SGLang reports a 128K prompt on Qwen3-235B-A22B-FP8 going from ~55.5 s TTFT (PP1 TP4) to ~10.5 s (PP8 TP4) with chunked PP ([LMSYS blog](https://lmsys.org/blog/2026-01-15-chunked-pipeline), checked 2026-11-25). Here PP *does* cut latency, because one long prompt is cut into chunks that flow through the stages like separate cars.

---

## 3. How it works, step by step

### 3.1 Partition the layers
1. Read `num_hidden_layers` (L) and the stage count `p`.
2. Give each stage a contiguous range. Even split: `L/p` layers each. Uneven: e.g. `15,15,15,16`.
3. Stage 0 also owns the **embedding**. The last stage owns the **final norm + LM head** (and sampling).
4. Each stage allocates KV cache for **its layers only**.

### 3.2 Run one micro-batch
```
stage 0: ids -> embed -> layers[0..k) -> send(h, residual) to stage 1
stage i: recv(h, residual) -> layers[..] -> send to stage i+1
last   : recv -> layers -> norm -> lm_head -> logits -> sample -> token ids back to scheduler
```

### 3.3 Keep several micro-batches in flight
The scheduler splits the running set into `m` micro-batches (MB). Timeline with `p=4`, `m=4`, each box = one stage-time `t`:

```
time ->   t1   t2   t3   t4   t5   t6   t7
GPU0     [A]  [B]  [C]  [D]  [A'] [B'] [C']     A' = A's next decode step
GPU1      .   [A]  [B]  [C]  [D]  [A'] [B']
GPU2      .    .   [A]  [B]  [C]  [D]  [A']
GPU3      .    .    .   [A]  [B]  [C]  [D]
          '---- fill (bubble) ----'   steady state: every GPU busy
```
A' can only start at t5, after A left GPU3 at t4 and was sampled. So **m >= p** is needed for a full pipeline in decode. With `m < p`, gaps appear every round.

### 3.4 Key formulas

Notation: `p` stages, `m` micro-batches, `t_s` time of one stage on one micro-batch, `t_c` send time per boundary.

| Quantity | Formula | Note |
|---|---|---|
| Latency of one token (one MB) | `p*t_s + (p-1)*t_c` | Same compute as 1 GPU (`p*t_s` = whole model) plus sends. PP never cuts this |
| Bubble fraction, fill-and-drain (GPipe style, a batch then flush) | `(p-1) / (m + p - 1)` | From the GPipe/Megatron analysis ([Megatron-LM 2021](https://arxiv.org/abs/2104.04473), section 2.2; formula as commonly stated, checked 2026-11-25) |
| Interleaved schedule (v chunks per GPU) | bubble time shrinks by `v` | Megatron "interleaved 1F1B" |
| Steady-state decode throughput | `m_tokens / max_i(t_stage_i)` | Slowest stage sets the pace |
| Imbalance loss | `1 - mean(t_i)/max(t_i)` | Why layer splits and per-MB token counts must be even |
| Memory per GPU | `W/p + KV_per_tok*(L/p)/L*tokens + extras` | Extras: embedding on stage 0, LM head on last |

### 3.5 Worked example: Llama-3.1-8B on Kaggle 2x T4, PP=2

Config: 32 layers, hidden 4096, 32 Q heads, 8 KV heads, head_dim 128, MLP 14336, vocab 128256, untied LM head.

Parameters (my arithmetic):
- Attention per layer: `4096*4096 (q) + 2*4096*1024 (k,v) + 4096*4096 (o)` = 41.9 M
- MLP per layer: `3*4096*14336` = 176.2 M
- Per layer ~218.1 M -> **436 MB in FP16**
- Embedding = LM head = `128256*4096` = 525.3 M each -> 1.05 GB each in FP16

| | Stage 0 (GPU 0) | Stage 1 (GPU 1) |
|---|---|---|
| Layers | 0-15 (16 x 436 MB = 6.98 GB) | 16-31 (6.98 GB) |
| Extras | embedding 1.05 GB | final norm + LM head 1.05 GB |
| Weights total | **~8.0 GB** | **~8.0 GB** |
| Left for KV + activations (~15 GB usable) | ~6 GB | ~6 GB |

KV cache: `2 (K,V) * 8 heads * 128 * 2 B = 4 KiB per token per layer`. Each stage has 16 layers -> **64 KiB/token**. 6 GB / 64 KiB = **~98K tokens** of KV per stage. (TP=2 gives the same 64 KiB/token, by halving heads instead of layers.)

Time (**estimate**, memory-bound decode, T4 = 320 GB/s): reading 8 GB per stage ~ 25 ms. So:
- One request, one token: ~25 + 25 + 0.1 ms = **~50 ms/token** (~20 tok/s). Same as a hypothetical single 32 GB T4.
- Two MBs of 32 sequences each in flight: both GPUs busy -> one MB of 32 tokens leaves every ~25 ms -> **~1,280 tok/s** peak, vs ~640 tok/s if only one MB were in flight.
- TP=2 for comparison: each GPU reads 8 GB (~25 ms) + ~3-4 ms PCIe all-reduce -> ~29 ms/token for *one* request. TP wins latency; PP roughly matches or beats TP on throughput over PCIe.

Qwen2.5-1.5B (28 layers, hidden 1536, 2 KV heads, vocab 151936, **tied embeddings**; [config](https://huggingface.co/Qwen/Qwen2.5-1.5B/raw/main/config.json), checked 2026-11-25): PP=2 gives 14 layers each (~47 M params per layer). The tied embedding (233 M params, 467 MB FP16) must be **loaded twice**, once on stage 0 for lookup and once on the last stage as LM head. That makes the last stage heavier: a classic surprise.

---

## 4. Key papers and history

| Year | Paper / system | Idea |
|---|---|---|
| 2018 | [GPipe](https://arxiv.org/abs/1811.06965) (Huang et al., Google) | Split a batch into micro-batches and pipeline them across accelerators; "almost linear speedup" in training |
| 2019 | [PipeDream](https://arxiv.org/abs/1806.03377) (Narayanan et al., SOSP) | 1F1B schedule: alternate forward/backward to bound memory |
| 2019 | [Megatron-LM](https://arxiv.org/abs/1909.08053) | Intra-layer TP; later combined with PP |
| 2021 | [Megatron-LM at scale](https://arxiv.org/abs/2104.04473) (SC21) | Interleaved PP schedule, "10+%" throughput; TP inside node, PP across nodes ("PTD-P") |
| 2022 | [Orca](https://www.usenix.org/conference/osdi22/presentation/yu) (OSDI) | Iteration-level scheduling; used PP inside a serving system |
| 2023 | [Sarathi](https://arxiv.org/abs/2308.16369) / Sarathi-Serve (OSDI 24) | Chunked prefill makes micro-batches uniform, which cuts PP bubbles |
| 2024 | [llama.cpp PR #6017](https://github.com/ggml-org/llama.cpp/pull/6017) | Async ubatches across CUDA GPUs with layer split |
| 2025 | [gLLM](https://arxiv.org/abs/2504.14775) | "Token throttling": balance decode and prefill tokens per micro-batch |
| 2025 | [TD-Pipe](https://arxiv.org/abs/2506.10470) | Separate prefill and decode phases in time to kill phase-switch bubbles; up to 2.73x over an existing PP approach on PCIe nodes (authors' claim) |
| 2025 | [Qwen2.5-1M report](https://arxiv.org/abs/2501.15383) | Dynamic chunked PP (BladeLLM) for million-token prompts |
| 2026 | [SGLang chunked PP](https://lmsys.org/blog/2026-01-15-chunked-pipeline) | Async P2P + dynamic chunk sizing for long context |
| 2026 | "Revisiting Pipeline Parallelism for LLM Serving" (OSDI 26, [slides](https://www.usenix.org/system/files/osdi26_slides-hwang.pdf)) | SLO-guided chunking + delay scheduling. **Unverified**: only slides seen |

All links checked 2026-11-25. PipeDream, Megatron-2019 and Orca links were not re-opened today; titles are well known but treat them as **unverified links**.

---

## 5. How engines implement it

| Engine | How to turn on | Layer split control | Micro-batch / bubble handling | Source pointers |
|---|---|---|---|---|
| **vLLM** (V1) | `--pipeline-parallel-size N` | Uneven splits supported; env `VLLM_PP_LAYER_PARTITION` (**unverified**: not on the docs page) | V0 used one "virtual engine" (own scheduler + block manager) per stage. V1 uses one scheduler with a batch queue (submit/finish split) so several MBs are in flight ([RFC #11945](https://github.com/vllm-project/vllm/issues/11945), closed "already implemented" May 2025) | `vllm/distributed/parallel_state.py` (`get_pp_group`), `IntermediateTensors`, `make_layers` in model files (**paths from memory, unverified**) |
| **SGLang** | `--pp-size N` (with `--tp`) | env `SGLANG_PP_LAYER_PARTITION=15,15,15,16`; put larger part on higher rank | Async P2P (`P2PWork` handles), separate forward/copy streams, launch MB n while processing MB n-1; chunked + dynamic chunked prefill (`--enable-dynamic-chunking`, smooth factor 0.75) ([docs](https://docs.sglang.io/advanced_features/pipeline_parallelism.html)) | PRs #5724 (first PP), #11852 (async redesign); v0.5.7+ for the blog features |
| **TensorRT-LLM** | `pipeline_parallel_size` in LLM API; `--pp_size` in `convert_checkpoint.py`; `tp*pp = world size` ([sharding guide](https://nvidia.github.io/TensorRT-LLM/performance/performance-tuning-guide/deciding-model-sharding-strategy.html)) | `pp_partition` (prototype, [PR #9003](https://github.com/NVIDIA/TensorRT-LLM/pull/9003)) | Docs: TP in node, PP between nodes; NVL72 can stretch TP across nodes | `tensorrt_llm/mapping.py` (**unverified path**) |
| **llama.cpp** | `--split-mode layer` (default with >1 GPU); `--tensor-split 3,1` for proportions | Proportional by `--tensor-split` | Batch cut into ubatches (`-ub`, default 512); `GGML_SCHED_MAX_COPIES` (default 4) input copies; async `llama_decode`. Helps **prompt processing**, not single-stream generation ([PR #6017](https://github.com/ggml-org/llama.cpp/pull/6017)) | `ggml/src/ggml-backend.cpp` (scheduler splits), `common/arg.cpp` |
| **LMDeploy** | No PP flag found; TurboMind and PyTorch engine expose `tp` (and DP/EP for MoE) ([PyTorch engine doc](https://github.com/InternLM/lmdeploy/blob/main/docs/en/inference/pytorch.md)) | - | - | **Unverified** whether newer releases add PP |
| **NVIDIA Dynamo** | Orchestrates vLLM / SGLang / TRT-LLM workers; PP comes from the backend | backend's | backend's | - |
| **Ray Serve / KServe** | Not engines; pass `pipeline_parallel_size` to vLLM; Ray places stages on nodes | - | - | - |

Main differences:
- **One scheduler vs many.** vLLM V0 and early designs gave each stage its own scheduler (cannot share KV). vLLM V1 and SGLang keep **one scheduler** that feeds MBs in, which shares the KV pool and prefix cache.
- **What is sent.** vLLM-style models send `hidden_states` and `residual` (both hidden-size vectors), because the residual add is fused with the next RMSNorm.
- **Prefill focus.** llama.cpp and SGLang show the biggest PP wins on *long prompts*, where one request alone can be cut into many chunks.

---

## 6. Hardware and model requirements / limits

| Requirement | Detail |
|---|---|
| Link | Any: PCIe, Ethernet, InfiniBand. P2P transfers via NCCL `send/recv` (NVIDIA) or RCCL (AMD). Even TCP works (llama.cpp RPC, "proof-of-concept") |
| Stages | `p <= L`. Realistic: 2-8 per model copy. More stages = more fill bubble and more latency hops |
| Divisibility | None strict (unlike TP, which needs heads divisible by `tp`). Uneven splits OK |
| Batch | Needs **>= p micro-batches** of work in flight; each MB still big enough to use the GPU well |
| Memory | Stage 0 and last stage carry embedding / LM head. With large vocab (128-152K) and small models this is a big share |
| Heterogeneous GPUs | Possible (llama.cpp `--tensor-split`), but the slowest stage sets the pace |
| Mixing | `world = dp * pp * tp`; vLLM rank order puts TP fastest so TP peers share a node ([distributed-inference](../../domains/distributed-inference.md)) |
| Kaggle 2x T4 | PCIe Gen3, no NVLink; P2P between the T4s **unverified**. A good PP vs TP lab |

---

## 7. Measured gains, and when it does NOT help

| Source | Setup | Result |
|---|---|---|
| [llama.cpp #6017](https://github.com/ggml-org/llama.cpp/pull/6017) | 8x A100 80GB PCIe, Llama 7B F16, prompt 8192 | 4,836 tok/s (1 GPU) -> 23,821 tok/s (8 GPUs, layer split + ubatches): ~4.9x |
| same | Llama 7B F16, prompt 512 | 8,321 -> 12,101 tok/s at 8 GPUs (~1.45x): short prompts do not fill the pipe |
| same | Llama 7B Q4_0, generation (tg128) | 145.9 tok/s (1 GPU) -> 135.0 tok/s (8 GPUs): **slower** |
| [SGLang blog](https://lmsys.org/blog/2026-01-15-chunked-pipeline) | 6 nodes x 8 H20, DeepSeek-V3.1, 128K, batch 1 | PP4 TP8 prefill throughput 3.31x vs TP8; TP32 only 2.54x |
| same | Qwen3-235B-A22B-FP8, 128K | TTFT 55.5 s (PP1 TP4) -> 10.5 s (PP8 TP4); 76.9% strong scaling at PP8 |
| same | DeepSeek-V3.1, 128K | TTFT 48.5 s -> 15.5 s (PP4 TP8); 82.8% scaling |
| [TD-Pipe](https://arxiv.org/abs/2506.10470) | PCIe-only nodes | up to 1.91x over TP, 2.73x over prior PP (authors' claim) |

All checked 2026-11-25.

**When PP does NOT help:**
- **Model fits on one GPU.** vLLM's rule: do not distribute at all ([docs](https://docs.vllm.ai/en/latest/serving/parallelism_scaling.html)).
- **Single-user, short-prompt chat.** One request = one MB. Only one stage works at a time. Tokens/s is the same as one big GPU, or a bit worse (llama.cpp tg numbers above).
- **Small batches.** With 8 running requests and `p=4`, each MB has 2 sequences: tiny GEMMs, poor GPU use.
- **NVLink inside one node.** TP gives lower latency there at similar throughput.
- **Latency SLO on inter-token latency (ITL).** PP adds `(p-1)` hops and scheduler round-trips per token.

---

## 8. Pitfalls and common bugs

| Pitfall | Symptom | Fix |
|---|---|---|
| Fewer MBs than stages | GPUs show 1/p utilisation | Schedule >= p MBs; split running set evenly |
| Prefill MB next to decode MBs | Big bubble: decode stages wait for a 4K-token prefill | Chunked prefill with a token budget per MB (Sarathi); dynamic chunking (SGLang) |
| Uneven stage time | Throughput = slowest stage | Count embedding/LM head in the split; profile per stage; larger part on later ranks (SGLang advice) |
| Tied embeddings | Last stage OOM or wrong weights | Load the shared tensor on both first and last stage |
| Same request in two in-flight MBs | Wrong tokens; KV written twice | Mark requests "in flight" and skip them until their token returns |
| Sending only `hidden_states` | Mismatch vs PP=1 | Also send `residual` if norms are fused; test bit-match vs PP=1 |
| Sampling on wrong rank | Ranks disagree on tokens | Only last stage samples; broadcast token ids back to stage 0 / scheduler |
| Blocking send/recv | Stage i waits for stage i+1 to receive; deadlock with cycles | Async `isend/irecv`, double buffers (llama.cpp `GGML_SCHED_MAX_COPIES`) |
| NCCL P2P on PCIe without P2P support | Hangs or slow host bounce | Test `NCCL_P2P_DISABLE=1`; check `nvidia-smi topo -m` |
| CUDA graphs per stage | Graph captured with shape of one MB size only | Capture per (stage, batch-size bucket) |
| Preemption mid-pipeline | Freed KV still read by an in-flight MB | Free blocks only after all in-flight MBs drain for that request |
| Cancellation | Same | Apply at step boundary after drain (ADR-0017 rule extended) |
| Fault in one stage | Other stages hang on recv | Timeouts + fail-fast whole group (D17 sticky-error rule) |

---

## 9. How ULIE should do it

**Current position.** ULIE's research says: TP first (Phase 5: TP=2 on Kaggle 2x T4), and "pipeline/expert/context parallelism: out of scope on this budget" ([architecture](../../../design-history/architecture.md), "Designed for later" table; [distributed-inference](../../domains/distributed-inference.md) section on B2/PP: "Defer"). v1 only accepts `ParallelConfig{tp=1, pp=1, ...}` (AR-10). I agree with that order: PP only pays off with multi-node, long prompts, or busy servers, none of which the owner has.

**Recommendation.** Keep PP as a **Phase 5 Could**, right after TP=2. It is cheap to learn because it reuses Kaggle 2x T4 and a CPU thread test. But protect these seams *now* (Phase 2), because they are hard to retrofit:

| Seam | Where | What to add for PP |
|---|---|---|
| `ParallelConfig{tp, pp, dp, ep, cp}` | `dist/` (exists, AR-10) | Accept `pp>1` later; validate `pp <= num_layers` |
| Layer range in model build | `ModelRegistry::build(ModelConfig, ParallelConfig)` ([ADR-0009](../../../adr/0009-model-architecture-registry-and-scope.md)) | `LayerRange{begin,end}`; `has_embedding`, `has_lm_head`; weight loader skips other layers |
| KV cache spec | per-layer cache spec ([ADR-0016](../../../adr/0016-paged-kv-cache-and-prefix-index.md)) | Allocate only local layers; **same block IDs on every stage** so one block table serves all |
| `Communicator` | `dist/` | Add `send(tensor, peer)` / `recv(tensor, peer)` beside `all_reduce`; `ThreadCommunicator` implements both for CPU tests |
| `IntermediateTensors` | `model/` | Struct `{hidden, residual}` passed between stages |
| `StepPlan` + `Executor` | [ADR-0017](../../../adr/0017-token-budget-step-scheduler.md) | `StepPlan.microbatch_id`; `Executor::submit(plan) -> Future` and `finish()` (vLLM V1 option 2), not one blocking `execute()` |
| Scheduler | ADR-0017 | Batch queue of depth `pp`; "in-flight" flag per request; per-MB token budget = total / pp |
| Errors | D17 / [ADR-0012](../../../adr/0012-staged-process-model.md) | A stage error is fatal for the whole PP group |

Design sketch:
```
  Scheduler (1 thread, owns KV + block tables)
     | StepPlan(mb=0)  StepPlan(mb=1)   <- queue depth = pp
     v
  PipelineExecutor
     rank0: embed + layers[0..k)  --send{h,res}-->  rank1: layers[k..L) + norm + lm_head + sample
                                                         |
     <------------------- token ids (small) -------------'
```

Milestones:
1. **Phase 2:** seams above with world size 1; unit test "all-ones config".
2. **Phase 4:** CPU PP=2 with `ThreadCommunicator` on Qwen3-0.6B / Qwen2.5-1.5B must **bit-match** PP=1 (mirror the TP=2 test in AR-10).
3. **Phase 5 (Could):** NCCL send/recv on Kaggle 2x T4; benchmark ULIE PP=2 vs TP=2 vs vLLM PP=2 (D20) on Qwen2.5-7B FP16.
4. **Later:** chunked-prefill-aware MB balancing; multi-node only if budget allows.

An ADR ("Pipeline parallelism seams and schedule") should be written when Phase 5 starts. None exists yet.

---

## 10. Hands-on exercises

### E1. Bubble simulator (CPU, 15 minutes)
```python
# bubble_sim.py: python3 bubble_sim.py
def sim(p, m, steps, t_stage):          # t_stage: list of per-stage times
    free = [0.0]*p; ready = [0.0]*m; busy = [0.0]*p; done = 0
    for s in range(steps):
        for mb in range(m):
            t = ready[mb]
            for i in range(p):
                start = max(t, free[i]); t = start + t_stage[i]
                free[i] = t; busy[i] += t_stage[i]
            ready[mb] = t; done += 1     # token returns, next decode step may start
    end = max(free); return [b/end for b in busy]
for p, m in [(4,1),(4,2),(4,4),(4,8)]:
    print(p, m, [round(u,2) for u in sim(p, m, 100, [1]*p)])
print("imbalanced", sim(4, 4, 100, [1,1,1,1.5]))
```
Expect ~0.25 utilisation at m=1, ~1.0 at m>=4, and every stage capped by the slow one when imbalanced. Compare with `(p-1)/(m+p-1)`.

### E2. Two-process PP on CPU with PyTorch + gloo (CPU, 14 GB RAM OK)
Outline, `Qwen/Qwen2.5-0.5B-Instruct` (fits easily; 1.5B also fits):
```python
# torchrun --nproc_per_node=2 pp_cpu.py
import torch, torch.distributed as dist
from transformers import AutoModelForCausalLM, AutoTokenizer
dist.init_process_group("gloo"); r = dist.get_rank()
m = AutoModelForCausalLM.from_pretrained("Qwen/Qwen2.5-0.5B-Instruct", torch_dtype=torch.float32)
L = m.config.num_hidden_layers; k = L//2
layers = m.model.layers[:k] if r == 0 else m.model.layers[k:]
# rank 0: embed -> layers -> dist.send(h, 1); rank 1: dist.recv(h, 0) -> layers -> norm -> lm_head
# position embeddings: call m.model.rotary_emb(h, position_ids) on both ranks
# compare rank-1 logits with full-model logits: torch.allclose(atol=1e-4)
```
Then delete the unused layers on each rank and print RSS to see memory halve (except the tied embedding).

### E3. llama.cpp layer split on Kaggle 2x T4
```bash
cmake -B build -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=75 && cmake --build build -j
huggingface-cli download Qwen/Qwen2.5-7B-Instruct-GGUF qwen2.5-7b-instruct-q4_k_m*.gguf --local-dir m
./build/bin/llama-bench -m m/<file>.gguf -sm none,layer,row -ub 256,512 -p 512,4096 -n 128
```
Record pp512, pp4096 and tg128 per split mode. Expect layer split to help long prompts most and generation little (as in PR #6017).

### E4. vLLM PP=2 vs TP=2 on Kaggle 2x T4
```bash
pip install vllm   # T4 (sm75) support in current wheels: **unverified**; pin a version known to work
vllm serve Qwen/Qwen2.5-7B-Instruct --dtype half --max-model-len 4096 --pipeline-parallel-size 2
# second run: --tensor-parallel-size 2
vllm bench serve --model Qwen/Qwen2.5-7B-Instruct --random-input-len 512 --random-output-len 128 \
  --num-prompts 200 --max-concurrency 1   # then 8, 32, 64
```
Plot ITL and output tok/s per concurrency. Expect TP to win at concurrency 1; PP to close the gap or win at 32-64 over PCIe.

### E5. Comm-volume calculator (CPU, paper exercise)
For Llama-3.1-8B and Llama-3.3-70B, compute bytes per decode step for TP=2/4 and PP=2/4 at batch 1, 64, 256, using section 2's formulas. Then plug in PCIe Gen3 (~12 GB/s), Gen4 (~25 GB/s), NVLink (900 GB/s) and 25 Gb Ethernet (~3 GB/s). Find the batch size where TP comm exceeds 10% of step time.

---

## 11. Quiz

1. Why does PP not reduce the time to generate one token for a single user?
2. With `p=4` stages and a fill-and-drain schedule of `m=4` micro-batches, what is the bubble fraction?
3. In decoding, why must the engine keep at least `p` micro-batches in flight?
4. Name two situations where vLLM recommends PP over TP.
5. Qwen2.5-1.5B has tied embeddings. What does that mean for a PP=2 split?
6. Why does chunked prefill reduce pipeline bubbles?

<details>
<summary>Answers</summary>

1. The token still passes through every layer in order; PP only moves layers to other GPUs. Latency = `p*t_s + (p-1)*t_c`, which is the full model plus send time.
2. `(p-1)/(m+p-1)` = 3/7 ≈ 43%.
3. A sequence's next token depends on the previous one, which leaves the last stage only after `p` stage-times. Without other micro-batches, earlier stages idle during that time.
4. GPUs without NVLink (e.g. L40S), and uneven splits / multi-node (TP per node, PP across nodes).
5. The same matrix is the input embedding (stage 0) and the LM head (last stage). It must be loaded on both, so the last stage carries ~467 MB extra in FP16.
6. It makes every micro-batch carry a similar number of tokens, so stage times are similar and no decode micro-batch waits behind a huge prefill.
</details>

---

## 12. Sources

All checked 2026-11-25 unless marked.
- vLLM, Parallelism and scaling: https://docs.vllm.ai/en/latest/serving/parallelism_scaling.html
- vLLM RFC #11945, PP for V1: https://github.com/vllm-project/vllm/issues/11945
- SGLang PP docs: https://docs.sglang.io/advanced_features/pipeline_parallelism.html
- LMSYS, Pipeline Parallelism in SGLang (Jan 2026): https://lmsys.org/blog/2026-01-15-chunked-pipeline
- TensorRT-LLM, Deciding model sharding strategy: https://nvidia.github.io/TensorRT-LLM/performance/performance-tuning-guide/deciding-model-sharding-strategy.html
- TensorRT-LLM parallelism: https://nvidia.github.io/TensorRT-LLM/features/parallel-strategy.html
- TensorRT-LLM PR #9003 (`pp_partition`): https://github.com/NVIDIA/TensorRT-LLM/pull/9003
- llama.cpp PR #6017, pipeline parallelism: https://github.com/ggml-org/llama.cpp/pull/6017
- LMDeploy PyTorch engine doc: https://github.com/InternLM/lmdeploy/blob/main/docs/en/inference/pytorch.md
- GPipe: https://arxiv.org/abs/1811.06965
- Megatron-LM at scale (interleaved PP): https://arxiv.org/abs/2104.04473
- PipeDream: https://arxiv.org/abs/1806.03377 (not re-opened today, unverified link)
- Megatron-LM 2019: https://arxiv.org/abs/1909.08053 (not re-opened, unverified link)
- Orca (OSDI 22): https://www.usenix.org/conference/osdi22/presentation/yu (not re-opened, unverified link)
- Sarathi: https://arxiv.org/abs/2308.16369
- gLLM: https://arxiv.org/abs/2504.14775
- TD-Pipe: https://arxiv.org/abs/2506.10470
- Qwen2.5-1M report: https://arxiv.org/abs/2501.15383
- OSDI 26 slides, Revisiting PP for LLM serving: https://www.usenix.org/system/files/osdi26_slides-hwang.pdf (slides only)
- Qwen2.5-1.5B config: https://huggingface.co/Qwen/Qwen2.5-1.5B/raw/main/config.json
- ULIE internal: [distributed-inference](../../domains/distributed-inference.md), [architecture](../../../design-history/architecture.md), [recommended-stack](../../recommended-stack.md), [decisions](../../../decisions.md)
