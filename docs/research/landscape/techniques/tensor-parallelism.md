# Tensor parallelism

| Field | Value |
|---|---|
| Topic | Tensor parallelism (TP): Megatron column/row splits, all-reduce cost, NCCL, how a 70B model is split |
| Date | 2026-11-25 |
| ULIE status | Seams in v1 (`ParallelConfig`, `Communicator`, sharding rules; AR-10). CPU TP=2 test in Phase 4. Real TP over NCCL in Phase 5 (FR-E09, epic E6.2) |
| Related notes | [distributed-inference](../../domains/distributed-inference.md) (the deeper domain note; this note builds on it), [recommended-stack](../../recommended-stack.md), [architecture](../../../design-history/architecture.md) section 6.3 |

## 1. Plain-English summary

- **TP cuts every big weight matrix into N slices and puts one slice on each GPU.** All N GPUs work on
  the same token at the same time, each doing 1/N of the maths.
- **Why do it:** a model too big for one GPU fits, and each GPU reads only 1/N of the weights per step.
  Decode is limited by memory reads, so per-token latency drops.
- **The cost:** the GPUs must add their partial results together twice per layer (an **all-reduce**).
  That traffic happens on every layer of every step.
- **The Megatron trick:** split the first matrix by **columns** and the second by **rows**. Then the
  middle part (activation, attention per head) needs no talk at all. Only one sum at the end.
- **Attention splits by heads.** Each GPU owns some query heads and their KV heads, and its own part
  of the KV cache. So the KV cache is also divided by N.
- **TP needs a fast link.** On NVLink it is cheap. On plain PCIe (like Kaggle's 2x T4) it works but
  the sums can eat a big part of each step.
- **Nobody writes their own comms library.** Engines use NCCL (NVIDIA) or RCCL (AMD). Some add a
  hand-written "custom all-reduce" for small messages.

**Everyday analogy.** Four accountants must add up one huge ledger. Instead of one person reading
every page, each takes a quarter of the columns and works out a subtotal. At the end of each page
they shout their subtotals across the table and everyone writes down the total. The work per person
is a quarter. But they must stop and shout twice per page. If they sit at one table (NVLink), the
shouting is quick. If they are in different rooms on the phone (PCIe, network), the calls dominate.

## 2. The problem it solves

**Memory.** Llama 3.3 70B has about 70.6 B parameters. In BF16 that is about 141 GB of weights
(from its config: 80 layers, hidden 8192, MLP 28672, 64 query heads, 8 KV heads, vocab 128256;
[config.json](https://huggingface.co/unsloth/Llama-3.3-70B-Instruct/raw/main/config.json), checked
2026-11-24 in the domain note). No single 80 GB GPU holds it. Even Qwen2.5-7B (about 7.6 B
parameters, 15.2 GB in FP16) does not fit on one 16 GB T4 once you add KV cache and workspace.

**Latency.** A decode step must read every weight once. Time per step is roughly
`weight bytes / memory bandwidth`. Split over N GPUs, each reads 1/N, all in parallel.

| Setup (estimate, not measured) | Weight bytes per GPU | Ideal read time per step |
|---|---|---|
| Qwen2.5-7B FP16, 1x T4 (320 GB/s) | 15.2 GB (does not fit) | ~48 ms |
| Qwen2.5-7B FP16, TP=2 on 2x T4 | 7.6 GB | ~24 ms + comms |
| Llama 3.3 70B BF16, TP=8 on H100 (3.35 TB/s) | ~17.6 GB | ~5 ms + comms |

T4 bandwidth 320 GB/s and H100 SXM 3.35 TB/s are NVIDIA spec-sheet figures (checked 2026-11-24 via
the domain note). The latency rows are my arithmetic, **unverified by measurement**.

**Throughput.** TP also frees memory for KV cache, so more sequences fit in a batch. But TP is not
the best tool for pure throughput: if the model fits on one GPU, N separate copies (data parallelism)
avoid all comms. See section 7.

## 3. How it works, step by step

### 3.1 The two building blocks

```
Column-parallel  Y = X A,  A = [A1 | A2]          Row-parallel  Z = Y B,  B = [B1 ; B2]
                                                                 Y = [Y1 | Y2]
  GPU0: Y1 = X A1   (no talk)                       GPU0: P1 = Y1 B1
  GPU1: Y2 = X A2   (no talk)                       GPU1: P2 = Y2 B2
  output stays split: [Y1 | Y2]                     Z = P1 + P2   <-- ALL-REDUCE (sum)
```

- **Column split:** each GPU holds some output columns. Input `X` is the full vector (copied on all
  GPUs). Output is split. No communication.
- **Row split:** each GPU holds some input rows. Input must already be split (exactly what a column
  layer produced). Each GPU gets a *partial sum* of the full output. One all-reduce adds them.

Chaining column then row means one all-reduce per pair. Megatron-LM: "This enables us to perform all
GEMMs in a simple transformer layer using only two all-reduces in the forward path"
([arXiv:1909.08053](https://arxiv.org/abs/1909.08053) section 3, checked 2026-11-24 via the domain note).

### 3.2 One transformer layer under TP

```
            x (full, same on every GPU)
            |
         RMSNorm (replicated, cheap)
            |
   [Q|K|V] column-parallel: GPU r gets heads_q/N query heads, heads_kv/N KV heads
            |
   attention on local heads only, local KV cache        <- no talk
            |
   o_proj row-parallel  -> partial sums
            |
   ALL-REDUCE #1  ---------------------------------------  every GPU now has full output
            |
   + residual, RMSNorm (replicated)
            |
   [gate|up] column-parallel: GPU r gets ffn/N columns of each
            |
   SiLU(gate) * up, local                                <- no talk
            |
   down_proj row-parallel -> partial sums
            |
   ALL-REDUCE #2
            |
   + residual -> next layer
```

Ends of the model:
- **Embedding (vocab-parallel):** each GPU holds `vocab/N` rows. A token outside your range gives
  zeros; an all-reduce gives everyone the real embedding (vLLM `VocabParallelEmbedding`).
- **LM head:** column-parallel over the vocab; then all-gather (or gather to one rank) the logits so
  one rank can sample.
- **Biases** in row-parallel layers are added on one rank only, or they get counted N times
  (vLLM `RowParallelLinear` adds bias on rank 0 only;
  [linear.py](https://github.com/vllm-project/vllm/blob/main/vllm/model_executor/layers/linear.py),
  checked 2026-11-25).

### 3.3 Worked example: Qwen2.5-7B at TP=2

Shape from [config.json](https://huggingface.co/Qwen/Qwen2.5-7B-Instruct/raw/main/config.json)
(checked 2026-11-25): hidden `h = 3584`, MLP `f = 18944`, 28 query heads, 4 KV heads, head dim 128,
28 layers, vocab 152064.

| Weight | Full shape (in x out) | Split | Per GPU at TP=2 |
|---|---|---|---|
| q_proj | 3584 x 3584 | column (by head) | 3584 x 1792 (14 heads) |
| k_proj, v_proj | 3584 x 512 | column (by KV head) | 3584 x 256 (2 KV heads) |
| o_proj | 3584 x 3584 | row | 1792 x 3584 |
| gate_proj, up_proj | 3584 x 18944 | column | 3584 x 9472 |
| down_proj | 18944 x 3584 | row | 9472 x 3584 |
| embed / lm_head | 152064 x 3584 | vocab rows | 76032 x 3584 |
| norms | 3584 | replicated | 3584 |

Parameters per layer: attention ≈ 12.85 M + 3.67 M + 12.85 M ≈ 29.4 M; MLP = 3 x 3584 x 18944
≈ 203.7 M. Layers: 28 x 233 M ≈ 6.53 B. Embed + LM head (untied) ≈ 1.09 B. Total ≈ 7.6 B,
so ≈ 15.2 GB in FP16, ≈ 7.6 GB per GPU at TP=2.

**KV cache per token:** `2 (K,V) x layers x kv_heads x head_dim x bytes`
= 2 x 28 x 4 x 128 x 2 = 57,344 B = 56 KiB. At TP=2 each GPU stores 28 KiB per token.

**Communication per decode step.** One all-reduce moves one hidden vector per token:
`h x bytes = 3584 x 2 = 7 KiB` per token. For a batch of `b` tokens:

```
bytes per all-reduce   S = b * h * dtype_bytes
all-reduces per step     = 2 * L                (+1 for embedding, +1 gather for logits)
ring all-reduce time   T ≈ 2(N-1) * alpha  +  2(N-1)/N * S / B_link
```

`alpha` is per-hop latency, `B_link` is link bandwidth. The `2(N-1)/N` factor is NCCL's "bus
bandwidth" correction for all-reduce ([nccl-tests PERFORMANCE.md](https://github.com/NVIDIA/nccl-tests/blob/master/doc/PERFORMANCE.md),
checked 2026-11-25).

For `b = 32`, `S = 224 KiB`, 56 all-reduces per step. At N=2 each GPU sends about `S` per call.
Assume PCIe Gen3 x16 gives ~10-12 GB/s per direction in practice and ~20-40 µs latency per small
NCCL call (both **unverified assumptions**): about 20 µs data + 30 µs latency ≈ 50 µs per call,
≈ 2.8 ms per step. Against ~24 ms of weight reading, that is ~10 % overhead. On a Kaggle pair
**without P2P**, data bounces through host memory and this could double. Measure it (exercise 3).

### 3.4 How a 70B model is split (Llama 3.3 70B)

| TP | Q heads / GPU | KV heads / GPU | FFN cols / GPU | Weights / GPU (BF16) | KV / token / GPU |
|---|---|---|---|---|---|
| 1 | 64 | 8 | 28672 | ~141 GB (no fit) | 320 KiB |
| 2 | 32 | 4 | 14336 | ~70.6 GB (tight on 80 GB) | 160 KiB |
| 4 | 16 | 2 | 7168 | ~35.3 GB | 80 KiB |
| 8 | 8 | 1 | 3584 | ~17.6 GB | 40 KiB |
| 16 | 4 | 1 (replicated x2) | 1792 | ~8.8 GB + dup KV weights | 40 KiB (no further saving) |

KV per token = 2 x 80 x 8 x 128 x 2 B = 320 KiB. Each all-reduce carries 8192 x 2 = 16 KiB per token;
160 all-reduces per step. The usual production layout is TP=8 inside one 8-GPU NVLink node, or TP=4
with INT8/FP8 weights. Beyond the KV head count (8), KV heads must be **replicated**: vLLM gives each
rank one KV head and sets `num_kv_head_replicas = tp_size / total_num_kv_heads`
([linear.py](https://github.com/vllm-project/vllm/blob/main/vllm/model_executor/layers/linear.py),
checked 2026-11-25). TensorRT-LLM says the same: with GQA/MQA/MLA "the KV-cache is replicated on
every GPU" when heads are fewer than TP ([parallel strategy](https://nvidia.github.io/TensorRT-LLM/features/parallel-strategy.html), checked 2026-11-25).

## 4. Key papers and history

| Year | Paper / system | Idea |
|---|---|---|
| 2018 | Mesh-TensorFlow (Shazeer et al., [arXiv:1811.02084](https://arxiv.org/abs/1811.02084)) | General "split any tensor dimension over a mesh" (not re-read today, **unverified detail**) |
| 2019 | Megatron-LM (Shoeybi et al., [arXiv:1909.08053](https://arxiv.org/abs/1909.08053)) | Column-then-row split; 2 all-reduces per layer forward; 8.3 B GPT-2 on 512 GPUs at 76 % scaling efficiency (checked 2026-11-25) |
| 2021 | Megatron 3D parallelism (Narayanan et al., [arXiv:2104.04473](https://arxiv.org/abs/2104.04473)) | TP inside a node, PP across nodes, DP on top (**unverified detail**, not re-read) |
| 2022 | Sequence parallelism (Korthikanti et al., [arXiv:2205.05198](https://arxiv.org/abs/2205.05198)) | Works "in conjunction with tensor parallelism"; splits norm/dropout regions along the sequence, turning all-reduce into reduce-scatter + all-gather (the second half is from memory, **unverified**; abstract checked 2026-11-25) |
| 2022 | Efficiently Scaling Transformer Inference (Pope et al., [arXiv:2211.05102](https://arxiv.org/abs/2211.05102)) | Analytical model to pick multi-dimensional partitioning for inference; PaLM 540B at 29 ms/token (int8 weights) on TPU v4 (checked 2026-11-25) |
| 2024 | TensorRT-LLM MultiShot ([NVIDIA blog](https://developer.nvidia.com/blog/3x-faster-allreduce-with-nvswitch-and-tensorrt-llm-multishot), 1 Nov 2024) | NVSwitch multicast all-reduce in 2 steps instead of ring's 2N-2; "nearly 3x faster than Ring AllReduce" (checked 2026-11-25) |
| 2025 | TokenWeave ([arXiv:2505.11329](https://arxiv.org/abs/2505.11329)) | Overlap compute with comm; fused AllReduce+RMSNorm kernel (from search summary, **unverified**) |
| 2026 | Topcu et al. ([arXiv:2603.05692](https://arxiv.org/abs/2603.05692)); Mirzaei & Mitra ([arXiv:2610.05305](https://arxiv.org/abs/2610.05305)) | TP helps latency, PP helps throughput; mixing degrees trades one for the other (abstracts, checked 2026-11-25) |

## 5. How engines implement it

| Engine | How you turn it on | Layers / comms | Notes |
|---|---|---|---|
| vLLM | `vllm serve M --tensor-parallel-size N` | `ColumnParallelLinear`, `MergedColumnParallelLinear`, `QKVParallelLinear`, `RowParallelLinear` in [linear.py](https://github.com/vllm-project/vllm/blob/main/vllm/model_executor/layers/linear.py); `VocabParallelEmbedding` in [vocab_parallel_embedding.py](https://github.com/vllm-project/vllm/blob/main/vllm/model_executor/layers/vocab_parallel_embedding.py); NCCL + [custom all-reduce](https://github.com/vllm-project/vllm/blob/main/vllm/distributed/device_communicators/custom_all_reduce.py) | One worker process per GPU (`mp` default on one node, Ray for multi-node). Custom all-reduce only for world sizes 2, 4, 6, 8, 16 and messages under 8 MiB; needs P2P; on PCIe only for 2 GPUs (checked 2026-11-25) |
| SGLang | `--tp-size N` | Same class family in [layers/linear.py](https://github.com/sgl-project/sglang/blob/main/python/sglang/srt/layers/linear.py) plus its own [custom_all_reduce.py](https://github.com/sgl-project/sglang/blob/main/python/sglang/srt/distributed/device_communicators/custom_all_reduce.py) | `--attn-dp-size`: data-parallel attention groups inside the TP group while the FFN stays TP; `--enable-quant-communications` (INT8 TP comms, NPU only) ([server args](https://docs.sglang.io/advanced_features/server_arguments.html), checked 2026-11-25) |
| TensorRT-LLM | YAML `tensor_parallel_size: N` (+ `enable_attention_dp`) | Own all-reduce kernels; `allreduce_strategy` = AUTO (default), NCCL, UB, MINLATENCY, ONESHOT, TWOSHOT, LOWPRECISION, MNNVL ([low-precision doc](https://nvidia.github.io/TensorRT-LLM/latest/legacy/advanced/lowprecision-pcie-allreduce.html), checked 2026-11-25) | LOWPRECISION sends FP8 over PCIe for 8-GPU, 2-NUMA boxes; fused allreduce+residual+RMSNorm op exists ([PR 9145](https://github.com/NVIDIA/TensorRT-LLM/pull/9145), from search, **unverified**) |
| llama.cpp | `-sm row` or `-sm tensor`; `-ts 3,1` for uneven shares | `--split-mode {none, layer, row, tensor}`; "layer (default): split layers and KV across GPUs (pipelined)"; "row: split weight across GPUs by rows"; "tensor: split weights and KV across GPUs (parallelized, EXPERIMENTAL)" ([arg.cpp](https://github.com/ggml-org/llama.cpp/blob/master/common/arg.cpp), checked 2026-11-25) | Default is really pipeline-style layer split. One process drives all GPUs. Uneven splits allowed |
| LMDeploy (TurboMind) | `--tp N` | Comms in [src/turbomind/comm](https://github.com/InternLM/lmdeploy/tree/main/src/turbomind/comm): `nccl/`, `cuda_ipc/` (custom), `gloo/`, `thread_comm.cc` (checked 2026-11-25) | TP needs KV heads divisible by TP; newer PR derives TP/CP/EP/DP layout from constraints ([PR 4769](https://github.com/InternLM/lmdeploy/pull/4769), from search, **unverified**) |
| Hugging Face TGI / transformers | `--num-shard N` / `tp_plan="auto"` | Megatron-style sharding | Not re-checked today (**unverified**) |

**Differences that matter for ULIE:**
- **Process model.** vLLM/SGLang: one process per GPU plus a driver. llama.cpp: one process, many
  GPUs. LMDeploy: threads with a `thread_comm` (close to ULIE's planned `ThreadCommunicator`).
- **Comms layering.** Everyone uses NCCL as the base and a custom IPC all-reduce for small decode
  messages, chosen by size and topology. NCCL first, custom second, is the proven order.
- **Attention DP.** For MoE and MLA models, TRT-LLM and SGLang replicate attention and split only the
  FFN, because TP on few KV heads wastes KV memory.

## 6. Hardware and model requirements / limits

| Requirement | Why | Rule |
|---|---|---|
| Head counts divisible by N | Each GPU must own whole heads | `n_heads % N == 0`; if `N > n_kv_heads`, replicate KV heads (`N % n_kv_heads == 0`) |
| FFN width divisible by N | Even column split | Qwen2.5-7B 18944 / 2 = 9472 OK; check quantization group size too (e.g. 128-wide AWQ groups must not straddle ranks) |
| Fast link | 2L all-reduces per step | NVLink/NVSwitch best; PCIe OK for N=2; across nodes needs InfiniBand/RoCE. vLLM: GPUs without NVLink (e.g. L40S) should use PP ([vLLM docs](https://docs.vllm.ai/en/latest/serving/parallelism_scaling.html), checked 2026-11-25) |
| Same GPU model | Lock-step; slowest GPU sets the pace | Mixed GPUs work only with uneven splits (llama.cpp `-ts`) |
| Linux | NCCL has no native Windows x86 build | Multi-GPU Linux-only (domain note) |
| Shared memory in Docker | NCCL and custom all-reduce use `/dev/shm` / IPC | `--ipc=host` or large `--shm-size` |
| N usually ≤ GPUs in one node | Cross-node all-reduce is slow | TP inside node, PP across nodes (vLLM guidance) |

Kaggle "T4 x2": two T4s on PCIe Gen3, no NVLink; whether P2P works between them is **unverified**.
Without P2P, NCCL stages through host memory, which is fine for correctness, poor for speed numbers.

## 7. Measured gains, and when TP does not help

| Result | Conditions | Source |
|---|---|---|
| 76 % scaling efficiency, 15.1 PFLOPs | Training, 8.3 B model, 512 V100s (TP x DP) | [Megatron-LM](https://arxiv.org/abs/1909.08053) (checked 2026-11-25) |
| NVSwitch vs point-to-point: 1.0x at batch 1, up to 1.5x at batch 32 (112 vs 168 tok/s/GPU) | Llama 3.1 70B, 2x H200, TP=2, 8K in / 256 out; **modelled** from internal measurements | [NVIDIA blog, 12 Aug 2024](https://developer.nvidia.com/blog/nvidia-nvlink-and-nvidia-nvswitch-supercharge-large-language-model-inference) (checked 2026-11-25) |
| "Up to 20 GB of TP synchronization data" per GPU for one query | Same setup | same |
| All-reduce latency up to ~3x lower than ring | MultiShot on NVSwitch, mostly small messages | [NVIDIA blog](https://developer.nvidia.com/blog/3x-faster-allreduce-with-nvswitch-and-tensorrt-llm-multishot) (checked 2026-11-25) |
| Comms > 50 % of time at 32 GPUs; better all-reduce cut decode time per token up to 15 % (70B, 16 GPUs) and 38.8 % (405B, 64 GPUs) | Multi-node A100 (4 per node, Slingshot-11), decode message 256 KiB | [UMD PSSG blog](https://pssg.cs.umd.edu/blog/2025/beyond-nccl/) (checked 2026-11-25) |
| PaLM 540B at 29 ms/token | TPU v4, int8 weights, careful partitioning | [Pope et al.](https://arxiv.org/abs/2211.05102) (checked 2026-11-25) |

**When TP does NOT help:**
- **The model already fits on one GPU and you want throughput.** N independent copies (DP) have zero
  comms. TP's per-GPU throughput is lower; it only buys latency.
- **No fast link.** On PCIe at N ≥ 4, or across nodes on TCP, all-reduce time can exceed the compute
  saved. vLLM recommends PP for such cases.
- **Tiny models.** A 1.5 B model at TP=2 has small matmuls; per-call latency (tens of µs x 56 calls)
  is a large share of a ~5 ms step.
- **N above the KV head count.** KV must be replicated, so memory savings stop.
- **Large-batch prefill on slow links.** Prefill all-reduces are large (the UMD post quotes 620 MiB),
  so they are bandwidth-bound. Topcu et al. and Mirzaei & Mitra both find PP better for throughput
  and prefill-heavy work.

## 8. Pitfalls and common bugs

1. **Wrong slice of fused weights.** `gate_up` or `qkv` stored fused in the checkpoint: you must
   slice each part separately, not the fused tensor in half. Classic silent-garbage bug.
2. **Bias added N times** in row-parallel layers. Add on rank 0 only.
3. **GQA head mapping.** Rank r's query heads must sit with the KV heads they attend to. Slicing Q
   and KV independently is only correct when `n_heads/N` is a multiple of the group size.
4. **RoPE / head order permutation.** Some checkpoints (Meta original vs HF) permute Q/K rows for
   RoPE. Slice after you have the right layout.
5. **Quantized weights.** Group scales (AWQ/GPTQ groups of 128) must split on group boundaries;
   row-parallel splits cut the input dim, where groups live.
6. **Divergent sampling.** If each rank samples on its own, RNG drift makes ranks pick different
   tokens and the KV caches go out of sync. Sample on one rank and broadcast, or seed identically.
7. **Scheduler state drift.** All ranks must run the same `StepPlan` with identical block tables.
8. **NCCL hangs instead of crashing.** One rank dies, the others wait forever inside the all-reduce.
   Use non-blocking communicators plus timeouts, and `ncclCommAbort` on all ranks
   ([NCCL communicators doc](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/usage/communicators.html),
   checked 2026-11-24 via the domain note).
9. **Mismatched call order.** Every rank must issue collectives in the same order. A rank that skips
   one (e.g. an early-exit branch) deadlocks the group.
10. **FP16 non-determinism.** Ring order changes the sum order, so TP=2 output differs from TP=1 in the
    last bits. Compare with a tolerance and on greedy token match over short runs, not bit-exact.
11. **Docker `/dev/shm` too small** gives cryptic NCCL errors. Run with `--ipc=host`.
12. **CUDA graphs + NCCL.** Capturing collectives needs care (graph-safe buffers). Add CUDA graphs
    after TP works eagerly.

## 9. How ULIE should do it

**Fit with decisions.** TP is post-v1 ([recommended-stack](../../recommended-stack.md) "defer
(post-v1)"; [architecture](../../../design-history/architecture.md) section 4 says Phase 5). NCCL/RCCL are reused,
never written (D7/D10 pattern: library first, own kernel compared later; [ADR-0004](../../../adr/0004-kernel-strategy-split-hybrid.md)).
RCCL keeps the same code under HIP (D12, [ADR-0007](../../../adr/0007-gpu-backend-order-cuda-first-hip-portable.md)).
Linux only for multi-GPU (D13, [ADR-0008](../../../adr/0008-platform-support-tiers.md)).
One-process-per-GPU fits the staged process model (D17, [ADR-0012](../../../adr/0012-staged-process-model.md)).
`--tensor-parallel-size` key in flags/env/YAML (D18, [ADR-0013](../../../adr/0013-configuration-flags-env-yaml.md)).
Benchmark against vLLM at the same TP (D20).

**Design sketch** (types already in architecture section 6.3):

```
           Scheduler (engine thread, rank 0)
                 | StepPlan (ids, positions, block tables; no pointers)
                 v
        MultiWorkerExecutor  -- broadcast plan -->  worker r = 0..N-1 (one per GPU)
                                                      |
            Model built with ParallelContext{rank r, world N}
              Linear kinds: Replicated | Column | Row | VocabParallel
              Row/Vocab layers call comm.all_reduce(); LM head all_gather -> rank 0 samples
                                                      |
            Communicator: Null (N=1) | Thread (CPU tests) | Nccl | Rccl
```

1. **Phase 2 (v1 seams, AR-10, NFR-SC03):** `ParallelConfig` validates `tp` against heads
   (`n_heads % tp == 0`, KV replicate rule). Registry gives each weight a sharding rule
   (`column`, `row`, `replicated`, `vocab`, plus fused-part offsets for `qkv` and `gate_up`).
   `WeightSource::load(rank, world)` reads only its slice from safetensors. Layers size themselves
   from local heads. KV pool sized from local KV heads ([ADR-0016](../../../adr/0016-paged-kv-cache-and-prefix-index.md)).
   `StepPlan`/`Executor` split ([ADR-0017](../../../adr/0017-token-budget-step-scheduler.md)).
   Tests run with all-ones config.
2. **Phase 4 (milestone row 8, epic E4.8, NFR-SC04):** `ThreadCommunicator` (two CPU threads,
   shared buffer, barrier) runs Qwen2.5-1.5B or Qwen3-0.6B at TP=2 and must match TP=1 within
   tolerance and on greedy tokens. Free, runs on the owner's 6-core laptop. LMDeploy's
   `thread_comm.cc` is a useful reference.
3. **Phase 5 (FR-E09, epic E6.2, NFR-SC05):** `NcclCommunicator` (non-blocking init, timeouts,
   abort on any fatal error per S7 in the domain note). TP=2 on Kaggle 2x T4 with Qwen2.5-7B FP16,
   then TP=4 on a rented PCIe/NVLink box; optional 70B INT4/FP8 demo. Record all-reduce share of
   step time in metrics labelled by rank ([ADR-0019](../../../adr/0019-observability-metrics-and-profiling-markers.md)).
4. **Later (Could):** own one-shot/two-shot custom all-reduce over CUDA IPC for messages < 8 MiB,
   benchmarked against NCCL (the vLLM/SGLang/LMDeploy pattern). Then fused all-reduce + residual +
   RMSNorm. Sequence parallelism and attention-DP only when MoE/MLA models land.

## 10. Hands-on exercises

**E1. TP on paper, in NumPy (CPU, 10 min).** Prove column-then-row equals the full MLP.

```python
import numpy as np
h, f, N = 1536, 8960, 2                       # Qwen2.5-1.5B sizes
x = np.random.randn(4, h).astype(np.float32)
G, U, D = (np.random.randn(h, f), np.random.randn(h, f), np.random.randn(f, h))
silu = lambda z: z / (1 + np.exp(-z))
full = (silu(x @ G) * (x @ U)) @ D
parts = []
for r in range(N):                            # each "GPU"
    s = slice(r * f // N, (r + 1) * f // N)
    parts.append((silu(x @ G[:, s]) * (x @ U[:, s])) @ D[s, :])   # partial sum
print(np.abs(sum(parts) - full).max())        # the "all-reduce" is sum(parts)
```
Then split `D` by columns instead and see that you would need an all-gather *and* another op.

**E2. Two-process TP with real collectives (CPU, gloo).** Install `torch` (CPU) and `transformers`.
Load one layer of `Qwen/Qwen2.5-0.5B-Instruct` (14 heads, 2 KV heads; check its config), slice
`q/k/v/o/gate/up/down` per rank as in section 3.3, and run with
`torchrun --nproc_per_node=2 tp_layer.py`, using `dist.init_process_group("gloo")` and
`dist.all_reduce(t)` after `o_proj` and `down_proj`. Compare to the unsliced layer
(`torch.allclose(..., atol=1e-4)`). Then try 4 ranks and handle KV replication.

**E3. Measure all-reduce on Kaggle 2x T4.** In a "GPU T4 x2" notebook:
```bash
nvidia-smi topo -m                       # PHB/PIX/NODE/SYS shows the link; check P2P
python -c "import torch;print(torch.cuda.can_device_access_peer(0,1))"
```
Then a `torchrun --nproc_per_node=2` script with backend `nccl` that times `dist.all_reduce` on FP16
tensors of 7 KiB x {1, 8, 32, 128, 512} tokens (100 warm-up, 1000 timed, `torch.cuda.synchronize()`).
Compute bus bandwidth `S/t x 2(N-1)/N`. Plot latency vs size: find where latency stops being flat.
Optional: build [nccl-tests](https://github.com/NVIDIA/nccl-tests) and run
`./build/all_reduce_perf -b 8 -e 256M -f 2 -g 2` (needs `NCCL_HOME` pointing at an NCCL install;
**unverified** on Kaggle images).

**E4. Layer split vs row split in llama.cpp (Kaggle 2x T4).** Build llama.cpp with
`cmake -B build -DGGML_CUDA=ON && cmake --build build -j`. Download a Qwen2.5-7B-Instruct Q4_K_M GGUF.
Run `./build/bin/llama-bench -m model.gguf -sm layer,row -ngl 99 -p 512 -n 128` and compare prompt
and generation tokens/s. Expect row split to help decode little or even hurt on PCIe. Try
`-sm tensor` (experimental) if your build has it.

**E5. Engine-level TP (Kaggle 2x T4, optional).** `vllm serve Qwen/Qwen2.5-7B-Instruct --dtype half
--tensor-parallel-size 2 --max-model-len 4096`, then `vllm bench serve` against it. Whether current
vLLM wheels still support T4 (sm75) is **unverified**; if not, use an older pinned release. Log
`NCCL_DEBUG=INFO` output and find which transport (P2P or SHM) NCCL chose.

## 11. Quiz

1. Why is the first MLP matrix split by columns and the second by rows, not the other way round?
2. How many all-reduces does one Llama-style layer need per forward pass under Megatron TP, and where?
3. Qwen2.5-7B, TP=2, batch 64 decode tokens, FP16: how many bytes in each all-reduce, and how many
   all-reduces per step (ignore embedding/LM head)?
4. Llama 3.3 70B has 8 KV heads. What happens at TP=16, and why is it wasteful?
5. You have 2 models: 1.5 B on 2x L40S (no NVLink). TP=2 or two copies? Why?
6. TP=2 output differs from TP=1 in the 4th decimal. Bug or not? How should the test be written?

<details>
<summary>Answers</summary>

1. Column split leaves each GPU with complete values for its own output columns, so the non-linear
   activation (SiLU, element-wise) can run locally. The row split of the next matrix then consumes
   exactly those local columns and produces partial sums, needing one all-reduce. Splitting the first
   by rows would need a sum *before* the non-linearity, i.e. an extra all-reduce.
2. Two: one after attention's `o_proj` (row-parallel) and one after the MLP's `down_proj`
   (row-parallel).
3. `64 x 3584 x 2 B = 458,752 B` (448 KiB) per all-reduce; `2 x 28 = 56` all-reduces per step.
4. Each rank needs its own KV head, so pairs of ranks hold copies of the same KV head
   (`num_kv_head_replicas = 2`). KV weights and KV cache stop shrinking; you pay comms for no memory win.
5. Two copies (data parallelism). The model fits on one GPU, there is no NVLink, and copies have no
   per-layer comms. vLLM's docs say to prefer PP or no split on GPUs without NVLink.
6. Usually not a bug: the all-reduce changes summation order in FP16/BF16. Test with a tolerance on
   logits (e.g. max abs diff on a few layers) and on greedy token match for short outputs; a large
   jump or garbage text is the real bug (often a wrong fused-weight slice).
</details>

## 12. Sources

All checked 2026-11-25 unless marked otherwise.

- Shoeybi et al., *Megatron-LM*, [arXiv:1909.08053](https://arxiv.org/abs/1909.08053)
- Korthikanti et al., *Reducing Activation Recomputation in Large Transformer Models*, [arXiv:2205.05198](https://arxiv.org/abs/2205.05198) (abstract only)
- Pope et al., *Efficiently Scaling Transformer Inference*, [arXiv:2211.05102](https://arxiv.org/abs/2211.05102)
- Topcu et al., [arXiv:2603.05692](https://arxiv.org/abs/2603.05692); Mirzaei & Mitra, [arXiv:2610.05305](https://arxiv.org/abs/2610.05305) (abstracts only)
- Mesh-TensorFlow [arXiv:1811.02084](https://arxiv.org/abs/1811.02084), Narayanan et al. [arXiv:2104.04473](https://arxiv.org/abs/2104.04473), TokenWeave [arXiv:2505.11329](https://arxiv.org/abs/2505.11329) (not opened; **unverified**)
- NCCL tests, [PERFORMANCE.md](https://github.com/NVIDIA/nccl-tests/blob/master/doc/PERFORMANCE.md); NCCL [communicators doc](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/usage/communicators.html) (checked 2026-11-24)
- vLLM [linear.py](https://github.com/vllm-project/vllm/blob/main/vllm/model_executor/layers/linear.py), [vocab_parallel_embedding.py](https://github.com/vllm-project/vllm/blob/main/vllm/model_executor/layers/vocab_parallel_embedding.py), [custom_all_reduce.py](https://github.com/vllm-project/vllm/blob/main/vllm/distributed/device_communicators/custom_all_reduce.py), [parallelism docs](https://docs.vllm.ai/en/latest/serving/parallelism_scaling.html)
- SGLang [server arguments](https://docs.sglang.io/advanced_features/server_arguments.html), [linear.py](https://github.com/sgl-project/sglang/blob/main/python/sglang/srt/layers/linear.py), [custom_all_reduce.py](https://github.com/sgl-project/sglang/blob/main/python/sglang/srt/distributed/device_communicators/custom_all_reduce.py)
- TensorRT-LLM [parallel strategy](https://nvidia.github.io/TensorRT-LLM/features/parallel-strategy.html), [low-precision PCIe all-reduce](https://nvidia.github.io/TensorRT-LLM/latest/legacy/advanced/lowprecision-pcie-allreduce.html), [PR 9145](https://github.com/NVIDIA/TensorRT-LLM/pull/9145) (search only)
- llama.cpp [common/arg.cpp](https://github.com/ggml-org/llama.cpp/blob/master/common/arg.cpp)
- LMDeploy [src/turbomind/comm](https://github.com/InternLM/lmdeploy/tree/main/src/turbomind/comm), [PR 4769](https://github.com/InternLM/lmdeploy/pull/4769) (search only)
- NVIDIA blogs: [NVLink/NVSwitch for LLM inference](https://developer.nvidia.com/blog/nvidia-nvlink-and-nvidia-nvswitch-supercharge-large-language-model-inference), [MultiShot all-reduce](https://developer.nvidia.com/blog/3x-faster-allreduce-with-nvswitch-and-tensorrt-llm-multishot)
- UMD PSSG, [Beyond NCCL](https://pssg.cs.umd.edu/blog/2025/beyond-nccl/)
- Model configs: [Qwen2.5-7B-Instruct](https://huggingface.co/Qwen/Qwen2.5-7B-Instruct/raw/main/config.json), [Qwen2.5-1.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct/raw/main/config.json), [Llama 3.3 70B](https://huggingface.co/unsloth/Llama-3.3-70B-Instruct/raw/main/config.json) (checked 2026-11-24)
- ULIE: [distributed-inference](../../domains/distributed-inference.md), [recommended-stack](../../recommended-stack.md), [architecture](../../../design-history/architecture.md), [decisions](../../../decisions.md), [plan/milestones](../../../design-history/milestones.md), [PRD functional requirements](../../../prd/functional-requirements.md)
