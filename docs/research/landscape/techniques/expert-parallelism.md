# Expert parallelism (EP) for Mixture-of-Experts models

| Field | Value |
|---|---|
| Topic | Expert parallelism: all-to-all dispatch/combine, DeepEP, load balancing, EPLB, wide-EP |
| Written | 2026-11-25 |
| For | ULIE (repo `tinyserve`), owner learning inference engineering |
| Related ULIE docs | [decisions.md](../../../decisions.md) D14, D12, D20; [architecture.md](../../../design-history/architecture.md) (MoE expert compute, `ParallelConfig`, `Communicator`, AR-10); [recommended-stack.md](../../recommended-stack.md); [distributed-inference](../../domains/distributed-inference.md); [model-architectures](../../domains/model-architectures.md) |
| Verdict for ULIE | Support MoE on one GPU first (v1 Should). EP is a **post-v1 learning milestone** (Phase 5), tested on CPU threads and Kaggle 2x T4. No DeepEP: it needs Hopper + NVLink + RDMA. |

Links say "(checked 2026-11-25)" when they were opened for this note. Anything marked
**unverified** was not opened today (often an arXiv ID from memory).

---

## 1. Plain-English summary

- A **Mixture-of-Experts (MoE)** layer replaces one big MLP with many small MLPs ("experts").
  A tiny **router** picks a few experts (top-k) for each token. Only those run.
- So a model can have a huge number of weights (memory) but use few per token (compute).
  Qwen3-30B-A3B has ~30B weights but ~3B are active per token.
- **Expert parallelism (EP)** puts different experts on different GPUs. GPU 0 holds experts
  0-31, GPU 1 holds 32-63, and so on. No GPU needs all the expert weights.
- Each MoE layer then needs two network steps: **dispatch** (send each token to the GPUs that
  own its chosen experts) and **combine** (send the results back and add them up). Both are
  **all-to-all** collectives: every GPU sends a different amount to every other GPU.
- **DeepEP** (DeepSeek) is the best-known library of fast dispatch/combine GPU kernels. It has a
  "normal" (high-throughput, prefill) mode and a "low-latency" (decode, CUDA-graph-safe) mode.
- **Load balance** is the main headache. Some experts are "hot". The GPU holding them is
  slowest, and every GPU waits for it. **EPLB** copies hot experts ("redundant experts") and
  re-places them so every GPU gets similar work.
- **Wide-EP** means very large EP groups (EP32 to EP144 and more) across many nodes or a whole
  NVL72 rack, usually with attention run as data parallel (DP attention).
- EP matters for **big** MoE (DeepSeek-V3/R1, Kimi K2, Qwen3-235B). Small MoE fits on one GPU or
  works fine with plain tensor parallelism (TP). That is ULIE's case.

**Everyday analogy.** A hospital with 128 specialist doctors spread over 4 buildings. At the
front desk (router), each patient gets a list of 8 specialists. Porters (dispatch) carry
patients to the right buildings. Each specialist writes a short report; the porters bring the
reports back (combine) and the front desk merges them. If every patient needs the cardiologist
in building 2, building 2 has a queue and the other buildings sit idle. The hospital manager
(EPLB) hires a second cardiologist for building 3 and moves doctors around every few days.

---

## 2. The problem it solves

### 2.1 Memory: the experts do not fit

| Model | Experts x top-k | Expert weights | Bytes | Fits on |
|---|---|---|---|---|
| OLMoE-1B-7B | 64 x 8, 16 layers | 3 x 2048 x 1024 x 64 x 16 = 6.4B params | 12.9 GB BF16 | One 16 GB GPU, barely |
| Qwen3-30B-A3B | 128 x 8, 48 layers | 3 x 2048 x 768 x 128 x 48 = 29.0B params | 58 GB BF16 | One 80 GB GPU, or 4 x 16 GB with EP/TP |
| DeepSeek-V3/R1 | 256 x 8 (+1 shared), 58 MoE layers | 3 x 7168 x 2048 x 256 x 58 = 654B params | ~654 GB FP8 | Does not fit one 8 x H100 node with room for KV cache |

Configs: Qwen3-30B-A3B `hidden_size 2048, moe_intermediate_size 768, num_experts 128,
num_experts_per_tok 8, num_hidden_layers 48`
([config.json](https://huggingface.co/Qwen/Qwen3-30B-A3B/raw/main/config.json), checked 2026-11-25);
OLMoE `hidden 2048, intermediate 1024, 64 experts, top-8, 16 layers`
([config.json](https://huggingface.co/allenai/OLMoE-1B-7B-0924/raw/main/config.json), checked 2026-11-25).
DeepSeek-V3 dims are from [model-architectures](../../domains/model-architectures.md) and the
V3 report (**unverified** today).

### 2.2 Throughput: TP splits experts into tiny matrices

With TP=8, every expert of Qwen3-30B-A3B is cut into 8 slices of width 768 / 8 = 96. A GEMM
with N=96 runs far below peak on a GPU. With EP=8 each GPU keeps 16 **whole** experts, and the
tokens of a whole batch are gathered per expert, so each expert GEMM has more rows (M) and full
width. That is why SGLang measured **up to 5x output throughput** for DeepSeek-V3 with large-scale
EP versus a TP16 baseline on the same 96 H100s
([LMSYS blog](https://lmsys.org/blog/2025-05-05-large-scale-ep/), checked 2026-11-25).

### 2.3 Latency: the cost of EP

Every MoE layer adds two all-to-alls. DeepEP's own low-latency numbers (H800, 400 Gb/s IB, 128
tokens, hidden 7168, top-8, FP8 dispatch) are **77 us dispatch + 114 us combine at EP8** and
**194 us + 360 us at EP256**, per layer
([DeepEP v1 README mirror](https://github.com/Wohox/DeepEP), checked 2026-11-25). Over 58 MoE
layers that is 11-32 ms per decode step unless it is hidden behind compute. Hence the overlap
tricks in section 3.6.

---

## 3. How it works, step by step

### 3.1 The MoE layer on one GPU

For a token vector `x` (size `d`), with `E` experts and top-`k` routing:

```
logits = x · W_g                     W_g is d x E   (Qwen3-30B-A3B: 2048 x 128)
p      = softmax(logits)             E probabilities
S      = topk_indices(p, k)          k expert ids     (k = 8)
w_i    = p_i / sum_{j in S} p_j      renormalise if norm_topk_prob = true (Qwen3: true)
y      = sum_{i in S} w_i · Expert_i(x)
Expert_i(x) = W_down,i · ( SiLU(W_gate,i · x) * (W_up,i · x) )
```

DeepSeek-V3 differs: sigmoid scores, a per-expert **bias** added only for selection (the
"auxiliary-loss-free" balancing trick), group-limited top-k, plus one shared expert that every
token uses ([model-architectures](../../domains/model-architectures.md)).

### 3.2 The same layer with EP

```
            EP group of 4 GPUs, each owns E/4 = 32 experts (Qwen3-30B-A3B)

  GPU0 tokens     GPU1 tokens     GPU2 tokens     GPU3 tokens
      |               |               |               |
  [router+topk]   [router+topk]   [router+topk]   [router+topk]     (local, no comms)
      |               |               |               |
  [ permute: sort token copies by destination GPU, count per GPU ]
      \______________ ALL-TO-ALL  "dispatch" ________________/        (comms #1)
      |               |               |               |
  experts 0-31   experts 32-63   experts 64-95   experts 96-127
  grouped GEMM   grouped GEMM    grouped GEMM    grouped GEMM        (compute)
      \______________ ALL-TO-ALL  "combine"  ________________/        (comms #2)
      |               |               |               |
  [ unpermute + weighted sum  y = sum w_i * out_i ]                   (local)
```

Steps:
1. **Route.** Each GPU computes `topk` for its own tokens.
2. **Count.** Build `send_counts[r]` = number of token copies going to rank `r`. Exchange the
   counts first (a small all-to-all) so each rank knows how much it will receive. This is the
   **all-to-all-v** pattern (variable sizes).
3. **Permute.** Reorder token copies so all copies for rank 0 are first, then rank 1, ...
4. **Dispatch.** All-to-all-v of the hidden vectors (often FP8 + scales to halve bytes).
5. **Expert compute.** Each rank groups received tokens by local expert and runs a **grouped
   GEMM** (one launch, many small GEMMs).
6. **Combine.** All-to-all-v back to the source rank (BF16 in DeepEP).
7. **Unpermute + weighted sum** with the router weights `w_i`.

Deduplication: if a token picks 3 experts on the same rank, smart kernels (DeepEP) send the
token **once** to that rank and fan it out there.

### 3.3 Worked example: Qwen3-30B-A3B, EP=4, one decode step

Llama-3.1-8B and Qwen2.5-1.5B are **dense** (no experts), so EP does not apply to them. The
example uses Qwen3-30B-A3B, the MoE layout ULIE's model research names as the most downloaded.

| Quantity | Formula | Value |
|---|---|---|
| Params per expert | 3 x d x d_ff = 3 x 2048 x 768 | 4.72 M |
| Expert params per layer | x 128 | 604 M |
| All expert params | x 48 layers | 29.0 B = 58 GB BF16 |
| Per GPU at EP=4 | 58 / 4 | 14.5 GB (+ attention, embeddings replicated or TP-split) |
| Expert FLOPs per token per layer | 2 x 3 x 2048 x 768 x 8 | 75.5 MFLOP |
| Bytes per token copy (BF16) | 2048 x 2 | 4 KiB |
| P(a given rank gets none of a token's 8 experts) | C(96,8) / C(128,8) | 0.093 |
| Expected ranks hit per token | 4 x (1 - 0.093) | 3.63 |
| Expected **remote** ranks per token | 3 x (1 - 0.093) | 2.72 |
| Dispatch bytes per rank, 256 tokens | 256 x 2.72 x 4 KiB | 2.85 MB |
| Dispatch + combine, all 48 layers | 2 x 2.85 MB x 48 | 274 MB per step |
| Time on PCIe-only 2-4 x T4 (~10 GB/s usable, **assumed**) | 274 MB / 10 GB/s | ~27 ms per step |
| Time on NVLink H100 (~150 GB/s measured by DeepEP on H800) | 274 MB / 150 GB/s | ~1.8 ms per step |

Lesson: on PCIe GPUs like the T4, EP communication alone can cost more than the whole decode
step of a 3B-active model. EP pays off with NVLink/NVSwitch or RDMA, big batches and big models.

### 3.4 Load imbalance, in one formula

All ranks wait at the combine, so the layer time is set by the busiest rank:

```
T_moe  ≈ max_r ( tokens_r ) x t_token  +  T_dispatch + T_combine
imbalance ratio = (max_r tokens_r - mean_r tokens_r) / mean_r tokens_r
```

TensorRT-LLM measured DeepSeek-R1 on 32 GB200 GPUs (EP32): without EPLB the hottest rank got
about **1.56x the mean** (ratio 0.564), per-expert-slot ratio 10.9; with EPLB the per-rank ratio
fell to **0.109** ([TRT-LLM blog 4](https://nvidia.github.io/TensorRT-LLM/latest/blogs/tech_blog/blog04_Scaling_Expert_Parallelism_in_TensorRT-LLM.html), checked 2026-11-25).
A ratio of 0.56 means MoE compute takes ~1.56x as long as a perfect split.

### 3.5 EPLB: redundant experts and placement

[EPLB](https://github.com/deepseek-ai/EPLB) (checked 2026-11-25) takes a per-layer table of
estimated expert loads (for example a moving average of router counts) and returns a plan:

```
phy2log, log2phy, logcnt = eplb.rebalance_experts(weight, num_replicas, num_groups, num_nodes, num_gpus)
  weight        [layers, E]          load per logical expert
  num_replicas  E + redundant         physical slots (must divide by num_gpus)
  phy2log       [layers, slots]      which logical expert sits in each physical slot
  log2phy       [layers, E, max_rep] where the copies of each logical expert are
  logcnt        [layers, E]          how many copies each expert has
```

Algorithm, in plain words: (1) give extra copies to the experts with the highest load per
copy, (2) bin-pack the copies onto GPUs so each GPU's total load is as even as possible.
**Hierarchical** policy (nodes divide expert groups): pack groups onto nodes first, then
replicate inside a node; suits prefill with smaller EP. **Global** policy: replicate across
everything; suits decode with large EP. At run time the router picks one copy per chosen expert
(e.g. by token index modulo `logcnt`).

Online EPLB (TensorRT-LLM): weights are written **in place into fixed slots** layer by layer, so
captured CUDA graphs stay valid; a routing table `ExpertId -> SlotId` is swapped; statistics are
collected on GPU and the plan computed on CPU. A stop-the-world update was estimated at 0.5-1 s
of stall and rejected (same TRT-LLM blog).

### 3.6 Hiding the communication

- **Two-batch overlap (TBO / DBO):** split the batch into two micro-batches; while one does its
  all-to-all, the other computes. SGLang: +27-35% prefill throughput, +25.5% decode at 256
  tokens per GPU, but **-27% at 32 tokens per GPU** (LMSYS blog, checked 2026-11-25).
- **DP attention:** attention runs data-parallel (each GPU its own requests and KV), only MoE
  layers are EP. Avoids replicating KV cache across TP ranks.
- **Prefill/decode split:** prefill uses DeepEP normal mode (high bandwidth, dynamic shapes);
  decode uses low-latency mode (fixed buffers, CUDA-graph-safe). They cannot share one
  communication group well, which is one reason SGLang uses PD disaggregation.

---

## 4. Key papers and history

| Year | Paper / release | Idea |
|---|---|---|
| 1991 | Jacobs, Jordan, Nowlan, Hinton, "Adaptive Mixtures of Local Experts" (**unverified** link-free) | Original gated mixture of experts |
| 2017 | Shazeer et al., "Outrageously Large Neural Networks", [arXiv 1701.06538](https://arxiv.org/abs/1701.06538) (**unverified** ID) | Sparsely-gated MoE, noisy top-k, load-balancing loss |
| 2020 | Lepikhin et al., "GShard", [arXiv 2006.16668](https://arxiv.org/abs/2006.16668) (**unverified** ID) | Experts sharded across TPUs with all-to-all; expert capacity; top-2 |
| 2021 | Fedus et al., "Switch Transformer", [arXiv 2101.03961](https://arxiv.org/abs/2101.03961) (**unverified** ID) | Top-1 routing, capacity factor, token dropping |
| 2022 | Rajbhandari et al., "DeepSpeed-MoE", [arXiv 2201.05596](https://arxiv.org/abs/2201.05596) (**unverified** ID) | MoE **inference** system: EP + TP, hierarchical all-to-all |
| 2022 | Hwang et al., "Tutel", [arXiv 2206.03382](https://arxiv.org/abs/2206.03382) (**unverified** ID) | Switch parallelism and capacity at run time |
| 2022 | Gale et al., "MegaBlocks", [arXiv 2211.15841](https://arxiv.org/abs/2211.15841) (**unverified** ID) | Dropless MoE with block-sparse kernels (no capacity limit) |
| 2024 | Jiang et al., "Mixtral of Experts", [arXiv 2401.04088](https://arxiv.org/abs/2401.04088) (**unverified** ID) | Popular open 8-expert top-2 MoE |
| 2024 | Dai et al., "DeepSeekMoE", [arXiv 2401.06066](https://arxiv.org/abs/2401.06066) (**unverified** ID) | Fine-grained experts + shared experts |
| 2024 | Wang et al., "Auxiliary-Loss-Free Load Balancing", [arXiv 2408.15664](https://arxiv.org/abs/2408.15664) (**unverified** ID) | Per-expert bias for selection instead of an aux loss |
| 2024 | DeepSeek-AI, "DeepSeek-V3 Technical Report", [arXiv 2412.19437](https://arxiv.org/abs/2412.19437) (**unverified** ID) | 256 experts, node-limited routing, redundant experts in serving |
| 2025 (Feb) | [DeepEP](https://github.com/deepseek-ai/DeepEP), [EPLB](https://github.com/deepseek-ai/EPLB), [inference system overview](https://github.com/deepseek-ai/open-infra-index/blob/main/202502OpenSourceWeek/day_6_one_more_thing_deepseekV3R1_inference_system_overview.md) (checked 2026-11-25) | Open dispatch/combine kernels, balancer, EP32 prefill / EP144 decode |
| 2025 (May) | [SGLang large-scale EP](https://lmsys.org/blog/2025-05-05-large-scale-ep/) (checked 2026-11-25) | First open reproduction of DeepSeek's serving layout on 96 H100 |
| 2025 | [TRT-LLM wide-EP blog](https://nvidia.github.io/TensorRT-LLM/latest/blogs/tech_blog/blog04_Scaling_Expert_Parallelism_in_TensorRT-LLM.html) (checked 2026-11-25) | Online EPLB, MNNVL all-to-all on GB200 NVL72 |
| 2026 | NCCL EP paper, [arXiv 2603.13606](https://arxiv.org/abs/2603.13606) (found by search, **not read**) | EP dispatch/combine inside NCCL, design derived from DeepEP |
| 2026 | DeepEP V2 (README, checked 2026-11-25) | One `EPBuffer` API for both modes; JIT kernels; CUDA 13.1+, NCCL 2.32.3+ |

---

## 5. How engines implement it

| Engine | Turn on EP | All-to-all backends | Load balancing | Notes |
|---|---|---|---|---|
| **vLLM** | `--enable-expert-parallel`; EP size = TP x DP | `--all2all-backend`: `auto`, `allgather_reducescatter`, `deepep_high_throughput`, `deepep_low_latency`, `flashinfer_nvlink_one_sided`, `flashinfer_nvlink_two_sided`, `mori` (AMD) | `--enable-eplb`, `--eplb-config '{"window_size":1000,"step_interval":3000,"num_redundant_experts":...}'` | DP ranks of MoE run in lockstep with dummy batches; `--enable-dbo` for overlap; fault-tolerant EP needs `--enable-fault-tolerance` ([docs](https://docs.vllm.ai/en/latest/serving/expert_parallel_deployment.html), checked 2026-11-25) |
| **SGLang** | `--ep N` with `--tp N` (DeepEP etc. require EP = TP) | `--moe-a2a-backend`: `none`, `deepep`, `mooncake`, `nixl`, `mori`, `flashinfer`, `ascend_fuseep`, `pplx`; `--deepep-mode auto/normal/low_latency` | `--enable-eplb` | `--moe-runner-backend` picks the expert GEMM (triton, deep_gemm, cutlass, flashinfer_*); `--enable-two-batch-overlap` ([docs](https://docs.sglang.io/advanced_features/expert_parallelism.html), checked 2026-11-25) |
| **TensorRT-LLM** | `moe_expert_parallel_size`; `moe_tp x moe_ep = tp` | Own MNNVL kernels on GB200 (LL128-like, CUDA-graph-safe, sizes read from GPU memory); DeepEP on Hopper | Static and **online** EPLB (in-place slot updates, host-memory weight pool) | "Wide-EP" ([blog 4](https://nvidia.github.io/TensorRT-LLM/latest/blogs/tech_blog/blog04_Scaling_Expert_Parallelism_in_TensorRT-LLM.html); [parallel strategy](https://nvidia.github.io/TensorRT-LLM/features/parallel-strategy.html) via [distributed-inference](../../domains/distributed-inference.md)) |
| **LMDeploy** | PyTorch engine: `ep`, `dp`, `moe_tp_size`, `enable_eplb`, `enable_microbatch`; TurboMind: `ep`, `moe_a2a_backend` in `['auto','default','deepep']` | DeepEP | `enable_eplb` | From [messages.py](https://raw.githubusercontent.com/InternLM/lmdeploy/main/lmdeploy/messages.py) (checked 2026-11-25); user docs did not describe EP |
| **llama.cpp** | No EP across GPUs. MoE runs on one device set with layer/row split | - | - | Instead offers **expert offload**: `--cpu-moe`, `--n-cpu-moe N`, `-ot "exps=CPU"`; experts in RAM, attention on GPU. A newer `--moe-cache-mib` GPU cache for experts was reported (search result, **unverified**) |
| **NVIDIA Dynamo** | Orchestrates vLLM/SGLang/TRT-LLM wide-EP deployments with PD disaggregation | Through the engine | Through the engine | See [distributed-inference](../../domains/distributed-inference.md) |

Main differences:
- **Who decides EP size.** vLLM derives it (TP x DP). SGLang and TRT-LLM let you set it, with
  the constraint that it matches the TP group for the fast backends.
- **Fallback path.** vLLM's `allgather_reducescatter` works anywhere (every rank gathers all
  tokens, computes its experts, reduce-scatters). Simple, more bytes. This is the path a
  learner can build first.
- **Online vs periodic EPLB.** TRT-LLM rebalances continuously with in-place slots; vLLM and
  SGLang rebalance every N steps.

Source pointers (paths **unverified** today; search the repo if moved):
vLLM `vllm/model_executor/layers/fused_moe/` and `vllm/distributed/eplb/`;
SGLang `python/sglang/srt/layers/moe/` and `python/sglang/srt/eplb/`;
TRT-LLM `tensorrt_llm/_torch/modules/fused_moe/`;
DeepEP `deep_ep/` + `csrc/`; EPLB `eplb.py` (one file, ~200 lines, good to read).

---

## 6. Hardware and model requirements and limits

| Item | Requirement | Source |
|---|---|---|
| DeepEP | Linux, **Hopper or newer**, CUDA 13.1+, PyTorch 2.10+, NCCL 2.32.3+, NVLink inside a node, RDMA between nodes | [DeepEP README](https://github.com/deepseek-ai/DeepEP), checked 2026-11-25 |
| vLLM DeepEP backends | Install DeepEP via `tools/ep_kernels`; gdrcopy recommended; `deepep_v2` needs NCCL 2.30.4+ on CUDA 13+ | vLLM EP docs, checked 2026-11-25 |
| SGLang `pplx` | Hopper, FP8 DeepGEMM models, NVSHMEM 3.2.5, `--attn-dp-size > 1` | SGLang EP docs, checked 2026-11-25 |
| Divisibility | (routed + redundant experts) must divide by EP size | vLLM EP docs |
| Model | Must be MoE. Dense models (Llama-3.1-8B, Qwen2.5-1.5B) gain nothing | - |
| T4 (ULIE's free GPU) | sm75, PCIe, no NVLink, no BF16/FP8 compute. DeepEP: **no**. Plain NCCL all-to-all over PCIe: yes | [architecture.md](../../../design-history/architecture.md) |

Rule of thumb: EP is worth it when (a) the expert weights do not fit the GPUs you would use
for TP, or (b) per-GPU expert GEMMs under TP get too thin, and (c) the interconnect is NVLink-
class or RDMA. Two PCIe T4s satisfy (a) for some models but not (c).

---

## 7. Measured gains, and when EP does not help

| Result | Conditions | Source |
|---|---|---|
| 52.3k input + 22.3k output tok/s per node; up to 5x output vs TP16 | DeepSeek-V3, 12 nodes x 8 H100, IB, PD disaggregation, EP32 prefill, EP72 decode, 2k inputs | [LMSYS](https://lmsys.org/blog/2025-05-05-large-scale-ep/), checked 2026-11-25 |
| EPLB: 1.49x prefill, 2.54x decode | Same setup | same |
| TBO: +27-35% prefill, +25.5% decode at 256 tok/GPU, -27% at 32 tok/GPU | Same setup | same |
| ~73.7k input / ~14.8k output tok/s per H800 node | DeepSeek production: EP32 prefill (4 nodes, 32 redundant experts, 9 routed experts per GPU), EP144 decode (18 nodes, 2 routed experts per GPU) | [DeepSeek overview](https://github.com/deepseek-ai/open-infra-index/blob/main/202502OpenSourceWeek/day_6_one_more_thing_deepseekV3R1_inference_system_overview.md), checked 2026-11-25 |
| Rank imbalance 0.56 -> 0.11 with EPLB | DeepSeek-R1, 32 GB200, EP32 | TRT-LLM blog 4, checked 2026-11-25 |
| DeepEP normal: 153 GB/s NVLink (EP8), 43-58 GB/s RDMA (EP16-64) | H800, CX7 400 Gb/s, 4096 tokens, FP8 dispatch | DeepEP v1 README mirror, checked 2026-11-25 |

When EP does **not** help:
- **Model fits one GPU.** Single-GPU MoE has zero communication. Always better.
- **Small batches (low concurrency).** Few tokens per rank: all-to-all latency dominates and
  overlap backfires (SGLang's -27% at 32 tokens per GPU).
- **PCIe-only GPUs.** See the worked example: ~27 ms of comms per step on T4s.
- **Few, large experts (Mixtral 8 x top-2).** TP over experts already gives fat GEMMs; EP adds
  imbalance with only 8 experts to balance.
- **Mixed prefill and decode in one group.** DeepEP's two modes conflict; vLLM docs warn that
  DeepEP kernels "may perform poorly on mixed workloads".
- **EPLB memory cost.** Redundant experts eat memory that the KV cache wanted (vLLM docs).

---

## 8. Pitfalls and common bugs

| Pitfall | What goes wrong | Guard |
|---|---|---|
| Wrong top-k renormalisation | Qwen3 renormalises (`norm_topk_prob: true`), OLMoE does not (`false`). Swap them and output drifts quietly | Read the flag from config; test against HF logits |
| Softmax before vs after top-k | Mixtral-style (top-k then softmax over k) vs Qwen-style (softmax then top-k then renorm) give different weights | Per-architecture router in the registry |
| Router in low precision | FP16 router logits flip near-ties, so a different expert is chosen | Router GEMM + softmax in FP32 |
| Counts not exchanged / stale | all-to-all-v with wrong receive sizes: garbage or hang | Exchange counts first; assert totals match |
| Unpermute order bug | Results added to the wrong token; output plausible but wrong | Test EP=N against EP=1 bit-for-bit on CPU (FP32) |
| Static buffers overflow | DeepEP low-latency preallocates; too many tokens raises a run-time error (LMSYS) | Cap tokens per rank in the scheduler |
| Token dropping (capacity factor) | Training-style capacity drops tokens at inference: silent quality loss | Inference must be **dropless** |
| DP lockstep | One DP rank idle while others run MoE: collective hangs | Idle ranks run dummy batches (vLLM does this) |
| Shared experts | DeepSeek/GLM shared expert must run for every token, outside the dispatch | Model it as a separate dense MLP |
| CUDA graphs + dynamic shapes | Normal-mode dispatch has data-dependent shapes; graphs capture the wrong size | Graph only the low-latency / fixed-size path |
| EPLB mapping update mid-step | Weight copy races with compute: wrong expert weights used | Layer-wise lock, in-place slots, swap `log2phy` atomically |
| Version drift | DeepEP built against one NCCL, run with another | Pin NCCL; rebuild DeepEP on change (vLLM docs) |

---

## 9. How ULIE should do it

### 9.1 What the decisions already say

- **D14 / [ADR-0009](../../../adr/0009-model-architecture-registry-and-scope.md):** MoE is a v1
  **Should** (Qwen3-MoE style first). Must be correct against HF, speed reported honestly.
- **[architecture.md](../../../design-history/architecture.md):** "MoE expert compute: naive gather/scatter
  first; grouped GEMM later behind the same op"; `ParallelConfig` already has an `ep` field
  (v1 accepts all ones); `Communicator` has all-reduce, all-gather, reduce-scatter, **no
  all-to-all**; AR-10 requires parallel seams with world size 1; multi-node, pipeline and
  **expert** parallelism are out of scope on this budget.
- **[distributed-inference](../../domains/distributed-inference.md):** EP / DeepEP "defer /
  skip": needs Hopper + RDMA; small MoE runs with TP alone.
- **D12:** CUDA first, HIP-portable; **D20:** compare against vLLM (and SGLang).

This note agrees: EP is not needed to *support* MoE. It is a learning milestone.

### 9.2 Design sketch

```
                     ParallelConfig { tp, dp, ep }        (ep = 1 in v1)
                                |
 MoeLayer::forward(x)           v
   router (FP32) ──► topk ──► ExpertPlacement.log2phy ──► choose replica
                                |
                     if ep == 1: local grouped GEMM (no comms)
                     else:       Dispatcher (interface)
                                   ├─ AllGatherDispatcher   (gather all, compute local, reduce-scatter)  step 1
                                   ├─ AllToAllDispatcher    (counts + all_to_all_v, NCCL/RCCL/thread)    step 2
                                   └─ DeepEPDispatcher      (only if Hopper rental; Could)              step 3
                                |
                     ExpertStats (per-layer counters on device)  ──► /metrics + JSON dump
                     Rebalancer (offline: port of eplb.py; writes placement file)
```

Concrete steps, by phase:

| Phase | Item | Why |
|---|---|---|
| Phase 4 (v1 Should, with MoE) | Router + naive gather/scatter MoE, FP32 router, per-architecture renorm flags; **expert-count metrics** (`ulie_moe_expert_tokens_total{layer,expert}`) and an imbalance gauge | Correctness first; stats are free and feed EPLB later |
| Phase 4 | Grouped GEMM behind the same op (cuBLAS grouped or own) | Single-GPU MoE speed |
| Phase 4 | `--cpu-moe`-style **expert offload** (experts in host RAM) as a Could | The llama.cpp trick; the only way a 30B MoE runs on a 16 GB T4 |
| Phase 5 (post-v1) | Add `all_to_all_v(send, send_counts, recv, recv_counts)` to `Communicator`; `ThreadCommunicator` version; CPU test **EP=2 and EP=4 match EP=1** (same as the CPU TP=2 test in AR-10) | Learn the mechanism with no GPU |
| Phase 5 | `AllGatherDispatcher` then `AllToAllDispatcher` on Kaggle 2x T4 (NCCL), OLMoE FP16 | Real collectives; measure the PCIe cost honestly |
| Phase 5 | Static EPLB: `ulie tools eplb` reads dumped stats, writes `placement.yaml` (D18 YAML), loaded at start | No online weight moves; simple and safe |
| Later / Could | DeepEP backend on a rented H100/H200 pair; online EPLB | Only if a Hopper rental is in budget |

Interface rules: the `Dispatcher` must take a **fixed-capacity** buffer so a CUDA graph can be
captured later; it must be dropless; and EP=1 must not pay any cost (no permute when `ep == 1`).
Suggested ADR: "ADR-00xx MoE dispatch interface and expert placement" when Phase 5 starts.

---

## 10. Hands-on exercises

All run on the owner's CPU (6 cores, 14 GB RAM) unless marked Kaggle. Commands are outlines;
pin versions when you run them.

**Ex 1. MoE layer and fake EP in NumPy (CPU, 30 min).**
```python
import numpy as np
d, f, E, k, T, EP = 64, 32, 16, 4, 10, 4
rng = np.random.default_rng(0)
Wg = rng.standard_normal((d, E)); Wgate, Wup = rng.standard_normal((2, E, d, f)); Wdn = rng.standard_normal((E, f, d))
x = rng.standard_normal((T, d))
def expert(e, v): h = v @ Wgate[e]; return ((h / (1 + np.exp(-h))) * (v @ Wup[e])) @ Wdn[e]
p = np.exp(x @ Wg); p /= p.sum(1, keepdims=True)
S = np.argsort(-p, 1)[:, :k]; w = np.take_along_axis(p, S, 1); w /= w.sum(1, keepdims=True)
ref = np.stack([sum(w[t, j] * expert(S[t, j], x[t]) for j in range(k)) for t in range(T)])
# Now EP: rank r owns experts [r*E/EP, (r+1)*E/EP). Build per-rank send lists (token, slot),
# "dispatch" by copying, compute on owner rank, "combine" back, and assert np.allclose(out, ref).
```
Goal: write the permute / unpermute yourself; then add dedup (one copy per token per rank) and
count bytes saved.

**Ex 2. Real all-to-all on CPU with torch.distributed (CPU, 45 min).**
```bash
pip install torch --index-url https://download.pytorch.org/whl/cpu
torchrun --nproc_per_node=4 ep_gloo.py
```
In `ep_gloo.py`: `dist.init_process_group("gloo")`; exchange counts with
`dist.all_to_all_single(recv_counts, send_counts)`, then hidden vectors with
`all_to_all_single(recv, send, output_split_sizes=..., input_split_sizes=...)`. Whether Gloo
supports `all_to_all_single` in your PyTorch version is **unverified**; if not, fall back to
`dist.isend/irecv` pairs. Check the result equals Ex 1's reference.

**Ex 3. Router statistics on a real MoE (Kaggle CPU or T4, 1 h).**
Load `allenai/OLMoE-1B-7B-0924` with `transformers` (12.9 GB in BF16: too big for 14 GB local
RAM; Kaggle gives ~30 GB RAM). Pass `output_router_logits=True`, run 200 prompts from a dataset
(e.g. GSM8K), record top-8 counts per layer and expert. Plot the histogram; compute the
imbalance ratio `(max - mean) / mean` for EP=2, 4, 8 with contiguous placement.

**Ex 4. Run EPLB on your histogram (CPU, 30 min).**
```bash
git clone https://github.com/deepseek-ai/EPLB && cd EPLB
python -I -c "import torch, eplb; ..."   # load counts from Ex 3 as weight [16, 64]
```
Call `eplb.rebalance_experts(weight, num_replicas=64+8, num_groups=1, num_nodes=1, num_gpus=8)`
(72 slots divide by 8). Recompute per-rank load using `phy2log` and `logcnt` (split each
expert's load evenly across its copies). Compare the imbalance ratio before and after. Try 0,
8, 16 redundant experts and plot ratio vs extra memory.

**Ex 5. MoE on a T4 with expert offload, and EP on 2x T4 (Kaggle, 1-2 h).**
- llama.cpp on one T4: build with `-DGGML_CUDA=ON`, download a Qwen3-30B-A3B Q4_K_M GGUF
  (~18 GB, larger than the T4's 16 GB), run
  `llama-bench -m model.gguf -ngl 99 --n-cpu-moe 24` and vary N. Watch tokens/s vs VRAM.
- vLLM on 2x T4 (Kaggle "GPU T4 x2"): `vllm serve allenai/OLMoE-1B-7B-0924 --dtype half
  --tensor-parallel-size 2` vs the same plus `--enable-expert-parallel`. Measure with
  `vllm bench serve`. Whether the current vLLM still supports sm75 is **unverified**; if not,
  pin an older release. Expect EP to be no faster on PCIe: explain why using section 3.3.

---

## 11. Quiz

1. Why does EP need two all-to-alls per MoE layer, while TP's MLP needs one all-reduce?
2. Qwen3-30B-A3B, EP=8 (16 experts per rank), top-8. Roughly how many ranks does one token
   reach? Why not 8?
3. What does EPLB change: the model's routing decisions, or where experts live?
4. Why does DeepEP have a separate low-latency mode for decode?
5. Two-batch overlap made SGLang decode 27% slower at 32 tokens per GPU. Why?
6. Name two reasons ULIE should not ship EP in v1.

<details>
<summary>Answers</summary>

1. Tokens must travel to the ranks that own their experts (dispatch) and the outputs must come
   back to the token's home rank to be summed (combine). TP keeps tokens in place and only sums
   partial results (all-reduce).
2. About 5.3 ranks: P(rank gets none) = C(112,8)/C(128,8) ≈ 0.33, so 8 x 0.67 ≈ 5.3. Some
   experts share a rank, so with dedup a token is sent fewer than 8 times.
3. Only where experts live (and how many copies exist). Routing decisions are unchanged; the
   router's choice of a logical expert is mapped to one of its physical copies.
4. Decode has few tokens per step, so latency matters more than bandwidth. Low-latency mode uses
   fixed preallocated buffers (CUDA-graph-safe) and pure RDMA; normal mode has dynamic shapes.
5. With few tokens, each half-batch's compute is too short to hide the communication, and
   splitting adds launch and sync overhead.
6. Any two of: no multi-GPU hardware in the regular budget; T4s are PCIe-only so EP is slower
   than one-GPU or TP; DeepEP needs Hopper + RDMA; MoE is itself only a v1 Should (D14); the
   architecture marks expert parallelism out of scope; correctness of single-GPU MoE comes first.
</details>

---

## 12. Sources

All checked 2026-11-25 unless marked.

- DeepEP README (V2: requirements, `EPBuffer`, FP8 dispatch): https://github.com/deepseek-ai/DeepEP
- DeepEP V1 performance tables (fork mirror of the old README): https://github.com/Wohox/DeepEP
- EPLB: https://github.com/deepseek-ai/EPLB
- DeepSeek-V3/R1 inference system overview: https://github.com/deepseek-ai/open-infra-index/blob/main/202502OpenSourceWeek/day_6_one_more_thing_deepseekV3R1_inference_system_overview.md
- LMSYS, "Deploying DeepSeek with PD Disaggregation and Large-scale Expert Parallelism on 96 H100 GPUs": https://lmsys.org/blog/2025-05-05-large-scale-ep/
- vLLM, Expert Parallel Deployment: https://docs.vllm.ai/en/latest/serving/expert_parallel_deployment.html
- SGLang, Expert Parallelism: https://docs.sglang.io/advanced_features/expert_parallelism.html
- TensorRT-LLM, "Scaling Expert Parallelism in TensorRT LLM (Part 1)": https://nvidia.github.io/TensorRT-LLM/latest/blogs/tech_blog/blog04_Scaling_Expert_Parallelism_in_TensorRT-LLM.html
- NVIDIA blog, "Scaling Large MoE Models with Wide Expert Parallelism on NVL72" (search result only): https://developer.nvidia.com/blog/scaling-large-moe-models-with-wide-expert-parallelism-on-nvl72-rack-scale-systems
- LMDeploy engine config (source): https://raw.githubusercontent.com/InternLM/lmdeploy/main/lmdeploy/messages.py
- llama.cpp MoE offload guide (search result only, **unverified**): https://huggingface.co/blog/Doctor-Shotgun/llamacpp-moe-offload-guide
- Qwen3-30B-A3B config: https://huggingface.co/Qwen/Qwen3-30B-A3B/raw/main/config.json
- OLMoE-1B-7B config: https://huggingface.co/allenai/OLMoE-1B-7B-0924/raw/main/config.json
- NCCL EP paper (found by search, not read): https://arxiv.org/abs/2603.13606
- Papers in section 4: arXiv IDs from memory, **unverified** today.
- ULIE internal: [decisions.md](../../../decisions.md), [architecture.md](../../../design-history/architecture.md), [recommended-stack.md](../../recommended-stack.md), [distributed-inference](../../domains/distributed-inference.md), [model-architectures](../../domains/model-architectures.md)
