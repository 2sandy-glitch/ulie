# Domain 8: Distributed inference

**Priority:** Medium (design interfaces now, build later) · **Status:** ✅ researched 2026-11-24 (draft, awaiting owner review) · **Feeds PRD sections:** Architecture; Roadmap (later phases)

Scope as given: [brief.md, domain 8](../brief.md). This note holds the analysis.

## Plain-English summary
- Splitting a model over several GPUs is needed only when it does not fit on one, or when one GPU is too slow. Most of the time a single GPU, or several independent copies of the model, is simpler and faster.
- There are five ways to split. **Tensor parallelism (TP)** cuts each layer across GPUs. **Pipeline parallelism (PP)** gives each GPU a block of layers. **Data parallelism (DP)** runs full copies. **Expert parallelism (EP)** spreads MoE experts. **Context parallelism (CP)** splits one very long prompt.
- A 70B model (Llama 3.3 70B) needs about 141 GB of weights in BF16. The standard layout is TP=4 or TP=8 inside one machine with fast links (NVLink). Across machines, use TP inside each machine and PP between machines.
- Nobody writes their own GPU communication library. NCCL (NVIDIA), RCCL (AMD, a port of NCCL) and oneCCL (Intel, now with an NCCL-style API) all do the job. We should reuse them behind one small `Communicator` interface.
- v1 should stay single-GPU, as the brief says. But a few choices are cheap now and expensive later: config fields for parallel sizes, a weight loader that can load "my slice", layers that know how many heads they own, a scheduler that sends a plain "step plan" to an executor, and a communicator that does nothing when there is only one GPU.
- Failure handling in distributed inference is crude everywhere: if one GPU in a TP group dies, the whole group is stopped and restarted. Our design should plan for "abort the group and restart", not for clever partial recovery.
- Multi-GPU can be tested for free: Kaggle offers 2× T4 GPUs (PCIe, no NVLink). That is enough to build and verify TP=2 on a 7B model. A 70B run costs roughly $6-11 per hour on rented 4-GPU machines.
- Multi-GPU is Linux-only in practice: NCCL has no native Windows x86 build, and PyTorch says all its Windows backends work except NCCL.

## Questions to answer
- Tensor, pipeline, data, expert and context parallelism: what each splits and costs
- NCCL/RCCL; NVLink vs PCIe; RDMA/InfiniBand
- How a 70B model is split across GPUs in vLLM / TensorRT-LLM
- Which interfaces must exist in v1 so multi-GPU can be added without a rewrite
- Failure handling of distributed workers

## Sources
Primary sources used (all checked 2026-11-24):

| Source | What it gave |
|---|---|
| Shoeybi et al., *Megatron-LM* ([arXiv:1909.08053](https://arxiv.org/abs/1909.08053)), section 3 | How TP splits MLP and attention; two all-reduces per layer in the forward pass |
| vLLM docs, [Parallelism and scaling](https://docs.vllm.ai/en/latest/serving/parallelism_scaling.html) | When to use TP vs PP; Ray vs multiprocessing; NCCL/IB tips |
| vLLM docs, [Architecture overview](https://docs.vllm.ai/en/latest/design/arch_overview.html) | Process layout: API server, engine core, one worker process per GPU |
| vLLM docs, [Data parallel deployment](https://docs.vllm.ai/en/latest/serving/data_parallel_deployment.html) | DP for dense vs MoE; lockstep dummy batches; load balancing |
| vLLM source, [`parallel_state.py`](https://github.com/vllm-project/vllm/blob/main/vllm/distributed/parallel_state.py) | Group types, rank layout, device group + CPU (Gloo) group per parallel group |
| vLLM source, [`custom_all_reduce.py`](https://github.com/vllm-project/vllm/blob/main/vllm/distributed/device_communicators/custom_all_reduce.py) | When the hand-written all-reduce is used vs NCCL |
| vLLM [releases](https://github.com/vllm-project/vllm/releases) | Current version (v0.34.0) and recent distributed features |
| TensorRT-LLM docs, [Parallelism strategy](https://nvidia.github.io/TensorRT-LLM/features/parallel-strategy.html) | TP, PP, DP-attention, EP, Wide-EP, CP |
| llama.cpp source, [`common/arg.cpp`](https://github.com/ggml-org/llama.cpp/blob/master/common/arg.cpp) and [RPC README](https://github.com/ggml-org/llama.cpp/blob/master/tools/rpc/README.md) | `--split-mode` options; RPC multi-host backend status |
| NCCL docs, [Communicators](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/usage/communicators.html) and [2.32.6 release notes](https://docs.nvidia.com/deeplearning/nccl/release-notes/rel_2-32-6.html) | Init, abort, shrink/grow, error rules; current version |
| NCCL [GitHub README](https://github.com/NVIDIA/nccl) | Supported interconnects |
| RCCL [docs](https://rocm.docs.amd.com/projects/rccl/en/latest/) and [releases](https://github.com/ROCm/rccl/releases) | AMD library, versions, NCCL compatibility note |
| Intel oneCCL [2022.2 release notes](https://www.intel.com/content/www/us/en/developer/articles/release-notes/oneapi-collective-communication-library-ccl/2022-2.html) | NCCL-like C API now the default; Linux only |
| PyTorch [distributed docs 2.15](https://docs.pytorch.org/docs/2.15/distributed.html) | Backend table (gloo, nccl, xccl, mpi); Windows status |
| Yang et al., *Context Parallelism for Scalable Million-Token Inference* ([arXiv:2411.01783](https://arxiv.org/abs/2411.01783)) | Ring-attention CP for inference (pass-KV / pass-Q) |
| Zhong et al., *DistServe* ([arXiv:2401.09670](https://arxiv.org/abs/2401.09670)) | Prefill/decode disaggregation |
| [DeepEP](https://github.com/deepseek-ai/DeepEP), [NIXL](https://github.com/ai-dynamo/nixl), [LMCache](https://github.com/LMCache/LMCache) | EP all-to-all kernels; KV transfer; distributed KV store |
| Llama 3.3 70B [config.json](https://huggingface.co/unsloth/Llama-3.3-70B-Instruct/raw/main/config.json) (ungated mirror of Meta's config) | Model shape for the 70B worked example |
| NVIDIA [H100](https://www.nvidia.com/en-us/data-center/h100/) and [T4](https://www.nvidia.com/en-us/data-center/tesla-t4/) pages; [RunPod pricing](https://www.runpod.io/pricing) | Link bandwidths; rental prices |

## Findings

### 1. The five kinds of parallelism

| Kind | What is split | Communication | Good for | Cost / catch |
|---|---|---|---|---|
| **Tensor (TP)** | Each weight matrix, by columns or rows; attention by heads | 2 all-reduces per layer per forward pass (Megatron) | Fitting a big model inside one machine; cuts per-token latency | Needs fast links (NVLink). Sizes must divide head counts. Comms on every layer |
| **Pipeline (PP)** | Blocks of whole layers per GPU | One point-to-point send of activations per stage boundary | Crossing machines; GPUs without NVLink; uneven splits | "Bubbles": a stage idles unless several micro-batches are in flight. Does not cut latency of one request |
| **Data (DP)** | Nothing; full model copies, each serves different requests | None for dense models (just a load balancer). MoE needs lockstep | Throughput when the model fits on one GPU (or one TP group) | Memory per copy; each copy has its own KV cache, so routing affects prefix-cache hits |
| **Expert (EP)** | MoE experts, spread across GPUs | All-to-all "dispatch" and "combine" per MoE layer | Large MoE (DeepSeek-V3, Qwen3-MoE, Llama 4) | Load imbalance between experts; needs special kernels (DeepEP) and fast networks |
| **Context (CP)** | The sequence (tokens) of one long request | Ring passing of K/V (or Q) between GPUs | Prompts of 100k-1M tokens | Complex attention; only pays off for very long prompts |

Details and evidence:
- **TP (Megatron):** the first MLP matrix is split by columns, so each GPU applies GeLU to its own part with no talk. The second matrix is split by rows, and the partial results are summed with one all-reduce. Attention is split the same way, by heads (Q, K, V column-parallel; output projection row-parallel). "This enables us to perform all GEMMs in a simple transformer layer using only two all-reduces in the forward path" ([Megatron-LM §3](https://arxiv.org/abs/1909.08053), checked 2026-11-24). Inference has no backward pass, so it is exactly two all-reduces per layer.
- **vLLM guidance** (checked 2026-11-24, [docs](https://docs.vllm.ai/en/latest/serving/parallelism_scaling.html)): if the model fits on one GPU, do not distribute. One node, many GPUs: set TP to the GPU count. Many nodes: TP = GPUs per node, PP = number of nodes. GPUs without NVLink (the docs name L40S) or uneven splits: use PP with TP=1.
- **TensorRT-LLM** (checked 2026-11-24, [docs](https://nvidia.github.io/TensorRT-LLM/features/parallel-strategy.html), commit `ab2dfeb`, updated 16 Nov 2026) offers TP, PP, DP, "DP attention" (attention weights replicated, KV cache split by request), EP, Wide-EP (replicated hot experts, load balancing), and CP (linked to "Helix" parallelism). For MoE layers, `moe_tensor_parallel_size × moe_expert_parallel_size` must equal `tensor_parallel_size`.
- **DP for MoE is not free:** in vLLM, DP ranks of an MoE model must run forward passes in lockstep, and an idle rank runs empty "dummy" batches so expert-layer sync does not stall ([vLLM DP docs](https://docs.vllm.ai/en/latest/serving/data_parallel_deployment.html), checked 2026-11-24). For dense models, vLLM says you can just run independent copies.
- **CP for inference:** Meta's paper adapts ring attention with two variants. "pass-KV" suits full prefill; "pass-Q" suits decode and prefill with high KV cache hit rates. It reports 1M-token prefill of Llama 3 405B in 77 s at 93% parallel efficiency, and near-linear scaling to 128 H100s over 16 nodes ([arXiv:2411.01783](https://arxiv.org/abs/2411.01783), checked 2026-11-24). vLLM now has separate "prefill CP" (PCP) and "decode CP" (DCP) groups ([`parallel_state.py`](https://github.com/vllm-project/vllm/blob/main/vllm/distributed/parallel_state.py), checked 2026-11-24).
- **llama.cpp** offers `--split-mode none | layer (default, "pipelined") | row | tensor ("EXPERIMENTAL")` plus `--tensor-split` proportions ([arg.cpp](https://github.com/ggml-org/llama.cpp/blob/master/common/arg.cpp), checked 2026-11-24). Its default is layer splitting, which is a simple form of PP. Its RPC backend spreads work over machines via TCP, but is "proof-of-concept", "fragile and insecure" ([RPC README](https://github.com/ggml-org/llama.cpp/blob/master/tools/rpc/README.md), checked 2026-11-24).

### 2. How a 70B model is split (worked example)

Llama 3.3 70B shape ([config.json](https://huggingface.co/unsloth/Llama-3.3-70B-Instruct/raw/main/config.json), checked 2026-11-24): 80 layers, hidden 8192, MLP 28672, 64 query heads, 8 KV heads, head dim 128, vocab 128256, BF16.

Memory (my arithmetic from the config; about 70.6 B parameters):

| Item | Size |
|---|---|
| Weights, BF16 | ≈ 141 GB |
| Weights, FP8 / INT8 | ≈ 71 GB |
| Weights, INT4 (AWQ/GPTQ, with scales) | ≈ 38-40 GB |
| KV cache per token, BF16 = 2 × 80 × 8 × 128 × 2 bytes | 320 KiB |
| KV for one 8k-token sequence | 2.5 GiB |
| KV for one 128k-token sequence | 40 GiB |

Which TP sizes are legal: TP must divide the 8 KV heads (or KV heads are copied), and the 64 query heads, 28672 MLP width and 128256 vocab. So **TP ∈ {1, 2, 4, 8}** works cleanly. TP=16 would need KV-head replication.

| Layout | Hardware | Per-GPU weights | Fits? | Notes |
|---|---|---|---|---|
| TP=1, INT4 | 1× 48 GB or 80 GB GPU | ~40 GB | Yes | Cheapest way to *run* 70B; no distribution at all |
| TP=2, BF16 | 2× 80 GB | ~70.6 GB | Barely; little KV room | Not practical |
| **TP=4, BF16** | 4× 80 GB, NVLink | ~35 GB | Yes, ~40 GB/GPU for KV | Common choice |
| **TP=8, BF16** | 8× 80 GB, NVLink | ~17.6 GB | Yes, lots of KV | Highest throughput and lowest latency |
| TP=4 × PP=2 | 2 nodes × 4 GPUs | ~17.6 GB | Yes | Multi-node pattern from vLLM docs; 40 layers per stage |
| PP=4, TP=1, BF16 | 4 GPUs, PCIe only | ~35 GB | Yes | Works without NVLink; 20 layers per stage; latency not reduced |

What crosses the wire under TP: each all-reduce moves one hidden vector per token, 8192 × 2 bytes = 16 KiB per token. A decode step with 64 sequences does 160 all-reduces (2 × 80 layers) of 1 MiB each. Rough estimate (mine, not measured): with ring all-reduce each GPU sends about 1.5 MiB per all-reduce at TP=4. On NVLink (H100 SXM: 900 GB/s total, [NVIDIA](https://www.nvidia.com/en-us/data-center/h100/), checked 2026-11-24) that is microseconds and latency dominates. On PCIe (Gen5 128 GB/s total; T4 is only Gen3 x16, [NVIDIA T4](https://www.nvidia.com/en-us/data-center/tesla-t4/), checked 2026-11-24) it can add several milliseconds per step. This is why vLLM recommends PP rather than TP on GPUs without NVLink. **Unverified estimate; must be measured.**

### 3. Communication libraries

| Library | Vendor | Version (checked 2026-11-24) | OS | Notes |
|---|---|---|---|---|
| **NCCL** | NVIDIA | 2.32.6 ([release notes](https://docs.nvidia.com/deeplearning/nccl/release-notes/rel_2-32-6.html)); CUDA 12.x and 13.x | Linux. The notes mention a new Windows-on-Arm64 build; no native Windows x86 (unverified beyond that note) | PCIe, NVLink, NVSwitch, InfiniBand Verbs, TCP sockets ([README](https://github.com/NVIDIA/nccl)). C API. BSD-style licence (per LICENSE.txt; not re-read today, **unverified**) |
| **RCCL** | AMD | Docs show 2.32.3 ([docs](https://rocm.docs.amd.com/projects/rccl/en/latest/)); latest tagged release 2.27.7 for ROCm 7.2.x ([releases](https://github.com/ROCm/rccl/releases)). Mismatch: docs may track an unreleased branch (**unverified**) | Linux | Port of NCCL; ROCm 7.1.0 notes state "Compatibility with NCCL 2.27.7". Uses PCIe and xGMI. Source moving into the `ROCm/rocm-systems` monorepo |
| **oneCCL** | Intel | 2022.2 ([release notes](https://www.intel.com/content/www/us/en/developer/articles/release-notes/oneapi-collective-communication-library-ccl/2022-2.html)) with oneAPI 2026.2 | Linux; Windows only via WSL2 | Since 2022.0 the default API is a C API that "closely follows" NCCL (a breaking change). Since 2022.2 uses OFI/libfabric by default. Intel Xeon CPUs, Arc Pro B60/B70, Data Center GPU Max |
| **Gloo** | Meta (in PyTorch) | ships with PyTorch 2.15 | Linux, macOS, Windows (prototype) | CPU collectives; vLLM uses it for its control-plane "CPU group" ([parallel_state.py](https://github.com/vllm-project/vllm/blob/main/vllm/distributed/parallel_state.py)) |
| **MPI** | many | - | many | Older HPC route; PyTorch needs a source build for it ([PyTorch docs](https://docs.pytorch.org/docs/2.15/distributed.html)) |

Key fact for portability: **the three GPU vendors' libraries now share one API shape** (NCCL's: communicator + unique ID + all-reduce / all-gather / reduce-scatter / send / recv on a stream). One thin `Communicator` interface can wrap all three.

PyTorch's rule of thumb (checked 2026-11-24, [docs](https://docs.pytorch.org/docs/2.15/distributed.html)): NCCL for CUDA GPUs, XCCL for Intel XPU, Gloo for CPU. "Windows supports all collective backends except NCCL". Windows distributed support is "prototype".

### 4. Links: NVLink, PCIe, RDMA

| Link | Bandwidth (checked 2026-11-24) | Meaning for us |
|---|---|---|
| NVLink (H100 SXM) | 900 GB/s ([NVIDIA](https://www.nvidia.com/en-us/data-center/h100/)) | TP=8 inside a node is cheap |
| NVLink bridge (H100 NVL) | 600 GB/s (same source) | Pairs of cards |
| PCIe Gen5 x16 | 128 GB/s (same source, bidirectional) | TP works but comms matter |
| PCIe Gen3 x16 (T4) | ~32 GB/s bidirectional (standard PCIe figure; NVIDIA page gives no number, **unverified**) | Kaggle 2× T4: TP=2 is fine for learning, not for speed |
| InfiniBand / RoCE with GPUDirect RDMA | NIC-dependent | Needed for cross-node TP; with plain TCP, NCCL falls back to `NET/Socket`, which vLLM calls "inefficient for cross-node TP" ([vLLM](https://docs.vllm.ai/en/latest/serving/parallelism_scaling.html)) |

Practical details from vLLM's docs: Docker needs `--ipc=host` or a large `/dev/shm`; GPUDirect RDMA needs the `IPC_LOCK` capability; `NCCL_DEBUG=TRACE` shows whether IB/GDRDMA or sockets are used; inter-node traffic is unencrypted, so use a private network.

**Peer-to-peer (P2P) matters:** vLLM's own fast all-reduce kernel works only for world sizes 2, 4, 6, 8, 16 and messages under 8 MiB. It needs GPU P2P access, and on PCIe-only machines it works only with 2 GPUs. Otherwise it falls back to NCCL ([custom_all_reduce.py](https://github.com/vllm-project/vllm/blob/main/vllm/distributed/device_communicators/custom_all_reduce.py), checked 2026-11-24). So "use NCCL, add a custom small-message all-reduce later" is the proven order.

### 5. How vLLM structures distributed execution (the design to learn from)
From [arch overview](https://docs.vllm.ai/en/latest/design/arch_overview.html) and [`parallel_state.py`](https://github.com/vllm-project/vllm/blob/main/vllm/distributed/parallel_state.py) (checked 2026-11-24, vLLM v0.34.0 released 16 Nov 2026 per [releases](https://github.com/vllm-project/vllm/releases)):
- **One process per GPU** ("worker"). Each worker owns a model runner and loads only its own weight shard ("each layer creates only the shard it needs").
- **One engine core per DP rank** runs the scheduler and KV cache manager and sends work to its TP × PP workers. So there is *one scheduler per model copy*, not one per GPU.
- **Rank layout** is `ExternalDP × DP × PP × PCP × TP`, with TP varying fastest so TP neighbours sit on the same node.
- **Each parallel group has two communicators:** a device group (NCCL) for tensors and a CPU group (Gloo) for metadata, objects and barriers. `broadcast_tensor_dict` sends metadata on the CPU group, then tensors on the device group.
- **Launch:** Python multiprocessing for one node, Ray (optional) or `--nnodes/--node-rank/--master-addr` for many.
- Recent work is mostly MoE and huge-scale: fault-tolerant DP+EP scale-down "removes dead ranks and redistributes their experts without a restart" (v0.34.0); a watchdog that dumps stack traces of stuck workers (v0.33.0); NIXL ≥ 1.5 required for KV transfer (v0.33.0).

### 6. Distributed KV cache and disaggregation
- **Within a TP group** the KV cache is split by KV heads: each rank holds its 8/TP heads for every token, but all ranks use **the same block IDs**. So one block table (from one scheduler) serves the whole group. Under PP, each stage holds KV for its own layers only.
- **Prefill/decode disaggregation** (DistServe) runs the two phases on different GPUs and ships the KV cache between them. It reports "7.4x more requests or 12.6x tighter SLO" ([arXiv:2401.09670](https://arxiv.org/abs/2401.09670), checked 2026-11-24).
- **KV transfer and storage libraries** (all checked 2026-11-24): [NIXL](https://github.com/ai-dynamo/nixl) (NVIDIA, Apache-2.0; plugins for UCX, GDS, libfabric, Mooncake and others; used by Dynamo and vLLM); [LMCache](https://github.com/LMCache/LMCache) (Apache-2.0; KV tiers in CPU RAM, disk, Redis, Mooncake, S3; integrates with vLLM); Mooncake (KV store and transfer, vLLM connector).
- The brief already puts disaggregation in phase 5. Nothing here needs v1 code. It only needs the KV cache to be addressable as **blocks that can be copied out and in** (also useful for CPU offload, domain 5).

### 7. Expert parallelism libraries
[DeepEP](https://github.com/deepseek-ai/DeepEP) (MIT) gives dispatch/combine all-to-all kernels. It requires Linux, Hopper or newer, CUDA 13.1+, NCCL 2.32.3+, NVLink and RDMA (checked 2026-11-24). That hardware is outside our budget for regular use. Small MoE models (Mixtral 8x7B, Qwen MoE) can run with plain TP over all experts, so EP is not needed to *support* MoE.

### 8. Failure handling
NCCL's rules (checked 2026-11-24, [NCCL communicators](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/usage/communicators.html)):
- Internal, CUDA, system and usage errors are **fatal** for the communicator. "To recover, the application needs to call ncclCommAbort on the communicator and re-create it."
- Network errors arrive asynchronously; such operations "will usually not progress and never complete". In blocking mode "the thread can possibly get stuck inside NCCL calls". So **safe abort needs non-blocking communicators** plus our own timeout.
- If one rank fails, "all other ranks need to call ncclCommAbort". Newer `ncclCommShrink` (with `NCCL_SHRINK_ABORT`) can drop failed ranks; `ncclCommGrow` can add ranks.
- One device per rank: reusing a device "is not supported and may lead to hangs".

What engines do in practice:
- A TP group is all-or-nothing: losing one rank loses the model copy. Recovery = abort the group, restart all its workers, reload weights.
- Elastic recovery (shrink and keep going) exists only for DP+EP in vLLM (v0.34.0), where ranks are replicas of each other.
- Hangs are the common failure, not crashes. vLLM added a watchdog that dumps stack traces (v0.33.0).
- With DP for dense models, copies are independent; one dies, the router stops sending to it. That is ordinary process supervision (domain 11).

### 9. Testing on our budget
| Option | Cost (checked 2026-11-24) | What it can test |
|---|---|---|
| Kaggle "T4 x2" notebook | Free, ~30 GPU-hours/week quota (secondary sources, e.g. [free-gpus list](https://github.com/loganthorneloe/free-gpus); quota varies, **unverified**) | TP=2 / PP=2 with NCCL on a 7B BF16 model (Qwen2.5-7B: 28 Q heads, 4 KV heads, both divisible by 2 and 4). An unofficial build reports vLLM TP=2 working there ([HF](https://huggingface.co/waqasm86/kaggle-vllm-binaries)); P2P support between the two T4s is **unverified** |
| CPU only, local | Free | The `Communicator` logic with Gloo-style CPU collectives, or with N threads on one machine; correctness of sharded loading (compare TP=2-on-CPU to TP=1 output) |
| RunPod 2× A5000 / 2× RTX 4090 | $0.16-0.27 / $0.34-0.89 per GPU-hour ([RunPod](https://www.runpod.io/pricing)) | Cheap PCIe TP=2 benchmarks |
| RunPod 4× A100 80 GB SXM | $1.39-2.19 per GPU-hour → ~$5.6-8.8/h | A real 70B BF16 TP=4 run |
| RunPod 4× H100 SXM | $2.69-4.39 per GPU-hour → ~$11-18/h | NVLink-class numbers; use sparingly |

## Options

### A. When to add multi-GPU at all
| Option | Effort | Value | Risk |
|---|---|---|---|
| A1. Never; single GPU only, scale by running copies | None | Low learning; a 70B model only via INT4 on one 48-80 GB GPU | Misses a core technique of modern engines |
| **A2. Single GPU in v1, interfaces ready; TP inside one node in a later phase** | Small now, medium later | High: TP is the most asked-about distributed topic, and testable free on Kaggle 2× T4 | Low, if interfaces are in place |
| A3. TP in v1 | Medium-high now | Same learning, earlier | Delays the core engine (KV cache, batching), which matters more |
| A4. Multi-node in early versions | High | Medium | Needs RDMA hardware we cannot rent cheaply; the brief says no |

### B. Which parallelism first (when we add it)
| Option | Effort | Performance | Portability | Learning |
|---|---|---|---|---|
| **B1. TP within a node** | Medium: sharded loader, parallel linear layers, all-reduce | Best latency with NVLink; OK over PCIe for 2 GPUs | NCCL/RCCL/oneCCL all support it | High (Megatron, column/row splits) |
| B2. PP (layer split) | Low-medium; llama.cpp's default | Good throughput only with micro-batching; no latency gain | Works without NVLink | Medium |
| B3. DP (copies) | Low: it is a router plus N engines | Linear throughput for dense models | Any | Low, mostly deployment work |
| B4. EP / CP | High | Only for big MoE / 100k+ prompts | Needs Hopper + RDMA (DeepEP) | High but not testable on our budget |

### C. Communication layer
| Option | Effort | Notes |
|---|---|---|
| C1. Write own collectives (ring all-reduce over CUDA IPC / sockets) | High | Great learning, but the brief says don't; NCCL is far better tuned |
| **C2. Thin `Communicator` interface; NCCL first, RCCL via the same code (HIP), oneCCL later; a no-op for world size 1; a CPU (threads or Gloo) version for tests** | Low | Matches how vLLM layers it; one API shape across vendors |
| C3. Depend on PyTorch `torch.distributed` | Low only if the engine is Python | Pulls in PyTorch; conflicts with D6 (no Python at run time). Decided by R1 |
| C4. Optional later: own small-message all-reduce kernel (as vLLM's custom all-reduce) | Medium | A good, measurable learning step *after* NCCL works; fits the D7 pattern (library first, own kernel compared against it) |

### D. Process model for workers
| Option | Notes |
|---|---|
| D1. One process, one thread per GPU | Simplest; NCCL allows one process driving several GPUs via group calls. But one crashed GPU context can take down everything, and abort/restart is messy |
| **D2. One worker process per GPU, driven by one scheduler process** | vLLM's design. Clean "kill and restart the group". Needs IPC for step plans and results (shared memory or sockets) |
| D3. Ray or another cluster framework | Only for multi-node; Python dependency; vLLM made it optional |

## Recommendation

**v1: single GPU, but with the seven seams below. Add TP within one node (TP=2, then 4) in the multi-GPU phase. Leave PP, DP routing, EP, CP, multi-node and disaggregation for later. Reuse NCCL/RCCL/oneCCL behind a thin interface.** Confidence: **high** for the direction, **medium** for the exact phase (depends on how fast the core engine lands).

Why: the brief says "don't implement multi-node in the first version, but design the interfaces". Evidence agrees. The three things that are painful to retrofit are (1) weight loading by shard, (2) layers that assume they own all heads, and (3) a scheduler tangled with the executor. Everything else (NCCL calls, process launch) is additive.

### The seven v1 seams (cheap now, expensive later)
| # | Seam | v1 behaviour | Later behaviour |
|---|---|---|---|
| S1 | `ParallelConfig {tp, pp, dp, ep, cp}` in config, validated against the model (e.g. TP divides KV heads); rank layout fixed as `DP × PP × CP × TP` (TP fastest, as vLLM) | Only all-ones accepted; anything else fails with a clear message | Real values |
| S2 | `Communicator` interface: `all_reduce`, `all_gather`, `reduce_scatter`, `send`, `recv`, `broadcast`, `barrier`, `abort`; stream-ordered; plus a separate small control channel for metadata | `NullCommunicator` (world size 1, every call returns at once) | NCCL / RCCL / oneCCL; CPU version for tests |
| S3 | Model registry declares a **sharding rule per weight** (column, row, replicated, vocab); loader API is `load(rank, world)` and reads only its slice (safetensors allows slicing) | Called with (0, 1), loads everything | Each worker loads its slice |
| S4 | Layers take local sizes from `ParallelContext` (`heads_local = heads / tp`, `kv_heads_local`, `ffn_local`); row-parallel and vocab-parallel layers call `comm.all_reduce` / `all_gather` | No-ops at TP=1 | Real collectives |
| S5 | KV cache manager sized from **local** KV heads and **local** layers; block tables are plain IDs that are identical across TP ranks | Same as now | One block table serves the whole TP group |
| S6 | Scheduler emits a serializable `StepPlan` (token IDs, positions, block tables, sampling params; no pointers); an `Executor` runs it and returns sampled tokens | `LocalExecutor` in-process | `MultiWorkerExecutor`: broadcast plan to one worker per GPU; only one rank samples |
| S7 | Errors from execution are typed as `RecoverableRequestError` vs `FatalWorkerError`; health reported per worker; metrics labelled by rank | One worker | A fatal error on any rank aborts and restarts the whole group |

### Reuse / abstract / build
| Component | Approach | Choice | Why |
|---|---|---|---|
| GPU collectives (NVIDIA) | Reuse | NCCL 2.3x | The standard; BSD-style licence (unverified today); every engine uses it |
| GPU collectives (AMD) | Reuse | RCCL (NCCL port) | Same API; fits the HIP "one source" plan |
| GPU collectives (Intel) | Reuse, later | oneCCL 2022.x NCCL-like C API | Same API shape since 2022.0 |
| CPU collectives (tests, CPU TP) | Reuse or build small | Gloo, or a tiny in-process thread version for unit tests | Lets TP logic be tested on the local CPU-only machine |
| `Communicator` interface | Abstract | Own thin C++ interface over the above | Keeps backends swappable; the one seam all parallel code calls |
| `ParallelConfig` / rank layout | Build | Own, modelled on vLLM | Small; must exist in v1 |
| Sharded weight loading | Build | Per-weight sharding rules in the model registry | Core engine knowledge; not separable |
| Parallel layers (column/row/vocab) | Build | Megatron-style | Main learning value of TP |
| Executor + worker processes | Build | `LocalExecutor` now, one-process-per-GPU later | Ties to R9; no library fits a C++ core |
| Custom small-message all-reduce | Defer (build later as a learning step) | Compare with NCCL, as vLLM does | Only after NCCL works; measurable |
| Pipeline parallelism | Defer | - | Needed for multi-node or PCIe-only boxes |
| DP router / load balancer | Defer | Ties to domain 9 / 10 (simple router or K8s) | Copies of a dense model need no engine changes |
| Expert parallelism, DeepEP | Defer / skip | - | Needs Hopper + RDMA; MoE runs with TP alone |
| Context parallelism | Skip for now | - | Only for 100k+ prompts at scale |
| Multi-node launch, Ray | Skip for now | - | Brief says not in v1; Ray is Python |
| Distributed KV store / transfer (NIXL, LMCache, Mooncake) | Defer, reuse if ever | NIXL or LMCache | Phase 5 disaggregation; only needs block copy-out/in now |

## Impact on the PRD

**Add**
- AR-new: the seven seams S1-S7 as Must for v1 architecture (S1-S6 as interfaces with single-GPU implementations; S7 as error typing). Test: unit tests that run the model with `ParallelConfig` all ones, and a CPU test that runs TP=2 with a thread-based communicator and matches TP=1 output to a tolerance.
- FR-E4 (TP over 2+ GPUs) refined: TP=2 first, verified on Kaggle 2× T4 with a 7B model (output matches TP=1 within tolerance); then TP=4 on a rented 4-GPU node. Benchmark against vLLM at the same TP.
- A "70B on rented 4× 80 GB, TP=4" milestone as a stretch public demo (budget ~$10-20 for a session).
- Platform note: multi-GPU is **Linux only** (NCCL has no native Windows x86; oneCCL Windows only via WSL2). Windows stays single-GPU.
- Reliability: "a fatal error on any rank of a TP group aborts and restarts the whole group; communicators run non-blocking with a timeout" (Later, with FR-E4).

**Change**
- AR-7 ("interfaces leave room for TP; a model can be told its rank and world size", Should, v0.13) → raise to **Must** and expand into S1-S7. Rank and world size alone are not enough; the loader, KV sizing and scheduler/executor split matter more.
- BC-8 (pick one device with `--device cuda:N`) stays; it is compatible with S1.

**Keep**
- NG2 (multi-node is a non-goal for v1) and "multi-node and disaggregation are Won't for v1".

**Risks**
- Kaggle T4 pair may lack P2P, so NCCL goes through host memory; fine for correctness, poor for speed numbers. Use rented PCIe/NVLink boxes for published numbers.
- TP over PCIe can be slower than one GPU for small models; benchmarks must say so honestly.
- NCCL hangs (not crashes) are the typical failure; without non-blocking mode and timeouts a worker can hang forever.
- Version churn: NCCL ships often (2.32.x in Nov 2026); RCCL lags NCCL by several minor versions.

**Open questions for the owner**
1. Is TP a v1.x goal (good learning value, free to test on Kaggle) or strictly "later"?
2. If R1 ends as a Python hybrid, do we reuse `torch.distributed` instead of calling NCCL directly? (That trades learning for speed of delivery.)
3. Is a one-off ~$10-20 spend for a 70B TP=4 demo acceptable?
