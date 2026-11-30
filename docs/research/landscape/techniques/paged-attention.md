# PagedAttention: paged KV cache memory management

**Status:** researched 2026-11-25 (draft, awaiting owner review) · **Area:** KV cache and memory
· **ULIE home:** [architecture.md section 4.4](../../../design-history/architecture.md), [ADR-0016](../../../adr/0016-paged-kv-cache-and-prefix-index.md)
· **Builds on:** [domains/memory-and-kv-cache.md](../../domains/memory-and-kv-cache.md) (read it for prefix caching, KV quantization and offload in depth)

Conventions: "(checked 2026-11-25)" means the link was opened on that day and the claim was seen
there. "(from domain note, checked 2026-11-24)" means the claim comes from our earlier note and was
not re-opened today. **Unverified** means we could not confirm it from a primary source.

---

## 1. Plain-English summary

- Every live request keeps a **KV cache**: one key and one value vector per token, per layer, per KV head.
  It grows by one token every decode step. It, not the weights, decides how many users fit on a GPU.
- Old engines reserved one **contiguous** buffer per request, sized for the maximum length.
  Most of it stayed empty. The vLLM paper measured that only **20.4%-38.2%** of KV memory held real tokens.
- **PagedAttention** splits the KV cache into small fixed-size **blocks** (for example 16 tokens),
  like an operating system splits memory into pages.
- Each request has a **block table**: the list of physical block numbers it uses, in order.
  The blocks do not need to be next to each other in memory.
- A block is taken from a free list only when the request needs it. So waste is at most one
  partly filled block per request: **under 4%** in the paper.
- Because blocks are numbered and **reference-counted**, two requests can share the same blocks
  (same system prompt, parallel samples, beam search). A write to a shared block first copies it
  (**copy-on-write**).
- The attention kernel must follow the block table to find each token's K and V. That costs a
  little kernel speed (the paper: 20-26% slower attention kernel) but wins far more in batch size.
- Result in the paper: **2-4x throughput** at the same latency versus FasterTransformer and Orca.

**Everyday analogy: a parking garage with numbered bays.**
Old way: every arriving bus group books a whole row of 40 bays "in case more buses come".
Most rows stay half empty, and a new group cannot park even though there are many free bays,
because no single free row is long enough. New way: each bus parks in any free bay. The group's
ticket (the block table) lists bays 7, 21 and 40. Only the last bay of each group can be partly
used. Two groups on the same tour can share the first bays (shared prefix).

---

## 2. The problem it solves

### 2.1 Where memory went before paging

The vLLM paper names three kinds of waste in contiguous KV allocation
([paper](https://arxiv.org/html/2309.06180), checked 2026-11-25):

| Waste type | What it is | Example (request uses 800 of a 4,096-token reservation) |
|---|---|---|
| Reserved slots | Space kept for future tokens that are not generated yet | Slots 801-4,096 are held from the start |
| Internal fragmentation | Space inside the reservation that is never used, because output was shorter than `max_tokens` | 3,296 slots never used = 80% of the buffer |
| External fragmentation | Free gaps between buffers, each too small for a new request | 3 free gaps of 1,000 tokens cannot host a 2,000-token request |

```
Contiguous (one buffer per request, sized for max length)
 GPU KV memory: |AAAAAAA.................|BBB......................|CCCCCCCCCCCC.........|  gap  |
                  used    reserved/wasted   used  reserved/wasted     used   wasted           too small
Paged (blocks of 4 tokens here)
 Physical blocks: [A0][B0][C0][A1][C1][free][C2][B1][A2][free][free]...
 Block tables:    A -> 0,3,8      B -> 1,7      C -> 2,4,6
 Only the last block of each request (A2, B1, C2) may be partly empty.
```

### 2.2 Numbers

| Metric | Value | Source |
|---|---|---|
| Share of KV memory holding real tokens, pre-vLLM systems | 20.4%-38.2% | [paper section 1](https://arxiv.org/html/2309.06180) (checked 2026-11-25) |
| Waste with paging | "under 4%" (last block only) | [vLLM launch blog](https://vllm.ai/blog/2023-06-20-vllm) (from domain note, checked 2026-11-24) |
| KV per token, OPT-13B | about 800 KB; a 2,048-token request about 1.6 GB | [paper section 2](https://arxiv.org/html/2309.06180) (checked 2026-11-25) |
| KV per token, Llama-3.1-8B fp16 | 128 KiB; a 128K-token request = 16 GiB, more than a whole T4 | computed, [domain note F1](../../domains/memory-and-kv-cache.md) |
| Throughput | 2-4x vs FasterTransformer and Orca at the same latency | [paper abstract](https://arxiv.org/abs/2309.06180) (checked 2026-11-25) |
| Attention kernel cost | 20-26% higher attention-kernel latency than FasterTransformer's contiguous kernel | [paper section 7.1](https://arxiv.org/html/2309.06180) (checked 2026-11-25) |

Why throughput rises: decode is memory-bandwidth-bound. Reading the weights once serves the
whole batch, so a bigger batch is almost free per step. Paging fits more requests into the same
memory, so the batch is bigger. Latency per token stays about the same until the GPU becomes
compute-bound.

---

## 3. How it works, step by step

### 3.1 Sizes

KV bytes per token (all layers):

```
kv_bytes_per_token = 2 (K and V) x L (layers) x H_kv (KV heads) x D (head dim) x b (bytes per element)
block_bytes        = block_size x kv_bytes_per_token
num_blocks         = floor(KV_budget / block_bytes)
KV_budget          = usable_device_memory - weights - activations/workspace (profiled)
```

**Worked example 1: Llama-3.1-8B, fp16, block size 16.**
L = 32, H_kv = 8, D = 128, b = 2.
`2 x 32 x 8 x 128 x 2 = 131,072 B = 128 KiB per token`. One block = 16 x 128 KiB = **2 MiB**.
On an A100 40 GB with about 22.5 GiB left for KV: 22.5 GiB / 2 MiB = **11,520 blocks = 184,320 tokens**.
That is 45 requests of 4K tokens each.

**Worked example 2: Qwen2.5-1.5B, fp16, block size 16, on a free Kaggle T4.**
L = 28, H_kv = 2, D = 128, b = 2.
`2 x 28 x 2 x 128 x 2 = 28,672 B = 28 KiB per token`. One block = 16 x 28 KiB = **448 KiB**.
With a KV budget of about 10.6 GiB (15 GiB usable - 2.9 GiB weights - 1.5 GiB reserve):
10.6 GiB / 448 KiB = **24,810 blocks = 396,960 tokens**, about 97 requests of 4K tokens.
(Planning estimate from [domain note F1](../../domains/memory-and-kv-cache.md), not a measurement.)

**Worked example 3: waste for one request.** Prompt 500 tokens, output 301 tokens, total 801.
- Contiguous with `max_model_len` = 4,096: 4,096 reserved, 801 used, **80.4% wasted**.
- Paged with block 16: ceil(801 / 16) = 51 blocks = 816 slots, 15 empty, **1.8% wasted**.
- On average a request wastes (block_size - 1) / 2 tokens: 7.5 tokens at 16, 31.5 at 64.

### 3.2 Address translation (the "page table walk")

For logical token position `t` of a request with block table `bt`:

```
logical_block  = t / block_size          (integer division)
offset         = t % block_size
physical_block = bt[logical_block]
K address      = K_pool[layer][physical_block][offset][kv_head][0..D)   (NHD layout)
```

Example: block size 16, request block table `[7, 21, 40]`, token t = 37.
logical_block = 2, offset = 5, physical_block = 40. So token 37 lives in slot 5 of block 40.
This matches FlashInfer's rule: length = page_size x (pages - 1) + last_page_len =
16 x 2 + 6 = 38 tokens (t = 0..37) ([FlashInfer KV layout](https://docs.flashinfer.ai/tutorials/kv_layout.html), checked 2026-11-25).

### 3.3 The attention maths, block by block

Normal attention for query `q_i` over tokens `j = 1..i`:

```
a_ij = exp(q_i . k_j / sqrt(D)) / sum_{t<=i} exp(q_i . k_t / sqrt(D))
o_i  = sum_j a_ij v_j
```

PagedAttention computes the same thing, but in pieces of `B` tokens. With `K_j` and `V_j` the
keys and values of block `j` (paper section 4.1, [paper](https://arxiv.org/html/2309.06180), checked 2026-11-25):

```
A_ij = exp(q_i . K_j / sqrt(D)) / sum_{t=1..ceil(i/B)} exp(q_i . K_t 1 / sqrt(D))
o_i  = sum_{j=1..ceil(i/B)} V_j A_ij^T
```

The result is **mathematically identical** to contiguous attention. Only where the kernel reads
K and V changes. Modern kernels use an online softmax (running max and running sum), so each
block is read once and the softmax never needs all scores in memory at once.

### 3.4 Lifecycle of one request

```
 arrive ──> admit? (enough free blocks for the prompt?) ──no──> wait in queue
              │yes
              v
 prefill: allocate ceil(prompt/B) blocks, write K/V of all prompt tokens ("KV write" / "reshape_and_cache")
              │
              v
 decode step: if last block is full -> pop one block from the free list, append to block table
              write new token's K/V into (last block, offset); run paged attention
              │   (no free block?) -> preempt a request: recompute later or swap to host
              v
 finish: ref_count-- on every block; ref_count == 0 -> back to the free list
         (with prefix caching, full blocks keep their hash and stay reusable until evicted)
```

### 3.5 Sharing and copy-on-write

- Each physical block has a `ref_count`. Parallel sampling (n = 4) forks one prompt into 4
  sequences: the prompt blocks get ref_count = 4, no copy.
- When a sequence must write into a block with ref_count > 1 (the last, partly filled prompt
  block), the manager first copies that block, then writes. Full blocks are never written again,
  so they never need a copy.
- Prefix caching is the same idea across requests: a full block is found again by a hash of its
  tokens and all tokens before it (vLLM), or by a radix tree walk (SGLang). See
  [domain note F4](../../domains/memory-and-kv-cache.md).

---

## 4. Key papers and history

| Year | Paper / event | Idea |
|---|---|---|
| 2022 | Orca (Yu et al., OSDI 2022) | Iteration-level (continuous) batching; still reserved contiguous KV per request |
| 2022 | FlashAttention (Dao et al.) [arXiv 2205.14135](https://arxiv.org/abs/2205.14135) | IO-aware tiled attention with online softmax; later versions accept a block table |
| 2023 | **PagedAttention / vLLM** (Kwon et al., SOSP 2023) [arXiv 2309.06180](https://arxiv.org/abs/2309.06180) | Paged KV blocks, block tables, ref counts, copy-on-write, recompute or swap on preemption |
| 2023 | SGLang / RadixAttention (Zheng et al.) [arXiv 2312.07104](https://arxiv.org/abs/2312.07104) | Radix tree over token sequences for automatic prefix reuse; page size 1 |
| 2024 | vAttention (Prabhu et al., ASPLOS 2025) [arXiv 2405.04437](https://arxiv.org/abs/2405.04437) | Keep KV contiguous in virtual memory; map physical pages on demand via CUDA VMM; no block table |
| 2024 | KIVI, KVQuant | Quantize the paged KV to 2-4 bits |
| 2025 | FlashInfer (Ye et al., MLSys 2025) [arXiv 2501.01005](https://arxiv.org/abs/2501.01005) | Block-sparse (CSR) view of paged KV; one kernel family for any page size; JIT templates |
| 2025 | Jenga (heterogeneous KV memory) | Paging for layers with different cache shapes (sliding window, MLA, Mamba). **Unverified** details |
| 2025-26 | vLLM V1 "hybrid KV cache manager"; TRT-LLM KV manager V2 | Per-layer cache groups, one pool for mixed layer types |

---

## 5. How engines implement it

| Engine | Unit and default size | Manager (language) | Sharing / prefix | Attention kernels | Source pointers |
|---|---|---|---|---|---|
| vLLM (V1) | Block; default **64** since v0.34.0 (was 16); ROCm paged attention still 16 | Python: `BlockPool`, `KVCacheBlock`, `FreeKVCacheBlockQueue`, `KVCacheManager`, `SingleTypeKVCacheManager`, `KVCacheCoordinator` | Hash chain per full block, `sha256` default; LRU free queue | Backends: FlashAttention, FlashInfer, Triton, Flex; FLASHINFER listed for sm 8.x+ only | [vllm/v1/core/](https://github.com/vllm-project/vllm/tree/main/vllm/v1/core) (checked 2026-11-25); [release v0.34.0](https://github.com/vllm-project/vllm/releases/tag/v0.34.0) (from domain note, checked 2026-11-24) |
| SGLang | Token slots; `--page-size` default **1** | Python: `ReqToTokenPool` (request -> slot indices) + token-to-KV pool in `memory_pool.py`; allocators in `mem_cache/allocator` | Radix tree (`radix_cache.py`), LRU and other policies; HiCache host/disk tiers | FlashInfer (default on many GPUs), Triton, FA3 | [sglang/srt/mem_cache/](https://github.com/sgl-project/sglang/tree/main/python/sglang/srt/mem_cache) (checked 2026-11-25) |
| TensorRT-LLM | Block; `tokens_per_block` must be a power of two > 1 | C++ `KVCacheManager` (V2 has C++ default and Python backend), called from Python | Radix-tree reuse, **partial block reuse on by default**, priorities 0-100 (default 35) then LRU; host offload via `host_cache_size` (default 0) | Own XQA / FMHA kernels | [KV cache docs](https://nvidia.github.io/TensorRT-LLM/latest/features/kvcache.html) (checked 2026-11-25) |
| LMDeploy TurboMind | Block; `cache_block_seq_len` default **64** | C++: `LogicalBlockPool`, `CacheBlockPool` with intrusive ref-counted handles, engine-thread-only (`src/turbomind/engine/block.h`) | `enable_prefix_caching` default False | Own CUDA kernels; int4/int8 KV via `quant_policy` 4 / 8 | [messages.py](https://github.com/InternLM/lmdeploy/blob/main/lmdeploy/messages.py), [block.h](https://github.com/InternLM/lmdeploy/blob/main/src/turbomind/engine/block.h) (checked 2026-11-25) |
| LMDeploy PyTorch engine | `block_size` default 64 | Python | Prefix caching opt-in | Triton / own | same `messages.py` |
| llama.cpp | **Cells** of one token; no block table | C++ `llama_kv_cells`: per-cell `pos` and a bitset of sequence ids, so one cell can belong to many sequences | Shared cells across sequences; `--kv-unified` pool; slot save/restore | ggml kernels (CPU, CUDA, Metal, Vulkan...) with a mask over cells | [llama-kv-cells.h](https://github.com/ggml-org/llama.cpp/blob/master/src/llama-kv-cells.h) (checked 2026-11-25) |
| FlashInfer (library) | Any `page_size` | None (kernel library); caller builds CSR tables | Caller's job | Paged decode, prefill, append; NHD or HND layouts | [KV layout](https://docs.flashinfer.ai/tutorials/kv_layout.html) (checked 2026-11-25) |
| FlashAttention 2/3 | `page_block_size` multiple of 256 | None | - | `flash_attn_with_kvcache` with a block table | [repo](https://github.com/Dao-AILab/flash-attention) (from domain note, checked 2026-11-24) |

**Key differences, in short:**
- **Granularity.** vLLM, TRT-LLM and LMDeploy page in blocks (16-64 tokens). SGLang and llama.cpp
  work per token. Per-token gives exact prefix sharing; blocks give cheaper metadata and faster kernels.
- **Where the manager lives.** vLLM and SGLang: Python. TRT-LLM: C++ behind Python. LMDeploy
  TurboMind: C++, owned by one engine thread (the same pattern ULIE chose in ADR-0017).
- **Kernel coupling.** vLLM's original `paged_attention_v1/v2` CUDA kernels no longer appear in
  `csrc/attention` today; vLLM now relies on backend libraries (FlashAttention, FlashInfer, Triton)
  that all read a block table (directory listing checked 2026-11-25).
- **llama.cpp is not PagedAttention.** It has a pool of token cells with a sequence bitset per
  cell. It gets most of the sharing benefit without a block table, but its kernels take a mask
  over the whole cell range.

---

## 6. Hardware and model requirements and limits

| Item | Requirement / limit |
|---|---|
| GPU | Any. Paging is host-side bookkeeping plus a kernel that reads indirect addresses. Works on CPU too |
| T4 (sm75) | FlashInfer lists sm75 as supported, but not every feature on every arch; FlashAttention 2 does not support T4. vLLM on T4 uses Triton or Flex backends ([domain note F11](../../domains/memory-and-kv-cache.md)) |
| Block size vs kernels | FlashAttention needs pages that are multiples of 256; vLLM Triton/Flex backends need multiples of 16; TRT-LLM needs a power of two |
| Model shape | GQA/MQA shrink KV per token (Llama-3.1-8B: 8 KV heads, 128 KiB/token instead of 512 KiB with full MHA) |
| Sliding-window layers | Blocks outside the window can be freed; needs a per-layer cache type (vLLM hybrid manager, ULIE `SlidingKV`) |
| MLA (DeepSeek) | Caches one latent vector, not K and V; block layout differs (ULIE `Latent`, not in v1) |
| Mamba / linear attention | A fixed-size state per request, not a growing cache; paging gives little (ULIE `State`) |
| Memory | All blocks are allocated once at start-up. `cudaMalloc`/`cudaFree` on the token path would stall the device |

---

## 7. Measured gains, and when it does NOT help

| Result | Conditions | Source |
|---|---|---|
| 2-4x throughput at the same latency | OPT 13B-175B, LLaMA-13B, ShareGPT and Alpaca traces, A100, vs FasterTransformer and Orca | [paper](https://arxiv.org/abs/2309.06180) (checked 2026-11-25) |
| Memory saved by sharing: parallel sampling 6.1-9.8%, beam search 37.6-55.2% | OPT-13B, Alpaca trace | [paper section 7.2](https://arxiv.org/html/2309.06180) (checked 2026-11-25) |
| Same, ShareGPT trace: 16.2-30.5% (sampling), 44.3-66.3% (beam) | OPT-13B | same |
| Best block size 16-128 (ShareGPT), 16-32 (Alpaca, short prompts) | Paper ablation | same |
| Recompute vs swap: recompute never more than 20% of swap latency; equal end-to-end at block 16-64; swap poor at small blocks (small PCIe copies) | OPT-13B | same |
| Up to 1.23x over paged kernels by NOT paging (vAttention) | CUDA VMM, contiguous kernels | [arXiv 2405.04437](https://arxiv.org/abs/2405.04437) (from domain note, checked 2026-11-24) |

**When it does not help (much):**
- **One user, batch size 1.** Nothing to pack. llama.cpp on a laptop does fine without blocks.
- **All requests have the same, known length.** A static contiguous reservation wastes little.
- **Compute-bound prefill.** Paging changes where K/V live, not the FLOPs.
- **Very short prompts with big blocks.** A 64-token block for a 20-token request wastes 69%
  of that block, and prefixes shorter than one block are never shared.
- **Kernel quality.** A naive paged kernel can be slower than a good contiguous one (the paper paid
  20-26% on the attention kernel). The win comes from batch size, so if memory is not the
  limit, the kernel cost is pure loss.
- **Recurrent / Mamba layers.** Fixed-size state; there is nothing to page.

---

## 8. Pitfalls and common bugs

| Pitfall | Symptom | Guard |
|---|---|---|
| Ref-count leak (block not released on abort, timeout or client disconnect) | Free blocks slowly drop to zero; engine stalls under load | Invariant `free + used = total`; leak test that cancels requests at random points |
| Double free / ref count below zero | Two requests write the same block: fluent but wrong output | Debug asserts; fuzzed alloc/free/share traces (ADR-0016 check) |
| Writing into a shared block without copy-on-write | One sample's tokens corrupt another's | Rule: only the owner of ref_count 1 may write; test with n > 1 sampling |
| Off-by-one in `last_page_len` (0 vs block_size when the last block is exactly full) | Last token ignored or garbage read | FlashInfer requires 1 <= last_page_len <= page_size; property tests over lengths k x B - 1, k x B, k x B + 1 |
| Stale block table on the device | Kernel reads blocks of a finished request | Rebuild or patch CSR tables every step from host state; check versions in debug builds |
| Prefix-cache hash collision | Another prompt's KV reused: wrong output or a data leak | sha256 (vLLM) or 64-bit hash plus token compare on hit (ULIE design) |
| Cross-tenant prefix sharing | Timing side channel reveals other users' prompts | Tenant salt in the first block hash (ULIE ADR-0020) |
| Preemption thrash | Requests evicted and recomputed again and again; throughput collapses | Admission control: reserve blocks for running requests; reject requests that can never fit |
| Profiling too optimistic | OOM on the first long prompt after start-up | Profile a worst-case forward (max batched tokens) before sizing the pool |
| Layout mismatch (NHD vs HND, K/V interleave) between KV-write kernel and attention kernel | Garbage after the first decode step, prefill looks fine | One layout constant shared by both; CPU reference compare per op |
| Block size not allowed by the attention backend | Start-up error or silent fallback to a slow path | Check capability at load time, log the chosen backend |

---

## 9. How ULIE should do it

ULIE already chose this design: [ADR-0016](../../../adr/0016-paged-kv-cache-and-prefix-index.md)
(own paged pool plus hash-chain prefix index), with [D10](../../../decisions.md) (own paged decode
attention, FlashInfer fast path if spike S1 passes), [D14](../../../decisions.md) (per-layer cache
spec), [D12](../../../decisions.md) (CUDA first, HIP-portable), [D20](../../../decisions.md)
(benchmark against vLLM and llama.cpp), and architecture rule AR-09 (no device allocation on the
per-token path). ADR-0016 has no D-number yet; the owner should add one at review.

### 9.1 Design sketch

```
                 engine thread (owns all of this, no locks; ADR-0017)
 ┌──────────────────────────────────────────────────────────────────────┐
 │ Scheduler ──asks──> KVCacheManager                                   │
 │                       ├─ BlockPool: num_blocks, free list (LRU),     │
 │                       │             ref_count[], block_hash[]        │
 │                       ├─ PrefixIndex (HashChainIndex v1)             │
 │                       ├─ per request: BlockTable {vector<int32>}     │
 │                       └─ MemoryEstimator (admission)                 │
 │ ModelRunner: build CSR per step -> indptr[], indices[], last_len[]   │
 └───────────────┬──────────────────────────────────────────────────────┘
                 │ upload (pinned host -> device, async)
                 v
 Device: one KV allocation at start-up, per layer
   K,V pools: [num_blocks][block_size][kv_heads_local][head_dim]  (NHD)
 Ops registry: kv_write(slot_mapping) · paged_decode_attn(CSR) · prefill_attn(CSR)
   CPU reference │ own CUDA (HIP-buildable) │ FlashInfer fast path (if S1 passes)
```

Rules to follow:
- **CSR int32 tables** (`indptr`, `indices`, `last_page_len`), exactly the FlashInfer format, so
  own kernels and FlashInfer read the same data (architecture 4.4).
- **NHD layout** first (matches FlashInfer's default and the CPU reference). Keep the layout in one
  header used by `kv_write` and every attention op.
- **Block size is a setting**: start at 16; benchmark 16, 32, 64 on the T4 with Qwen2.5-1.5B and
  commit results (ADR-0016 check). Do not hard-code 16 anywhere in kernels.
- **Sized from local KV heads** so tensor parallelism later only changes `kv_heads_local`.
- **Preemption by recompute first** (no host copies; simplest, and the paper found it competitive
  at blocks 16-64). Swap to a pinned host tier is a later "CPU offload" item.
- **CPU backend uses the same manager and tables**, so the whole manager is tested on the laptop
  in CI with no GPU.

### 9.2 Milestones

| Phase | What lands |
|---|---|
| Phase 1 (basic runtime, v0.1) | CPU reference attention that already reads a block table (block size = setting); single request. Cheap to do now, avoids a rewrite |
| **Phase 2 (performance engine)** | Full `BlockPool`, ref counts, copy-on-write, LRU, `PrefixIndex`, admission, own CUDA paged-decode kernel, FlashInfer path, all ADR-0016 checks (invariants, cache on/off A/B, forced collision, allocator-call count, block-size benchmark) |
| Phase 3 (production serving) | Metrics: KV usage %, free blocks, prefix hit rate, preemptions (ADR-0019) |
| Phase 4 (breadth, v1.0) | `SlidingKV` cache type, int8 KV per token-head in `kv_write` and attention, HIP build of the kernels |
| Phase 5 | Host offload tier, radix tree `PrefixIndex` if measured, KV export/import hook for disaggregation |

---

## 10. Hands-on exercises

All run on the laptop (CPU) or a free Kaggle T4. Put scratch code under `tools/experiments/`
(not committed unless useful).

**E1. Waste simulator (CPU, 30 minutes).** Measure contiguous vs paged waste.
```python
import random, math
random.seed(0)
MAX = 4096
reqs = [(random.randint(20, 1500), random.randint(10, 800)) for _ in range(1000)]  # (prompt, output)
used = sum(p + o for p, o in reqs)
contig = len(reqs) * MAX
for B in (1, 16, 32, 64, 256):
    paged = sum(math.ceil((p + o) / B) * B for p, o in reqs)
    print(f"B={B:4d} used/alloc paged={used/paged:.3f}  contiguous={used/contig:.3f}")
```
Expected: contiguous near 0.2-0.3 (like the paper's 20-38%); paged above 0.97 at B = 16.
Extend: replace the uniform lengths with real ShareGPT lengths.

**E2. Block allocator with ref counts and copy-on-write (CPU, 2 hours).** Write a Python (later
C++) `BlockPool` with `allocate`, `fork(seq)`, `append_token(seq)`, `free(seq)`. Fuzz it: 10,000
random operations, then assert `free + used == total`, all ref counts >= 0, and no block owned by
two sequences with ref_count 1. This is the ADR-0016 invariant test in miniature.

**E3. Paged attention reference in NumPy (CPU, 1 hour).** Build a K/V pool of shape
`[num_blocks, B, H_kv, D]`, scatter a random sequence of length 37 into shuffled blocks, then
compute decode attention by walking the block table with an online softmax. Assert it matches
dense `softmax(q K^T / sqrt(D)) V` to 1e-5. Try lengths 15, 16, 17 to catch `last_page_len` bugs.
Add GQA: 12 query heads share 2 KV heads (Qwen2.5-1.5B shape).

**E4. Watch vLLM size its pool (Kaggle T4).**
```bash
pip install vllm   # pin the version you test; T4 support in the newest release is unverified
vllm serve Qwen/Qwen2.5-1.5B-Instruct --dtype half --max-model-len 8192 \
     --gpu-memory-utilization 0.90 --block-size 16
# read the start-up log: "GPU KV cache size: N tokens" and "Maximum concurrency"
# repeat with --block-size 32 and 64 (if the T4 backend accepts it), and with --kv-cache-dtype fp8 (expect refusal or a slow path on sm75)
vllm bench serve --model Qwen/Qwen2.5-1.5B-Instruct --dataset-name random \
     --random-input-len 512 --random-output-len 256 --num-prompts 200
```
Compare N with section 3.1 (expected about 28 KiB per token). Record throughput per block size.

**E5. llama.cpp cells on CPU (laptop).**
```bash
./llama-server -m qwen2.5-1.5b-instruct-q4_k_m.gguf -c 8192 -np 4 --kv-unified
./llama-server -m qwen2.5-1.5b-instruct-q4_k_m.gguf -c 8192 -np 4 -ctk q8_0 -ctv q8_0 -fa on
```
Send 4 parallel requests with the same long system prompt; read the start-up log for KV size
(MiB), then compare the q8_0 KV size and tokens per second. Note how 4 slots share one pool
without a block table.

Stretch (Kaggle T4): write a naive CUDA paged-decode kernel (one thread block per (sequence,
head), loop over the block table) and check it against E3.

---

## 11. Quiz

1. Name the three kinds of KV memory waste the vLLM paper found in contiguous allocation.
2. Llama-3.1-8B in fp16: how many bytes of KV per token, and how big is one 16-token block?
3. Block size 16, block table `[3, 9, 4]`, token position 40. Which physical block and slot?
4. Why is PagedAttention's output identical to normal attention, even though K/V are scattered?
5. Two sampled sequences share a prompt that ends half-way through a block. What happens when each writes its first new token?
6. Give two cases where paging gives little or no benefit.

<details>
<summary>Answers</summary>

1. Reserved slots for future tokens, internal fragmentation, external fragmentation.
2. 2 x 32 x 8 x 128 x 2 = 131,072 B (128 KiB); one block = 2 MiB.
3. logical block 40 / 16 = 2, offset 40 % 16 = 8: physical block 4, slot 8.
4. Attention is a sum over tokens; the order of reading does not change the result. The kernel
   only follows the block table to find each K/V; with online softmax it combines block results exactly.
5. The shared last block has ref_count 2. Copy-on-write: the first writer gets a copy (or both
   do, depending on design), writes into its private copy, and ref counts are adjusted. Full
   prompt blocks stay shared.
6. Any two of: batch size 1; all requests the same known length; very short prompts with large
   blocks; recurrent/Mamba layers; compute-bound prefill; when memory is not the limit and the
   paged kernel is slower.
</details>

---

## 12. Sources

Primary (checked 2026-11-25 unless marked):
- Kwon et al., *Efficient Memory Management for Large Language Model Serving with PagedAttention*, SOSP 2023: https://arxiv.org/abs/2309.06180, HTML https://arxiv.org/html/2309.06180
- vLLM V1 KV manager source: https://github.com/vllm-project/vllm/tree/main/vllm/v1/core (`block_pool.py`, `kv_cache_utils.py`, `kv_cache_manager.py`, `single_type_kv_cache_manager.py`, `kv_cache_coordinator.py`)
- vLLM `csrc/attention` listing: https://github.com/vllm-project/vllm/tree/main/csrc/attention
- SGLang mem_cache source: https://github.com/sgl-project/sglang/tree/main/python/sglang/srt/mem_cache (`memory_pool.py`, `radix_cache.py`, `allocator/`)
- TensorRT-LLM KV cache system: https://nvidia.github.io/TensorRT-LLM/latest/features/kvcache.html
- LMDeploy engine configs: https://github.com/InternLM/lmdeploy/blob/main/lmdeploy/messages.py; TurboMind blocks: https://github.com/InternLM/lmdeploy/blob/main/src/turbomind/engine/block.h
- llama.cpp KV cells: https://github.com/ggml-org/llama.cpp/blob/master/src/llama-kv-cells.h
- FlashInfer KV layout: https://docs.flashinfer.ai/tutorials/kv_layout.html
- Zheng et al., SGLang / RadixAttention: https://arxiv.org/abs/2312.07104
- Ye et al., FlashInfer: https://arxiv.org/abs/2501.01005 (not re-opened today)

From [domains/memory-and-kv-cache.md](../../domains/memory-and-kv-cache.md) (checked 2026-11-24):
- vLLM launch blog: https://vllm.ai/blog/2023-06-20-vllm
- vLLM v0.34.0 release notes (default block size 64): https://github.com/vllm-project/vllm/releases/tag/v0.34.0
- vLLM attention backends: https://docs.vllm.ai/en/latest/design/attention_backends/
- vLLM prefix caching design: https://docs.vllm.ai/en/latest/design/prefix_caching.html
- SGLang server args (page size 1): https://docs.sglang.io/advanced_features/server_arguments.html
- FlashAttention repo: https://github.com/Dao-AILab/flash-attention
- vAttention: https://arxiv.org/abs/2405.04437

ULIE: [ADR-0016](../../../adr/0016-paged-kv-cache-and-prefix-index.md), [ADR-0017](../../../adr/0017-token-budget-step-scheduler.md), [decisions D8-D21](../../../decisions.md), [architecture 4.4](../../../design-history/architecture.md), [recommended-stack section 4](../../recommended-stack.md).

Unverified: Jenga paper details; Orca venue details were not re-opened; whether the newest vLLM
release still runs on a T4; FlashInfer C++ use on sm75 (spike S1).
