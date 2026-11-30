# FlashAttention 1 / 2 / 3 / 4

Technique note for ULIE. Checked 2026-11-25. Claims carry a link; anything not checked against a
primary source today is marked **(unverified)**.

Related notes: [paged-attention](paged-attention.md), [speculative-decoding](speculative-decoding.md),
[inference-fundamentals](../../domains/inference-fundamentals.md),
[memory-and-kv-cache](../../domains/memory-and-kv-cache.md),
[recommended-stack](../../recommended-stack.md).

---

## 1. Plain-English summary

- Attention compares every query token with every key token. The naive way writes an N x N
  score matrix to GPU main memory (HBM), reads it back for softmax, writes it again, reads it again.
- FlashAttention computes **exactly the same answer** but never stores that N x N matrix. It works
  on small tiles that fit in fast on-chip memory (SRAM / shared memory / registers).
- The trick that makes tiles possible is **online softmax**: keep a running max `m` and running sum
  `l` per row, and rescale the partial output when a bigger max shows up.
- It is **IO-aware**: it is designed around the cost of moving bytes, not the cost of FLOPs.
  Memory for attention goes from O(N^2) to O(N).
- FA1 (2022) proved the idea; FA2 (2023) fixed work partitioning (about 2x); FA3 (2024) used
  Hopper's async hardware (TMA, WGMMA, FP8); FA4 (2026) targets Blackwell, where tensor cores
  outgrew the exp units and shared memory.
- It helps most in **prefill** (long prompts, many queries). Plain decode (1 query per sequence)
  needs a different split, **Flash-Decoding / split-KV**.
- The official library does **not** run on the T4 (Turing). On a T4 you use other
  FlashAttention-style kernels (llama.cpp, PyTorch memory-efficient SDPA, FlashInfer if spike S1
  passes, a community Turing port, or ULIE's own).

**Everyday analogy.** You must find the average mark of 10,000 exam papers, weighted by a score.
The naive clerk photocopies every paper into a giant pile on the far warehouse floor, walks back
to read them, then walks again to write results. The FlashAttention clerk takes 64 papers to the
desk at a time, keeps a running "best so far" and "running total" on a sticky note, fixes the
total when a new best appears, and never builds the warehouse pile. Same answer, far fewer walks.

## 2. The problem it solves

Standard attention for one head, sequence length N, head size d:

```
S = Q K^T / sqrt(d)      (N x N)   -> written to HBM
P = softmax(S)           (N x N)   -> read S, write P
O = P V                  (N x d)   -> read P
```

The FA1 paper's Theorem 2: standard attention needs **Theta(N d + N^2)** HBM accesses;
FlashAttention needs **Theta(N^2 d^2 / M)**, where M is SRAM size. With d = 64-128 and M around
100 KB, d^2 is many times smaller than M, so far fewer accesses
([FA1 paper, arXiv 2205.14135](https://arxiv.org/abs/2205.14135), checked 2026-11-25).

The paper's A100 numbers: 40-80 GB HBM at 1.5-2.0 TB/s, but 192 KB SRAM per SM x 108 SMs at about
19 TB/s ([FA1 paper, section 2.1](https://arxiv.org/abs/2205.14135), checked 2026-11-25). Fast memory
is ~10x faster but ~400,000x smaller.

**Worked numbers, Qwen2.5-1.5B on a T4, prefill of N = 4,096 tokens, batch 1, FP16.**
Config: 28 layers, 12 query heads, 2 KV heads, hidden 1536, so head size 128
([config.json](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct/raw/main/config.json), checked 2026-11-25).
T4: 65 TFLOPS FP16 tensor, 320 GB/s ([T4 datasheet](https://nvidia.com/content/dam/en-zz/Solutions/Data-Center/tesla-t4/t4-tensor-core-datasheet.pdf), checked 2026-11-25).

| Quantity | Naive | FlashAttention |
|---|---|---|
| Score matrix per head | 4096^2 x 2 B = 33.5 MB | never stored |
| Score matrices per layer (12 heads) | 403 MB | 0 |
| Extra stats per layer (m, l in FP32) | - | 4096 x 12 x 8 B = 0.4 MB |
| HBM traffic for S and P (write S, read S, write P, read P) | ~1.6 GB per layer | ~0 |
| Time just for that traffic at 320 GB/s | ~5 ms per layer, ~140 ms for 28 layers | ~0 |
| Attention FLOPs per layer (4 N^2 d H, halved for causal) | ~52 GFLOP | same |
| Ideal compute time at 65 TFLOPS | ~0.8 ms per layer | same |

So naive prefill attention is dominated by **memory traffic**, not maths. At N = 32,768 the
naive score matrices for one layer would be 25.8 GB, which does not fit in a 16 GB T4 at all.

**Llama-3.1-8B** (32 layers, 32 Q heads, 8 KV heads, d = 128 **(config not re-checked today)**),
N = 8,192: one layer's naive score matrices are 8192^2 x 2 B x 32 = 4.3 GB. FlashAttention stores
2 MB of stats instead.

What FlashAttention does **not** change: the FLOP count (still O(N^2 d)), and the **KV cache size**
(that is PagedAttention's and KV quantization's job).

## 3. How it works, step by step

### 3.1 Online softmax (Milakov and Gimelshein, 2018)

Softmax over a row x: `softmax(x)_i = exp(x_i - m) / sum_j exp(x_j - m)`, with `m = max(x)` for
safety. The online version processes the row in blocks and keeps `(m, l, o)`:

```
start: m = -inf, l = 0, o = 0 (vector of size d)
for each block j with scores s_j (size Bc) and values V_j (Bc x d):
    m_new = max(m, max(s_j))
    alpha = exp(m - m_new)              # rescale factor for the old state
    p     = exp(s_j - m_new)            # Bc numbers
    l     = alpha * l + sum(p)
    o     = alpha * o + p @ V_j         # unnormalised output
    m     = m_new
final: out = o / l,   lse = m + log(l)  # lse is saved for backward / split merges
```

Source idea: [Online normalizer calculation for softmax, arXiv 1805.02867](https://arxiv.org/abs/1805.02867)
(1.3x faster softmax alone; up to 5x fused with top-k), checked 2026-11-25.

**Worked example** (one query, d = 1, four keys in two blocks of two).
Scores s = [1, 2 | 3, 0], values v = [1, 2 | 3, 4].

| Step | m | l | o (unnormalised) |
|---|---|---|---|
| Block 1: m=2, p=[e^-1, 1]=[0.368, 1] | 2 | 1.368 | 0.368x1 + 1x2 = 2.368 |
| Block 2: m_new=3, alpha=e^-1=0.368, p=[1, e^-3]=[1, 0.050] | 3 | 1.368x0.368 + 1.050 = 1.553 | 2.368x0.368 + 3 + 0.199 = 4.070 |
| Final | | | 4.070 / 1.553 = **2.621** |

Direct check: weights exp(s-3) = [0.135, 0.368, 1, 0.050], sum 1.553, weighted sum 4.070,
answer 2.621. Same.

### 3.2 Tiling (one thread block, FA2 loop order)

```
           K, V in HBM (N x d), streamed tile by tile
           +------+------+------+------+
 Q tile    |  KV0 |  KV1 |  KV2 | ...  |       for each KV tile:
 (Br x d)  +------+------+------+------+         S  = Q_i K_j^T * scale   (Br x Bc, in registers)
 kept in       |      |      |                   mask (causal / window)
 registers     v      v      v                   online-softmax update of m, l
    |      [ SRAM: K_j, V_j tiles ]              O += P V_j               (tensor cores)
    +----> O_i accumulators (Br x d, FP32) ----> write O_i / l and lse once at the end
```

- FA1 looped over K/V tiles outside and Q tiles inside, so O was re-read and rescaled in HBM
  ([FA1 Figure 1](https://arxiv.org/abs/2205.14135), checked 2026-11-25).
- FA2 swapped the loops: each thread block owns one Q tile and streams all K/V, divides by `l`
  only once at the end, parallelises over sequence length as well as batch x heads, and splits
  work between warps on Q (not K) to cut shared-memory traffic
  ([FA2, arXiv 2307.08691](https://arxiv.org/abs/2307.08691), checked 2026-11-25).
- FA1 block sizes: `Bc = ceil(M / 4d)`, `Br = min(ceil(M / 4d), d)` ([FA1 Algorithm 1](https://arxiv.org/abs/2205.14135)).
  In practice kernels pick fixed tiles such as 64x64 or 128x64.
- **Causal mask:** tiles fully above the diagonal are skipped (about half the work); only
  diagonal tiles apply a per-element mask.
- **GQA:** query head h reads KV head `h / (Hq / Hkv)`. Qwen2.5-1.5B: 12/2 = 6 query heads share
  one KV head, so one K/V tile load can serve 6 heads.

**Shared-memory budget, T4-sized tile** (Br = Bc = 64, d = 128, FP16): Q 16 KB + K 16 KB +
V 16 KB = 48 KB. That fits Turing's 64 KB per-block limit **(Turing limit from the CUDA guide,
not re-checked today)**. Accumulators O (64 x 128 FP32) live in registers spread across 4 warps.

### 3.3 Backward (training only)

The forward saves only `O` and `lse` per row. The backward **recomputes** S and P tile by tile
from Q, K, V and lse, trading extra FLOPs for far less memory
([FA1 section 3.1](https://arxiv.org/abs/2205.14135)). ULIE is inference-only, so it needs the
forward pass only, but `lse` is still useful (section 3.4).

### 3.4 Split-KV / Flash-Decoding (the decode variant)

In decode there is one query per sequence, so "one thread block per Q tile" leaves most SMs idle
at small batch. Flash-Decoding splits the **KV length** into chunks, runs the online-softmax loop
per chunk in parallel, writes `(o_c, lse_c)` per chunk, and merges:

```
lse = log(sum_c exp(lse_c))        out = sum_c exp(lse_c - lse) * o_c
```

([Flash-Decoding blog, Stanford CRFM, Oct 2023](https://crfm.stanford.edu/2023/10/12/flashdecoding.html), checked 2026-11-25.)
The same merge combines a **cached prefix** with a **new chunk** in chunked prefill or prefix caching
(FlashInfer calls this cascade / merge-state **(FlashInfer API name not re-checked today)**).

## 4. Key papers and history

| Year | Paper / release | Idea |
|---|---|---|
| 2018 | Milakov and Gimelshein, *Online normalizer calculation for softmax* ([1805.02867](https://arxiv.org/abs/1805.02867)) | One-pass softmax with running max and sum |
| 2021 | Rabe and Staats, *Self-attention does not need O(n^2) memory* ([2112.05682](https://arxiv.org/abs/2112.05682)) **(not re-read today)** | Chunked attention with O(sqrt n) / O(1) extra memory, on TPU/JAX |
| 2022 | Dao et al., *FlashAttention* ([2205.14135](https://arxiv.org/abs/2205.14135)) | IO-aware tiling + online softmax + recompute in backward; 7.6x on GPT-2 attention |
| 2023 | Dao, *FlashAttention-2* ([2307.08691](https://arxiv.org/abs/2307.08691)) | Better work partitioning; ~2x over FA1; 50-73% of A100 peak |
| 2023 | Dao et al., *Flash-Decoding* ([blog](https://crfm.stanford.edu/2023/10/12/flashdecoding.html)) | Split-KV for decode, LSE merge |
| 2024 | Shah et al., *FlashAttention-3* ([2407.08608](https://arxiv.org/abs/2407.08608)) | Hopper: warp specialisation, TMA + WGMMA async, GEMM/softmax overlap, FP8 with block quant + incoherent processing |
| 2025 | Ye et al., *FlashInfer* ([2501.01005](https://arxiv.org/abs/2501.01005), MLSys 2025) | FA-style kernels over block-sparse / paged KV, JIT templates, load-balanced scheduler, CUDA-graph safe |
| 2026 | Zadouri, Hoehnerbach, Shah, Liu, Thakkar, Dao, *FlashAttention-4* ([2603.05451](https://arxiv.org/abs/2603.05451)) | Blackwell: async MMA, tensor memory (TMEM), 2-CTA MMA, software-emulated exp, smarter rescaling; written in CuTe-DSL (Python) |

Current releases: `flash-attn` 2.8.3.post2 on PyPI, uploaded 2026-10-14
([PyPI](https://pypi.org/pypi/flash-attn/json)); `flash-attn-4` 4.0.0b41 (beta), BSD-3-Clause,
uploaded 2026-11-25 ([PyPI](https://pypi.org/pypi/flash-attn-4/json)); both checked 2026-11-25.

## 5. How engines implement it

| Engine | Prefill attention | Decode attention | T4 (sm75) story | Pointer |
|---|---|---|---|---|
| **vLLM** | `FLASH_ATTN` backend (FA2 on sm80+, FA3 on sm90, FA4 on sm100+), `FLASHINFER`, `TRITON_ATTN`, `FLEX_ATTENTION` | same backends over paged KV; blocks %16 for FLASH_ATTN | No FLASH_ATTN; doc lists no sm75 priority; Triton backend says "Any" | [attention backends](https://docs.vllm.ai/en/latest/design/attention_backends/) |
| **SGLang** | FA3 default on Hopper; TRTLLM MHA on Blackwell; FlashInfer else Triton on Ampere/Ada; `fa4` opt-in, page size 128 | Separate `--decode-attention-backend` possible | Falls to FlashInfer / Triton **(sm75 not stated)** | [attention backend](https://docs.sglang.io/docs/advanced_features/attention_backend) |
| **TensorRT-LLM** | Fused "context FMHA" kernels, optional FP8 context FMHA | Masked MHA kernel, XQA for MQA/GQA, "multi-block" mode = split-KV | Older TRT-LLM versions supported Turing **(unverified)** | [GPT attention doc](https://nvidia.github.io/TensorRT-LLM/legacy/advanced/gpt-attention.html) |
| **llama.cpp** | `ggml_flash_attn_ext`; CUDA picks VEC / TILE / MMA_F16 in `ggml_cuda_get_best_fattn_kernel` | VEC kernel for 1-2 queries; quantized K/V types supported | Turing has an MMA (tensor-core) path; `-fa auto` is the server default | [fattn.cu](https://github.com/ggml-org/llama.cpp/blob/master/ggml/src/ggml-cuda/fattn.cu), [server README](https://github.com/ggml-org/llama.cpp/blob/master/tools/server/README.md) |
| **LMDeploy (TurboMind)** | Own C++/CUDA attention kernels (FA-style) **(internals unverified)** | Own decode kernel with int8/int4 KV; ~91-95% bandwidth (16-bit KV), ~86-93% (8-bit KV) | Not checked | [TurboMind paper 2508.15601](https://arxiv.org/abs/2508.15601) |
| **FlashInfer** (library) | Prefill / ragged / paged kernels, JIT templates | Decode with split-KV, cascade merge | README lists sm75 and names T4; kernel coverage on sm75 = ULIE spike S1 | [repo](https://github.com/flashinfer-ai/flashinfer) |
| **PyTorch SDPA** | Backends: FlashAttention-2, memory-efficient (xformers), cuDNN, math | - | Flash backend needs sm80; on Turing it uses memory-efficient | [SDPA doc](https://docs.pytorch.org/docs/2.15/generated/torch.nn.functional.scaled_dot_product_attention.html); Turing fallback per [flash-attention-turing](https://github.com/ssiu/flash-attention-turing) |

Differences worth noticing:

- **Page size.** Upstream FA2 paged KV needs `page_block_size` to be a multiple of 256
  ([FA repo README](https://github.com/Dao-AILab/flash-attention), checked 2026-11-25). vLLM's
  FLASH_ATTN takes blocks in multiples of 16, so vLLM runs its own build of FA **(vLLM fork name not
  re-checked today)**. SGLang's FA4 path uses page size 128. ULIE's
  [ADR-0016](../../../adr/0016-paged-kv-cache-and-prefix-index.md) remark "FlashAttention needs
  256-token pages" is true for **upstream** FA2 only.
- **Who owns decode.** Nobody uses plain FA for decode at scale; all add split-KV (Flash-Decoding,
  TRT-LLM multi-block, FlashInfer split-KV, llama.cpp VEC kernel).
- **Language.** FA2 is C++ CUDA templates on CUTLASS; FA3 is CUTLASS 3 / CuTe; FA4 is CuTe-DSL in
  Python with 20-30x faster compile than C++ templates ([FA4 abstract](https://arxiv.org/abs/2603.05451)).
  For a C++-only engine (ULIE D9), FA4 means a Python build step or ahead-of-time compiled kernels.
- **AMD.** The FA repo ships a ROCm Composable Kernel backend (MI200/MI250/MI300/MI355, RDNA 3/4) and a
  Triton backend ([FA repo](https://github.com/Dao-AILab/flash-attention)). vLLM uses
  `ROCM_AITER_FA` / `ROCM_ATTN` ([vLLM doc](https://docs.vllm.ai/en/latest/design/attention_backends/)).

## 6. Hardware and model requirements / limits

| GPU (arch) | FA1 | FA2 | FA3 | FA4 | Notes |
|---|---|---|---|---|---|
| T4 / RTX 20xx (Turing, sm75) | 1.x had Turing **(old README, unverified)** | **No** | No | No | Use [flash-attention-turing](https://github.com/ssiu/flash-attention-turing) (fwd+bwd, head 64/96/128, causal, GQA, varlen; **no KV cache**, no local mask); FP16 only, no BF16 tensor cores |
| A100 / RTX 30xx / L4 / RTX 40xx (sm80/86/89) | yes | **Yes** (FP16, BF16 on Ampere+) | No | No | `cp.async` exists from sm80 **(PTX ISA, not re-checked)** |
| H100 / H200 (sm90) | - | Yes | **Yes** (beta, CUDA >= 12.3, FP8 forward) | Yes | TMA + WGMMA |
| B200 (sm100) | - | - | - | **Yes** | TMEM, 2-CTA MMA |
| RTX 50xx (sm120) | - | - | - | community ports only **(unverified)** | Not the datacenter Blackwell ISA |

Source for FA2/FA3/FA4 rows: [FA repo README](https://github.com/Dao-AILab/flash-attention), checked 2026-11-25.

Model-side limits:

- **Head size.** FA2 supports up to 256. llama.cpp CUDA accepts 40, 64, 72, 80, 96, 112, 128, 192,
  256, 320, 512, 576 with K/V pairing rules ([fattn.cu](https://github.com/ggml-org/llama.cpp/blob/master/ggml/src/ggml-cuda/fattn.cu)).
  MLA (DeepSeek, head 576/512) needs special kernels.
- **Features to check per kernel:** causal, sliding window (FA2 >= 2.3), ALiBi (2.4), softcap (2.6,
  Gemma-2), GQA/MQA, varlen (`cu_seqlens`), paged KV (2.5), attention sinks
  ([FA README changelog](https://github.com/Dao-AILab/flash-attention)).
- **Dtypes.** FP16 / BF16 compute, FP32 accumulate. FP8 needs Hopper+ (FA3/FA4). T4 has no BF16
  tensor cores, so BF16 checkpoints (Qwen2.5 ships BF16) run as FP16 on T4 and need an overflow check.

## 7. Measured gains, and when it does NOT help

| Result | Conditions | Source |
|---|---|---|
| 7.6x faster attention | GPT-2, A100, vs PyTorch attention | [FA1](https://arxiv.org/abs/2205.14135) |
| 15% end-to-end; 3x; 2.4x | BERT-large seq 512 vs MLPerf 1.1; GPT-2 seq 1K training; LRA 1K-4K | [FA1](https://arxiv.org/abs/2205.14135) |
| ~2x over FA1; 50-73% of peak; 225 TFLOPs/s (72% MFU) | A100, fwd+bwd; GPT-style training | [FA2](https://arxiv.org/abs/2307.08691) |
| 1.5-2.0x over FA2; 740 TFLOPs/s FP16 (75%); ~1.2 PFLOPs/s FP8; FP8 error 2.6x lower than baseline FP8 | H100 | [FA3](https://arxiv.org/abs/2407.08608) |
| 1613 TFLOPs/s (71%); 1.3x over cuDNN 9.13; 2.7x over Triton | B200, BF16 | [FA4](https://arxiv.org/abs/2603.05451) |
| Up to 8x decode speed; attention up to ~50x vs FA, flat to 64K | CodeLlama-34B, very long sequences; micro-bench A100 batch 1 | [Flash-Decoding](https://crfm.stanford.edu/2023/10/12/flashdecoding.html) |
| 29-69% lower inter-token latency vs compiler backends; 28-30% long-context | Serving benchmark | [FlashInfer](https://arxiv.org/abs/2501.01005) |
| Fwd up to 2.19x (non-causal), 1.95x (causal) vs PyTorch SDPA | **T4**, vs xformers memory-efficient backend | [flash-attention-turing](https://github.com/ssiu/flash-attention-turing) (author's claim) |

All numbers above are the authors' own; none were reproduced for this note.

When it does **not** help (or helps little):

- **Short prompts** (N of a few hundred). The N x N matrix is small and fits in L2; the kernel is
  launch- and GEMM-bound. Most end-to-end time is in the linear layers anyway.
- **Plain decode with FA's prefill grid.** One query per sequence: little reuse, poor SM occupancy
  at small batch. Use split-KV (section 3.4).
- **KV cache memory.** FA does not shrink the cache. Long-context OOM is usually the KV cache, not
  the score matrix.
- **CPU.** CPUs have big caches and no tensor cores; llama.cpp's CPU flash attention mostly saves
  memory and enables a quantized V cache **(effect on CPU speed unverified; measure it, exercise 3)**.
- **End-to-end in a whole model.** A 7x faster attention kernel is not a 7x faster model; FA1's
  BERT end-to-end gain was 15%.

## 8. Pitfalls and common bugs

| Pitfall | Symptom | Fix |
|---|---|---|
| Fully masked row (all scores -inf) | `exp(-inf - (-inf))` = NaN | If `m == -inf`, use 0 for the rescale and output 0 |
| Causal mask with chunked prefill / prefix cache | Wrong tokens only when a prefix is cached | Query i of a chunk sits at absolute position `p0 + i`; it may see keys `<= p0 + i`, not `<= i` |
| FP16 accumulation | Drift, Inf on long prompts | Keep `S`, `m`, `l`, `O` in FP32; only P is cast to FP16 for the P·V MMA |
| Scale applied twice or not at all | Very flat or very peaked attention | Apply `1/sqrt(d)` once; if using `exp2`, fold `log2(e)` into the same scale |
| GQA head mapping | Correct for MHA models, wrong for Qwen/Llama-3 | `kv_head = q_head / (Hq / Hkv)` |
| `cu_seqlens` / page-table off by one | Garbage at sequence boundaries in a batch | CSR test with sequences of length 1, page_size, page_size+1 |
| Sliding window bounds | Wrong outputs only past the window | Window is inclusive/exclusive per model config; test N = window +/- 1 |
| Split-KV merge without LSE | Output looks plausible but is wrong | Merge must weight by `exp(lse_c - lse)`; test against single-pass |
| Shared-memory bank conflicts, register spills | Correct but slow | Check `-Xptxas -v` spill count; swizzle shared memory layout |
| Building `flash-attn` from source | Hours of compile, OOM | Use wheels; `MAX_JOBS=4` if building **(env var from FA README, not re-checked)** |
| Assuming FA2 on T4 | Import works, call fails at runtime | Capability check at load time (ULIE ops registry) |
| Comparing to a naive reference in FP16 | False test failures | Reference in FP32 or FP64 on CPU, tolerance per dtype |

## 9. How ULIE should do it

Fixed by existing decisions: [D10](../../../decisions.md) /
[ADR-0004](../../../adr/0004-kernel-strategy-split-hybrid.md) (split hybrid: FlashInfer fast path if
spike S1 passes, own FA-style prefill as a **Should** learning milestone, CPU reference for every
op); [D12](../../../decisions.md) (CUDA first, HIP-portable); [ADR-0016](../../../adr/0016-paged-kv-cache-and-prefix-index.md)
(CSR int32 page table shared with FlashInfer); [ADR-0017](../../../adr/0017-token-budget-step-scheduler.md)
(chunked prefill); [architecture 4.6](../../../design-history/architecture.md) (ops registry).
Requirement: **FR-G12**, milestone **M4**, plan item **E4.7**, MFU reported per **NFR-P11**
([functional requirements](../../../prd/functional-requirements.md), [plan](../../../design-history/milestones.md)).

```
ops registry key: attention.prefill  x dtype x capability
  cpu.naive          M1  FP32 reference, materialises S (test oracle, small N only)
  cpu.tiled_online   M1  same loop as the GPU kernel, FP32; proves the algorithm on the laptop
  cuda.simple        M2/M3  one query row per warp, no tensor cores (MVP default fallback)
  flashinfer         M3  if spike S1 passes on sm75
  cuda.flash_own     M4  FR-G12: tiled, online softmax, causal, GQA, paged, returns lse
attention.decode
  cuda.paged_decode  M3  own, with split-KV + lse merge (Flash-Decoding)
attention.merge_state    shared helper: (o1,lse1)+(o2,lse2) -> (o,lse)
```

Design sketch for `cuda.flash_own` on a T4:

- **Inputs:** Q for the chunk (ragged, `cu_seqlens`), K/V via the CSR page table
  (`indptr`, `indices`, `last_page_len`), per-sequence `p0` (start position), scale, window.
- **Grid:** (Q tiles of 64 rows) x (KV heads) x (sequences). Each block loads one K/V tile and
  serves all `Hq/Hkv` query heads of that group (6 for Qwen2.5-1.5B), which divides K/V traffic by 6.
- **Tiles:** Br = Bc = 64, d = 128, FP16 in shared memory (48 KB), FP32 accumulators in registers,
  4 warps. Page size 16 means a 64-wide K tile spans 4 pages: gather by page index.
- **Turing tools:** `mma.sync` m16n8k8 FP16 and `ldmatrix`; no `cp.async`, so double-buffer through
  registers **(sm75 instruction set from PTX ISA, not re-checked today)**. Keep a no-tensor-core path
  for HIP until a CK/rocWMMA path exists (D12; AMD warp size 64).
- **Outputs:** O (FP16) and `lse` (FP32), so chunked prefill over a cached prefix can merge.
- **Order of build (learning path):** CPU tiled_online -> CUDA scalar tiled (no MMA) -> add `mma.sync`
  -> add causal tile skipping -> add paged gather -> add GQA sharing -> tune. Each step passes the
  shared attention grid (head 64/128, N in {1, 15, 16, 17, 63, 64, 65, 4095, 4096}, causal on/off,
  GQA 1/6/8, page sizes 16/32) against `cpu.naive` in FP32.
- **Reporting:** ship as an option, never default; publish its MFU and the gap to FlashInfer
  (NFR-P11, at 512 and 4,096 tokens, Qwen2.5-1.5B).

What ULIE should **not** do: vendor upstream FA2/FA3 (no T4, 256-token pages, Python-centric build)
or FA4 (CuTe-DSL Python, Hopper/Blackwell only) in v1. Revisit FA3/FA4 only for a rented H100/B200
"ceiling" run, like the TensorRT-LLM one-off in [D20](../../../decisions.md).

## 10. Hands-on exercises

**Ex 1 (CPU, 15 min): online softmax equals softmax.**

```python
# ex1_online_softmax.py   run: python3 ex1_online_softmax.py
import numpy as np
rng = np.random.default_rng(0)
N, d, Bc = 1024, 128, 64
q = rng.standard_normal(d); K = rng.standard_normal((N, d)); V = rng.standard_normal((N, d))
s = K @ q / np.sqrt(d)
ref = (np.exp(s - s.max()) / np.exp(s - s.max()).sum()) @ V
m, l, o = -np.inf, 0.0, np.zeros(d)
for j in range(0, N, Bc):
    sj = s[j:j+Bc]; m_new = max(m, sj.max())
    a = np.exp(m - m_new); p = np.exp(sj - m_new)
    l = a*l + p.sum(); o = a*o + p @ V[j:j+Bc]; m = m_new
print(np.abs(o/l - ref).max())   # expect ~1e-15
```

**Ex 2 (CPU, 30 min): tiled causal attention with GQA, plus split-KV merge.** Extend Ex 1 to
`Q (N x Hq x d)`, `K, V (N x Hkv x d)` with Qwen2.5-1.5B shapes (Hq=12, Hkv=2, d=128, N=512).
Add causal tile skipping and count skipped tiles (expect about half). Then split K/V into 4 chunks,
compute `(o_c, lse_c)` per chunk and merge with the section 3.4 formula. Check against the naive
version. Add the fully-masked-row case and make sure there is no NaN.

**Ex 3 (CPU, 30 min): llama.cpp with and without flash attention.**

```bash
git clone https://github.com/ggml-org/llama.cpp && cd llama.cpp
cmake -B build && cmake --build build -j6 --target llama-bench llama-cli
# download the GGUF once (about 1 GB)
./build/bin/llama-cli -hf Qwen/Qwen2.5-1.5B-Instruct-GGUF:Q4_K_M -p hi -n 1
./build/bin/llama-bench -m ~/.cache/llama.cpp/*qwen2.5-1.5b-instruct-q4_k_m.gguf \
    -p 512,2048 -n 64 -fa 0,1 -t 6
```

Record prompt tok/s and gen tok/s for `-fa 0` and `-fa 1`. Then try `-ctk q8_0 -ctv q8_0` with
both. Check `llama-bench --help` first: the `-fa` value format has changed across builds
**(exact current syntax unverified)**.

**Ex 4 (Kaggle T4, 30 min): PyTorch SDPA backends on Turing.**

```python
import torch, time
from torch.nn.attention import sdpa_kernel, SDPBackend
print(torch.cuda.get_device_capability())          # (7, 5)
for N in [1024, 4096, 8192]:
    q = torch.randn(1, 12, N, 128, device="cuda", dtype=torch.float16)
    k = torch.randn(1, 2, N, 128, device="cuda", dtype=torch.float16).repeat_interleave(6, 1)
    v = torch.randn_like(k)
    for be in [SDPBackend.MATH, SDPBackend.EFFICIENT_ATTENTION, SDPBackend.FLASH_ATTENTION]:
        try:
            torch.cuda.reset_peak_memory_stats(); torch.cuda.synchronize()
            with sdpa_kernel(be):
                t = time.time()
                for _ in range(10): torch.nn.functional.scaled_dot_product_attention(q, k, v, is_causal=True)
                torch.cuda.synchronize()
            print(N, be, f"{(time.time()-t)/10*1e3:.1f} ms",
                  f"{torch.cuda.max_memory_allocated()/2**20:.0f} MiB")
        except RuntimeError as e:
            print(N, be, "FAILED:", str(e)[:80])
```

Expect FLASH_ATTENTION to fail on sm75, MATH to use far more memory as N grows, and
EFFICIENT_ATTENTION to stay flat. Compute achieved TFLOP/s = `2 * N^2 * 128 * 12 / t` (causal)
and compare with 65 TFLOPS.

**Ex 5 (Kaggle T4, 1-2 h, optional): a community FA kernel on Turing.** Build
[flash-attention-turing](https://github.com/ssiu/flash-attention-turing) (`pip install -v .`), run its
`pytest -q`, and add it as a fourth row to Ex 4. Read its forward kernel and map each part to the
section 3.2 diagram; this is the closest public model for ULIE's `cuda.flash_own`. Its licence is not
stated on the README: **read only, do not copy code into ULIE** until that is clear (ADR-0022).

## 11. Quiz

1. Does FlashAttention change the number of FLOPs or the output of attention?
2. In online softmax, what happens to `l` and `o` when a new block has a larger max?
3. Why does naive prefill attention for Qwen2.5-1.5B at N = 4,096 on a T4 spend more time on memory
   than on maths?
4. Why is plain FA a poor fit for decode at batch 1, and what fixes it?
5. Name two reasons ULIE cannot simply link upstream FA2 for its T4 path.
6. Chunk 2 of a prompt starts at position 512. Which keys may query 10 of this chunk see under a
   causal mask?

<details>
<summary>Answers</summary>

1. Neither, for the forward pass: same maths, exact output (up to floating-point rounding). It
   reduces HBM traffic and memory. The backward pass adds FLOPs through recomputation.
2. Both are multiplied by `alpha = exp(m_old - m_new)` before the new block's terms are added.
3. Writing and reading S and P moves about 1.6 GB per layer (about 5 ms at 320 GB/s) while the maths
   is about 52 GFLOP (about 0.8 ms at 65 TFLOPS).
4. One query per sequence gives too few Q tiles to fill the SMs. Split the KV length into chunks
   (Flash-Decoding / split-KV) and merge the partial results with their log-sum-exp.
5. FA2 does not support Turing (sm75); its paged KV needs pages in multiples of 256 while ULIE uses
   small pages; also it is a Python/PyTorch extension build, while ULIE is C++ only (D9).
6. Keys at positions 0 to 522 (absolute position 512 + 10), including the cached prefix.

</details>

## 12. Sources

All checked 2026-11-25 unless marked.

- Dao et al., FlashAttention, [arXiv 2205.14135](https://arxiv.org/abs/2205.14135) (PDF text read for Theorem 2, Figure 1, A100 figures)
- Dao, FlashAttention-2, [arXiv 2307.08691](https://arxiv.org/abs/2307.08691)
- Shah et al., FlashAttention-3, [arXiv 2407.08608](https://arxiv.org/abs/2407.08608)
- Zadouri et al., FlashAttention-4, [arXiv 2603.05451](https://arxiv.org/abs/2603.05451); [Tri Dao blog](https://tridao.me/blog/2026/flash4/) (not read in full)
- Milakov and Gimelshein, Online normalizer calculation for softmax, [arXiv 1805.02867](https://arxiv.org/abs/1805.02867)
- Rabe and Staats, [arXiv 2112.05682](https://arxiv.org/abs/2112.05682) (not re-read)
- Flash-Decoding, [Stanford CRFM blog](https://crfm.stanford.edu/2023/10/12/flashdecoding.html)
- Ye et al., FlashInfer, [arXiv 2501.01005](https://arxiv.org/abs/2501.01005); [repo](https://github.com/flashinfer-ai/flashinfer) (sm75 claim per [recommended-stack](../../recommended-stack.md), checked 2026-11-24)
- FlashAttention repo README, [Dao-AILab/flash-attention](https://github.com/Dao-AILab/flash-attention); PyPI [flash-attn](https://pypi.org/project/flash-attn/), [flash-attn-4](https://pypi.org/project/flash-attn-4/)
- [flash-attention-turing](https://github.com/ssiu/flash-attention-turing)
- vLLM [attention backends](https://docs.vllm.ai/en/latest/design/attention_backends/)
- SGLang [attention backend](https://docs.sglang.io/docs/advanced_features/attention_backend)
- TensorRT-LLM [GPT attention](https://nvidia.github.io/TensorRT-LLM/legacy/advanced/gpt-attention.html) (search snippets only)
- llama.cpp [fattn.cu](https://github.com/ggml-org/llama.cpp/blob/master/ggml/src/ggml-cuda/fattn.cu), [server README](https://github.com/ggml-org/llama.cpp/blob/master/tools/server/README.md)
- LMDeploy TurboMind, [arXiv 2508.15601](https://arxiv.org/abs/2508.15601) (search summary only)
- PyTorch [SDPA doc](https://docs.pytorch.org/docs/2.15/generated/torch.nn.functional.scaled_dot_product_attention.html)
- Qwen2.5-1.5B-Instruct [config.json](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct/raw/main/config.json)
- NVIDIA [T4 datasheet](https://nvidia.com/content/dam/en-zz/Solutions/Data-Center/tesla-t4/t4-tensor-core-datasheet.pdf)
