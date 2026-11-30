# FlashInfer: attention engine and GPU kernel library

Research note, 2026-11-25, ULIE landscape study. External claims link a source "(checked 2026-11-25)";
anything not confirmed from a primary source is marked **unverified**.

Related ULIE docs: [D10](../../../decisions.md), [ADR-0004](../../../adr/0004-kernel-strategy-split-hybrid.md),
[ADR-0016](../../../adr/0016-paged-kv-cache-and-prefix-index.md), [ADR-0017](../../../adr/0017-token-budget-step-scheduler.md),
[recommended-stack §6](../../recommended-stack.md), [milestones §4 S1](../../../design-history/milestones.md), [risks RK-25](../../../risks.md).

---

## 1. Plain-English summary

- FlashInfer is an open-source (Apache-2.0) library of fast GPU kernels for LLM serving.
  Its core is **attention**, but it also ships sampling, RoPE, norms, MoE, GEMM and all-reduce kernels.
- It reads the KV cache in many shapes: **padded, ragged and paged** (a page table in CSR form).
- It splits attention work into **plan** (on the CPU, once per step) and **run** (on the GPU, once per layer).
  Planning balances work across GPU cores and keeps `run` CUDA-Graph-friendly.
- **Cascade attention** computes a shared prefix (a system prompt) once for many requests, then
  merges the partial results exactly with a log-sum-exp (LSE) formula.
- **Sorting-free sampling** does top-k / top-p / min-p without sorting the whole vocabulary.
- Kernels are **CUDA C++ templates** in `include/flashinfer/`. Python compiles the needed
  instances at first use (JIT) or downloads prebuilt ones (AOT cubins).
- It is used inside vLLM, SGLang, TensorRT-LLM (optional backend), MLC-LLM, TGI and LightLLM.
- For ULIE it is the **NVIDIA fast path** for attention, gated on spike S1 (C++ only, on a T4).

**Everyday analogy.** Think of a library (books = KV cache) where each reader's notes are spread
over many shelves (pages). A slow clerk walks to each shelf in order for every reader.
FlashInfer is a head librarian who, before opening time (plan), writes a route card for every
clerk so that all clerks finish at the same moment, and who reads a popular shared book
(shared prefix) aloud once to the whole room instead of once per reader (cascade).

---

## 2. The problem it solves

LLM serving has three attention shapes, and each needs a different kernel:

| Stage | Query tokens per request | Bound by | Why it is hard |
|---|---|---|---|
| Prefill | Hundreds to thousands | Compute (tensor cores) | Big matmuls; must tile well |
| Decode | 1 | Memory bandwidth | Reads all KV for one token; low arithmetic intensity |
| Append / spec-verify / chunked prefill | 2 to a few hundred | Either | Mixed; easy to get wrong |

Plus serving-specific mess: every request has a **different length**, the KV is **paged**
(non-contiguous), batches change every step, and CUDA Graphs want **fixed shapes**.

**Numbers (worked out by us, not measured):**

KV bytes per token = `2 (K and V) x layers x kv_heads x head_dim x bytes_per_elem`.

| Model | Layers | Q heads | KV heads | head_dim | KV per token (FP16) |
|---|---|---|---|---|---|
| Qwen2.5-1.5B | 28 | 12 | 2 | 128 | 2x28x2x128x2 = 28,672 B = **28 KiB** |
| Llama-3.1-8B | 32 | 32 | 8 | 128 | 2x32x8x128x2 = 131,072 B = **128 KiB** |

(Shapes from the models' Hugging Face `config.json`; **unverified** in this pass.)

Decode step on a **T4** (about 320 GB/s, 16 GB) with Qwen2.5-1.5B, batch 32, 2,048 tokens each:

- KV read per step = 32 x 2,048 x 28 KiB = **1.75 GiB** (~**5.9 ms**); FP16 weights ~3.1 GB (~**9.7 ms**).
- So attention is about **38%** of the step, and it grows linearly with context. A kernel that
  reaches only 40% of bandwidth makes that 5.9 ms into about 15 ms.

The original FlashInfer post reports that a CUDA-core GQA decode kernel reaches only "40%+" of
bandwidth, and that a tensor-core version and better scheduling fix this
([intro blog](https://flashinfer.ai/2024/02/02/introduce-flashinfer.html), checked 2026-11-25).

Shared prefixes waste most: 128 requests sharing a 32K-token prompt read it 128 times per step; cascade reads it once.

---

## 3. How it works, step by step

### 3.1 The page table (CSR format)

FlashInfer stores the paged KV as one big pool of pages, and three int32 arrays per batch
([KV layout docs](https://docs.flashinfer.ai/tutorials/kv_layout.html), checked 2026-11-25):

```
kv_indptr       [batch+1]   prefix sum of page counts per request
kv_indices      [nnz_pages] page ids, all requests concatenated
kv_last_page_len[batch]     tokens used in each request's last page (1..page_size)

kv_len[i] = page_size * (kv_indptr[i+1] - kv_indptr[i] - 1) + kv_last_page_len[i]
```

Worked example, `page_size = 16`, three requests of 40, 16 and 5 tokens:

```
request 0: 40 tokens -> 3 pages  (16 + 16 + 8)   pages {7, 2, 9}
request 1: 16 tokens -> 1 page   (16)            pages {4}
request 2:  5 tokens -> 1 page   (5)             pages {11}

kv_indptr        = [0, 3, 4, 5]
kv_indices       = [7, 2, 9, 4, 11]
kv_last_page_len = [8, 16, 5]
check: kv_len[0] = 16*(3-0-1) + 8 = 40   OK
```

Page memory layout: NHD `[pages, page_size, kv_heads, head_dim]` (default, matches the K/V
projection output) or HND `[pages, kv_heads, page_size, head_dim]` (better for FP8). The docs
say there is no big speed difference for FP16, and warn that **int64 index arrays cause indexing errors**
(same source). In C++ this is `flashinfer::paged_kv_t<DType, IdType>` in `include/flashinfer/page.cuh`
([page.cuh](https://github.com/flashinfer-ai/flashinfer/blob/main/include/flashinfer/page.cuh), checked 2026-11-25).

Ragged tensors (prefill Q/K/V) use the same idea: one `indptr` of length `batch+1`, data
`[indptr[-1], heads, head_dim]`, no padding.

### 3.2 Attention with online softmax and attention states

For one query `q` over key/value positions `I`:

```
s_i   = (q . k_i) / sqrt(d)                       scores
m     = max_i s_i                                 running max (stability)
LSE(I)= m + log( sum_i exp(s_i - m) )             log-sum-exp
o(I)  = sum_i exp(s_i - LSE(I)) * v_i             normalised output
```

The pair `(o(I), LSE(I))` is an **attention state**. Two disjoint states merge exactly ([cascade blog](https://flashinfer.ai/2024/02/02/cascade-inference.html), checked 2026-11-25):

```
o(I u J)   = ( o(I) e^{LSE(I)} + o(J) e^{LSE(J)} ) / ( e^{LSE(I)} + e^{LSE(J)} )
LSE(I u J) = log( e^{LSE(I)} + e^{LSE(J)} )
```

The merge is **associative and commutative**. This one operator powers three features:

1. **Split-K decode**: a long sequence is cut into chunks, each block computes a state, then a
   merge kernel combines them (`MergeStates` / `VariableLengthMergeStates` in
   [decode.cuh](https://github.com/flashinfer-ai/flashinfer/blob/main/include/flashinfer/attention/decode.cuh), checked 2026-11-25).
2. **Cascade attention**: shared prefix state + unique suffix state.
3. **Load balancing**: long requests are split so every SM gets equal work.

Tiny worked merge: chunk A has scores {1, 2}, chunk B has {3}, values v1=10, v2=20, v3=30 (1-D).
- LSE(A) = log(e^1 + e^2) = 2.3133; o(A) = (e^1*10 + e^2*20)/(e^1+e^2) = 17.31.
- LSE(B) = 3; o(B) = 30.
- Merge: weights e^2.3133 = 10.107 and e^3 = 20.086 -> o = (10.107*17.31 + 20.086*30)/30.193 = **25.75**.
- Direct: (e^1*10 + e^2*20 + e^3*30)/(e^1+e^2+e^3) = 777.8/30.19 = **25.76**. Same (rounding).

### 3.3 GQA decode on tensor cores

Llama-3.1-8B has 32 query heads and 8 KV heads: group size 4. In decode, the 4 query heads of a
group read the **same** K/V. FlashInfer can treat those 4 queries as a tiny "prefill" and run them
on tensor cores (`use_tensor_cores=True`), which loads each KV tile once for the whole group
([intro blog](https://flashinfer.ai/2024/02/02/introduce-flashinfer.html); [API docs](https://docs.flashinfer.ai/api/attention.html), checked 2026-11-25).

Arithmetic intensity per KV token per KV head (FP16):

```
FLOPs = group * head_dim * 2 (QK) + group * head_dim * 2 (PV) = 4*128*2 + 4*128*2 = 2048
Bytes = (K + V) * head_dim * 2 B = 2 * 128 * 2 = 512
Intensity = 2048 / 512 = 4 FLOP/byte
T4 ridge point ~ 65 TFLOPS / 320 GB/s ~ 200 FLOP/byte   -> deeply memory-bound
```

So decode speed = how close you get to 320 GB/s. Tensor cores help by cutting instruction overhead
and register pressure, not by adding FLOPs. Qwen2.5-1.5B has group size 6, so it gains more.

### 3.4 Plan / run and load balancing

```
 per scheduler step (CPU)                 per layer (GPU), x num_layers
 ------------------------                 ------------------------------
 kv_indptr, last_page_len  --plan()-->    run(q, paged_kv) --> o, lse
   - choose split-KV chunk size            uses the same plan for all layers
   - assign (request, chunk) tiles         fixed grid size -> CUDA Graph OK
   - write tile lists to int workspace
   - copy to GPU once (page-locked buf)
```

`plan()` is called once per step with the page table and shapes; `run()` is called per layer
and reuses the plan. A float workspace (about **128 MB** recommended) holds split-K partial
results; it must be zeroed once and 16-byte aligned. With `use_cuda_graph=True` the index arrays
live in fixed buffers that the caller owns and the batch size must stay fixed
([API docs](https://docs.flashinfer.ai/api/attention.html), checked 2026-11-25). The paper calls
this "load-balanced scheduling ... compatible with CUDA Graphs"
([arXiv 2501.01005](https://arxiv.org/abs/2501.01005), checked 2026-11-25).

### 3.5 JIT and templates

Each kernel is a C++ template over head dim, dtypes, position encoding, mask mode and an
"attention variant" (a small functor for logits soft-cap, ALiBi, sliding window, custom masks).
The Python package renders a Jinja config (for example `batch_decode_customize_config.jinja` ->
`batch_decode_config.inc`), compiles it with nvcc on first use, and caches the `.so`; or it
downloads prebuilt cubins (`flashinfer download-kernels`)
([csrc/](https://github.com/flashinfer-ai/flashinfer/tree/main/csrc); [install docs](https://docs.flashinfer.ai/installation.html), checked 2026-11-25).

### 3.6 Sorting-free sampling

Normal top-p: softmax, **sort** 150K logits, prefix-sum, cut, sample. FlashInfer instead uses
rejection sampling with a pivot: draw a token by inverse-transform sampling among tokens above the
pivot, raise the pivot to that token's probability, stop when the rule (top-k count, top-p mass,
min-p threshold) is met. The **dual-pivot** version (v0.2.3) halves the range each round, so the
worst case is O(log(1/eps)) rounds. In vLLM on 1xH100 it cut total sampling time by more than 50%
([sampling blog](https://flashinfer.ai/2025/03/10/sampling.html), checked 2026-11-25).

---

## 4. Key papers and history

| Year | Work | Idea |
|---|---|---|
| 2018 | Milakov & Gimelshein, "Online normalizer calculation for softmax" ([arXiv 1805.02867](https://arxiv.org/abs/1805.02867)) | One-pass softmax: the maths behind attention states |
| 2022 | Dao et al., FlashAttention ([arXiv 2205.14135](https://arxiv.org/abs/2205.14135)) | Tiled, IO-aware exact attention |
| 2023 | Kwon et al., PagedAttention / vLLM ([arXiv 2309.06180](https://arxiv.org/abs/2309.06180)) | Paged KV cache with block tables |
| 2023 | Dao, FlashAttention-2 ([arXiv 2307.08691](https://arxiv.org/abs/2307.08691)) | Better work split; Ampere+ only |
| 2023 | Flash-Decoding (Dao et al. blog, PyTorch) | Split-K over the KV for long-context decode |
| Jan 2024 | FlashInfer first public release + intro blog ([blog](https://flashinfer.ai/2024/02/02/introduce-flashinfer.html)) | Prefill/decode/append over padded, ragged and paged KV; GQA on tensor cores |
| Feb 2024 | Cascade inference ([blog](https://flashinfer.ai/2024/02/02/cascade-inference.html)) | LSE merge of shared-prefix and suffix states |
| 2024 | FlashAttention-3 ([arXiv 2407.08608](https://arxiv.org/abs/2407.08608)) | Hopper async + FP8; FlashInfer adds an `fa3` backend |
| Jan 2025 | Ye et al., "FlashInfer: Efficient and Customizable Attention Engine for LLM Inference Serving", **MLSys 2025** ([arXiv 2501.01005](https://arxiv.org/abs/2501.01005)) | Block-sparse KV format, composable formats, JIT templates, load-balanced scheduling |
| Mar 2025 | Sorting-free sampling ([blog](https://flashinfer.ai/2025/03/10/sampling.html)) | Dual-pivot rejection sampling for top-k/p, min-p |
| Oct 2025 | v0.4.0: Blackwell support (README) | trtllm-gen, CuTe DSL kernels |
| Apr 2026 | FlashInfer on ROCm 0.5.3+amd.1 ([AMD blog](https://rocm.blogs.amd.com/artificial-intelligence/flashinfer-release2/README.html)) | AMD port: decode + FA2-style prefill on MI300X/MI355X |
| Nov 2026 | **v0.7.6** released 2026-11-25 ([PyPI](https://pypi.org/project/flashinfer-python/)) | Current release (ULIE's stack pinned 0.7.5.post1 on 2026-11-24) |

All links checked 2026-11-25. The Flash-Decoding blog link was not re-fetched (**unverified** URL).

---

## 5. How engines use it

| Engine | Uses FlashInfer? | How / where | Default? |
|---|---|---|---|
| vLLM | Yes, backend `FLASHINFER` | Native path for CC 8.x-9.x, XQA path on 9.0, trtllm-gen on 10.x; FP16/BF16 models; FP8/NVFP4 KV; head sizes 64/128/256/512; also FlashInfer sampler | Priority 1 on Blackwell; priority 2 (after FlashAttention) on Ampere/Hopper ([vLLM backends](https://docs.vllm.ai/en/latest/design/attention_backends/)). Source: `vllm/v1/attention/backends/flashinfer.py` |
| SGLang | Yes, `--attention-backend flashinfer` (MHA and MLA) | Page size > 1, FP8 KV, spec decoding topk>=1, sliding window | Default on Ampere/Ada; Hopper defaults to `fa3`; Blackwell to `trtllm_mha` ([SGLang backends](https://docs.sglang.io/advanced_features/attention_backend.html)) |
| TensorRT-LLM (PyTorch flow) | Optional, `attn_backend="flashinfer"` | Paged KV + in-flight batching; TRT-LLM's own backend has everything FlashInfer has plus fused-QKV input and FP8 output | No, `TRTLLM` is default ([TRT-LLM attention](https://nvidia.github.io/TensorRT-LLM/torch/attention.html)). Note: the flow also goes the other way: FlashInfer now wraps TRT-LLM's `trtllm-gen` and XQA kernels |
| llama.cpp | No | Own ggml CUDA/HIP flash-attention kernels over its own KV layout | n/a (see [llama-cpp note](../../engines/llama-cpp.md)) |
| LMDeploy | No (PyTorch engine) | Own Triton kernels: `pagedattention.py`, `flashattention.py`, `fill_kv_cache.py` ([kernels dir](https://github.com/InternLM/lmdeploy/tree/main/lmdeploy/pytorch/kernels/cuda)); TurboMind has own CUDA kernels | n/a |
| MLC-LLM, TGI, LightLLM, ScaleLLM, LoRAX | Yes | Listed as adopters in the README ([repo](https://github.com/flashinfer-ai/flashinfer)) | Varies (**unverified** per engine) |
| ROCm (AMD) | Fork | `ROCm/flashinfer` 0.5.3+amd.1 on gfx942/gfx950 ([AMD blog](https://rocm.blogs.amd.com/artificial-intelligence/flashinfer-release2/README.html)) | n/a |

All checked 2026-11-25.

**Key differences in how they integrate:**
- vLLM and SGLang call the Python wrappers (`BatchDecodeWithPagedKVCacheWrapper`,
  `BatchPrefillWithPagedKVCacheWrapper`, ...) and build `kv_indptr / kv_indices` from their own
  block tables each step. SGLang uses page size 1 for its radix cache in many paths.
- vLLM picks FlashInfer per architecture; on Hopper it prefers FlashAttention-3.
- Nobody we found uses FlashInfer from pure C++ without Python today. The C++ entry points
  exist (`include/flashinfer/*.cuh`), but the glue in `csrc/` is TVM-FFI + Jinja-generated configs
  ([csrc/batch_decode.cu](https://github.com/flashinfer-ai/flashinfer/blob/main/csrc/batch_decode.cu), checked 2026-11-25).
  The old CMake C++ tests/benches (`src/`, top-level `CMakeLists.txt`) are **no longer in the repo**
  top level; the build is `pyproject.toml` + `build_backend.py` ([repo tree](https://github.com/flashinfer-ai/flashinfer/tree/main), checked 2026-11-25).

---

## 6. Hardware and model requirements / limits

| Item | Value | Source (checked 2026-11-25) |
|---|---|---|
| GPUs | SM75 (T4, RTX 20), SM80/86, SM89, SM90, SM100/103, SM110, SM120/121 | [README](https://github.com/flashinfer-ai/flashinfer) |
| Caveat | "Not all features are supported across all compute capabilities"; BF16 GEMM needs SM10.0+ | README |
| OS | Linux only | [install docs](https://docs.flashinfer.ai/installation.html) |
| CUDA | 12.9, 13.0 (13.4 preview) wheels | install docs, PyPI |
| Python / torch | Python 3.10-3.14; the Python package needs PyTorch | install docs |
| Index dtype | int32 only for indptr/indices/last_page_len | KV layout docs |
| Head dims (vLLM's use) | 64, 128, 256, 512 | vLLM backends page |
| KV dtypes | FP16, BF16, FP8 (E4M3/E5M2), NVFP4 on Blackwell | vLLM backends page |
| Workspace | ~128 MB float workspace, zeroed, 16-B aligned | API docs |
| Licence | Apache-2.0 | README |

**T4-specific limits (our reading):**
- T4 tensor cores do FP16 and INT8, not BF16 or FP8. So on a T4 use **FP16 KV and FP16
  activations**. BF16 models must be cast to FP16 (watch for overflow in some models).
- FP8 KV kernels may still run on sm75 via conversion, but with no FP8 maths there is little gain (**unverified**).
- T4 shared memory per block is 64 KB, smaller than Ampere's; large head dims (256/512) and
  big tiles may fail. A vLLM forum report shows Triton attention failing on sm75 with head_dim 512
  for this reason ([vLLM forum](https://discuss.vllm.ai/t/title-outofresources-shared-memory-98304-65536-on-turing-sm75-global-attention-layers-with-head-dim-512/2990), checked 2026-11-25).
- PDL (`griddepcontrol`) paths are guarded to sm90+ in `decode.cuh`, so they compile away on sm75.
- Which exact FlashInfer kernels pass on sm75 from C++ is **unverified**: this is spike S1.
- vLLM's FlashInfer backend lists only CC 8.x+; that is vLLM's limit, not FlashInfer's.

**Model limits:** standard MHA/GQA/MQA, MLA (DeepSeek), sliding window, logit soft-cap, ALiBi,
custom masks, block-sparse. Linear attention / Mamba layers are separate kernels (`gdn/`, `mamba/`
directories exist in `include/flashinfer/`; maturity **unverified**).

---

## 7. Measured gains, and when it does NOT help

| Claim | Conditions | Source (checked 2026-11-25) |
|---|---|---|
| 29-69% lower inter-token latency vs compiler backends | Serving benchmark in the paper | [arXiv 2501.01005](https://arxiv.org/abs/2501.01005) |
| 28-30% lower latency for long-context inference | Paper's long-context setup | same |
| 13-17% speedup with parallel generation | Shared-prefix / n>1 sampling | same |
| Up to 31x vs vLLM PagedAttention kernel; 26x vs FlashInfer non-cascade | H100 SXM, Llama2-7B shapes (32 heads, d=128), page 16, **32K shared prefix, batch >= 128, suffix <= 256** | [cascade blog](https://flashinfer.ai/2024/02/02/cascade-inference.html) |
| ~3x faster batch GQA decode vs vLLM PagedAttention (batch 64); 2-3x overall | A100/H100, vLLM 0.2.6 era | [intro blog](https://flashinfer.ai/2024/02/02/introduce-flashinfer.html) |
| FP8 decode up to 2x faster than FP16 | Same era | same |
| > 50% less sampling time | vLLM, 1xH100, three models | [sampling blog](https://flashinfer.ai/2025/03/10/sampling.html) |

No published numbers on a **T4** were found. Treat all of the above as "datacentre GPU, 2024-2025
baseline" claims; vLLM's own kernels have improved since.

**When it does NOT help (or helps little):**
- **Batch 1, short context**: weights dominate the step (9.7 ms vs < 1 ms of KV in our T4 example).
  A faster attention kernel barely moves tokens/s.
- **Cascade with short shared prefix or long unique suffixes**: the gain shrinks as the suffix
  dominates (cascade blog). Also adds a merge kernel per layer.
- **Non-NVIDIA hardware** (CPU, Apple, Intel) and AMD without the ROCm fork.
- **When the Python/JIT runtime is not allowed** (ULIE's one C++ binary, D9): you pay the cost of
  doing the code generation and instantiation yourself.
- **Prefill on Hopper/Blackwell**: engines often prefer FA3 / trtllm-gen there; FlashInfer may
  itself dispatch to those (backend `auto`).
- **Sampling with small vocabularies or greedy decoding**: nothing to sort anyway.

---

## 8. Pitfalls and common bugs

| Pitfall | What goes wrong | How to avoid |
|---|---|---|
| int64 index arrays | Silent wrong indexing (docs warn) | Always int32 `indptr`, `indices`, `last_page_len` |
| `last_page_len = 0` | Must be in 1..page_size; 0 breaks the length formula | When a page is exactly full, store `page_size`, not 0 |
| Plan reused after the batch changed | Kernel reads stale tiles -> garbage or OOB | Re-plan every step when indptr changes; plan before the first layer |
| Workspace not zeroed / too small | Wrong split-K results or crash | Allocate once at startup (ULIE WL-03), zero once, size from the docs (~128 MB) |
| CUDA Graph capture with varying batch | Replays a wrong plan | `use_cuda_graph=True`, fixed caller-owned buffers, one graph per padded batch size |
| K and V stride mismatch | `run` rejects or reads wrong data (`csrc/batch_decode.cu` checks this) | Same layout for K and V pools |
| NHD vs HND confusion | Transposed heads, plausible-looking but wrong output | One layout constant in ULIE; test against a CPU reference |
| BF16 on T4 | No BF16 tensor cores; slow or unsupported | FP16 on sm75; BF16 only on sm80+ |
| Version mismatch of JIT cache / cubins | Slow first call or ignored kernels | Pin exact version; re-download kernels after upgrades |
| Head-dim / group-size not instantiated | Missing symbol or dispatch error | Instantiate exactly the (head_dim, dtype, group) set your models use |
| Float non-associativity in sampling prefix sums | Non-monotonic CDF -> invalid token (sampling blog caveat) | Use the library's handling; test with fixed seeds |
| RoPE applied twice | FlashInfer can fuse RoPE (`pos_encoding_mode`); if the model already applied it, keys are rotated twice | Set RoPE mode to none when ULIE applies RoPE in its own kernel |
| Fast-moving API | 0.7.x releases weekly (PyPI shows 7 releases in Nov 2026) | Pin by commit hash, keep a tiny C++ wrapper, re-run the grid on every bump |

---

## 9. How ULIE should do it

**Position (already decided):** D10 / ADR-0004 say: own paged decode kernel is a Must; FlashInfer
is the NVIDIA fast path **only if spike S1 passes**; own simple prefill is the fallback; the
page-table format is "CSR int32 (indptr, indices, last_page_len), FlashInfer-compatible"
([recommended-stack §2](../../recommended-stack.md), [architecture §4.2](../../../design-history/architecture.md), ADR-0016).
This note supports that position and adds three facts:

1. FlashInfer no longer ships a CMake C++ build; the C++ route is **headers + our own launcher**.
2. Its `plan/run` split maps cleanly onto ULIE's `StepPlan -> Executor` (ADR-0017).
3. v0.7.6 is out (2026-11-25); pin by commit, not by "latest".

**Design sketch:**

```
 Scheduler (ADR-0017)                       Executor / ModelRunner
 ---------------------                      ----------------------
 StepPlan {req ids, q lens, block tables}
        |
        v
 PageTableBuilder  (one, shared)  ---> int32 kv_indptr / kv_indices / kv_last_page_len
        |                                  (host pinned -> device, once per step)
        v
 AttentionBackend::plan(step)     (once per step)
        |      ops registry picks: own_paged_decode | flashinfer_decode | cpu_ref
        v
 for layer in layers:
     qkv = gemm(...); rope(...); kv_write(...)       (own kernels)
     AttentionBackend::run(layer, q, kv_pool) -> o   (same plan, every layer)
```

```cpp
// src/backends/cuda/attention/flashinfer_backend.cu  (sketch, unverified API details)
#include <flashinfer/attention/scheduler.cuh>   // DecodePlan, DecodePlanInfo
#include <flashinfer/attention/decode.cuh>      // BatchDecodeWithPagedKVCacheDispatched
#include <flashinfer/attention/default_decode_params.cuh>
#include <flashinfer/attention/variants.cuh>    // DefaultAttention
// Explicit instantiations ONLY for: head_dim {64,128} x half x group {1..8} x PosEncoding::kNone.
// No TVM-FFI, no Jinja: we write the few instantiations by hand (what the .jinja would generate).
```

**Rules for ULIE:**
- FlashInfer lives **only** behind `AttentionBackend`; the ops registry chooses at load time
  (op x dtype x capability). Every call has a CPU-reference twin in the shared grid (M3 exit 3).
- **One** page-table builder feeds own kernels and FlashInfer (RK-25 mitigation).
- Workspace (float + int + pinned host) reserved before KV sizing (WL-03).
- RoPE and KV write stay **own kernels** (ADR-0004); FlashInfer gets `PosEncodingMode::kNone`.
- Sampling stays own (ADR-0004); FlashInfer's sampler is used only as a speed/quality comparison.
- Cascade attention: not in v1. ULIE's prefix cache (M3) shares **pages**, which already saves memory;
  cascade saves **bandwidth** on top. Revisit with the radix index (E6.6, after v1.0).
- Licence Apache-2.0 (matches D5): NOTICE + SBOM. AMD: own kernels, later CK/aiter; `ROCm/flashinfer` is a Could at the MI300X milestone.

**Which milestone:**

| When | What | Link |
|---|---|---|
| Phase 0b | S1 add-on (half day, optional): headers compile on sm_75, one paged decode + one prefill match CPU ref in FP16 | [milestones §4](../../../design-history/milestones.md), RK-25 |
| M3 (E3.3) | FR-G11 (Should): FlashInfer decode/prefill path behind `AttentionBackend`; own-vs-library table | [plan/mvp.md](../../../design-history/mvp.md) |
| M4 | CUDA Graph mode (fixed buffers), FP8 KV on L4 (sm89) via FlashInfer as comparison | [milestones](../../../design-history/milestones.md) |
| After v1.0 | Cascade attention with the radix index; POD (fused prefill+decode) study | E6.6 |

---

## 10. Hands-on exercises

Ex 1-2: laptop CPU (numpy). Ex 3-5: Kaggle T4 (GPU + internet on); whether the wheels install on Kaggle's driver is **unverified** (RK-13).

**Ex 1 (CPU): CSR page table + paged decode vs dense.**
```python
import numpy as np
P, H, D, G = 16, 2, 128, 6            # page_size, kv_heads, head_dim, group (Qwen2.5-1.5B)
lens = [40, 16, 5]
pool_k = np.random.randn(64, P, H, D).astype(np.float32)   # NHD pages
pool_v = np.random.randn(64, P, H, D).astype(np.float32)
# 1. build kv_indptr, kv_indices (random free pages), kv_last_page_len
# 2. for each request gather K,V via the page table -> [len, H, D]
# 3. q: [H*G, D]; for each q head h use kv head h//G; softmax(q.K^T/sqrt(D)) @ V
# 4. compare with attention on the contiguous K,V you started from (max abs err < 1e-5)
```

**Ex 2 (CPU): attention states and merge.** Split one request's KV into 3 random chunks,
compute `(o, lse)` per chunk, merge with the formula in 3.2 in two different orders, compare to
the full softmax. Then reproduce the tiny worked example (25.75).

**Ex 3 (Kaggle T4): install and smoke test.**
```bash
nvidia-smi; nvcc --version; python -c "import torch;print(torch.__version__, torch.version.cuda)"
pip install flashinfer-python==0.7.6       # pin; try 0.7.5.post1 if the stack pin is kept
flashinfer show-config
```
```python
import torch, flashinfer
q = torch.randn(12, 128, dtype=torch.half, device="cuda")       # 12 q heads
k = torch.randn(2048, 2, 128, dtype=torch.half, device="cuda")  # NHD, 2 kv heads
v = torch.randn_like(k)
o = flashinfer.single_decode_with_kv_cache(q, k, v)             # FP16 only on T4
ref = torch.softmax((q.view(2,6,128) @ k.permute(1,2,0)) / 128**0.5, -1) @ v.transpose(0,1)
print((o - ref.reshape(12,128)).abs().max())
```
Record: did it JIT-compile? How long was the first call? Any sm75 error? Write it into S1.

**Ex 4 (Kaggle T4): batch paged decode, bandwidth.** Use `BatchDecodeWithPagedKVCacheWrapper`
with a 128 MB zeroed workspace, page 16, batch 32, 2,048 tokens, Qwen2.5-1.5B head shapes.
Time `run()` with CUDA events (warm-up 10, measure 100). Compute
`achieved GB/s = KV bytes per layer / time` and compare to ~320 GB/s. Repeat with
`use_tensor_cores=True`. Expect memory-bound behaviour (section 3.3).

**Ex 5 (Kaggle T4): cascade.** With `MultiLevelCascadeAttentionWrapper` (2 levels), 64 requests
share a 4,096-token prefix and have 64-token suffixes. Compare time vs plain batch decode over
the full 4,160 tokens, then shrink the prefix to 256 and grow suffixes to 2,048 to see the
gain disappear. (API argument names: check the docs for your pinned version.)

**Stretch (S1 itself, T4):** compile a `.cu` that includes `flashinfer/attention/decode.cuh` with
`nvcc -std=c++17 -arch=sm_75 -I flashinfer/include -I flashinfer/3rdparty/cutlass/include`,
instantiate one decode for head_dim 128 / half, and check it against Ex 1's reference.
Needed include paths and the `Params` fields are **unverified**: read `csrc/batch_decode.cu` and
`default_decode_params.cuh` first.

---

## 11. Quiz

1. Write the formula for request i's KV length from FlashInfer's page table.
2. Why is GQA decode attention memory-bound even on tensor cores? Give the intensity for Llama-3.1-8B.
3. What two values make up an "attention state", and why is their merge useful in three places?
4. Why does FlashInfer split work into `plan()` and `run()`?
5. When does cascade attention give little or no gain?
6. Name two reasons FlashInfer cannot be dropped straight into ULIE's one-binary C++ build.

<details>
<summary>Answers</summary>

1. `kv_len[i] = page_size * (kv_indptr[i+1] - kv_indptr[i] - 1) + kv_last_page_len[i]`.
2. Each KV byte is used by only `group` query heads: 2048 FLOP / 512 B = 4 FLOP/B, far below the
   T4 ridge (~200 FLOP/B). Tensor cores cut overhead; bandwidth still limits.
3. The normalised output `o` and the log-sum-exp `LSE`. The merge is exact and associative, so it
   enables split-K decode, cascade (shared prefix + suffix) and load-balanced splitting.
4. Planning (tile assignment, split sizes) depends only on lengths, so it runs once per step on the
   CPU and is reused by all layers; `run` then has a fixed launch shape, which works with CUDA Graphs.
5. When the shared prefix is short, the batch is small, or unique suffixes are long (the suffix
   decode dominates); also when there is no shared prefix at all.
6. The repo builds via Python (`pyproject.toml`), with TVM-FFI glue and Jinja-generated configs
   compiled by JIT; there is no CMake C++ target. ULIE must write its own instantiations and
   launcher from the headers, and pin the version because the API changes fast.
</details>

---

## 12. Sources

All checked 2026-11-25 unless marked.

- FlashInfer repo, README, tree, headers (`page.cuh`, `attention/decode.cuh`) and `csrc/batch_decode.cu`:
  https://github.com/flashinfer-ai/flashinfer (and paths under it as linked above)
- PyPI release history (0.7.6 on 2026-11-25): https://pypi.org/project/flashinfer-python/
- Installation docs: https://docs.flashinfer.ai/installation.html
- KV layout docs: https://docs.flashinfer.ai/tutorials/kv_layout.html
- Attention API docs: https://docs.flashinfer.ai/api/attention.html
- Paper, Ye et al., MLSys 2025: https://arxiv.org/abs/2501.01005
- Intro blog (Feb 2024): https://flashinfer.ai/2024/02/02/introduce-flashinfer.html
- Cascade inference blog: https://flashinfer.ai/2024/02/02/cascade-inference.html
- Sorting-free sampling blog: https://flashinfer.ai/2025/03/10/sampling.html
- vLLM attention backends: https://docs.vllm.ai/en/latest/design/attention_backends/
- SGLang attention backends: https://docs.sglang.io/advanced_features/attention_backend.html
- TensorRT-LLM attention (PyTorch flow): https://nvidia.github.io/TensorRT-LLM/torch/attention.html
- LMDeploy PyTorch kernels: https://github.com/InternLM/lmdeploy/tree/main/lmdeploy/pytorch/kernels/cuda
- FlashInfer on ROCm (AMD blog, Apr 2026): https://rocm.blogs.amd.com/artificial-intelligence/flashinfer-release2/README.html
- vLLM forum, sm75 shared-memory limit: https://discuss.vllm.ai/t/title-outofresources-shared-memory-98304-65536-on-turing-sm75-global-attention-layers-with-head-dim-512/2990
- Background papers in section 4 (arxiv.org; not re-fetched in this pass).
- ULIE internal: decisions.md D10; adr/0004, 0016, 0017; research/recommended-stack.md; plan/milestones.md; risks.md RK-25, WL-03.
