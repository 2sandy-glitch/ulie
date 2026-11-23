# Domain 5: Memory management and KV cache

**Priority:** Critical · **Status:** ✅ researched 2026-11-24 (draft, awaiting owner review) · **Feeds PRD sections:** Functional (KV cache); Architecture; Non-functional

Scope as given: [brief.md, domain 5](../brief.md). This note holds the analysis.

## Plain-English summary
- The **KV cache** is the model's short-term memory. Every token in every live request keeps a key and a value vector for every layer. It grows with each generated token, and it, not the weights, decides how many users fit on one GPU.
- Size per token = `2 × layers × kv_heads × head_dim × bytes`. For our models in fp16: **Qwen2.5-1.5B = 28 KiB**, **Qwen2.5-7B = 56 KiB**, **Llama-3.1-8B = 128 KiB** per token. One 128K-token Llama-3.1-8B request needs 16 GiB of KV: more than a whole T4.
- **Paging** (vLLM's PagedAttention) cuts the cache into fixed blocks of tokens, like OS memory pages. Waste drops from 60-80% to under 4%. Every serious engine does this now; we should too.
- **Block size** is a trade-off: small blocks waste less memory and share prefixes better; large blocks make kernels faster. The vLLM paper picked 16; vLLM itself moved its default to **64** in v0.34.0 (Nov 2026). We should make it a setting and measure.
- **Prefix caching:** reuse the KV of a shared prompt start (system prompt, chat history). Two designs: a **hash per full block** (vLLM: simple, O(1) lookup) or a **radix tree** (SGLang, TensorRT-LLM: finer-grained, enables cache-aware scheduling). Start with the hash design.
- **KV quantization** halves (int8/FP8) or quarters (4-bit) the cache. A T4 has no FP8 hardware, so **int8 per-token-head** is the first variant to build; FP8 comes on an L4 or newer.
- **R2 (own kernels vs reuse):** the KV cache *manager* (allocator, block tables, prefix cache, eviction, admission) is CPU-side logic with no kernels at all, and it is the most valuable part to build ourselves. For the attention *kernels* that read the paged cache, the evidence favours a **hybrid**: write our own simple paged-decode and int8-KV kernels (learning, correctness reference), behind an interface, and plug in **FlashInfer** (Apache-2.0, supports T4) for speed. Confidence: medium.

## Questions to answer
- KV size formula applied to our target models (table: model × context × batch × dtype)
- PagedAttention block design; block size trade-offs
- Prefix caching designs: hash blocks (vLLM) vs radix tree (SGLang)
- Eviction policies; KV quantization (int8, FP8, KIVI); CPU offloading
- Fragmentation and memory pooling; admission control based on memory estimates
- Results already measured in llm-serving-on-cpu that carry over
- **R2:** for the memory/attention path, which kernels do we build and which do we reuse?

## Sources
Papers (primary):
- Kwon et al., *Efficient Memory Management for LLM Serving with PagedAttention*, SOSP 2023: https://arxiv.org/abs/2309.06180 (HTML: https://arxiv.org/html/2309.06180)
- Zheng et al., *SGLang: Efficient Execution of Structured LM Programs* (RadixAttention): https://arxiv.org/abs/2312.07104
- Liu et al., *KIVI: tuning-free asymmetric 2-bit KV quantization*: https://arxiv.org/abs/2402.02750
- Hooper et al., *KVQuant*, NeurIPS 2024: https://arxiv.org/abs/2401.18079
- Zhang et al., *H2O: Heavy-Hitter Oracle*: https://arxiv.org/abs/2306.14048
- Xiao et al., *StreamingLLM (attention sinks)*: https://arxiv.org/abs/2309.17453
- Prabhu et al., *vAttention: dynamic memory management without PagedAttention*, ASPLOS 2025: https://arxiv.org/abs/2405.04437

Engine docs and source (primary):
- vLLM prefix caching design: https://docs.vllm.ai/en/latest/design/prefix_caching.html
- vLLM engine args: https://docs.vllm.ai/en/latest/configuration/engine_args/
- vLLM attention backends: https://docs.vllm.ai/en/latest/design/attention_backends/
- vLLM quantized KV cache: https://docs.vllm.ai/en/latest/features/quantization/quantized_kvcache/
- vLLM optimization and preemption: https://docs.vllm.ai/en/latest/configuration/optimization/
- vLLM v0.34.0 release notes: https://github.com/vllm-project/vllm/releases/tag/v0.34.0
- vLLM KV offloading connector blog (Jan 2026): https://vllm.ai/blog/2026-01-08-kv-offloading-connector
- vLLM launch blog (2023): https://vllm.ai/blog/2023-06-20-vllm
- SGLang server arguments: https://docs.sglang.io/advanced_features/server_arguments.html
- SGLang HiCache design: https://docs.sglang.io/advanced_features/hicache_design.html
- SGLang RadixAttention blog (LMSYS, 2024): https://lmsys.org/blog/2024-01-17-sglang/
- TensorRT-LLM KV cache: https://nvidia.github.io/TensorRT-LLM/latest/features/kvcache.html
- llama.cpp server README: https://github.com/ggml-org/llama.cpp/blob/master/tools/server/README.md
- FlashInfer repo and KV layout: https://github.com/flashinfer-ai/flashinfer, https://docs.flashinfer.ai/tutorials/kv_layout.html
- FlashAttention repo: https://github.com/Dao-AILab/flash-attention
- LMCache repo: https://github.com/LMCache/LMCache
- NVIDIA, stream-ordered allocator: https://developer.nvidia.com/blog/using-cuda-stream-ordered-memory-allocator-part-1/
- Model configs: https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct, https://huggingface.co/Qwen/Qwen2.5-7B-Instruct, https://huggingface.co/unsloth/Meta-Llama-3.1-8B-Instruct (ungated mirror of the Meta config)

## Findings

### F1. The KV size formula, applied to our models
Formula from the brief: `M_KV = 2 × L × B × S × H_KV × D × bytes`. Values from each model's `config.json` (checked 2026-11-24, links above). Head dim = `hidden_size / num_attention_heads` when `head_dim` is absent.

| Model | Layers L | Q heads | KV heads H_KV | Head dim D | Max context | KV per token, fp16 | Weights, fp16 |
|---|---|---|---|---|---|---|---|
| Qwen2.5-1.5B | 28 | 12 | 2 | 128 | 32,768 | 28,672 B = **28 KiB** | ≈ 2.9 GiB (1.54B params) |
| Qwen2.5-7B | 28 | 28 | 4 | 128 | 32,768 | 57,344 B = **56 KiB** | ≈ 14.2 GiB (7.61B params) |
| Llama-3.1-8B | 32 | 32 | 8 | 128 | 131,072 | 131,072 B = **128 KiB** | ≈ 15.0 GiB (8.03B params) |

Parameter counts are from the model cards (unverified to the last digit; they only change the weights column slightly). GQA is why the numbers are small: Llama-3.1-8B with full MHA (32 KV heads) would need 512 KiB per token.

**KV for one batch, fp16, in GiB** (computed with the formula; S = tokens per sequence, B = sequences):

| Model | S = 4K, B = 1 / 8 / 32 | S = 8K, B = 1 / 8 / 32 | S = 32K, B = 1 / 8 / 32 | S = 128K, B = 1 |
|---|---|---|---|---|
| Qwen2.5-1.5B | 0.11 / 0.88 / 3.5 | 0.22 / 1.75 / 7.0 | 0.88 / 7.0 / 28 | n/a (32K max) |
| Qwen2.5-7B | 0.22 / 1.75 / 7.0 | 0.44 / 3.5 / 14 | 1.75 / 14 / 56 | n/a (32K native) |
| Llama-3.1-8B | 0.5 / 4.0 / 16 | 1.0 / 8.0 / 32 | 4.0 / 32 / 128 | 16 |

Other data types scale linearly: int8 or FP8 = × 0.5 (plus a few % for scales), 4-bit = × 0.25, 2-bit (KIVI) ≈ × 0.125 plus scales and a small full-precision window.

**What fits on hardware we can actually use.** Assumptions: usable memory 15 GiB (T4 16 GB), 22 GiB (L4 24 GB), 39 GiB (A100 40 GB); 1.5 GiB held back for activations, CUDA context and workspace; int4 weights ≈ 0.56 byte/param with scales. These are planning estimates, not measurements.

| Model, weights | GPU | KV budget | Tokens in cache, fp16 KV | Tokens, 8-bit KV | 4K-token sequences, fp16 / 8-bit |
|---|---|---|---|---|---|
| Qwen2.5-1.5B fp16 | T4 16 GB | ≈ 10.6 GiB | ≈ 398K | ≈ 796K | 97 / 194 |
| Qwen2.5-1.5B fp16 | L4 24 GB | ≈ 17.6 GiB | ≈ 660K | ≈ 1.32M | 161 / 322 |
| Qwen2.5-7B fp16 | T4 | **does not fit** | – | – | – |
| Qwen2.5-7B int8 | T4 | ≈ 6.4 GiB | ≈ 120K | ≈ 240K | 29 / 58 |
| Qwen2.5-7B int4 | T4 | ≈ 9.5 GiB | ≈ 178K | ≈ 356K | 43 / 86 |
| Qwen2.5-7B fp16 | L4 | ≈ 6.3 GiB | ≈ 118K | ≈ 237K | 28 / 57 |
| Llama-3.1-8B fp16 | T4 | **does not fit** | – | – | – |
| Llama-3.1-8B int4 | T4 | ≈ 9.3 GiB | ≈ 76K | ≈ 152K | 18 / 37 |
| Llama-3.1-8B fp16 | L4 | ≈ 5.5 GiB | ≈ 45K | ≈ 91K | 11 / 22 |
| Llama-3.1-8B fp16 | A100 40 GB | ≈ 22.5 GiB | ≈ 185K | ≈ 369K | 45 / 90 |

Take-aways:
- Qwen2.5-1.5B is the right first GPU model: it leaves most of a T4 for KV, so batching and paging effects are visible.
- 7B/8B models in fp16 need an L4 or bigger. On a T4 they need weight quantization (domain 7) first.
- Llama-3.1-8B has 2.3× the KV per token of Qwen2.5-7B (8 KV heads and 32 layers vs 4 and 28). With the same memory it serves less than half the tokens. Good material for a portfolio write-up.
- On the owner's laptop (14 GB RAM, CPU only): Qwen2.5-1.5B fp16 = 2.9 GiB weights + 0.88 GiB for a full 32K context. Comfortable for CPU tests.

### F2. Why paging: fragmentation numbers
- The vLLM paper measured that in earlier systems "only 20.4% - 38.2% of the KV cache memory is used to store the actual token states" ([paper §1](https://arxiv.org/html/2309.06180), checked 2026-11-24). The rest is lost to per-request reservation for `max_tokens`, internal fragmentation and external fragmentation.
- With PagedAttention "memory waste only happens in the last block of a sequence", "under 4%" ([vLLM blog](https://vllm.ai/blog/2023-06-20-vllm), checked 2026-11-24). Throughput rose 2-4× at the same latency vs FasterTransformer and Orca ([abstract](https://arxiv.org/abs/2309.06180), checked 2026-11-24).
- Sharing blocks across parallel samples / beam search cut memory "by up to 55%", "up to 2.2x" throughput ([vLLM blog](https://vllm.ai/blog/2023-06-20-vllm)).
- The cost: the paged kernel was 20-26% slower than FasterTransformer's contiguous kernel in the paper, though only the attention operator is affected ([paper §7.1](https://arxiv.org/html/2309.06180)). Modern kernels (FlashInfer, FlashAttention with a block table) have closed most of this gap (not re-measured here).
- **Alternative, vAttention:** keep KV contiguous in *virtual* memory and map physical pages on demand with CUDA virtual-memory APIs. Standard non-paged kernels then work unchanged. Reported up to 1.23× throughput over paged FlashAttention/FlashInfer kernels ([arXiv 2405.04437](https://arxiv.org/abs/2405.04437), ASPLOS 2025, checked 2026-11-24). Downside: tied to CUDA driver APIs; no equivalent on CPU; HIP and Windows behaviour unverified.

### F3. Block design and block size
How vLLM does it ([prefix caching design](https://docs.vllm.ai/en/latest/design/prefix_caching.html), checked 2026-11-24):
- All `KVCacheBlock` objects are **preallocated** in a block pool at start-up.
- Each block has a `ref_cnt` and links for a doubly linked **free queue**.
- Each request has an append-only block table (logical block → physical block).
- The kernel receives the block table and a slot mapping, and gathers K/V from scattered blocks.

FlashInfer's equivalent is a CSR-style page table: `kv_indptr` (per-request offsets), `kv_indices` (physical pages), `kv_last_page_len` (tokens in the last page). `page_size` is a free parameter. Layouts `NHD` (default) and `HND` ("friendlier for low-precision types like fp8"). Indices must be int32 ([FlashInfer KV layout](https://docs.flashinfer.ai/tutorials/kv_layout.html), checked 2026-11-24). This is a good, documented format to copy even if we write our own kernel.

Block size trade-offs:

| | Small blocks (1-16 tokens) | Large blocks (64-256 tokens) |
|---|---|---|
| Internal waste per sequence | ≈ (block − 1)/2 tokens on average: 7.5 tokens at 16 | 31.5 tokens at 64; 127.5 at 256 |
| Prefix-cache granularity | Fine: more hits (only *full* blocks are cached in vLLM) | Coarse: a prefix shorter than one block is never reused |
| Kernel efficiency | More indirections, smaller memory transactions | Fewer lookups, larger contiguous reads |
| Block-table size, metadata cost | Larger | Smaller |

Evidence:
- vLLM paper §7.2: "block sizes from 16 to 128 lead to the best performance" on ShareGPT; on short Alpaca prompts "16 and 32 work well". Too small under-uses GPU parallelism; too large raises fragmentation and lowers sharing. vLLM chose 16 ([paper](https://arxiv.org/html/2309.06180), checked 2026-11-24).
- **vLLM v0.34.0 (16 Nov 2026): "Default `--block-size` is 64 (was 16)"**; ROCm paged attention still uses 16 ([release notes](https://github.com/vllm-project/vllm/releases/tag/v0.34.0), checked 2026-11-24).
- SGLang default `--page-size 1`: one token per page, so radix matching is exact to the token ([server args](https://docs.sglang.io/advanced_features/server_arguments.html), checked 2026-11-24).
- TensorRT-LLM: `tokens_per_block` "must be a power of two greater than 1" ([TRT-LLM KV cache](https://nvidia.github.io/TensorRT-LLM/latest/features/kvcache.html), checked 2026-11-24).
- FlashAttention's `flash_attn_with_kvcache` requires "page_block_size must be a multiple of 256" ([FlashAttention README](https://github.com/Dao-AILab/flash-attention), checked 2026-11-24). vLLM's TRITON_ATTN and FLEX_ATTENTION backends require block size `%16` ([vLLM attention backends](https://docs.vllm.ai/en/latest/design/attention_backends/), checked 2026-11-24).

Worked waste example, Llama-3.1-8B, 32 live sequences: block 16 wastes ≈ 32 × 7.5 × 128 KiB ≈ 30 MiB; block 64 ≈ 126 MiB. Both are small next to a multi-GiB pool. So for our sizes, kernel speed and prefix granularity matter more than internal waste.

### F4. Prefix caching: hash vs radix tree

| | Hash per full block (vLLM) | Radix tree (SGLang; TensorRT-LLM) |
|---|---|---|
| Key | `hash(parent_hash, block_tokens, extra_keys)`; chained, so a block's hash covers the whole prefix | Token sequence on tree edges; children per divergence point |
| Granularity | Full blocks only | SGLang: one token (page size 1). TRT-LLM: blocks, with partial-block reuse on by default |
| Lookup | Walk the prompt block by block, dict lookup each | Walk the tree from the root, longest match |
| Eviction | LRU free queue of `ref_cnt = 0` blocks; when a request ends its blocks go to the tail in **reverse** order so the last (most specific) block is evicted first | LRU on leaf nodes, recursively (SGLang). TRT-LLM: priority 0-100 then LRU, leaf blocks only |
| Extras | Extra keys for LoRA ID, multimodal hashes, **cache salt** (tenant isolation) | Tree enables cache-aware scheduling (serve requests with the longest cached prefix first) |
| Complexity to build | Low: a hash map plus the free list we need anyway | Medium: tree splits/merges, lock-ref counts along paths |

Sources: [vLLM design](https://docs.vllm.ai/en/latest/design/prefix_caching.html); [LMSYS blog](https://lmsys.org/blog/2024-01-17-sglang/); [SGLang args](https://docs.sglang.io/advanced_features/server_arguments.html); [TRT-LLM KV cache](https://nvidia.github.io/TensorRT-LLM/latest/features/kvcache.html) (all checked 2026-11-24).

Details worth copying:
- **Hash choice is a security issue.** vLLM's default is `sha256`, chosen since v0.11 to address collision risk. `xxhash` is faster but non-cryptographic, and vLLM warns that collisions "could cause undefined behavior or leak private information in multi-tenant setups" ([engine args](https://docs.vllm.ai/en/latest/configuration/engine_args/), checked 2026-11-24). A cheap alternative for us: a fast 64-bit hash for lookup **plus a token-by-token compare on hit** (tokens are already stored per block). Collisions then cost only a miss, never wrong output. (This is our design idea, not taken from an engine.)
- **Cache salt** in the first block's hash lets tenants not share KV. That blocks timing side-channels ([vLLM design](https://docs.vllm.ai/en/latest/design/prefix_caching.html)).
- SGLang's eviction is now pluggable: `lru` (default), `lfu`, `slru`, `priority`, `tlru` and more. Its schedule policy list includes `lpm` (longest prefix match); the docs list `fcfs` as the default ([server args](https://docs.sglang.io/advanced_features/server_arguments.html), checked 2026-11-24).
- vLLM v0.34.0 added an opt-in "cache-aware admission ordering" (`--cache-aware-admission-window`) ([release notes](https://github.com/vllm-project/vllm/releases/tag/v0.34.0), checked 2026-11-24). So the hash design can also get cache-aware scheduling; the radix tree is not required for it.
- llama.cpp takes a simpler approach: per-slot prompt caching (`--cache-prompt`, on by default), a host-RAM prompt cache (`--cache-ram`, default 8192 MiB) and a unified KV buffer shared by all slots (`--kv-unified`) ([llama.cpp server README](https://github.com/ggml-org/llama.cpp/blob/master/tools/server/README.md), checked 2026-11-24).

### F5. Eviction and preemption
Two different things:
1. **Prefix-cache eviction:** freeing cached blocks no request is using (`ref_cnt = 0`). LRU is the standard in vLLM, SGLang and TRT-LLM (F4).
2. **Preemption:** taking blocks *from a running request* when the pool is full. vLLM V1: "the default preemption mode is `RECOMPUTE` rather than `SWAP`": the request is dropped and its prefill re-run later ([vLLM optimization](https://docs.vllm.ai/en/latest/configuration/optimization/), checked 2026-11-24). With prefix caching on, much of the recompute becomes cache hits if the blocks were not evicted yet.

**Lossy eviction inside a sequence** (drop unimportant tokens) is a research area, not a production default:
- H2O keeps "heavy hitter" tokens plus recent ones; with a 20% budget, up to 29× throughput over offloading baselines on OPT ([arXiv 2306.14048](https://arxiv.org/abs/2306.14048), checked 2026-11-24).
- StreamingLLM keeps the first few "attention sink" tokens plus a window; stable over 4M tokens, 22.2× faster than sliding-window recompute ([arXiv 2309.17453](https://arxiv.org/abs/2309.17453), checked 2026-11-24).
- These change model outputs, so they break our "same tokens as Hugging Face" tests. Out of scope for v1; possible "Later" experiment.

### F6. KV quantization

| Method | Bits | Scheme | Quality (as reported) | Hardware notes |
|---|---|---|---|---|
| FP8 E4M3 / E5M2 | 8 | Per-tensor scale (default 1.0, no calibration) or calibrated per-head scales | No numbers in vLLM docs; calibration recommended for "maximum accuracy"; sliding-window layers more sensitive | vLLM: E4M3 on CUDA 11.8+ and ROCm. FP8 *math* needs sm89+ (Ada/Hopper); storage-only with dequant works more widely |
| INT8 per-token-head | 8 | One scale per token per KV head, symmetric | Not reported in docs (unverified) | Plain int8 + fp16 math: works on T4 |
| KIVI | 2 | **Keys per-channel, values per-token**, recent tokens kept full precision | Peak memory ÷ 2.6 with weights, "nearly unchanged" quality; 4× batch, 2.35-3.47× throughput | Custom kernels |
| KVQuant | 3 | Per-channel pre-RoPE keys, non-uniform, outlier handling | < 0.1 perplexity loss at 3 bits; 1M context on one A100-80GB | Custom kernels |
| NVFP4, TurboQuant, Octave, ultraquant | 3-4 | Vendor and research formats | Varies | Mostly Blackwell / ROCm specific |

Sources: [vLLM quantized KV](https://docs.vllm.ai/en/latest/features/quantization/quantized_kvcache/), [vLLM engine args](https://docs.vllm.ai/en/latest/configuration/engine_args/) (`--kv-cache-dtype` now lists `int8_per_token_head`, `int4_per_token_head`, `fp8_per_token_head`, `nvfp4`, `turboquant_*`, `octave_*` and more), [KIVI](https://arxiv.org/abs/2402.02750), [KVQuant](https://arxiv.org/abs/2401.18079); all checked 2026-11-24.

Other engines:
- SGLang `--kv-cache-dtype`: `auto`, `fp8_e5m2`, `fp8_e4m3`, `mxfp8`, `bf16`, `nvfp4`, `fp4_mx_block16`; FP8 needs CUDA 11.8+ ([SGLang args](https://docs.sglang.io/advanced_features/server_arguments.html), checked 2026-11-24).
- TensorRT-LLM: `dtype: fp8`, plus a prototype mixed NVFP4 mode; INT8 KV not mentioned on the current page ([TRT-LLM KV cache](https://nvidia.github.io/TensorRT-LLM/latest/features/kvcache.html), checked 2026-11-24).
- llama.cpp: `-ctk/-ctv` accept `f32, f16, bf16, f8_e4m3, q8_0, q4_0, q4_1, iq4_nl, q5_0, q5_1`, default f16 ([server README](https://github.com/ggml-org/llama.cpp/blob/master/tools/server/README.md), checked 2026-11-24). Whether a quantized V cache still needs flash attention on: unverified (the README does not say).

T4 and FP8: vLLM-related docs and Red Hat's support matrix say FP8 W8A8 compute needs compute capability ≥ 8.9; Turing (T4) runs FP8 checkpoints only as weight-only via Marlin ([Red Hat AI support matrix](https://docs.redhat.com/en/documentation/red_hat_ai/3/html/supported_product_and_hardware_configurations/rhaiis-gpu-quantization-support_supported-configurations), [vLLM FP8 docs](https://docs.vllm.ai/en/stable/features/quantization/llm_compressor/fp8/), checked 2026-11-24). vLLM's TRITON_ATTN backend lists FP8 and int8 per-token-head KV with no compute-capability limit ([attention backends](https://docs.vllm.ai/en/latest/design/attention_backends/)). So FP8 *storage* on a T4 is possible in software, but its conversions are emulated (performance on T4 unverified).

Design point for our draft FR-K4: KIVI's per-channel key scheme matters at 2 bits. It needs a group of tokens before it can compute a per-channel scale, so it keeps a full-precision residual window. That complicates the append path and the paged layout. For **8-bit**, per-token-head scales are simpler, stream token by token, and are what vLLM now ships (`int8_per_token_head`).

### F7. CPU offloading and tiered caches
- **vLLM native offloading** arrived in v0.11.0: `--kv-offloading-backend native|lmcache` and `--kv-offloading-size <GiB>`. Reported 2-22× lower TTFT when KV is loaded back from CPU, and up to 9× throughput, depending on prompt size ([vLLM blog, Jan 2026](https://vllm.ai/blog/2026-01-08-kv-offloading-connector); [engine args](https://docs.vllm.ai/en/latest/configuration/engine_args/), checked 2026-11-24). Note `--cpu-offload-gb` offloads **weights**, not KV.
- **SGLang HiCache:** GPU = L1, host RAM = L2, distributed storage = L3 (Mooncake, 3FS, file). Write-through, selective write-through or write-back. Each radix node records where its KV lives ([HiCache design](https://docs.sglang.io/advanced_features/hicache_design.html), checked 2026-11-24).
- **TensorRT-LLM:** copies blocks to host before eviction when `host_cache_size` > 0 (default 0) ([TRT-LLM KV cache](https://nvidia.github.io/TensorRT-LLM/latest/features/kvcache.html), checked 2026-11-24).
- **LMCache** v0.5.8 (22 Nov 2026, Apache-2.0): a separate KV layer daemon with CPU, disk and remote tiers, and non-prefix reuse via CacheBlend ([GitHub](https://github.com/LMCache/LMCache), [PyPI](https://pypi.org/project/lmcache/), checked 2026-11-24). Python, tied to vLLM's connector API: not a fit for a C++ core.
- Relevance for us: offload helps when prefix reuse is high and the GPU pool is small (a T4!). Cost: pinned host memory, async copies on a separate stream, and a second tier in the block manager. On a T4 over PCIe 3.0 x16 (≈ 16 GB/s theoretical, unverified for cloud hosts), moving 1 GiB of KV takes roughly 60-70 ms. That beats re-running prefill for long prompts, not short ones.

### F8. Memory pooling and allocation
- `cudaMalloc`/`cudaFree` are slow and `cudaFree` "synchronizes the device". CUDA 11.2 added `cudaMallocAsync`/`cudaFreeAsync` with memory pools ([NVIDIA blog](https://developer.nvidia.com/blog/using-cuda-stream-ordered-memory-allocator-part-1/), checked 2026-11-24). HIP has matching `hipMallocAsync` (unverified detail for every ROCm version).
- The pattern in every engine: **one big KV pool allocated at start-up**, carved into blocks by the engine. Activations and workspace come from a separate arena or pool. Nothing is allocated in the decode loop.
- **Sizing by profiling:** vLLM loads weights, runs a worst-case forward and CUDA-graph capture, then gives the memory "actually free" to KV. In v0.34.0 this "extensible KV cache" is the default and `gpu_memory_utilization` defaults to 1.0 (0.92 without it). It also added headroom "for measured allocator fragmentation" ([optimization docs](https://docs.vllm.ai/en/latest/configuration/optimization/), [v0.34.0 notes](https://github.com/vllm-project/vllm/releases/tag/v0.34.0), checked 2026-11-24). SGLang: `--mem-fraction-static` covers weights + KV pool, computed automatically, 0.88 fallback. TRT-LLM: `free_gpu_memory_fraction` 0.9 ([sources above](https://nvidia.github.io/TensorRT-LLM/latest/features/kvcache.html)).
- Lesson: even mature engines get OOMs at start-up from fragmentation and later allocations by other libraries. Our engine owns its allocator, so we can count and assert allocations (draft FR-K7, AR-4). That is a real advantage of a C++ core.

### F9. Memory estimation and admission control
What engines do:
- vLLM V1 allocates blocks on demand each step (`allocate_slots()` checks capacity first) and preempts by recompute when the pool runs dry ([design](https://docs.vllm.ai/en/latest/design/prefix_caching.html), [optimization](https://docs.vllm.ai/en/latest/configuration/optimization/)). The knobs are `max_num_seqs` and `max_num_batched_tokens`.
- A request that can never fit (prompt + `max_tokens` > pool, or > model context) must be rejected at the door, or it loops forever in preemption.

A simple estimator for our engine (planning formula):
```
weights      = params × bytes_per_weight (+ scales for quantized)
kv_per_token = 2 × L × H_KV × D × kv_bytes   (+ scales)
workspace    = measured peak of one forward at max_num_batched_tokens (profiled, not guessed)
kv_pool      = (device_free × fraction) − weights − workspace − safety_margin
blocks       = floor(kv_pool / (block_size × kv_per_token))
admit(req)   = ceil((prompt + max_tokens) / block_size) ≤ blocks          # can ever fit
schedule(req)= ceil(prompt_uncached / block_size) + reserve ≤ free_blocks  # fits now
```
`reserve` is a few blocks per running sequence so decode does not trigger preemption every step (a watermark). This matches the draft FR-S6 and FR-K8.

### F10. Results from llm-serving-on-cpu
The owner's earlier project is **not in this repo or on this machine** (searched 2026-11-24). Only the roadmap mentions it (v0.15 compares int8 KV speed "against the CPU result from llm-serving-on-cpu"). Its measured numbers could not be checked: open question for the owner.

### F11. What this means for R2 (own kernels vs reuse)
The memory domain splits cleanly into two halves:

| Part | Runs on | Kernels? | Mature reusable option |
|---|---|---|---|
| Block allocator, block tables, ref counts, free list | CPU (host) | No | None as a C++ library; every engine has its own (vLLM, SGLang: Python; TRT-LLM: C++ inside TRT-LLM) |
| Prefix cache (hash or radix), eviction, admission, memory estimate | CPU | No | Same: engine-internal code |
| Device memory pool | CPU calls driver | No | `cudaMallocAsync` pools / own arena |
| KV write (append token K/V into slots, optional quantize) | GPU | Yes, small | vLLM `reshape_and_cache` (Python-bound, Apache-2.0) |
| Paged attention, decode | GPU | Yes, hard to make fast | **FlashInfer** (Apache-2.0, sm75+), FlashAttention (BSD-3, Ampere+, page size multiple of 256) |
| Paged attention, prefill / chunked prefill | GPU | Yes, hardest | FlashInfer, FlashAttention |
| KV dequant inside attention | GPU | Yes | FlashInfer (FP8); our own for int8 per-token-head |
| Block copy / swap to host | GPU/DMA | Trivial (`cudaMemcpyAsync`) | Driver |

Facts that matter for R2:
- **FlashInfer** latest is 0.7.5.post1 (20 Nov 2026), Apache-2.0 ([PyPI](https://pypi.org/project/flashinfer-python/), checked 2026-11-24). Its README lists Turing SM 7.5 (T4) as supported, warning "not all features are supported across all compute capabilities" ([GitHub](https://github.com/flashinfer-ai/flashinfer), checked 2026-11-24). Paged and ragged KV, any `page_size`. NVIDIA only (no ROCm mention in the README). The repo has `include/flashinfer` C++ headers; whether they can be used from a plain C++/CMake build without the Python JIT is **unverified** and must be prototyped. Note: vLLM's own FLASHINFER backend is listed for 8.x-10.x only, so vLLM does not use it on a T4 ([vLLM attention backends](https://docs.vllm.ai/en/latest/design/attention_backends/)).
- **FlashAttention** 2.8.3.post2 (Oct 2026, BSD-3): Ampere/Ada/Hopper only; T4 not supported by the main repo ([GitHub](https://github.com/Dao-AILab/flash-attention), [PyPI](https://pypi.org/project/flash-attn/), checked 2026-11-24). Its paged API needs 256-token pages, which clashes with fine-grained prefix caching.
- On a **T4**, vLLM itself falls back to Triton- or Flex-attention backends ([vLLM attention backends](https://docs.vllm.ai/en/latest/design/attention_backends/)). Triton is a Python JIT, which the C++ core (D6) rules out at run time.
- A first paged-decode kernel is a few hundred lines of CUDA. Decode attention is memory-bound (one query per sequence), so a simple kernel that reads KV with coalesced loads can reach a decent share of memory bandwidth. Prefill attention is compute-bound and needs tensor cores, tiling and online softmax: far harder to make competitive (FlashAttention took several papers). These are general engineering facts, not measured here.
- Interview value: hiring for inference roles asks about PagedAttention, block tables, prefix caching and KV quantization constantly. The manager logic is where these questions live; the kernel shows CUDA depth.

## Options

### Memory manager design
| Option | Effort | Performance | Portability | Learning value |
|---|---|---|---|---|
| M1. Contiguous per-request KV (max_len reserved) | Very low | Poor: 60-80% waste | All backends | Low, but a useful baseline to measure against |
| M2. Unified slot buffer (llama.cpp style) | Low | Good for few slots, no sharing | All | Medium |
| **M3. Paged block pool + block tables (vLLM style)** | Medium | Near-zero waste, sharing, preemption | All (CPU kernel reads the same table) | **High** |
| M4. Virtual-memory contiguous KV (vAttention) | Medium-high, driver APIs | Up to 1.23× over paged kernels | CUDA only; HIP/Windows unverified; no CPU | High, niche |

### Prefix cache
| Option | Effort | Hit rate | Notes |
|---|---|---|---|
| **P1. Chained hash per full block, LRU free queue** | Low (reuses the free list) | Good, block-granular | vLLM's proven design; add cache salt and verify-on-hit |
| P2. Radix tree over blocks | Medium | Better at small block sizes; enables longest-prefix scheduling | TRT-LLM, SGLang style |
| P3. Radix tree, page size 1 | Medium-high | Best | Needs kernels that handle 1-token pages efficiently |

### KV quantization
| Option | Effort | Gain | Runs on our hardware | Risk |
|---|---|---|---|---|
| **Q1. int8 per-token-head, dequant in kernel** | Medium | KV ÷ ~2 | T4, L4, CPU | Small quality loss; must be measured |
| Q2. FP8 E4M3 storage | Low once Q1 exists | KV ÷ 2 | L4 / sm89+ natively; T4 emulated | Calibration for best quality |
| Q3. KIVI 2-bit | High | KV ÷ ~5-8 | Any, custom kernels | Residual window complicates paging |
| Q4. Lossy token eviction (H2O, StreamingLLM) | Medium | Bounded memory | Any | Changes outputs; breaks HF-match tests |

### R2: kernels for the KV path
| Option | Effort | Performance on T4 / L4 | Portability (AMD, CPU) | Learning value | Risk |
|---|---|---|---|---|---|
| K1. All own kernels (earlier D7) | High (decode medium, prefill high) | Decode: likely fair. Prefill: likely well behind FlashInfer for months | One CUDA source, HIP-portable | Highest | Slow path to competitive numbers; prefill could eat the schedule |
| K2. Reuse only (FlashInfer for all attention) | Low-medium (integration, C++ build unknown) | Best available | NVIDIA only; AMD and CPU still need something else | Low on kernels | C++ use of FlashInfer unverified; no AMD path |
| **K3. Hybrid: own reference kernels + pluggable FlashInfer** | Medium | Own decode for learning and baseline; FlashInfer for headline numbers | Own kernels HIP-portable; FlashInfer where available | High, and honest benchmarks ("mine vs FlashInfer") | Two code paths to test; interface must fit both layouts |

## Recommendation

1. **Build the KV cache manager ourselves (M3 + P1).** Paged block pool allocated once at start-up; append-only block tables; ref counts; LRU free queue that doubles as the prefix-cache eviction list; chained block hashes with LoRA/cache-salt extra keys and a token compare on hit. Copy FlashInfer's CSR page-table format (`indptr / indices / last_page_len`, int32) so our own kernels and FlashInfer can read the same tables. Confidence: **high**. This is pure C++ host logic, the heart of the brief's "dedicated KV cache manager", and the best interview material.
2. **Block size: configurable, default 16 to start, then measure 16 / 32 / 64.** 16 suits fine-grained prefix caching and short prompts; vLLM's move to 64 says big blocks win for kernel speed on modern GPUs. Make it a benchmark result in the portfolio write-up, not a guess. Confidence: medium.
3. **Radix tree later (P2), only if** the benchmark shows hash-based reuse leaves hits on the table, or when cache-aware scheduling is added. Confidence: medium.
4. **Preemption by recompute first; CPU offload later.** Recompute needs no extra memory tier and becomes cheap with prefix caching. Add host-memory offload (pinned buffer, async copies) after v1, because a T4's small pool is exactly where it helps. Confidence: high.
5. **KV quantization: int8 per-token-head first (Q1), FP8 second (Q2) on an L4, KIVI-style 2-bit as a stretch (Q3).** Change the draft FR-K4 from "KIVI per-channel keys" to per-token-head for 8-bit. Confidence: medium-high.
6. **Admission control from the formula in F9,** with the workspace term profiled at start-up, a per-sequence block reserve, and a rejection for requests that can never fit. Print the estimate before loading. Confidence: high.
7. **R2: choose K3 (hybrid).**
   - Own: KV write/quantize kernel, paged **decode** attention (GQA, fp16 + int8 KV), block copy. These are moderate in size, memory-bound, where hand-written kernels can be respectable, and they work on AMD via HIP and as the CPU reference design.
   - Reuse: **FlashInfer** behind the attention interface for prefill/chunked prefill and as the fast decode path on NVIDIA, *if* the C++ build prototype succeeds. If it fails, fall back to our own simple prefill (correct but slower) and state the gap honestly.
   - Own FlashAttention-style prefill (draft FR-G2) moves from Must to Should/Later: a great learning project, but it should not block serving milestones.
   - This weighs both sides: the brief's "reuse unless compelling reason" (prefill, where reuse clearly wins) and D7's learning goal (decode and KV kernels, where the learning is high and the cost moderate). Confidence: **medium**. The FlashInfer-from-C++ question is the main unknown.

### Reuse / abstract / build

| Component | Approach | Choice | Why |
|---|---|---|---|
| KV block allocator, block tables, ref counts | Build | Own C++ | Core learning; no reusable C++ library; small |
| Prefix cache (block hashes, LRU) | Build | Own C++, vLLM design | Simple, proven; verify-on-hit removes collision risk |
| Radix-tree prefix cache | Defer | After hash version is measured | Extra complexity; gain depends on workload |
| Device memory pool / arena | Build on driver | One start-up allocation; `cudaMallocAsync`/`hipMallocAsync` for workspace | Allocation counting; no loop allocations |
| Memory estimator + admission control | Build | Formula + start-up profile | Small, high value for reliability |
| Attention kernel interface (paged decode/prefill) | Abstract | `attention_decode(PagedArgs)`, `attention_prefill(PagedArgs)` using FlashInfer-style CSR page table | Lets own and reused kernels coexist per backend |
| Paged decode attention kernel | Build (+ reuse for speed) | Own CUDA/HIP; FlashInfer as fast path on NVIDIA | Learning + baseline; memory-bound, feasible |
| Paged prefill attention kernel | Reuse (own later) | FlashInfer; own simple version as fallback | Compute-bound, hard; don't block milestones |
| KV write + int8 quantize kernel | Build | Own | Small, fused, T4-compatible |
| FP8 KV | Reuse/build | FlashInfer FP8 path or own dequant on sm89+ | Needs L4-class hardware to matter |
| KIVI / KVQuant low-bit KV | Defer | Stretch experiment | High effort, paging complications |
| CPU offload tier | Defer | Own, later; LMCache not usable (Python, vLLM-bound) | Helps small pools; adds a tier |
| Lossy eviction (H2O, StreamingLLM) | Skip for v1 | – | Breaks output-equality tests |
| vAttention-style virtual memory | Skip for v1 | – | CUDA-only, conflicts with portability goal |

## Impact on the PRD
Requirements to change (draft IDs from [../../prd/functional-requirements.md](../../prd/functional-requirements.md)):
- **FR-K1** (paged KV, default 16): keep; add "block size is a benchmark parameter; report 16/32/64". Note vLLM's default is now 64.
- **FR-K2** (pool from free memory, 0.90): keep; add "workspace measured by a profiled worst-case forward, not estimated".
- **FR-K3** (prefix cache): keep the hash design; add **cache salt** (tenant isolation) and **token compare on hash hit** (or a cryptographic hash). Eviction order: reverse block order on release.
- **FR-K4** (int8 KV, KIVI scheme): **change** to int8 **per-token-head** symmetric scales; move KIVI-style 2-bit to a "Later" item.
- **FR-K5** (FP8 KV): keep as Should; tie it to an sm89+ GPU (L4) in the test matrix; a T4 does not show its benefit.
- **FR-K8** (memory estimate): raise to Must; it feeds admission control (FR-S6) and the reliability story.
- **FR-K9** (CPU offload): keep as Later; note it pays off most on small-memory GPUs.
- **FR-G1** (own paged decode): keep as Must.
- **FR-G2** (own FA-style prefill): **change** to Should/Later; add a new Must "pluggable attention backend; FlashInfer integration on NVIDIA if the C++ prototype succeeds".
- **New:** "KV page-table format compatible with FlashInfer (CSR int32: indptr, indices, last_page_len)".
- **New metric (FR-K6):** add evictions/s and prefix hit rate by tokens, not only by requests.
- **NFR-P5** (< 5% waste): realistic per the vLLM paper (< 4%); keep.

Risks:
- FlashInfer may not build cleanly as a C++ library outside its Python JIT. Mitigation: a 1-2 day prototype on a T4/L4 before committing; our own kernels as fallback.
- T4 lacks FP8 and FlashAttention support; headline numbers likely need a rented L4 (budget).
- 7B/8B fp16 models do not fit a T4; they depend on weight quantization (domain 7).
- Two attention paths (own + FlashInfer) double the test matrix. Mitigation: one shared correctness test grid (NFR-C3) against a PyTorch reference.
- Hash collisions in prefix caching could leak data across tenants if a weak hash is used without verification.

Open questions for the owner:
- Where is llm-serving-on-cpu, and which of its KV measurements should carry over?
- Is a rented L4 (sm89) acceptable for the FP8 and headline benchmarks, or must everything run on free T4s?
- Is "own decode kernel + FlashInfer prefill" an acceptable reading of the learning goal, or should own prefill stay a Must?
- Default block size for the first release: 16 (paper) or 64 (current vLLM)? Recommendation: 16, then decide from measurements.
