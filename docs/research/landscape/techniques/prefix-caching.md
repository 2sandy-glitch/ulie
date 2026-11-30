# Prefix caching

| Field | Value |
|---|---|
| Topic | Reusing the KV cache of a shared prompt start across requests |
| Covers | Hash-chain blocks (vLLM APC), radix tree (SGLang RadixAttention, TensorRT-LLM), eviction, cache-aware routing, LMCache and other KV tiers |
| Written | 2026-11-25 |
| ULIE links | [ADR-0016](../../../adr/0016-paged-kv-cache-and-prefix-index.md), [ADR-0017](../../../adr/0017-token-budget-step-scheduler.md), [ADR-0020](../../../adr/0020-security-model.md), [decisions D10, D14, D20](../../../decisions.md), [architecture 4.4 and 6.3](../../../design-history/architecture.md), [memory-and-kv-cache F4](../../domains/memory-and-kv-cache.md) |

Every claim with a link was checked on 2026-11-25 unless it says otherwise. "Unverified" means
from memory or a secondary source, not re-read today.

---

## 1. Plain-English summary

- When a model reads a prompt (prefill), it writes a K and V vector per token per layer: the **KV cache**.
- Many prompts start the same way: a system prompt, few-shot examples, a long document, the chat so far.
- **Prefix caching** keeps the KV of that shared start after a request ends. The next request with
  the same start skips that part of prefill.
- It saves **prefill compute** (lower time to first token, TTFT) and **memory** (one copy shared by many requests).
- It does **not** speed up decoding. Each new output token costs the same.
- Two ways to find a cached prefix: a **hash per full block** (vLLM) or a **radix tree** of tokens
  (SGLang, TensorRT-LLM). Both give the same answer for full blocks; the tree can also match part of a block.
- When memory fills, cached blocks that no request uses are evicted, usually **LRU** (least recently used).
- With many replicas, a **cache-aware router** sends a request to the replica that already holds its prefix.

**Analogy.** A tutor marks 30 students' essays. Every essay starts by copying the same 2-page
question. A tutor without a cache reads the 2 pages 30 times. A tutor with a cache recognises the
first page ("I have read exactly this"), skips it, and reads only each student's answer. If two
essays only *paraphrase* the question, the tutor must read it again: matching is exact, word for word,
from the very first word.

---

## 2. The problem it solves

**KV size per token** (fp16, 2 bytes):

```
kv_bytes_per_token = 2 (K and V) x layers x kv_heads x head_dim x bytes_per_elem
```

| Model | Layers | KV heads | Head dim | KV per token | 1,000-token prompt | 4,000-token prompt |
|---|---|---|---|---|---|---|
| Qwen2.5-1.5B | 28 | 2 | 128 | 2x28x2x128x2 = 28,672 B = **28 KiB** | 27.3 MiB | 109 MiB |
| Llama-3.1-8B | 32 | 8 | 128 | 2x32x8x128x2 = 131,072 B = **128 KiB** | 125 MiB | 500 MiB |

(Config values from the models' `config.json` on Hugging Face; Llama figure matches
[memory-and-kv-cache](../../domains/memory-and-kv-cache.md).)

**Memory.** 32 users of Llama-3.1-8B share a 2,000-token system prompt and each add 200 tokens.

- Without sharing: 32 x 2,200 x 128 KiB = **8.6 GiB** of KV.
- With sharing: 2,000 x 128 KiB + 32 x 200 x 128 KiB = 250 MiB + 800 MiB = **1.03 GiB**.
- On a 16 GB T4 holding 8B fp16 weights (~15 GiB) this is the difference between "does not fit" and "fits".

**Latency.** Prefill cost is roughly `2 x params x new_tokens` FLOPs, plus attention.
Qwen2.5-1.5B, 1,050-token prompt: 2 x 1.54e9 x 1,050 ≈ 3.2 TFLOP. If 1,000 tokens are cached,
only ~50 new tokens are computed: ≈ 0.15 TFLOP, about 21x less work for the first token.

**Throughput.** Prefill time saved is GPU time given to other requests. SGLang reports up to 5x
(blog) and up to 6.4x (paper) higher throughput on prefix-heavy workloads
([LMSYS blog](https://lmsys.org/blog/2024-01-17-sglang/); [arXiv 2312.07104](https://arxiv.org/abs/2312.07104)).

---

## 3. How it works, step by step

### 3.1 Why reuse is exact
In a causal decoder, token *i*'s K and V depend only on tokens 0..*i* (and their positions).
So if two prompts share tokens 0..*p*-1, their KV for those positions is identical
(up to floating-point noise from different batch shapes, see section 8). Reuse is valid only for a
**prefix**: same tokens, same positions, from position 0. Same text in the middle is not a hit.

### 3.2 Hash chain over full blocks (vLLM APC; ULIE v1)

```
prompt tokens:  [t0 .. t15][t16 .. t31][t32 .. t47][t48 .. t52]
                  block 0     block 1     block 2    partial (not cached)
hash:           h0=H(salt, -, b0)  h1=H(h0, b1)  h2=H(h1, b2)
table:          {h0 -> blk 7, h1 -> blk 3, h2 -> blk 12}
```

1. Split the prompt into blocks of `B` tokens (vLLM default was 16; now 64 since v0.34.0,
   per [memory-and-kv-cache](../../domains/memory-and-kv-cache.md)).
2. For each **full** block *j*: `h_j = H(h_{j-1}, tokens_j, extra_keys)`. Extra keys are LoRA id,
   multimodal hashes and a cache salt; the salt goes into the first block
   ([vLLM design](https://docs.vllm.ai/en/latest/design/prefix_caching.html)).
3. Look up `h_0, h_1, ...` in a hash map until the first miss. Because each hash includes its parent,
   a hit on `h_j` means the **whole** prefix up to block *j* matches.
4. Matched blocks: ref count +1, add to the request's block table. Unmatched: allocate fresh blocks.
5. Prefill runs only on tokens after the matched prefix.
6. When a block fills during prefill or decode, compute its hash and insert it.
7. On finish, ref counts drop. Blocks at 0 go to the free queue **but keep their hash**, so they can
   still be hit until evicted. vLLM puts them in reverse order (the tail block is least likely to be reused).
8. Allocation takes from the free queue head (LRU). If that block is cached, its hash is removed first.

vLLM hash options: `sha256` (default), `sha256_cbor` (reproducible across languages), `xxhash`,
`xxhash_cbor`; the doc warns non-cryptographic hashes raise collision risk and can leak data across
tenants ([vLLM design](https://docs.vllm.ai/en/latest/design/prefix_caching.html)).

### 3.3 Radix tree (SGLang RadixAttention)

```
                       root
                        |
            "You are a helpful assistant."      (shared system prompt, ref=0)
               /                     \
     "User: Q about cats"      "User: Q about tax"     (ref=1 each while running)
           |                           |
     "Assistant: ..."            "Assistant: ..."     (output KV is cached too)
```

1. Keys are token sequences on edges; values are KV page indices. Edges can hold any length.
2. Match: walk from the root comparing tokens; stop at the first difference. A mismatch inside an
   edge **splits** that node.
3. "Each node maintains a reference counter indicating how many running requests are using it.
   A node is evictable if its reference counter is zero" ([paper v2](https://arxiv.org/html/2312.07104v2)).
4. Eviction: "evicts the least recently used leaf first", recursively, so shared parents survive longer.
5. Scheduling: "sort the requests by matched prefix length and prioritize requests with longer
   matched prefixes"; Theorem 3.1: DFS order over the request tree gives an optimal hit rate if the
   cache holds at least one maximum-length request (same source).
6. SGLang default `--page-size 1`, so matches are exact to the token
   ([server args](https://docs.sglang.io/advanced_features/server_arguments.html)).

### 3.4 Worked example (Qwen2.5-1.5B, block 16)
System prompt = 1,000 tokens. Request A = system + 50 user tokens = 1,050 tokens.

| Step | Hash chain, B=16 | Radix, page 1 |
|---|---|---|
| A arrives (cold) | 0 hits; prefill 1,050 tokens | 0 hits; prefill 1,050 |
| Blocks cached after A | floor(1,050/16) = 65 full blocks (1,040 tokens) | all 1,050 tokens (+ output) |
| B = system + different 60 tokens | match floor(1,000/16) = 62 blocks = 992 tokens | match 1,000 tokens |
| Prefill for B | 1,060 - 992 = **68 tokens** | 1,060 - 1,000 = **60 tokens** |
| Saved KV for B | 992 x 28 KiB = 27.1 MiB shared | 1,000 x 28 KiB = 27.3 MiB shared |

Simple prefill-time model, `T(n_new, n_ctx) ≈ a·n_new + b·n_new·n_ctx` (linear GEMM part plus
attention part). For short contexts the linear part dominates, so TTFT ratio ≈ 68/1,060 ≈ **6.4%**
for the hash chain, 5.7% for the radix tree, plus fixed overheads (tokenize, schedule, first decode).
ULIE's target NFR-P18 (cached TTFT ≤ 20% of uncached) leaves room for those overheads.

**Hit-rate formula** (what to report):
`token_hit_rate = sum(cached_prompt_tokens) / sum(prompt_tokens)`.
The block-size loss per request is `(p mod B)` tokens, on average about `B/2`: 8 tokens at B=16,
32 at B=64. That matters for short prefixes and multi-turn chat; not for a 4,000-token document.

**Full hit edge case.** If the whole prompt is cached, the engine still has to run at least the last
prompt token to get logits for the first output token. vLLM caps the hit at `prompt_len - 1`
(from source reading, unverified today).

---

## 4. Key papers and history

| Year | Work | Idea |
|---|---|---|
| 2023 | PagedAttention / vLLM ([arXiv 2309.06180](https://arxiv.org/abs/2309.06180), unverified today) | Paged KV blocks with ref counts and copy-on-write; sharing for parallel sampling and beam search |
| 2023 | Prompt Cache, Gim et al. ([arXiv 2311.04934](https://arxiv.org/abs/2311.04934)) | Precompute KV of reusable "prompt modules" via a schema; tackles the position problem |
| 2023-24 | SGLang / RadixAttention ([arXiv 2312.07104](https://arxiv.org/abs/2312.07104)) | Radix tree over all KV, LRU leaf eviction, longest-prefix-first scheduling |
| 2024 | vLLM V1 ([blog](https://vllm.ai/blog/v1-alpha-release)) | Hash-based APC with O(1) eviction, "near-zero" overhead, on by default |
| 2024 | Hydragen (arXiv 2402.05099), ChunkAttention (arXiv 2402.15220) (both unverified today) | Attention kernels that read a shared prefix once for many sequences |
| 2024 | CachedAttention / AttentionStore (arXiv 2403.19708, unverified today) | Multi-turn KV saved to host/disk tiers |
| 2024 | CacheBlend (arXiv 2405.16444, unverified today) | Reuse KV of non-prefix chunks (RAG) with partial recompute |
| 2024 | Mooncake (arXiv 2407.00079, unverified today) | KV-centric disaggregated serving with a distributed KV pool |
| 2024-25 | Preble ([arXiv 2407.00023](https://arxiv.org/html/2407.00023v2), ICLR 2025) | Distributed prompt-aware scheduling: exploit cache vs explore load (E2); 1.5-14.5x lower mean latency |
| 2024 | Early Bird ([arXiv 2409.20002](https://arxiv.org/html/2409.20002)), InputSnatch ([arXiv 2411.18191](https://arxiv.org/html/2411.18191v2)) | Timing side channels: prefix-cache hits leak other users' prompts |
| 2025 | LMCache ([arXiv 2510.09665](https://arxiv.org/abs/2510.09665)) | Engine-independent KV layer (GPU/CPU/disk/remote); up to 15x throughput with vLLM |

---

## 5. How engines implement it

| Engine | Index | Granularity | Eviction | Default | Extras | Pointer |
|---|---|---|---|---|---|---|
| vLLM | Chained hash per full block | Block (64 now) | LRU free queue, reverse order on free | On (V1) | `cache_salt`, LoRA/MM extra keys, hash algo flag, KV offload connectors (native, LMCache), cache-aware admission window (v0.34.0) | [design](https://docs.vllm.ai/en/latest/design/prefix_caching.html), `vllm/v1/core/kv_cache_utils.py`, `block_pool.py` (unverified paths) |
| SGLang | Radix tree | Token (page 1 default) | `--radix-eviction-policy` lru (default), lfu, slru, priority, tlru, joint_lru, state_cost | On (`--disable-radix-cache` to turn off) | `--schedule-policy` lpm/dfs-weight (default fcfs); HiCache L1/L2/L3; `--enable-cache-report`; `--strip-thinking-cache` | [server args](https://docs.sglang.io/advanced_features/server_arguments.html), `python/sglang/srt/mem_cache/radix_cache.py` (unverified path) |
| TensorRT-LLM | Radix tree of blocks | Block; **partial reuse on by default** (V2 copies partial tail page) | Prioritized LRU: priority 0-100, default 35, lowest priority first; only leaves evicted | `enable_block_reuse` on | Host tier `host_cache_size` (default 0), disk tier (V2), retention policies per token range, prefix-aware scheduling on | [KV cache docs](https://nvidia.github.io/TensorRT-LLM/latest/features/kvcache.html) |
| llama.cpp server | Per-slot longest common prefix with the slot's last prompt | Token | Slot reuse by similarity (`-sps 0.10`); host RAM prompt cache `--cache-ram 8192` MiB | `cache_prompt` on | `--cache-reuse N` (KV shifting for non-prefix chunks, default off); `/slots` save/restore; warns of nondeterminism | [server README](https://raw.githubusercontent.com/ggml-org/llama.cpp/master/tools/server/README.md) |
| LMDeploy | Block-level match (TurboMind and PyTorch engines) | Block (`cache_block_seq_len`, 64 in 0.6.x docs, 128 in current example) | Not stated in docs | **Off** (`enable_prefix_caching`) | Works with KV quant and AWQ; prefix shorter than a block gives no gain | [TurboMind config](https://lmdeploy.readthedocs.io/en/latest/inference/turbomind_config.html) |
| LMCache | Chunked KV store outside the engine | Chunk (size not verified) | Tiered (GPU/CPU/disk/remote) | Opt-in via vLLM/SGLang connector | CacheBlend non-prefix reuse; P/D transfer | [GitHub](https://github.com/LMCache/LMCache), [paper](https://arxiv.org/abs/2510.09665) |

**Key differences in one place:**
- **Hash vs tree is mostly about granularity and scheduling**, not correctness. At equal block size
  both match the same full blocks. The tree adds partial-block matches and an easy way to sort the
  queue by match length. vLLM v0.34.0 shows the hash design can also do cache-aware admission.
- **Output KV caching.** SGLang keeps generated tokens in the tree (good for multi-turn chat).
  vLLM caches decoded blocks too once they fill (hashes are added as blocks fill).
- **llama.cpp is slot-based**, built for few users on a laptop: each slot remembers its last prompt;
  there is no global shared pool across slots in the same sense (the RAM cache adds a host tier).
- **TRT-LLM priorities** let a client pin a system prompt (higher priority) so bursts of one-off
  prompts do not evict it.

### 5.1 Cache-aware routing (many replicas)
Each replica has its own cache. Round-robin spreads one prefix over N replicas, so each one
computes it: hit rate falls about N-fold for one-off prefixes.

```
                   +-------------------- router --------------------+
 request --------> | tokens -> match against per-worker prefix view |
                   | cost = w * new_prefill_blocks + load (decode)   |
                   +--------+----------------+----------------+------+
                            v                v                v
                        worker A          worker B          worker C
                    (holds prefix X)    (holds Y)         (idle)
```

| Router | How it knows what is cached | Balance rule |
|---|---|---|
| SGLang router / model gateway | Approximate radix tree per worker from request history (no worker query) | Cache routing if match ≥ `cache_threshold` (0.5 in Python docs; Rust gateway docs differ) and load balanced; else shortest queue ([router docs](https://docs.sglang.ai/advanced_features/router.html)) |
| NVIDIA Dynamo KV router | KV events (stored/removed) from workers into a radix-tree indexer; approximate mode with TTL | `cost = overlap_weight x prefill_blocks + decode_blocks`, lowest wins (wording varies by version) ([router design](https://docs.nvidia.com/dynamo/latest/knowledge-base/modular-components/router/router-design)) |
| llm-d (Kubernetes) | Approximate by default; "precise" mode consumes vLLM KV events over ZMQ | Prefix-cache scorer + queue scorer, weighted ([llm-d blog](https://llm-d.ai/blog/kvcache-wins-you-can-see), vendor numbers) |
| Preble (research) | Global prefix tree | Exploit longest match unless load too uneven; replicates hot prefixes ([arXiv 2407.00023](https://arxiv.org/html/2407.00023v2)) |

Simplest version anyone can build: **consistent hashing on a hash of the first K tokens** (or a
session id). No events, works for system-prompt-heavy traffic, poor for long shared documents.

---

## 6. Hardware and model requirements / limits

- **No special hardware.** The index is CPU code. The attention kernel must read KV through a
  block table (paged attention), which every modern engine already has.
- **Memory is the limit.** The cache is just "free blocks that still hold valid KV". A T4 with a
  small pool (16 GB minus weights) evicts quickly; host-RAM tiers help there.
- **Position encoding.** RoPE bakes the absolute position into K. A chunk reused at a different
  position is wrong unless re-rotated; that is why exact-prefix is the safe rule and why
  `--cache-reuse` (KV shifting) and CacheBlend are special cases.
- **Sliding-window attention** (Mistral, Gemma 2/3, gpt-oss layers): old blocks fall out of the
  window. Caching needs either the full KV (`--swa-full` in llama.cpp) or checkpoints. Relevant to
  ULIE's SlidingKV type ([D14](../../../decisions.md)).
- **Hybrid / Mamba / linear attention:** the state is not per token, so a prefix hit needs a saved
  state at that exact length (SGLang `--mamba-track-interval` 256). Plan for this in the State cache type.
- **MLA (DeepSeek):** works the same way on the latent cache; smaller blocks per token.
- **Everything that changes KV must be in the key:** model and revision, LoRA adapter, KV dtype /
  quant scales, multimodal inputs, tenant salt.

---

## 7. Measured gains and when it does NOT help

| Result | Conditions | Source |
|---|---|---|
| Up to 5x throughput vs vLLM v0.2.5 / Guidance; biggest win in first-token latency on hits | Llama-7B on one A10G, Mixtral-8x7B on 8 A10G, fp16, Jan 2024 | [LMSYS blog](https://lmsys.org/blog/2024-01-17-sglang/) |
| Up to 6.4x throughput; hit rates 50-99% on their benchmarks; tree management 0.2 s (<0.3%) | Agents, few-shot, JSON, RAG, multi-turn chat | [SGLang paper v2](https://arxiv.org/html/2312.07104v2) |
| "No noticeable overhead even in the absence of cache hits" | Ablation | [LMSYS blog](https://lmsys.org/blog/2024-01-17-sglang/) |
| V1 APC "near-zero performance degradation, even when the cache hit rate is 0%" | vLLM V1 | [vLLM V1 blog](https://vllm.ai/blog/v1-alpha-release) |
| 1.5-14.5x lower mean, 2-10x lower p99 latency vs SGLang/vLLM data parallel | Mistral 7B, Llama-3 70B, multi-GPU | [Preble](https://arxiv.org/html/2407.00023v2) |
| Up to 15x throughput with vLLM + LMCache | Multi-round QA, document analysis | [LMCache](https://arxiv.org/abs/2510.09665) |
| 57x faster response, 2x throughput with precise routing | Vendor benchmark, not independent | [llm-d blog](https://llm-d.ai/blog/kvcache-wins-you-can-see) |

**When it does not help:**
- Every prompt is unique (no shared start), or the shared part is shorter than one block.
- Decode-heavy work: short prompt, long answer. Prefix caching only cuts prefill.
- Something varies early in the prompt: a timestamp or request id in the system prompt kills
  every hit after it. Context truncation (dropping old turns from the front) does the same;
  LMCache reports it can roughly halve the hit ratio ([LMCache](https://arxiv.org/abs/2510.09665)).
- Pool too small for the working set: entries are evicted before reuse (thrashing).
- Replicas with round-robin routing (NFR-SC25 notes this for ULIE).
- Sampling with `n > 1` already shares the prompt inside one request; APC adds little there.

---

## 8. Pitfalls and common bugs

| Pitfall | What goes wrong | Guard |
|---|---|---|
| Ref-count leak or double free | Block reused while still in use: fluent, **wrong** output | Invariant checks; fuzzed traces; cache on/off A/B (ADR-0016) |
| Hash collision trusted blindly | Another prompt's KV is used | Strong hash or **token compare on hit** (ULIE design) |
| Missing extra key | LoRA A gets LoRA B's KV; image A's KV reused for image B; int8-KV block reused in fp16 run | Put adapter id, MM hash, KV dtype, model revision in the key |
| Partial block cached | Later tokens appended into a "shared" block corrupt other users | Only full blocks shared; copy-on-write if partial reuse (TRT-LLM V2 copies) |
| Hash not tied to parent | Same 16 tokens in different contexts look equal | Chain the hash (parent in key) |
| Full-prompt hit | Zero tokens to compute, no logits | Always recompute the last prompt token |
| Evicting a parent before a child | Tree has holes; chain walk stops early | Evict leaves only / reverse-order free |
| Non-determinism | Same prompt, different tokens with cache on vs off, because batch shapes and kernels differ | Compare with tolerance; batch-invariant kernels if exact match is needed; llama.cpp documents this |
| Timing side channel | Attacker measures TTFT to guess another tenant's prompt token by token (Early Bird; InputSnatch 87% accuracy on prefix length) | Per-tenant salt; never share across tenants |
| Prefix-starving scheduling | Longest-prefix-first starves cold requests | Aging, or a window (vLLM admission window, Preble quotas) |
| Cache counted as "used" memory | Admission rejects requests although cached blocks are evictable | Count ref-0 cached blocks as free |
| Hash on CPU in the hot loop | Python/CPU hashing slows the scheduler | Hash once per filled block; cheap 64-bit hash |
| Tokenizer drift | Same text, different tokens after a template or tokenizer change: no hits | Cache keys are tokens; pin tokenizer; normalise chat templates |

---

## 9. How ULIE should do it

**Already decided.** [ADR-0016](../../../adr/0016-paged-kv-cache-and-prefix-index.md): hash chain per
full block, tenant salt in the first block, 64-bit fast hash plus a token compare on every hit,
behind a `PrefixIndex` interface; LRU over ref-0 blocks; radix tree only if measured. Requirements:
FR-K06, NFR-P18 (cached TTFT ≤ 20% of uncached, Qwen2.5-1.5B), NFR-S23 (tenant id in the hash),
NFR-SC25 (cache per replica, no cache-aware routing in v1), NG-16 (radix tree later).
**Milestone: M3 (MVP), task M3-4** ([plan/mvp.md](../../../design-history/mvp.md)).
[D20](../../../decisions.md): SGLang joins the benchmarks from this milestone.

**Design sketch (C++, engine thread only, no locks):**

```
Scheduler (ADR-0017)                     KV manager (ADR-0016)
  new request ----> PrefixIndex::match(tenant, tokens) ---> [blk 7, blk 3, ...] (ref++)
       |                 |  for j in blocks:
       |                 |    h = H64(parent_h, tokens_j, extra)   // extra = model rev, LoRA,
       |                 |    b = map.find(h); if !b: stop          //  KV dtype, MM hash, salt(j=0)
       |                 |    if stored_tokens(b) != tokens_j: stop  // collision -> miss
       |                 v
       |        num_computed = min(matched*B, prompt_len - 1)
       v
  StepPlan{num_new_tokens = prompt_len - num_computed, ...}
  block fills ----> PrefixIndex::insert(tenant, block_tokens, parent_h, blk)
  request ends ---> ref--; ref==0 -> free list tail (reverse order), hash kept
  pool empty -----> pop LRU head; if hashed: PrefixIndex::on_evict(blk)
```

| Choice | ULIE value | Why |
|---|---|---|
| Hash | 64-bit fast hash (e.g. xxh3/rapidhash; pick in M3) + token compare | Collision = miss, never wrong output; cheaper than sha256 |
| Token storage | Keep each cached block's token ids on the host (B x 4 bytes) | Needed for the compare; 64 B per block at B=16 |
| Block size | 16 first; measure 16/32/64 incl. hit rate | Section 3.4: B/2 tokens lost per request |
| Free list | One intrusive doubly linked LRU list, O(1) remove on hit | vLLM V1 lesson: O(1) eviction made APC "free" |
| Scheduler | FCFS in v1; optional "longest match first" within a small window later | Avoid starvation; v0.34.0-style admission window is cheap with hashes |
| Metrics | `ulie_prefix_cache_queries_total`, `ulie_prefix_cache_hits_total` (tokens), evictions; `usage.prompt_tokens_details.cached_tokens` in the API | NFR-P18 needs hit rate from `/metrics`; OpenAI usage field |
| Tests | Cache on/off greedy A/B; forced collision; two tenants share zero blocks; fuzzed alloc/free invariant; full-prompt hit | ADR-0016 checks table |
| Per-layer cache spec | PagedKV: as above. SlidingKV: only cache while blocks are in window, or disable hits for SWA models at first | D14; avoid silent wrong output |

**Later, behind the same interface:**
1. `RadixTreeIndex` (after v1.0) only if the block-16 hash chain leaves measurable hits on the table
   (multi-turn chat with short turns is the likely case).
2. CPU KV tier (FR-K13): evicted blocks copied to pinned host memory, still hashed. Best fit for a T4.
3. Cache-aware routing: start with consistent hashing on the first-block hash in an external router;
   publish "block stored / removed" events later so Dynamo- or llm-d-style routers can use ULIE.
4. Priority retention (TRT-LLM style) so a pinned system prompt survives bursts.

---

## 10. Hands-on exercises

**E1. Hash-chain prefix cache in 80 lines of Python (CPU, 15 min).**
```python
# prefix_sim.py  -- run: python3 prefix_sim.py
import hashlib, random, collections
B = 16
class Pool:
    def __init__(self, n): self.free = collections.OrderedDict((i, None) for i in range(n)); self.map = {}; self.meta = {}; self.ref = [0]*n
    def h(self, parent, toks): return hashlib.blake2b(repr((parent, toks)).encode(), digest_size=8).hexdigest()
    def match(self, toks):
        out, parent = [], "salt"
        for j in range(len(toks)//B):
            blk_t = tuple(toks[j*B:(j+1)*B]); hh = self.h(parent, blk_t); b = self.map.get(hh)
            if b is None or self.meta[b][1] != blk_t: break          # token compare on hit
            out.append(b); parent = hh
        return out
    # TODO: alloc() pops LRU head (drop its hash), insert(), release() appends in reverse order
```
Feed a synthetic trace: 5 system prompts of 1,000 tokens, 2,000 requests, 50-200 user tokens each.
Print token hit rate for pool sizes 200, 500, 2,000 blocks and B = 1, 16, 64. Expect hit rate to
fall with B for short prefixes and collapse when the pool is smaller than the working set.

**E2. Radix tree version (CPU, 30 min).** Same trace, implement `match / insert / evict_lru_leaf`
with node splitting. Check that at B=1 it matches E1's hits exactly, and count how many extra
tokens it saves over E1 at B=16. This is the "is a radix tree worth it?" measurement ADR-0016 asks for.

**E3. llama.cpp on your laptop (CPU, 20 min).**
```bash
# build once: cmake -B build && cmake --build build -j6 --target llama-server
./build/bin/llama-server -hf Qwen/Qwen2.5-0.5B-Instruct-GGUF:Q4_K_M -c 4096 -np 1 --port 8080
SYS=$(python3 -c "print('You are a careful assistant. ' * 150)")   # ~900 tokens
for cp in false true true; do
  curl -s localhost:8080/completion -d "{\"prompt\":\"$SYS Q: 2+2?\",\"n_predict\":8,\"cache_prompt\":$cp}" \
   | python3 -c "import sys,json; t=json.load(sys.stdin)['timings']; print(t['prompt_n'], round(t['prompt_ms']))"
done
```
Expect `prompt_n` ≈ 900 on the first call and only a few tokens on the cached calls. Then change one
word at the **start** of SYS and see the hit disappear.

**E4. vLLM on a Kaggle T4 (GPU, 30 min).** T4 has no bf16, so use `--dtype half`.
```bash
pip install vllm openai
vllm serve Qwen/Qwen2.5-1.5B-Instruct --dtype half --max-model-len 4096 --enable-prefix-caching &
# second run: replace --enable-prefix-caching with --no-enable-prefix-caching
```
Script: 50 requests, same ~1,000-token system message, different 30-token questions, `stream=True`,
record time to first chunk with the `openai` SDK (base_url `http://localhost:8000/v1`). Report p50
TTFT on vs off and `vllm:prefix_cache_hits` / `vllm:prefix_cache_queries` from `/metrics`
(metric names unverified; grep `/metrics` for `prefix_cache`). This is exactly NFR-P18's setup.

**E5. See the side channel (CPU, 20 min).** With E3's server, send a "victim" prompt that starts
with a secret word. Then send guesses `"<guess> ..."` and read `prompt_ms`. The right guess is
faster. Then explain in two sentences why ULIE's tenant salt (NFR-S23) blocks this.

---

## 11. Quiz

1. Why can a cached block only be reused as part of a prefix, not anywhere in the prompt?
2. A prompt has 1,000 shared tokens and block size 64. How many shared tokens are reused?
3. What does chaining the parent hash into each block's hash buy you?
4. Why does vLLM put a finished request's blocks on the free queue in reverse order?
5. Name two reasons a hash-chain cache and a radix-tree cache give different hit counts on the same trace.
6. Why does ULIE do a token compare on every hit, and what happens on a collision?

<details>
<summary>Answers</summary>

1. K and V for a token depend on all earlier tokens and on its position (RoPE). Only an exact match
   from position 0 guarantees identical KV.
2. floor(1,000 / 64) = 15 blocks = **960 tokens**; 40 tokens are recomputed.
3. A hit on block *j* proves the whole prefix up to *j* matches, so lookup is one map probe per block
   and the same 16 tokens in different contexts never collide by design.
4. The last block covers the longest prefix and is least likely to be reused, so it should be
   evicted first; parents survive longer.
5. Granularity (the tree can match inside a block or at token level, the hash only full blocks) and
   scheduling/eviction differences (longest-prefix-first, leaf-only eviction, LFU/priority policies).
6. ULIE uses a fast 64-bit hash, so collisions are possible. Comparing the stored tokens makes a
   collision a cache **miss** (recompute), never wrong output, and costs only a small memcmp.
</details>

---

## 12. Sources

All checked 2026-11-25 unless marked.

- vLLM prefix caching design: https://docs.vllm.ai/en/latest/design/prefix_caching.html
- vLLM V1 blog (zero-overhead APC, on by default): https://vllm.ai/blog/v1-alpha-release
- vLLM automatic prefix caching feature page: https://docs.vllm.ai/en/latest/features/automatic_prefix_caching.html
- SGLang paper: https://arxiv.org/abs/2312.07104 and https://arxiv.org/html/2312.07104v2
- SGLang RadixAttention blog (LMSYS): https://lmsys.org/blog/2024-01-17-sglang/
- SGLang server arguments: https://docs.sglang.io/advanced_features/server_arguments.html
- SGLang router: https://docs.sglang.ai/advanced_features/router.html (defaults differ between Python router and Rust gateway)
- TensorRT-LLM KV cache reuse: https://nvidia.github.io/TensorRT-LLM/latest/features/kvcache.html
- llama.cpp server README: https://github.com/ggml-org/llama.cpp/blob/master/tools/server/README.md
- LMDeploy TurboMind config: https://lmdeploy.readthedocs.io/en/latest/inference/turbomind_config.html
- LMCache paper: https://arxiv.org/abs/2510.09665 ; repo: https://github.com/LMCache/LMCache
- NVIDIA Dynamo router design: https://docs.nvidia.com/dynamo/latest/knowledge-base/modular-components/router/router-design
- llm-d precise prefix-cache routing: https://llm-d.ai/blog/kvcache-wins-you-can-see (vendor numbers)
- Preble: https://arxiv.org/html/2407.00023v2
- Prompt Cache: https://arxiv.org/abs/2311.04934
- Early Bird timing side channels: https://arxiv.org/html/2409.20002
- InputSnatch: https://arxiv.org/html/2411.18191v2
- Unverified today (IDs from memory): PagedAttention 2309.06180, Hydragen 2402.05099, ChunkAttention
  2402.15220, CachedAttention 2403.19708, CacheBlend 2405.16444, Mooncake 2407.00079
- ULIE internal: [ADR-0016](../../../adr/0016-paged-kv-cache-and-prefix-index.md),
  [memory-and-kv-cache](../../domains/memory-and-kv-cache.md),
  [recommended-stack](../../recommended-stack.md), [nfr.md](../../../nfr.md)
