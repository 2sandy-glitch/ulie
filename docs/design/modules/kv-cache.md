# Module: KV cache

**Owner:** Santhosh · **Status:** in progress (T12) · **Last updated:** 2026-12-01 · **Applies to:** v0.1.0 (December 2026)

Folder: `src/kv_cache/`. Part of [architecture v2](../README.md), section 5.4.

## Purpose

Manage the memory that holds attention keys and values for every running request: a pool of
fixed-size blocks, an engine-wide page table, and a prefix cache that lets requests with the same
opening tokens share blocks.

## Responsibilities

| Area | What it does |
|---|---|
| Block pool | One device allocation at start-up, split into blocks. Ref count per block. Free list; cached blocks (ref 0, hash known) evicted LRU |
| Page table | Per request, an ordered list of block ids. Kept on the host; changes staged as diffs and copied to the device before each forward (CSR: `indptr`, `indices`, `last_page_len`) |
| KV layout | Bytes inside a block come from `Device::kv_layout()`; the pool never assumes a layout (D30) |
| Block hash | Deterministic, versioned hash per full block, SipHash-2-4 under a fixed key. Version 1 hashes, in this order: hash version, parent hash, token count, token ids, `tenant_salt`, `adapter_id`, `multimodal_key` (the last three are 0 in v0.1.0). Test vectors lock it (D30) |
| Prefix cache | Map hash to block; on a hit, compare the stored key (own tokens, extras, parent hash). A collision on one block is a miss; the link to the parent is checked by hash only |
| Sizing | Pool size from free memory after weights and workspace, or from `--kv-blocks` |

## Interface sketch

```cpp
class BlockPool {
 public:
  static Result<BlockPool> create(Device&, const KvShape&, int num_blocks, int block_size);
  Result<std::vector<BlockId>> allocate(int n);   // may evict cached blocks
  void ref(BlockId); void unref(BlockId);
  int num_free() const;                           // invariant: free + used == total
};

BlockHash block_hash_v1(BlockHash parent, uint64_t tenant_salt, uint32_t adapter_id,
                        std::span<const int32_t> tokens);

class PrefixIndex {                               // hash map now; radix tree later
 public:
  virtual std::vector<BlockId> match(uint64_t tenant, std::span<const int32_t> tokens) = 0;
  virtual void insert(BlockHash, std::span<const int32_t> tokens, BlockId) = 0;
  virtual void on_evict(BlockId) = 0;
};
```

## Depends on

[core](core.md), `Device` for the allocation and layout. Used by [scheduler](scheduler.md) and
[engine-loop](engine-loop.md). Kernels read blocks through the page table only.

## Build days

| Day | Date | Work |
|---|---|---|
| 6-7 | 2026-12-05 to 2026-12-06 | Block pool, page table, staged diffs (ported from spike S3) |
| 8-9 | 2026-12-07 to 2026-12-08 | Block hash with a locked test vector, prefix cache, LRU eviction |

## Tests

- Invariant after every operation: free + used + cached = total; no ref count below zero.
- Property fuzz with tiny pools: random allocate, ref, unref, evict sequences.
- Hash test vector: fixed inputs give a fixed 64-bit value on every OS and compiler.
- Prefix cache on vs off gives identical outputs; a forced collision is a miss.
- Shuffled block order gives identical attention output (kernel tests).

## As built (T12, 2026-12-01, branch feat/T12-paged-kv)

Module `ulie::kv_cache`, namespace `ulie::kv`, headers included as `kv_cache/<name>.h`.
Bookkeeping only: no tensor memory and no byte offsets (D30). One engine thread owns it (D28).

| File | Job |
|---|---|
| `kv_types.h` | `BlockId` (int32), `kNullBlock` (-1), `RequestId`, `BlockCopy{src, dst}` |
| `blocks/block_list.h/.cpp` | Intrusive doubly linked FIFO of block ids: O(1) push, pop and remove from the middle |
| `blocks/block_pool.h/.cpp` | `BlockPool`: ids 0..N-1, ref counts, free list and evictable list (both LRU), keys for cached blocks, `num_blocks_for_budget` |
| `blocks/block_table.h/.cpp` | `BlockTable`: block ids plus reserved token count; `append_slots` (all or nothing, copy-on-write), `fork`, `release` (last block first) |
| `blocks/block_table_diff.h/.cpp` | Staged diffs (`kCreate`, `kAppend`, `kReplace`, `kDrop`) and `apply_diffs`, the host replay |
| `page_table/csr_page_table.h/.cpp` | `build_csr`: int32 `indptr`, `indices`, `last_page_len`, with overflow checks |
| `hashing/siphash.h/.cpp` | SipHash-2-4, written from the paper |
| `hashing/block_hash.h/.cpp` | Version-1 block hash, hash chain, `BlockKey` |
| `kv_manager.h/.cpp` | `KvManager`: the FR-S11 interface plus diffs, CSR export and `check_invariants` |

Block states: **free** (ref 0, no key, on the free list), **used** (ref >= 1), **evictable**
(ref 0, has a key, on the evictable list). `allocate` takes free blocks first, then evicts
evictable blocks oldest first. `inc_ref` on an evictable block brings it back into use. A
double free or ref underflow returns `kInternal`, and a bad id returns `kInvalidArgument`.
Neither is undefined behaviour.

Scheduler interface (FR-S11): `can_allocate(req, k)`, `allocate_slots(req, k)` returns the
copy-on-write copies to run, `free(req)`, `prefix_hit(tokens, extras)` returns the number of
leading tokens in cached full blocks. Also `fork(parent, child)`, `register_full_blocks`,
`take_diffs()`, `export_csr(batch)`. `prefix_hit` takes no refs. Attaching a hit to a table is T31.

Copy-on-write (FR-K19): before a write into a partly filled last block that another table
shares, `append_slots` swaps in a new block and returns `BlockCopy{src, dst}`. The diff stream
records it as `kReplace`. Full shared blocks are never copied.

Block hash, version 1 (D30): SipHash-2-4, key `"ULIE-KV-HASH-V1!"`, over little-endian
`u32 version, u64 parent (0 = root), u32 n, i32 tokens[n], u64 tenant_salt, u32 adapter_id,
u64 multimodal_key`. Locked vectors in `tests/unit/kv_cache/block_hash_test.cpp` were checked
against a separate Python implementation. A hit needs the whole stored `BlockKey` to compare
equal (hash, parent, tokens and extras), so a collision counts as a miss. The salt is written into
every block, not only the first, which is stricter than D30 asks.

Tests (`ulie_kv_cache_tests`, 44 tests): unit tests per operation and error path; locked hash
vectors; CSR export against a hand-built example; a seeded property test (6 pool shapes x 25
seeds x 400 steps) that runs the full invariant after every step. The invariant checks
free + used + evictable == total, ref count == tables holding the block, list membership,
block count == ceil(tokens / block_size), diff replay == tables, keys match the tokens, and
writes only into ref-1 blocks. libFuzzer target `tests/fuzz/kv_ops_fuzz.cpp` uses the same
driver (`tests/unit/kv_cache/kv_ops_driver.h`). Five planted bugs (fork without ref, no
copy-on-write, eviction keeping a stale key, block count off by one, lookup without token
compare) each made a test fail.

## As built (T14, 2026-12-01, branch feat/T14-paged-attention)

T14 puts real KV bytes behind the T12 bookkeeping on the CPU. The split follows D30: this module
still has no byte offsets; the CPU backend owns the storage and its layout
([backend-cpu](backend-cpu.md), T14).

| Piece | Where | What |
|---|---|---|
| Page table | `KvManager::export_csr(batch)` (T12) | One CSR row per sequence of the step, in batch order; the forward and the kernels read only `indptr` and `indices` |
| Storage | `ulie::cpu::CpuPagedKvCache` (`backends/cpu/attention/paged_kv.h`) | Per layer K and V `[num_blocks][block_size][kv_heads][head_dim]` FP32, allocated once; `bytes_per_block()` for pool sizing; `copy_block` runs a `BlockCopy` |
| Slots | `LlamaCpuModel::forward_paged` | Once per step: `slot = indices[indptr[s] + pos / block_size] * block_size + pos % block_size` per token, checked against the sequence's blocks and the pool |
| Write | `paged_kv_write` | Each new token's K/V row to its slot, every layer, before attention |
| Read | `paged_attention` | Each token reads its sequence's keys `0..pos` through the page table |

Flow of one step (`engine/generate/greedy_generate.cpp` for one sequence, `engine/generate/batch_generate.cpp` for
many): `allocate_slots(req, n)` per scheduled sequence, `export_csr(scheduled)`, build the
flattened batch (`token_ids`, `positions`, `token_seq` = CSR row, `logit_tokens`), then
`forward_paged`. Both drivers size the pool so no request is ever preempted (preemption is T13/T15)
and check that `allocate_slots` returns no copy-on-write copies (they never fork; the engine does since ST3).

Tests: shuffled block ids in every kernel test; paged == contiguous bit for bit on the tiny
random model (block sizes 1, 3, 16) and on all 4 golden models x 8 prompts (block size 16); a
batch of the 8 golden prompts == each prompt alone, bit for bit, for 3 schedules (orders, admission
rate, prefill chunks of 8, a 32-token step budget, block sizes 16 and 4).

## As built (T31, 2026-12-08, branch feat/T31-prefix-cache)

Prefix caching, after vLLM's hash-based automatic prefix caching. It reuses the T12 pieces (block
hash, keyed lookup with a full compare, evictable LRU) and adds the attach step.

| Piece | What |
|---|---|
| `KvManager::attach_prefix(request, tokens, extras, max_tokens)` | Walks the hash chain over whole blocks (each block's hash includes its parent's) and stops at the first miss or at `max_tokens`. The new request's table is built from the hit blocks with one more ref each (`BlockTable::adopt`); an evictable block is revived with its key. Diffs: `kCreate` + one `kAppend` per block. Returns the tokens attached; no hit, no table |
| `register_full_blocks` | Now incremental: it remembers per request how many leading blocks are keyed and the last hash, so each block is hashed once, not from block 0 every step |
| Freed blocks | A keyed block whose last holder ends goes to the evictable tail with its key, so later requests still hit it until `allocate` reuses it (LRU, tail of a prefix before its head) |
| Collisions | A hit needs the stored key to equal the new one (hash, parent, tokens, extras), so a hash collision is a miss. Different `tenant_salt` never share blocks |

Scheduler side (`SchedulerConfig::enable_prefix_caching`, default off in the struct, on through
the `prefix-caching` setting):

- On admission (new or after a recompute preemption) the request attaches its longest cached
  prefix and starts at `num_computed = hit`. The cap is `num_tokens - 1`, so at least one token is
  always computed and the step has logits to sample from (whole blocks only, so a full-block hit
  recomputes its last block).
- If the request is then not admitted (budget, slots, no-evict reserve), the blocks are given
  back at once and stay cached.
- After each step, blocks a request filled are registered before a finished request is freed.
- No-evict admission counts only the blocks a request still needs, not the ones it attached.
- Counters in tokens: `prefix_query_tokens` (tokens of admitted requests) and `prefix_hit_tokens`,
  exported as `ulie_prefix_cache_queries_total` and `ulie_prefix_cache_hits_total`.

Done-check, CPU: the tiny Qwen3 gives bit-identical tokens with the cache off, on, and on in a
14-block pool with evictions and preemptions, for requests sharing a 13- or 18-token prefix (and
equal to each request run alone). A seeded property test with shared prefixes runs 1200 requests
per admission mode with the full invariant after every step and every output checked through the
page table. Qwen3-0.6B through `ulie serve`: same text with the cache on and off; 96 of 175 prompt
tokens served from the cache. The GPU re-run is part of T34.

## As built (T37, 2026-12-11, branch feat/T37-sliding-window)

Sliding window: `KvManager::free_outside_window(request, window)`, called after a step, gives back
every block wholly before the next query's first visible key (`num_tokens - window + 1`). The
slot becomes `kNullBlock`, so later positions keep their blocks, and a `kReplace` diff records it
(D28). A partly filled last block always stays. Null slots are skipped by fork and release, keep
the prefix-cache hash chain (it hashes tokens, not blocks), and are allowed only as a prefix of a
table. Freeing is only done when every layer uses the same window (`kv_free_window`), as all
layers share one table. The scheduler calls it for every running request after each step.

Tests: 4 manager tests, a window op in the random-ops property test (and so in `kv_ops_fuzz`), and
an engine test: a windowed tiny model gives every request its alone tokens with chunked prefill,
prefix caching and preemption, with at most 4 x 3 + 2 blocks in use (the test fails with freeing
off).

## As built (ST2, branch feat/ST2-int8-kv)

int8 KV cache on the GPU (#70). Off by default: Santhosh sets the quality bar first.

| Part | Where | What |
|---|---|---|
| Format | `backends/cpu/attention/paged_kv_int8.h` | The FP32 layout (D30) with FP16 keys and signed 8-bit values. Each (token, KV head) row of values has one FP32 scale: `scale = max abs / 127`, `q = round(x / scale)`, halves to even. `3 * head_dim + 4` bytes per key and value row instead of `8 * head_dim`: 2.6 times smaller |
| Why FP16 keys | [results](../../../results/models/2026-12-25-pc-1-int8-kv/README.md) | A few key channels are much larger than the rest in every token, so one int8 scale per row loses the small ones. With int8 keys Qwen3-0.6B picked the FP32-KV token at 92% of 5,034 positions, with FP16 keys at 99.5% |
| Why one scale per row | | A row is converted once, when it is written, from that token's numbers only. The conversion adds no dependence on the batch, the prefill chunk size or the block, so with kernels whose rows do not depend on the batch shape, batching, preemption and prefix caching give the same bits. With the fast kernels the FP32 numbers that go in differ in their last bits (see below). Int8 keys with one scale per channel over 32 tokens (the first idea in #70) score the same as FP16 keys and are smaller, but need an FP32 buffer for the tokens of an unfinished group |
| Bad numbers | same | A value row with a NaN or an infinity gets an infinite scale and reads back as NaN; a key past the FP16 range (65,504) becomes infinite, so the sampler reports it as it does with FP32 KV |
| CPU twin | `paged_kv_int8.cpp` | `quantize_kv_row`, `paged_kv_write_int8` and `dequantize_kv`. The oracle for attention is `paged_attention_ref` over the read-back numbers |
| GPU | `kernels/kv_int8.cuh`, `kernels/paged_attention.cu` | `paged_kv_write` converts when the view has int8 storage; the decode, split-KV and prefill kernels are templates over the storage (`KvRow<kInt8>`). The FP32 instance does the same maths as before |
| Memory budget | `apps/ulie/serve_command.cpp` | `kv-cache-mib` holds more blocks with int8 |
| Setting | `gpu-kv-dtype` (`ULIE_GPU_KV_DTYPE`, `--gpu-kv-dtype`) | `f32` (default) or `int8`, for `ulie serve` and `ulie bench`. On the CPU the cache stays FP32 and a warning says so |

Results on the RTX A4000 ([details](../../../results/models/2026-12-25-pc-1-int8-kv/README.md)): Qwen3-0.6B with FP32
weights picks the FP32-KV token at 1,024 of 1,024 steps, with BF16 weights at 1,020. The pool is 2.64
times smaller; decode is about 7% slower.

**Alone and in a batch.** With the fast kernels, a prompt can get other last bits beside other prompts
than alone: cuBLAS computes the same row differently for another number of rows, whatever the other rows hold
(`pc-2`: 5 results for one row in batches of 1 to 64, up to 3e-7 of its maximum apart). FP32 weights with FP32 KV keep
that small: log-probabilities of the 20 best tokens change by up to 6e-5. Rounding to int8 values and FP16 keys, or
to BF16 inputs of the GEMM, turns some last bits into whole steps, and the change grows to 0.05-0.3
nats. So int8 KV and BF16 weights can each flip a token whose two best candidates are close; the cached prefix of an
earlier request does the same without any neighbour. With `force-impl gemm:generic` and requests that start in
one step, alone and together are exactly equal with int8 KV
([measurements](../../../results/models/2026-12-29-pc-2-batch-effect/README.md), with what is still open). Tests:
`GpuEngineKv.TokensDoNotDependOnTheSchedule` compares log-probabilities bit for bit with batch-invariant kernels;
`GpuBatchGolden` does it on real weights, and prints the size of the change with the fast kernels.

Not built: int8 KV in the CPU engine (the twin is scalar and only for tests), and the integer
dot product of the notes in #70.

## Not in v0.1.0

Copy-on-write for n>1 (v0.2; ref counts are there from day one), int8 KV (v0.2), FP8 KV,
radix index, CPU offload tier, KV events.

## Decisions

D30, [ADR-0016](../../adr/0016-paged-kv-cache-and-prefix-index.md) (amended),
[spike S3](../../spikes/s3-paged-scheduler.md).
