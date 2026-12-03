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
| Block hash | Deterministic, versioned hash per full block, fixed key; exact version-1 field order below |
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
| `block_list.h/.cpp` | Intrusive doubly linked FIFO of block ids: O(1) push, pop and remove from the middle |
| `block_pool.h/.cpp` | `BlockPool`: ids 0..N-1, ref counts, free list and evictable list (both LRU), keys for cached blocks, `num_blocks_for_budget` |
| `block_table.h/.cpp` | `BlockTable`: block ids plus reserved token count; `append_slots` (all or nothing, copy-on-write), `fork`, `release` (last block first) |
| `block_table_diff.h/.cpp` | Staged diffs (`kCreate`, `kAppend`, `kReplace`, `kDrop`) and `apply_diffs`, the host replay |
| `csr_page_table.h/.cpp` | `build_csr`: int32 `indptr`, `indices`, `last_page_len`, with overflow checks |
| `siphash.h/.cpp` | SipHash-2-4, written from the paper |
| `block_hash.h/.cpp` | Version-1 block hash, hash chain, `BlockKey` |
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

## Not in v0.1.0

Copy-on-write for n>1 (v0.2; ref counts are there from day one), int8 KV (v0.2), FP8 KV,
radix index, CPU offload tier, KV events.

## Decisions

D30, [ADR-0016](../../adr/0016-paged-kv-cache-and-prefix-index.md) (amended),
[spike S3](../../spikes/s3-paged-scheduler.md).
