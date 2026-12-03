# Module: KV cache

**Owner:** Santhosh · **Status:** planned · **Last updated:** 2026-11-30 · **Applies to:** v0.1.0 (December 2026)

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

## Not in v0.1.0

Copy-on-write for n>1 (v0.2; ref counts are there from day one), int8 KV (v0.2), FP8 KV,
radix index, CPU offload tier, KV events.

## Decisions

D30, [ADR-0016](../../adr/0016-paged-kv-cache-and-prefix-index.md) (amended),
[spike S3](../../spikes/s3-paged-scheduler.md).
