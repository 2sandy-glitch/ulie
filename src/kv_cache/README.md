# src/kv_cache/

**Owner:** Santhosh · **Status:** in progress (T12) · **Last updated:** 2026-12-01 · **Applies to:** v0.1.0 (December 2026)

Paged KV cache memory: blocks, block tables and the prefix cache.

| Item | Plan |
|---|---|
| Goes here | Block pool with ref counts, engine-wide page table, staged block-table diffs, deterministic versioned block hash, hash prefix cache with LRU eviction |
| Never here | Byte layout inside a block (owned by the backend, D30), attention math, scheduling policy |
| Key interfaces | `BlockPool`, `BlockTable`, `BlockHash`, `PrefixCache` |
| Depends on | core |
| Planned build day | Day 6, 2026-12-05 (T12); prefix cache Day 15 (T31) |

Design: [kv-cache](../../docs/design/modules/kv-cache.md) ·
Layout: [repository-layout.md](../../docs/developer-guide/repository-layout.md)
