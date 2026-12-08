# src/loader/

**Owner:** Santhosh · **Status:** in progress (T07) · **Last updated:** 2026-12-01 · **Applies to:** v0.1.0 (December 2026)

Reads model weights from disk.

| Item | Plan |
|---|---|
| Goes here | safetensors reader: mmap, sharded index files, strict header and bounds checks, clear refusal messages |
| Never here | Model-architecture logic, GGUF (after v0.1.0), any network download |
| Key interfaces | `ulie::loader::WeightSource` ([include/ulie/loader.h](../../include/ulie/loader.h)); file list in the [module page](../../docs/design/modules/loader.md#as-built-t07-2026-12-01) |
| Depends on | core |
| Planned build day | Day 3, 2026-12-02 (T07, fuzz target included); full fuzz suite in T32 |

Design: [loader](../../docs/design/modules/loader.md) ·
Layout: [repository-layout.md](../../docs/developer-guide/repository-layout.md)
