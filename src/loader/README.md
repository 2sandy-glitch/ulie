# src/loader/

**Owner:** Santhosh · **Status:** planned · **Last updated:** 2026-11-30 · **Applies to:** v0.1.0 (December 2026)

Reads model weights from disk.

| Item | Plan |
|---|---|
| Goes here | safetensors reader: mmap, sharded index files, strict header and bounds checks, clear refusal messages |
| Never here | Model-architecture logic, GGUF (after v0.1.0), any network download |
| Key interfaces | `SafetensorsFile`, `WeightIndex` (name to tensor view) |
| Depends on | core |
| Planned build day | Day 3, 2026-12-02 (T07); fuzz target in T32 |

Design: [loader](../../docs/design/modules/loader.md) ·
Layout: [repository-layout.md](../../docs/developer-guide/repository-layout.md)
