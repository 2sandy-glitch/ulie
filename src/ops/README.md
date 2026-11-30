# src/ops/

**Owner:** Santhosh · **Status:** planned · **Last updated:** 2026-11-30 · **Applies to:** v0.1.0 (December 2026)

The operation registry: one name per op, many implementations, a fallback chain.

| Item | Plan |
|---|---|
| Goes here | Op descriptors, `supports(DeviceCaps, shape, dtype)` checks, registry that picks the best implementation and logs each fallback |
| Never here | Kernel bodies (they live in `backends/` and `kernels/`), vendor headers |
| Key interfaces | `OpRegistry`, `OpImpl::supports`, `OpImpl::run` |
| Depends on | core |
| Planned build day | Day 9, 2026-12-08 (T19); fallback tests Day 13 (T27) |

Rule (D23): no device ever crashes for lack of a fast kernel. The chain ends at a portable
implementation, and every fallback is logged once.

Design: [ops-registry](../../docs/design/modules/ops-registry.md) ·
Layout: [repository-layout.md](../../docs/developer-guide/repository-layout.md)
