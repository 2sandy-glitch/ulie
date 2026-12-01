# src/ops/

**Owner:** Santhosh · **Status:** in progress (T10) · **Last updated:** 2026-12-01 · **Applies to:** v0.1.0 (December 2026)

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

Built so far (T10): `OpKind`, `SimdLevel`, and the fallback chain walk `select_impl` with its log
lines. The full registry is T19. Details: [ops-registry, As
built](../../docs/design/modules/ops-registry.md#as-built-t10-first-part-branch-feat-t10-cpu-kernels).

Design: [ops-registry](../../docs/design/modules/ops-registry.md) ·
Layout: [repository-layout.md](../../docs/developer-guide/repository-layout.md)
