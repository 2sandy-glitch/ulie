# src/testkit/

**Owner:** Santhosh · **Status:** planned · **Last updated:** 2026-11-30 · **Applies to:** v0.1.0 (December 2026)

The portable test kit Santhosh runs on each of his machines.

| Item | Plan |
|---|---|
| Goes here | `ulie doctor` (OS, CPU, SIMD, GPUs, drivers, caps), `ulie selftest` (CPU-twin grids, golden subset on every present device), `ulie bench` (roofline %), results JSON writer |
| Never here | Hard-coded numbers for one GPU; pass/fail thresholds that are not in the schema |
| Key interfaces | `ulie doctor`, `ulie selftest`, `ulie bench`, results JSON ([test-kit.md](../../docs/developer-guide/test-kit.md)) |
| Depends on | everything above |
| Planned build day | Day 14, 2026-12-13 (T28, T29) |

Results feed the [compatibility matrix](../../docs/testing/compatibility-matrix.md) (D33, ADR-0024).

Design: [test-kit](../../docs/design/modules/test-kit.md) ·
Layout: [repository-layout.md](../../docs/developer-guide/repository-layout.md)
