# tests/kernels/

**Owner:** Santhosh · **Status:** planned · **Last updated:** 2026-11-30 · **Applies to:** v0.1.0 (December 2026)

Each op checked against its CPU twin over a grid of shapes and dtypes.

| Item | Plan |
|---|---|
| Goes here | Grid harness, per-op grid definitions and tolerance entries, fallback-chain tests (each fast kernel disabled in turn) |
| Never here | Model-level output checks (those are `tests/golden/`) |
| Checks | Poison-filled buffers (NaN fill), canaries around outputs, shuffled KV pages, 64-bit lane masks on HIP |
| Runs | CPU side in CI; GPU side on the dev GPU and on Santhosh's machines via `ulie selftest` |
| Planned build day | Day 10, 2026-12-09 (T21 harness); Days 11-13 (T22-T24, T27) |

Strategy: [testing.md](../../docs/developer-guide/testing.md) · Layout: [repository-layout.md](../../docs/developer-guide/repository-layout.md)
