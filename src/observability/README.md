# src/observability/

**Owner:** Santhosh · **Status:** in progress (T18 registry built) · **Last updated:** 2026-12-07 · **Applies to:** v0.1.0 (December 2026)

Observability: metrics, request logs and profiling markers.

| Item | Plan |
|---|---|
| Goes here | Prometheus counters and gauges (queue, running, KV use, tokens, prefix hits), one finish line per request, NVTX / ROCTX range macros that compile to nothing when off |
| Never here | Vendor headers in shared code (markers go through a thin wrapper), HTTP serving (that is `server/`) |
| Key interfaces | `Metrics`, `ULIE_RANGE(name)` |
| Depends on | core |
| Planned build day | Day 9, 2026-12-08 (T18) |

Design: [observability](../../docs/design/modules/observability.md) ·
Layout: [repository-layout.md](../../docs/developer-guide/repository-layout.md)
