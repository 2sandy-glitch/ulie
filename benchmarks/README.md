# benchmarks/

**Owner:** Santhosh · **Status:** planned · **Last updated:** 2026-11-30 · **Applies to:** v0.1.0 (December 2026)

Micro-benchmarks and bench scenario definitions.

| Item | Plan |
|---|---|
| Goes here | Op micro-benchmarks, scenario files (prompt and output lengths, concurrency) that `ulie bench` runs |
| Never here | Results files, numbers tuned to one GPU, model weights |
| Method | Results as % of each device's measured roofline; interleaved A/B runs ([benchmarking.md](../docs/developer-guide/benchmarking.md)) |
| Planned build day | Day 14, 2026-12-13 (T29) |

Never publish a number that was not measured. Report misses as they are. Layout: [repository-layout.md](../docs/developer-guide/repository-layout.md)
