# src/scheduler/

**Owner:** Santhosh · **Status:** in progress (T13) · **Last updated:** 2026-12-01 · **Applies to:** v0.1.0 (December 2026)

Decides what runs in each step under a token budget.

| Item | Plan |
|---|---|
| Goes here | Token-budget scheduler ported from spike S3, continuous batching, chunked prefill, recompute preemption |
| Never here | Device or model code; threads (the scheduler runs on the one engine thread, D28) |
| Key interfaces | `Scheduler::schedule() -> StepPlan`, `Request` state rows |
| Depends on | core, kv |
| Planned build day | Day 6, 2026-12-05 (T13); chunked prefill Day 15 (T30) |

Done-check: C++ trace replay equals the S3 oracle step by step.

Design: [scheduler](../../docs/design/modules/scheduler.md) ·
Layout: [repository-layout.md](../../docs/developer-guide/repository-layout.md)
