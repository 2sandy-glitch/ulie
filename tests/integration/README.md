# tests/integration/

**Owner:** Santhosh · **Status:** planned · **Last updated:** 2026-11-30 · **Applies to:** v0.1.0 (December 2026)

End-to-end tests across modules.

| Item | Plan |
|---|---|
| Goes here | Server tests with the official `openai` SDK, SSE streaming, cancel on disconnect, invariance tests (batch size, request order, chunk size, prefix cache, preemption give the same tokens), mutation self-test (T33) |
| Never here | Single-unit tests; performance numbers |
| Runs | CI with tiny-random models on CPU; GPU runs on GPU machines |
| Planned build day | Day 8, 2026-12-07 (T17) onward; invariance Day 16 (T32, T33) |

Strategy: [testing.md](../../docs/developer-guide/testing.md) · Layout: [repository-layout.md](../../docs/developer-guide/repository-layout.md)
