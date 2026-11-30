# tests/unit/

**Owner:** Santhosh · **Status:** planned · **Last updated:** 2026-11-30 · **Applies to:** v0.1.0 (December 2026)

Fast tests of one class or function. No model files, no GPU.

| Item | Plan |
|---|---|
| Goes here | `<unit>_test.cpp` with GoogleTest: dtypes, tensor view, config precedence, block pool, scheduler with a fake runner, sampler, stop rules |
| Never here | Tests that need weights, a GPU or the network |
| Runs | Every CI job on Linux, Windows and macOS (x64 and arm64) |
| Planned build day | Day 2, 2026-12-01 (T03) onward; each task adds its tests first (D27) |

Tests land in a separate commit before the code they check (D27).

Strategy: [testing.md](../../docs/developer-guide/testing.md) · Layout: [repository-layout.md](../../docs/developer-guide/repository-layout.md)
