# Status

**Owner:** Santhosh · **Status:** accepted · **Last updated:** 2026-11-30 · **Applies to:** v0.1.0 (December 2026)

Where each module stands. Updated at the end of every development day (2026-11-30 to 2026-12-17), then daily during buffer and testing. Tasks: [tasks.md](tasks.md). Dates: [timeline.md](timeline.md).

**Status values:** not started · in progress · done (done-check passes in CI) · blocked (reason in notes) · moved (to a later release, reason in the cut log)

## 1. Modules

| Module | Design | Tasks | Status | Updated | Notes |
|---|---|---|---|---|---|
| Build and CI | [developer-guide/building.md](../developer-guide/building.md) | T01, T02, T05, T26 | not started | 2026-11-30 | |
| core | [modules/core.md](../design/modules/core.md) | T03, T04 | not started | 2026-11-30 | |
| loader | [modules/loader.md](../design/modules/loader.md) | T07 | not started | 2026-11-30 | |
| models | [modules/models.md](../design/modules/models.md) | T08, T11 | not started | 2026-11-30 | |
| tokenizer | [modules/tokenizer.md](../design/modules/tokenizer.md) | T09 | not started | 2026-11-30 | |
| ops-registry | [modules/ops-registry.md](../design/modules/ops-registry.md) | T19, T27 | not started | 2026-11-30 | |
| backend-cpu | [modules/backend-cpu.md](../design/modules/backend-cpu.md) | T10, T14 | not started | 2026-11-30 | |
| backend-cuda-hip | [modules/backend-cuda-hip.md](../design/modules/backend-cuda-hip.md) | T20, T21, T25 | not started | 2026-11-30 | |
| kernels | [modules/kernels.md](../design/modules/kernels.md) | T22, T23, T24 | not started | 2026-11-30 | |
| kv-cache | [modules/kv-cache.md](../design/modules/kv-cache.md) | T12, T31 | not started | 2026-11-30 | |
| scheduler | [modules/scheduler.md](../design/modules/scheduler.md) | T13, T30 | not started | 2026-11-30 | |
| engine-loop | [modules/engine-loop.md](../design/modules/engine-loop.md) | T15 | not started | 2026-11-30 | |
| sampler | [modules/sampler.md](../design/modules/sampler.md) | T16, T24 | not started | 2026-11-30 | |
| server-api | [modules/server-api.md](../design/modules/server-api.md) | T17, T33 | not started | 2026-11-30 | |
| observability | [modules/observability.md](../design/modules/observability.md) | T18 | not started | 2026-11-30 | |
| test-kit | [modules/test-kit.md](../design/modules/test-kit.md) | T28, T29 | not started | 2026-11-30 | |
| Tests (golden, twin, fuzz, invariance) | [developer-guide/testing.md](../developer-guide/testing.md) | T06, T32, T33 | not started | 2026-11-30 | |
| User docs | [docs/README.md](../README.md) | T35 | not started | 2026-11-30 | Project base docs written 2026-11-30 |

## 2. Checkpoints

| Checkpoint | Due | Status | Passed on | Notes |
|---|---|---|---|---|
| CP0 Base, build system, CI | 2026-12-01 | not started | | |
| CP1 First CPU token | 2026-12-04 | not started | | |
| CP2 Serving core on CPU | 2026-12-07 | not started | | |
| CP3 CUDA and HIP backends | 2026-12-12 | not started | | |
| CP4 Test kit and hardening | 2026-12-15 | not started | | |
| CP5 Feature freeze | 2026-12-17 | not started | | |
| Go/no-go | 2026-12-24 | not started | | |

## 3. Cut log

Every scope cut under the [slip rule](timeline.md#5-slip-rule): date, item, moved to, reason.

| Date | Item | Moved to | Reason |
|---|---|---|---|
| - | none yet | - | - |

## 4. Daily log

One line per day: what passed, what did not, what is next.

| Date | Done | Not done | Next |
|---|---|---|---|
| 2026-11-30 | Project base docs, plan and decisions D23-D35 | Engine code not started | T01 CMake presets and CI skeleton |
