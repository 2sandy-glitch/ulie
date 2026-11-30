# Adding a backend

**Owner:** Santhosh · **Status:** planned · **Last updated:** 2026-11-30 · **Applies to:** v0.1.0 (December 2026)

> **Planned.** v0.1.0 has three backends: CPU, CUDA, HIP. New backends (Intel, Apple Metal,
> Vulkan) come after v1.0 and each starts with an RFC (D35). Interface design:
> [ADR-0005](../adr/0005-backend-abstraction.md), [backend-cpu](../design/modules/backend-cpu.md),
> [backend-cuda-hip](../design/modules/backend-cuda-hip.md).

## 1. What a backend provides

| Part | Responsibility |
|---|---|
| Device discovery | List devices; fill the capability struct (arch, memory, warp size, dtypes, matrix units, limits, driver/runtime versions) |
| Memory | Device allocation in pools, pinned host staging, copies, events |
| Streams/queues | Ordered execution; no global device synchronise inside the step loop |
| Ops | Implementations registered in the op registry, each with a `supports()` check |
| KV layout | The byte layout inside a KV block (`kv_layout()`); the page table stays engine-wide (D30) |
| GEMM | Vendor library or own kernel |
| Doctor info | Fields for `ulie doctor` and the results JSON |
| Error mapping | Vendor errors to ULIE errors; sticky errors marked as unrecoverable |

## 2. Steps

1. Write an RFC: target devices, toolchain, dependency, test hardware, who will run the tests.
2. Add the CMake option and preset (`ULIE_ENABLE_<NAME>`), compile-only in CI if no runner has
   the device.
3. Implement discovery and capability detection first; make `ulie doctor` show the device.
4. Implement memory, streams and copies; unit tests for each.
5. Register ops one at a time. Missing ops fall back to the CPU only for tests; a backend is usable
   for serving only when every required op has a device implementation.
6. Run the kernel twin grid and the golden tests through `ulie selftest`.
7. Add the backend's rows to the [compatibility matrix](../testing/compatibility-matrix.md).

## 3. Rules

- Vendor headers only inside `src/backends/<name>/` and `src/kernels/` (D31).
- No change to the scheduler, KV pool or engine loop is needed to add a backend. If one seems
  needed, that is an interface change and goes into the RFC.
- Multi-device work follows the process model in ADR-0025 (one process per device rank later; seams
  only in v0.1.0).
