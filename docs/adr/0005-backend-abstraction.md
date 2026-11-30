# ADR-0005: Backend abstraction: two layers, capability-based selection, no silent fallback

| Field | Value |
|---|---|
| Status | Accepted, pending owner review (amended 2026-11-30, D23) |
| Date | 2026-11-24 |
| Decision record | Supports D10, D12 and D13 in [../decisions.md](../decisions.md) |
| Supersedes / Amends | Replaces the brief's single `ExecutionBackend.execute()` class |

## Context
- Goal 1 of the brief is hardware agnostic ([../research/brief.md](../research/brief.md)).
- The brief's example backend is one class with `execute(inputs)` for the whole model. That fits
  whole-model runtimes (OpenVINO, QNN). A kernel-level engine also needs memory types,
  streams/events, per-op capability checks and device enumeration
  ([hardware-and-accelerators](../research/domains/hardware-and-accelerators.md) F8).
- ggml splits device / buffer / stream / scheduler and asks `supports_op` per op
  ([llama-cpp](../research/engines/llama-cpp.md)). ONNX Runtime asks each provider what it can
  run, but **falls back to CPU silently** by default
  ([onnx-runtime](../research/engines/onnx-runtime.md)).
- The brief forbids silent precision or device changes
  ([reliability](../research/domains/reliability.md)).

## Decision drivers
- One engine core for CPU, NVIDIA and AMD, with Intel, Apple and NPUs addable later.
- No per-token dispatch cost.
- Clear failure on unsupported setups, never a silent slow or wrong path.
- Room for run-time loadable backends later without a redesign.

## Options considered
| Option | Pros | Cons |
|---|---|---|
| Brief's single `execute()` class | Simple; fits whole-model runtimes | No memory, streams or per-op checks; KV manager and scheduler bypassed |
| Use ggml as the execution layer | 18 backends for free | ggml owns KV layout and kernels: the learning core is gone |
| **Two layers (Device/Buffer/Stream/Event + ops registry)** | Small; matches ggml and ORT plugin EPs; per-op capability checks | We write and test it ourselves |

## Decision
- **Layer 1, Device:** `Device` (info, caps, `memory_stats()`), `Buffer` (weights, KV, scratch,
  host-pinned), `Stream`, `Event`, async copy, `last_error()`. Carries an `api_version`.
- **Layer 2, ops registry:** entries keyed by op x dtype x device kind, each with
  `supports(caps, op_desc)` and a launch function, and an `impl` tag (own, library, CPU ref).
- **Selection:** at model load, for each op, pick the best entry whose `supports()` is true.
  Fixed after load; no per-token dispatch.
- **No silent fallback:** device is explicit (`--device cuda:0 | cpu | auto`; `auto` logs its
  choice). Missing device, or an op or dtype with no entry (for example BF16 on T4), fails at
  load with a clear message, unless the user passes an explicit flag (`--allow-fallback` or
  `--dtype fp16`). A running model is never moved to CPU.
- The effective backend, device and dtype are logged and exposed in metrics labels.
- CUDA/HIP headers only under `src/backends/` and `src/kernels/`.
- Dynamic `.so`/`.dll` loading is deferred; the interface is designed ABI-ready. A whole-model
  `ModelBackend` kind (OpenVINO, QNN, TensorRT) may be added after v1 without touching layer 1.

## Consequences
- **Good:** new hardware is additive (a device + registry entries); capability checks are
  testable on CPU.
- **Good:** users always know what ran; behaviour differs from ORT on purpose.
- **Bad:** strict refusal means more start-up errors for users on odd setups.
- **Risk:** interface designed around CPU + CUDA misses an AMD or Intel need. Mitigation:
  compile-only ROCm CI early; review the interface when AMD lands.

## How we check it
- Unit tests on CPU: a fake device with limited caps makes load fail with the expected message.
- Test: BF16 model on a T4 (or fake sm75 caps) refuses without the flag; with the flag it runs
  FP16 and logs it.
- `ulie info` and `/metrics` show the effective backend, device and dtype.
- CI grep: no CUDA/HIP includes outside `src/backends/` and `src/kernels/`.

## Amendment 2026-11-30 (D23)
- **Op fallback inside one device is allowed and always logged.** If a fast implementation does
  not support the device, selection takes the next entry in the op's fallback chain (for example
  library fast path, own tuned kernel, own generic kernel on the same device) and logs the choice at
  load. This narrows "no silent fallback": the fallback is never silent, and a missing fast
  kernel never crashes ULIE ([ADR-0004 amendment](0004-kernel-strategy-split-hybrid.md), [ADR-0023](0023-generality-first.md)).
- **Unchanged:** a running model is never moved to another device; an explicitly requested
  device or dtype that is not supported still fails at load with a clear message. `--dtype auto`
  picks a supported dtype and logs it ([design](../design/README.md)).

## Links
- [../research/domains/hardware-and-accelerators.md](../research/domains/hardware-and-accelerators.md) (F8, backend interface)
- [../research/engines/llama-cpp.md](../research/engines/llama-cpp.md)
- [../research/engines/onnx-runtime.md](../research/engines/onnx-runtime.md)
- [../research/domains/reliability.md](../research/domains/reliability.md)
- [../research/recommended-stack.md](../research/recommended-stack.md) (sections 6, 7)
- [ADR-0004](0004-kernel-strategy-split-hybrid.md)
