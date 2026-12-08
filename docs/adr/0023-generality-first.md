# ADR-0023: Generality first

**Owner:** Santhosh · **Status:** accepted · **Last updated:** 2026-11-30 · **Applies to:** v0.1.0 (December 2026)

| Field | Value |
|---|---|
| Status | Accepted (owner direction) |
| Date | 2026-11-30 |
| Decision record | D23 in [../decisions.md](../decisions.md) |
| Supersedes / Amends | Amends D12, D13; ADR-0004, ADR-0007, ADR-0008 (see their 2026-11-30 amendments) |

## Context
- Phase 0 planned around one development GPU (Kaggle T4, sm_75) and a few reference configs (REF-*).
  Targets such as "% of vLLM on a T4" tie the design to that card.
- Santhosh owns or can reach several GPUs, CPU architectures and operating systems. He will test
  ULIE on them in the testing window (2026-12-20 to 2026-12-24, D26).
- Devices differ in warp size (32 or 64), memory size, tensor-core shapes, dtype support (BF16 is
  missing on Turing, FP8 needs newer parts) and SIMD level (AVX2, AVX-512, NEON)
  ([hardware-and-accelerators](../research/domains/hardware-and-accelerators.md)).
- A fast path (vendor library, special kernel) often supports only some devices. Failing hard on
  the rest makes the engine narrow ([improvements §5.2](../research/improvements.md)).

## Decision drivers
- One engine, many machines, no per-device branches in the core.
- Correct output first; speed second; never a crash because a fast kernel is missing.
- Numbers that mean the same thing on every device.
- One developer: the matrix must be checkable with a portable kit, not a lab.

## Options considered
| Option | Pros | Cons |
|---|---|---|
| Optimise for the T4, port later | Fastest start | Turing habits (FP16 only, warp 32) leak into every kernel; ports become rewrites |
| A fixed list of supported GPUs, refuse others | Simple claims | Not general; refuses hardware that would work |
| **Capability detection plus a fallback chain per op; targets as % of each device's roofline** | Runs wherever a correct path exists; claims stay honest per device | More code paths to test; needs a test kit (ADR-0024) |

## Decision
- **Detect, never assume.** At start-up the device layer fills a capability record: vendor,
  architecture, warp size, memory, compute units, tensor-core support, dtypes (FP32, FP16, BF16,
  FP8, INT8), and on CPU the SIMD level. Kernels and the ops registry read only this record.
- **Build targets:**

| Family | Targets |
|---|---|
| NVIDIA (CUDA) | sm_75 to sm_120, plus PTX for newer parts |
| AMD (HIP) | gfx90a, gfx942, gfx1030, gfx1100, gfx1151 |
| CPU | x86-64 AVX2 and AVX-512, arm64 NEON; chosen at run time |
| OS | Linux, Windows, macOS (CPU everywhere; GPU where the vendor toolkit exists) |

- **Fallback chain per op.** Each op has an ordered list: fast path, own generic GPU kernel, then
  CPU reference where the backend allows host fallback. The first entry whose `supports(caps)` is
  true is chosen at load time. Every skip is logged with the reason. Details: ADR-0004 amendment.
- **Unsupported dtype** (for example BF16 on sm_75): the engine picks the nearest supported dtype
  (FP16 or FP32), logs it, and records it in `/metrics` labels.
- **Performance targets** are a % of the device's measured roofline (memory bandwidth for
  memory-bound ops, vendor-GEMM peak for compute-bound ones), measured by `ulie bench`. The old
  REF-* configs stay only as examples.
- **The T4 is a development GPU.** It is used because it is cheap, not because it is the target.

## Consequences
- **Good:** any machine with a supported OS runs ULIE, at least on CPU; GPU claims follow what
  was measured on that GPU.
- **Good:** new hardware usually needs a capability entry and a test run, not new core code.
- **Bad:** more paths per op to test; CI only compiles GPU code, so running is checked by Santhosh.
- **Risk:** a silent slow fallback. Mitigation: every fallback is logged, counted in metrics and
  listed by `ulie doctor`.
- **Risk:** the target list grows build time. Mitigation: presets build only the local targets
  by default; CI builds all.

## How we check it
| Check | Method | First milestone |
|---|---|---|
| No device name or warp size literal in core code | Grep check in CI | v0.1.0 |
| Every op has a chain that ends in an entry valid on any device of its backend | Registry test | v0.1.0 |
| Forcing each fast path off still gives the golden output | Selftest with `--disable-fast-paths` | v0.1.0 |
| CUDA and HIP compile for every listed target | CI compile-only jobs | v0.1.0 |
| Each owner machine has a results JSON and a matrix row | ADR-0024 test kit | 2026-12-24 |

## Amendment 2026-12-03 (clarification, no new decision)

Two lines of the Decision above disagree with the [ADR-0005 amendment](0005-backend-abstraction.md)
and the design home, which are the rules the code follows. This records which text applies:

- **Fallback stays on one device.** The chain is fast path, own tuned, own generic kernel on the
  same device. A running model never moves to the CPU; "CPU reference where the backend allows
  host fallback" means the CPU twin is the floor of the CPU backend and the test reference for GPU
  kernels, not a run-time fallback for a GPU model.
- **Dtype.** `--dtype auto` picks a dtype the device supports and logs it. An explicitly requested
  dtype the device lacks (for example `--dtype bf16` on sm_75) fails at load with a message that
  names the device and the missing support. It is never changed silently.

## Links
- [improvements](../research/improvements.md) §3, §5.2
- [hardware-and-accelerators](../research/domains/hardware-and-accelerators.md)
- [ADR-0004](0004-kernel-strategy-split-hybrid.md), [ADR-0005](0005-backend-abstraction.md),
  [ADR-0007](0007-gpu-backend-order-cuda-first-hip-portable.md), [ADR-0008](0008-platform-support-tiers.md)
- [ADR-0024](0024-portable-test-kit-and-compatibility-matrix.md)
