# ADR-0008: Platform support tiers

| Field | Value |
|---|---|
| Status | Accepted, pending owner review (amended 2026-11-30, D23, D33: tiers become validation status) |
| Date | 2026-11-24 |
| Decision record | D13 in [../decisions.md](../decisions.md) (settles R5) |
| Supersedes / Amends | Replaces the tier table that D3 pointed to in the pre-research `platform-support.md` |

## Context
- The brief asks for a hardware- and environment-agnostic engine: many OSes, CPUs and accelerators.
- One developer cannot test every OS x CPU x GPU at every release.
- What can be tested cheaply: Linux x86 CPU (laptop), NVIDIA (Kaggle T4, rentals), Linux arm64 / Windows / macOS CPU (free GitHub runners), AMD MI300X (paid, at milestones) ([feasibility](../research/feasibility.md), [deployment-and-environments](../research/domains/deployment-and-environments.md)).
- Graph-level runtimes (OpenVINO, QNN, TensorRT) take a whole compiled model. They bypass our KV manager and scheduler ([hardware-and-accelerators](../research/domains/hardware-and-accelerators.md), [onnx-runtime](../research/engines/onnx-runtime.md)).
- CUDA 13 cannot target pre-Turing GPUs ([deployment-and-environments](../research/domains/deployment-and-environments.md)).

## Decision drivers
- Honest claims: support only what is tested.
- Still let the engine run widely through the CPU path.
- Keep the backend interface open for later hardware.

## Options considered
| Option | Pros | Cons |
|---|---|---|
| Everything equally supported | Matches the brief's wording | Untestable; claims would be false |
| NVIDIA + AMD + CPU only; nothing else | Simple | Shuts the door on Apple, Intel, NPUs |
| **Tiers, with "designed for, not built" list** | Honest and extensible; uses free CI | Some users' platforms are Tier 2 or not built |

## Decision
| Tier | Platforms | What it means |
|---|---|---|
| Tier 1 | Linux x86-64 CPU; Linux + NVIDIA sm_75 and newer | Built and tested on every release; benchmarks published |
| Tier 2 | Linux arm64 CPU, Windows x64 CPU, macOS arm64 CPU (free CI runners) | Built and tested in CI; no performance claims |
| Tier 2 | Windows + CUDA | Built in CI, not GPU-tested |
| Tier 2 | Linux AMD ROCm (MI300X) | Once validated at a milestone (see [ADR-0007](0007-gpu-backend-order-cuda-first-hip-portable.md)) |
| Designed for, not built in v1 | Intel GPU (SYCL), Apple Metal, Vulkan, NPUs | Backend interface allows them; no code in v1 |
| Not in v1 | OpenVINO, QNN, TensorRT | Possible "whole-model delegate" backend after v1 |
| Never | Pre-Turing NVIDIA (includes Kaggle P100) | CUDA 13 cannot target it |

## Consequences
**Good**
- Every support claim maps to a CI job or a milestone run.
- The CPU path keeps the engine usable on most machines.

**Bad**
- No Apple GPU, Intel GPU or NPU in v1, although the brief lists them.
- Windows GPU users get a build that was never run on a GPU by us.

**Risks**
| Risk | Mitigation |
|---|---|
| Tier 2 rots because nobody runs it | CI fails the build, not a warning |
| Users read "designed for" as "supported" | Support matrix in the README states tiers plainly |
| AMD validation slips | ROCm stays out of Tier 2 until a milestone run passes |

## How we check it
- A support matrix in the README lists each platform, its tier and the CI job or run log that proves it. First milestone: v0.1 (phase 1).
- CI matrix covers every Tier 1 and Tier 2 build. Tier 2 CPU jobs from phase 1; Windows + CUDA build by v1.0.
- `ulie info` reports the platform and refuses unsupported GPUs with a clear message.

## Amendment 2026-11-30 (D23, D33): tiers become validation status
**Status:** Accepted (owner direction), Santhosh, 2026-11-30. Context:
[ADR-0023](0023-generality-first.md), [ADR-0024](0024-portable-test-kit-and-compatibility-matrix.md).

The tier table above described what the project promised to test. ULIE is now general (D23):
it builds for every target and runs wherever a correct path exists. What a user needs to know is
what was actually checked. So tiers are replaced by a per-cell **validation status** in the
[compatibility matrix](../testing/compatibility-matrix.md):

| Status | Meaning | Replaces |
|---|---|---|
| Validated by owner | Santhosh ran `ulie doctor`, `selftest` and the golden check on this machine; results JSON linked | Tier 1 |
| Built only | CI compiles it (and runs CPU tests where a runner exists); no GPU run yet | Tier 2 |
| Untested | Not built in CI or never run | "Designed for, not built" |

| Change | What it means |
|---|---|
| Build targets | NVIDIA sm_75 to sm_120 plus PTX; AMD gfx90a, gfx942, gfx1030, gfx1100, gfx1151; CPU AVX2, AVX-512, NEON; Linux, Windows, macOS ([ADR-0023](0023-generality-first.md)) |
| Kaggle T4 | A cheap development GPU only, not a tier anchor or a target |
| RDNA | No longer "not claimed": gfx1030, gfx1100 and gfx1151 are build targets and get a status like any other |
| `ulie info` refusing unsupported GPUs | Replaced by `ulie doctor`: it reports what will run and which fallbacks apply. Only GPUs below the minimum build target (pre-Turing NVIDIA) are refused |
| Still not in v1 | OpenVINO, QNN, TensorRT; Intel, Apple and Vulkan backends move to the roadmap after December |

The README support table is generated from (or copied from) the matrix; it never says more than
the matrix does.

## Links
- [feasibility](../research/feasibility.md) (platform tiers row)
- [hardware-and-accelerators](../research/domains/hardware-and-accelerators.md)
- [deployment-and-environments](../research/domains/deployment-and-environments.md) (R5 options)
- [vllm](../research/engines/vllm.md), [onnx-runtime](../research/engines/onnx-runtime.md)
- [recommended-stack](../research/recommended-stack.md), section 7 and "Backend plan by phase"
- [research README](../research/README.md), row R5
