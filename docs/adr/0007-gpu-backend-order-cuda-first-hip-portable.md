# ADR-0007: GPU backend order: CUDA first, HIP-portable from day one

| Field | Value |
|---|---|
| Status | Accepted, pending owner review (amended 2026-11-30, D23, D31) |
| Date | 2026-11-24 |
| Decision record | D12 in [../decisions.md](../decisions.md) (settles R4) |
| Supersedes / Amends | Amends D6 ("NVIDIA and AMD from the start") on timing |

## Context
- The brief asks for NVIDIA and AMD support. D6 said both from the start; the brief said AMD in phase 4.
- NVIDIA is cheap to test: Kaggle T4 is free, RTX 3090/4090/L4 rent for $0.22-0.44/h ([hardware-and-accelerators](../research/domains/hardware-and-accelerators.md), F7).
- AMD has no free tier. The only realistic rental is MI300X at $2.39/h. The owner's laptop iGPU (gfx1035) is not on AMD's support list ([deployment-and-environments](../research/domains/deployment-and-environments.md)).
- HIP is close to a copy of CUDA. llama.cpp builds its AMD backend from its CUDA sources ([llama-cpp](../research/engines/llama-cpp.md), [hardware-and-accelerators](../research/domains/hardware-and-accelerators.md)).
- CUDA 13 needs driver 580+ and keeps Turing (sm_75), so the T4 is still a valid target ([deployment-and-environments](../research/domains/deployment-and-environments.md)).

## Decision drivers
- Small budget; most GPU time must be free or cheap.
- AMD support must not become a rewrite later.
- Portability discipline is itself a skill worth showing.

## Options considered
| Option | Pros | Cons |
|---|---|---|
| A. NVIDIA and AMD from day one, both validated | Best portability on paper | Two toolchains and two bug sets from the start; AMD debugging on paid time; slows phase 1 a lot |
| B. CUDA only; AMD in phase 4 | Cheapest, fastest start | CUDA-only habits (inline PTX, warp size 32) make the port a rewrite |
| **C. CUDA first, HIP-portable from the first kernel, compile-only ROCm CI, MI300X runs at milestones** | Low cost; portability kept honest; proven pattern | Compiling is not running correctly; wave64 (MI300X) vs wave32 (RDNA) differences show only on real hardware |

## Decision
Option C.
- NVIDIA first: sm_75 (T4) to sm_90 plus PTX. A CUDA 13.x build, and a CUDA 12.x build if Kaggle's driver is older than 580.
- Every shared kernel must compile under HIP. Rules:
  - vendor calls only through one thin `gpu_*` wrapper header;
  - no inline PTX in shared kernels;
  - warp/wavefront size read from the device capability struct, never hard-coded to 32;
  - any CUDA-only fast path (for example Hopper features, FlashInfer) is a separate, optional kernel in the ops registry.
- A compile-only ROCm job runs in CI from early on.
- AMD MI300X (gfx942) is run and validated at milestones, not daily.

## Consequences
**Good**
- Phase 1 and 2 run on free or cheap NVIDIA hardware.
- The AMD port is a build flag plus fixes, not a rewrite.

**Bad**
- Some NVIDIA-only tricks are slower to use: they need a separate kernel and a HIP alternative.
- AMD numbers arrive late (v1.0 breadth phase).

**Risks**
| Risk | Mitigation |
|---|---|
| HIP portability rots between AMD runs | Compile-only CI on every change; MI300X run at each milestone ([feasibility](../research/feasibility.md), risk 5) |
| RDNA (wave32) stays untested | Stated in the support matrix; RDNA is not claimed |
| Kaggle driver older than 580 | Dual CUDA 12/13 builds; spike records `nvidia-smi` first |

## How we check it
- CI: ROCm compile-only job passes on every merge. First milestone: phase 1-2.
- Code review rule: no `asm("` PTX or literal warp size 32 in shared kernel files (grep check in CI).
- MI300X milestone run: op tests and golden outputs match the CPU reference within tolerance. First milestone: v1.0 (phase 4).

## Amendment 2026-11-30 (D23, D31): compile-time warp size, 64-bit masks, CI targets
**Status:** Accepted (owner direction), Santhosh, 2026-11-30. Evidence:
[improvements §3 item 8, §5.2](../research/improvements.md).

ROCm 7 made `warpSize` a run-time value, not a `constexpr`. Code that sizes arrays or unrolls
loops by warp size then fails to compile or is slow. A 32-bit ballot or shuffle mask silently drops
lanes 32-63 on wave64 GPUs (gfx90a, gfx942). llama.cpp and vLLM both moved to a compile-time
constant per target.

| Change | What it means |
|---|---|
| Warp size is a compile-time constant | `ULIE_WARP` is set per target at compile time: 32 on NVIDIA and on RDNA (gfx10xx, gfx11xx), 64 on CDNA (gfx9xx, from `__GFX9__`). Kernels use it as `constexpr`. **Replaces** the rule "warp size read from the device capability struct" above and the run-time `W` choice in the [spike S2](../spikes/s2-cuda-hip-one-source.md) plan |
| Host check | The host reads the device's warp size and checks it equals the compiled value for that target; a mismatch fails `ulie doctor` and load, with a clear message |
| 64-bit lane masks on HIP | A `lane_mask_t` type: 32-bit on CUDA, 64-bit on HIP. No literal `0xffffffff` masks in shared kernels |
| Vendor calls isolated | CUDA and HIP headers and calls only in `src/backends/` and `src/kernels/`, through one `vendor.h` wrapper |
| CI targets | Compile-only: CUDA sm_75, sm_80, sm_86, sm_89, sm_90, sm_100, sm_120 plus PTX; HIP gfx90a, gfx942, gfx1030, gfx1100, gfx1151. `-Werror` in kernel code |
| Resource reports | CI prints registers and spills per kernel (`-Xptxas -v` on CUDA; the HIP resource-usage report on AMD) and fails on new spills, following llama.cpp's HIP quality check |
| Validation | AMD and NVIDIA cards are run by Santhosh on his machines in the testing window (D26), not only "MI300X at milestones". The T4 is a development GPU (D23) |

Extra checks:
| Check | Method | First milestone |
|---|---|---|
| No literal warp size or 32-bit full mask in shared kernels | Grep check in CI | v0.1.0 |
| Every listed target compiles with no new spills | CI compile-only jobs | v0.1.0 |
| Warp-level ops give the same result on wave32 and wave64 | selftest on one card of each kind, when available | 2026-12-24 |

## Links
- [hardware-and-accelerators](../research/domains/hardware-and-accelerators.md) (R4 options and recommendation)
- [deployment-and-environments](../research/domains/deployment-and-environments.md)
- [llama-cpp](../research/engines/llama-cpp.md)
- [feasibility](../research/feasibility.md)
- [recommended-stack](../research/recommended-stack.md), section 7
