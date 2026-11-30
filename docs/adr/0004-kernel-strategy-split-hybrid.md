# ADR-0004: Kernel strategy: split hybrid behind one ops registry

| Field | Value |
|---|---|
| Status | Accepted, pending owner review (amended 2026-11-30, D23) |
| Date | 2026-11-24 |
| Decision record | D10 in [../decisions.md](../decisions.md) (settles R2) |
| Supersedes / Amends | Amends D7 (own kernels narrowed to memory-bound ops and paged decode) |

## Context
- D7: vendor GEMM, own kernels for everything LLM-specific.
- The brief: do not build kernels from scratch without a compelling reason (R2 in
  [../research/README.md](../research/README.md)).
- The owner's goal is to prove inference-engineering depth. Writing kernels is part of that.
- Norms, RoPE, activations, KV writes, sampling and decode attention are memory-bound
  (arithmetic intensity below 1). The roofline gives a clear target, and the kernels are small
  ([inference-fundamentals](../research/domains/inference-fundamentals.md)).
- GEMM and prefill attention are compute-bound and heavily tuned by large teams.
- No single attention library covers T4, AMD and a C++-only build. FlashAttention-2 does not run
  on Turing. FlashInfer lists sm75, but which kernels work from C++ on a T4 is unverified
  ([recommended-stack](../research/recommended-stack.md) section 6).

## Decision drivers
- Performance where it matters, without years of tuning.
- Learning goal, stated openly.
- Must run on the free T4, on AMD via HIP, and on CPU.
- Correctness must be testable on the laptop.

## Options considered
| Option | Pros | Cons |
|---|---|---|
| All own kernels incl. GEMM | Most learning | A competitive GEMM is a project of its own; slow results |
| D7 as written (own everything except GEMM) | Lots of learning | Own prefill attention will trail FlashInfer for a long time |
| All libraries (brief) | Fastest path to speed | Little kernel learning; no library covers T4 + AMD + C++-only |
| **Split hybrid** | Library speed where compute-bound; own code where small and memory-bound | Two kinds of kernel to maintain; FlashInfer depends on a spike |

## Decision
- **Reuse:** GEMM via cuBLAS(Lt), hipBLAS(Lt), oneDNN/OpenBLAS (CPU). FlashInfer as the NVIDIA
  fast path for attention, **only if spike S1** (FlashInfer from C++ on a T4) passes. CK / aiter
  on AMD later. Marlin-style INT4 GEMM.
- **Build:** RMSNorm, RoPE, SiLU-mul, residual, embedding, KV write, sampling, paged decode
  attention, KV int8 quant/dequant, GGUF dequant + GEMV. Written once in CUDA C++, built for AMD
  with HIP.
- **Learning milestone (Should):** own FlashAttention-style prefill. Shipped as an option, not
  the default.
- **Every op** has a CPU reference implementation.
- All of it sits behind **one ops registry** (op x dtype x device capability -> implementation),
  chosen once at load time (see [ADR-0005](0005-backend-abstraction.md)).
- Own GEMM is a learning step after v1, benchmarked against cuBLAS.

## Consequences
- **Good:** fast where libraries are fast; real kernel work where it teaches most.
- **Good:** CPU references make every GPU kernel testable against a known answer.
- **Bad:** more code paths to test (own, library, CPU per op).
- **Risk:** spike S1 fails. Then own simple prefill is the NVIDIA default, the gap is reported
  honestly, and nothing else in the design changes.
- **Risk:** own decode attention stays slower than FlashInfer. That is accepted and published.

## How we check it
- Kernel test suite: each GPU kernel vs its CPU twin over a shape grid (llama.cpp
  test-backend-ops style), in CI on CPU and on GPU runs.
- Each own kernel reports % of measured bandwidth roofline on T4 (and L4 at milestones).
- Own-vs-library benchmarks (decode attention, sampling, later GEMM) published per milestone.
- Spike S1 result recorded in `decisions.md` before the attention work starts.

## Amendment 2026-11-30 (D23): fallback chain per op, capability checks
**Status:** Accepted (owner direction), Santhosh, 2026-11-30. Context: [ADR-0023](0023-generality-first.md).

| Change | What it means |
|---|---|
| Fallback chain per op | Each op x dtype has an ordered list of implementations, for example: library fast path, own tuned kernel, own generic kernel, CPU reference. At load time the registry walks the list and takes the first entry whose `supports(caps, op_desc)` is true |
| Capability checks only | `supports()` reads the device capability record (warp size, shared memory, tensor-core shapes, dtypes, SIMD level). It never tests a device name or a GPU model |
| Every skip is logged | One log line per skipped entry with the reason, a counter in `/metrics`, and the full choice list in `ulie doctor` |
| No crash for a missing fast kernel | Every op on a GPU backend has an own generic kernel that needs only base capabilities, so the chain always ends in a valid entry. Load fails only when no entry at all exists for the op and dtype, with a clear message |
| Dtype fallback | If the requested dtype is not supported (BF16 on sm_75), the nearest supported dtype is chosen and logged. This narrows [ADR-0005](0005-backend-abstraction.md)'s "no silent fallback" rule to: fallback is allowed inside one device and is never silent. Moving a model to another device is still never automatic |
| Test hook | `--disable-fast-paths` forces the generic chain; selftest runs both |
| Targets | "% of measured bandwidth roofline on T4" becomes "% of each device's measured roofline" ([ADR-0024](0024-portable-test-kit-and-compatibility-matrix.md)) |
| December scope | Own kernels for v0.1.0: embedding, RMSNorm, RoPE, SiLU-mul, residual add, paged KV write, paged decode attention, simple paged prefill, sampler; vendor GEMM. FlashInfer, own FlashAttention-style prefill, KV int8 and GGUF kernels move after December (D26) |

Extra checks:
| Check | Method | First milestone |
|---|---|---|
| Each chain ends in an entry valid on base capabilities | Registry unit test | v0.1.0 |
| Golden output equal with fast paths on and off | `ulie selftest --disable-fast-paths` | v0.1.0 |
| No device-name test in any `supports()` | Grep check in CI | v0.1.0 |

## Links
- [../research/README.md](../research/README.md) (R2)
- [../research/domains/inference-fundamentals.md](../research/domains/inference-fundamentals.md)
- [../research/domains/memory-and-kv-cache.md](../research/domains/memory-and-kv-cache.md)
- [../research/domains/quantization-and-optimization.md](../research/domains/quantization-and-optimization.md)
- [../research/engines/sglang.md](../research/engines/sglang.md)
- [../research/engines/llama-cpp.md](../research/engines/llama-cpp.md)
- [../research/recommended-stack.md](../research/recommended-stack.md) (section 6, "What we build ourselves")
