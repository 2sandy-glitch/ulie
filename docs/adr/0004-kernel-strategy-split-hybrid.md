# ADR-0004: Kernel strategy: split hybrid behind one ops registry

| Field | Value |
|---|---|
| Status | Accepted, pending owner review |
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

## Links
- [../research/README.md](../research/README.md) (R2)
- [../research/domains/inference-fundamentals.md](../research/domains/inference-fundamentals.md)
- [../research/domains/memory-and-kv-cache.md](../research/domains/memory-and-kv-cache.md)
- [../research/domains/quantization-and-optimization.md](../research/domains/quantization-and-optimization.md)
- [../research/engines/sglang.md](../research/engines/sglang.md)
- [../research/engines/llama-cpp.md](../research/engines/llama-cpp.md)
- [../research/recommended-stack.md](../research/recommended-stack.md) (section 6, "What we build ourselves")
