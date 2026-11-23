# ADR-0016: Own paged KV cache with a hash-chain prefix index

| Field | Value |
|---|---|
| Status | Accepted, pending owner review |
| Date | 2026-11-24 |
| Decision record | No D-number of its own; follows [recommended-stack](../research/recommended-stack.md) section 4. Related: D10 (page tables shared with FlashInfer) and D14 (per-layer cache spec) in [../decisions.md](../decisions.md). The owner should add a D-number at review |
| Supersedes / Amends | None |

## Context
- The KV cache, not the weights, decides how many users fit on a GPU. Llama-3.1-8B in fp16 needs 128 KiB per token ([memory-and-kv-cache](../research/domains/memory-and-kv-cache.md)).
- Paging cuts waste from 60-80% to under 4% ([memory-and-kv-cache](../research/domains/memory-and-kv-cache.md), F2).
- No reusable C++ KV manager exists outside full engines. It is CPU-side logic, testable on the laptop, and the most valuable part to build and show ([memory-and-kv-cache](../research/domains/memory-and-kv-cache.md)).
- Block size is a trade-off. The vLLM paper picked 16; vLLM moved its default to 64 in v0.34.0 ([memory-and-kv-cache](../research/domains/memory-and-kv-cache.md), F3).
- Modern models are hybrids: a layer may own full KV, sliding-window KV, a latent (MLA) cache or a recurrent state. Adding cache types later would be a rewrite ([model-architectures](../research/domains/model-architectures.md)).

## Decision drivers
- Memory efficiency and concurrency (goal 4).
- Model agnostic (goal 2): hybrid and MLA layers must fit later.
- Correctness: a prefix-cache bug gives fluent wrong output ([feasibility](../research/feasibility.md), risk 4).
- Tenant safety: shared prefixes can leak prompts by timing ([security-and-supply-chain](../research/domains/security-and-supply-chain.md)).
- No device malloc on the per-token path: `cudaFree` synchronises the device.

## Options considered
| Option | Pros | Cons |
|---|---|---|
| Contiguous per-request buffers | Simplest | 60-80% waste; no sharing |
| **Own paged pool + hash-chain prefix cache** | Under 4% waste; O(1) lookup; small code; salt fits in the hash | Only full blocks are shared |
| Own paged pool + radix tree (SGLang) | Token-exact sharing; cache-aware scheduling | Tree splits and lock counts; more code to get right |
| Reuse an engine's KV manager | Proven | Python (vLLM, SGLang) or tied to TRT-LLM; no learning |
| vAttention (virtual memory KV) | No block tables | CUDA-only; breaks HIP and CPU paths |

## Decision
- **Block pool:** own C++ paged pool. Block tables, ref counts, LRU free list. One KV allocation at start-up, plus a workspace arena. No device malloc per token.
- **Block size:** a setting. Start at 16; pick 16, 32 or 64 by benchmark.
- **Prefix cache:** hash chain per full block (vLLM style). Key = hash(parent hash, block tokens, extra keys). Tenant salt in the first block. A fast 64-bit hash plus a token compare on every hit, so a collision is a miss, never wrong output.
- **`PrefixIndex` interface:** the hash chain is the first implementation. A radix tree may replace it later, only if measured.
- **Eviction:** LRU over blocks with ref count 0; a finished request's blocks go to the tail in reverse order.
- **Per-layer cache spec:** each layer declares PagedKV, SlidingKV, Latent or State. v1 builds PagedKV and SlidingKV.
- **Page table format:** CSR int32 (indptr, indices, last_page_len), so own kernels and FlashInfer read the same tables.
- **Memory estimator:** KV formula plus a profiled worst-case forward; reject requests that can never fit.

## Consequences
- **Good:** high concurrency per GPU; one manager for all backends; hybrids need a new cache type, not a rewrite; the core interview topic is built by hand.
- **Bad:** prefixes shorter than one block are never shared; we own every ref-count bug.
- **Risks:** silent wrong output from ref counts (mitigation: invariant checks, cache on/off A/B tests); a 64-bit hash is weaker than sha256 (mitigation: token compare on hit); FlashAttention needs 256-token pages, so it is not a fast path here.

## How we check it
| Check | Method | First milestone |
|---|---|---|
| Block accounting invariant (free + used = total, ref counts ≥ 0) | Test: fuzzed alloc/free/share traces in CPU CI | Phase 2 |
| Cache on and off give identical tokens | Test: A/B on a fixed prompt set | Phase 2 |
| Collision gives a miss, not wrong output | Test: forced hash collision | Phase 2 |
| No device allocation per token | Test: count allocator calls during decode | Phase 2 |
| Block size choice | Benchmark: 16 vs 32 vs 64, results committed | Phase 2 |

## Links
- [memory-and-kv-cache](../research/domains/memory-and-kv-cache.md), [model-architectures](../research/domains/model-architectures.md)
- [security-and-supply-chain](../research/domains/security-and-supply-chain.md), [vllm](../research/engines/vllm.md), [sglang](../research/engines/sglang.md)
- [recommended-stack](../research/recommended-stack.md), [feasibility](../research/feasibility.md)
