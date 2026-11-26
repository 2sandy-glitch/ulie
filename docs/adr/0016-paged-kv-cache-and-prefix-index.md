# ADR-0016: Own paged KV cache with a hash-chain prefix index

| Field | Value |
|---|---|
| Status | Accepted, pending owner review (2026-11-26 amendment approved by the owner; D22) |
| Date | 2026-11-24 |
| Decision record | No D-number of its own; follows [recommended-stack](../research/recommended-stack.md) section 4. Related: D10 (page tables shared with FlashInfer) and D14 (per-layer cache spec) in [../decisions.md](../decisions.md). The owner should add a D-number at review |
| Supersedes / Amends | None. Amended 2026-11-26 (see the amendment section) |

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
- **`PrefixIndex` interface:** the hash chain is the first implementation. A radix tree is the second implementation (FR-K20, Should, M4; see the amendment); the hash chain stays the default until the radix index measures equal or better.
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

## Amendment 2026-11-26: copy-on-write sharing and the radix index
**Status:** accepted by the owner on 2026-11-26 (D22), so that ULIE covers both a mini vLLM and a mini SGLang.

| Change | What it means | Requirement | Milestone |
|---|---|---|---|
| Copy-on-write blocks | A sequence can be forked: the child's block table points at the parent's blocks and ref counts go up. Only the holder of a ref-count-1 block may write into it. A write into a shared block first copies it; all copies in a step run as one batched device copy before the KV write | FR-K19 (Must) | M3 |
| Parallel sampling uses it | `n` > 1 prefills once, forks `n` ways, and shares the prompt blocks. This is the PagedAttention paper's parallel-sampling case | FR-D15, FR-S19, FR-A26 (Must) | M3 |
| Beam search uses it | Beams fork and drop through block-table forks and ref-count releases, never by copying a whole KV cache. The paper measured the biggest memory saving here (37.6-55.2% on OPT-13B, Alpaca) | FR-S20 (Should) | M4 |
| Radix-tree `PrefixIndex` | The radix tree (SGLang RadixAttention) becomes an explicit M4 item behind the same `PrefixIndex` interface. Nodes hold runs of whole blocks and split on divergence; a match ending inside a block reuses it through copy-on-write. The hash chain stays first (M3) and stays the default until the radix index measures equal or better | FR-K20 (Should), replaces FR-K16 | M4 |

Why now: copy-on-write is a block-manager rule. Adding it after the pool, the invariant tests and
the kernels exist would mean reworking all three. The radix index needs no new interface, only a
second implementation, so it waits for M4.

Extra checks:
| Check | Method | First milestone |
|---|---|---|
| A write into a shared block copies it once and leaves the other sequence unchanged | Test: fork, write, compare both block contents | M3 |
| Invariant holds with forks | Test: fuzzed fork/write/free traces in CPU CI | M3 |
| `n` = 4 counts prompt blocks once | Test: block counter after prefill | M3 |
| Hash chain and radix tree give the same outputs | Test: the FR-K07 interface suite and an A/B run on both | M4 |
| Radix vs hash hit rate and TTFT | Benchmark: shared-prefix and multi-turn workloads | M4 |

Learn-first notes: [paged-attention §3.5](../research/landscape/techniques/paged-attention.md),
[prefix-caching §3.3](../research/landscape/techniques/prefix-caching.md),
[sglang §4.1](../research/landscape/engines/sglang.md).

## Links
- [memory-and-kv-cache](../research/domains/memory-and-kv-cache.md), [model-architectures](../research/domains/model-architectures.md)
- [security-and-supply-chain](../research/domains/security-and-supply-chain.md), [vllm](../research/engines/vllm.md), [sglang](../research/engines/sglang.md)
- [recommended-stack](../research/recommended-stack.md), [feasibility](../research/feasibility.md)
