# ADR-0017: Token-budget step scheduler on one engine thread

| Field | Value |
|---|---|
| Status | Accepted, pending owner review |
| Date | 2026-11-24 |
| Decision record | No D-number of its own; follows [recommended-stack](../research/recommended-stack.md) section 3. Related: D17 (`EngineChannel`, one engine thread) in [../decisions.md](../decisions.md). The owner should add a D-number at review |
| Supersedes / Amends | None |

## Context
- The scheduler decides, every step, which requests run and how many tokens each gets. Batching, chunked prefill, preemption, priority and cancellation all live in it ([scheduling-and-batching](../research/domains/scheduling-and-batching.md)).
- Continuous batching is the standard. vLLM V1 uses one token budget per step and no separate prefill and decode phases. Chunked prefill falls out of it ([scheduling-and-batching](../research/domains/scheduling-and-batching.md), F2-F3).
- vLLM V1 removed swap. Recompute is the default, and the PagedAttention paper found it never more than 20% slower than swap (F6).
- On CPU, recompute is very slow, so "admit conservatively, don't preempt" is better there (F6 caveat; TensorRT-LLM's `GUARANTEED_NO_EVICT`).
- vLLM EngineCore and the SGLang scheduler both own all scheduler and KV state on one thread.

## Decision drivers
- Best-known design, and what interviewers ask about.
- Pure CPU logic: testable without a GPU, on the owner's laptop.
- Extensibility: speculative decoding and priority must fit without a rewrite (goal 6).
- Reliability: no lock bugs; cancellation safe at any point.

## Options considered
| Option | Pros | Cons |
|---|---|---|
| Static or timed batching | Simple | Wastes GPU on uneven output lengths |
| Slots (llama-server style) | Simple; proven | Weak on long-prompt interference and memory-aware admission |
| Separate prefill and decode batches | Familiar | Special cases; chunked prefill bolted on |
| **vLLM V1 token-budget step** | One rule covers chunking, prefix hits, preemption and draft tokens | Must port and test it ourselves |
| Swap-to-CPU preemption | Keeps KV | Removed by vLLM V1; second memory pool |

## Decision
- **Step plan:** each step produces `{request: num_tokens}` under one token budget. Running requests first, then waiting. Decode-first, with a long-prefill cap. Ported in C++ from vLLM V1 (Apache-2.0), credited.
- **Multi-token steps:** a request may get k tokens (prompt chunk, 1, or draft length), with rollback. This keeps speculative decoding cheap to add.
- **One engine thread** owns all scheduler and KV state. No locks. The front end talks to it only through `EngineChannel` (D17).
- **Preemption:** recompute only, all-or-nothing. Victim = latest admitted (FCFS) or lowest priority. A "no-evict" admission mode, default on the CPU backend. No swap in v1.
- **`Policy` interface:** waiting-queue order + victim choice. FCFS first; priority with aging later.
- **Cancellation:** applied at a step boundary; blocks freed; safe during chunked prefill.
- **Seam:** the scheduler emits a serialisable `StepPlan` to an `Executor`; v1 has `LocalExecutor`.
- **Deferred:** overlap (async) scheduling until profiling shows the need.

## Consequences
- **Good:** one model for every feature; starvation-free under FCFS; full test coverage on CPU with a fake runner.
- **Bad:** synchronous loop leaves some GPU idle time for small models; recompute wastes work under pressure.
- **Risks:** chunked prefill needs a prefill kernel over paged KV (mitigation: show it first on CPU and the fake runner); CPU thrash without no-evict mode (mitigation: no-evict default on CPU); vLLM's scheduler changes fast (copy the core idea, not every feature).

## How we check it
| Check | Method | First milestone |
|---|---|---|
| Trace replay gives expected step plans | Test: fake model runner in CPU CI | Phase 2 |
| Outputs identical under memory pressure | Test: same prompts with a tiny KV pool, preemption forced | Phase 2 |
| No starvation under FCFS | Test: max-queue-wait bound on a long trace | Phase 2 |
| Cancel during chunked prefill frees all blocks | Test: abort mid-prompt, check block invariant | Phase 2 |
| Chunked prefill lowers inter-token latency | Benchmark: mixed short chats + 4k prompts | Phase 2 |

## Links
- [scheduling-and-batching](../research/domains/scheduling-and-batching.md), [vllm](../research/engines/vllm.md), [sglang](../research/engines/sglang.md), [tensorrt-llm](../research/engines/tensorrt-llm.md)
- [distributed-inference](../research/domains/distributed-inference.md), [reliability](../research/domains/reliability.md)
- [ADR-0016](0016-paged-kv-cache-and-prefix-index.md), [recommended-stack](../research/recommended-stack.md)
