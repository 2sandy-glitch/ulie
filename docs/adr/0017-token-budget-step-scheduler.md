# ADR-0017: Token-budget step scheduler on one engine thread

| Field | Value |
|---|---|
| Status | Accepted, pending owner review (2026-11-26 amendment approved by the owner, D22; amended 2026-11-30, D28) |
| Date | 2026-11-24 |
| Decision record | No D-number of its own; follows [recommended-stack](../research/recommended-stack.md) section 3. Related: D17 (`EngineChannel`, one engine thread) in [../decisions.md](../decisions.md). The owner should add a D-number at review |
| Supersedes / Amends | None. Amended 2026-11-26 (see the amendment section) |

## Context
- The scheduler decides, every step, which requests run and how many tokens each gets. Batching, chunked prefill, preemption, priority and cancellation all live in it ([scheduling-and-batching](../research/domains/scheduling-and-batching.md)).
- Continuous batching is the standard. vLLM V1 uses one token budget per step and no separate prefill and decode phases. Chunked prefill falls out of it ([scheduling-and-batching](../research/domains/scheduling-and-batching.md), F2-F3).
- vLLM V1 removed swap. Recompute is the default, and the PagedAttention paper found it never more than 20% slower than swap (F6).
- On CPU, recompute is very slow, so "admit conservatively, don't preempt" is better there (F6 caveat; TensorRT-LLM's `GUARANTEED_NO_EVICT`).
- vLLM EngineCore and the SGLang scheduler both own all scheduler and KV state on one thread.

## Decision drivers
- Best-known design, and the core technique of modern engines.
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
- **Deferred:** overlap (async) scheduling until profiling shows the need (now an M4 item, see the 2026-11-26 amendment).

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

## Amendment 2026-11-26: overlap scheduling and sequence groups
**Status:** accepted by the owner on 2026-11-26 (D22), so that ULIE covers both a mini vLLM and a mini SGLang.

| Change | What it means | Requirement | Milestone |
|---|---|---|---|
| Overlap ("zero-overhead") scheduling is no longer deferred to after v1.0 | While the device runs step N, the engine thread plans and prepares step N+1 (SGLang's overlap loop). Step N's sampled ids reach step N+1 on the device through a future-token map, so the CPU never waits for them. Stop checks, streaming and cancel for step N run one step late, and a token made after a stop is dropped. Freeing a block is logical at once; physical reuse waits until the step that may read it is done. Still one engine thread: the overlap is CPU work against GPU work, not two scheduler threads | FR-S21 (Should), replaces FR-S16 | M4, after profiling |
| It is built only after profiling | First measure host time per step: a T4 Nsight profile as a pre-check, the NFR-P28 verdict on REF-L. Ship it on by default only if it measures faster; keep `--no-overlap` | NFR-P28 | M4 |
| Sequence groups | A request with `n` > 1 is one group of `n` sequences: scheduled together, preempted together as one victim, cancelled together | FR-S19 (Must) | M3 |
| Beam search | A group whose sequences are re-ranked each step | FR-S20 (Should) | M4 |

What this changes now (M3): per-request token buffers live in fixed rows of the persistent batch,
and the `StepPlan` already names the step it depends on, so the overlap loop can be added in M4
without changing the plan format.

Extra checks:
| Check | Method | First milestone |
|---|---|---|
| A group is preempted and cancelled as a whole | Test: fake-runner trace with `n` = 4 and a tiny pool | M3 |
| Same output with overlap on and off | Test: golden suite and the A/B matrix with overlap on | M4 |
| Stop, cancel and preemption still correct with overlap | Test: the existing scheduler suite with overlap on | M4 |
| Overlap hides host time | Benchmark: Nsight trace and step time at batch 1 and 32, before and after | M4 |

Learn-first notes: [sglang §4.4](../research/landscape/engines/sglang.md),
[continuous-batching §5, §8](../research/landscape/techniques/continuous-batching.md),
[vllm §4.3](../research/landscape/engines/vllm.md) (async scheduling).

## Amendment 2026-11-30 (D28): engine loop shape
**Status:** Accepted (owner direction), Santhosh, 2026-11-30. Evidence:
[improvements §3 item 5, §5.1, §8](../research/improvements.md). Changes the 2026-11-26 amendment above.

| Change | What it means |
|---|---|
| Depth knob | The loop has a pipeline depth: 1 now (plan, run, read results), 2 later (plan step N+1 while the device runs step N). Depth 2 ships after December, on by default only if an interleaved A/B run is faster |
| Output placeholders, not a future map | At depth 2, a request's next input slot holds a placeholder that the device fills with the sampled id (vLLM's async scheduler pattern). This replaces the SGLang future-token map named in the 2026-11-26 amendment, because SGLang turns overlap off for mixed chunked-prefill steps and every ULIE step is mixed |
| State rows separate from batch slots | Each request owns a fixed row for its token buffer, sampling state and RNG counter. The batch refers to rows through an index map, so reordering or removing requests does not move state. The sampler writes into the request's row |
| Staged block-table diffs | Block-table changes are sent to the device as diffs staged in the pinned ring (D29), not as a full table rebuild each step |
| Preemption = finish + re-add | A preempted request frees its blocks and goes back to the waiting queue with its generated tokens as prompt. No separate swap or resume path |
| One engine thread | Unchanged: one thread owns scheduler and KV state. The engine never calls a device-wide synchronize; it waits on events |
| Depth-1 rule | Requests that need host state between steps (grammar masks, host-side stop strings) run at depth 1 even when depth 2 is on |
| December scope | Depth 1 with the seams above; continuous batching, chunked prefill and recompute preemption are v0.1.0 Must; sequence groups (n>1) are stretch (D26) |

Extra checks:
| Check | Method | First milestone |
|---|---|---|
| Trace replay equals the spike S3 oracle step by step | Fake-runner test in CPU CI | v0.1.0 |
| Batched output equals unbatched output exactly on CPU | Invariance test | v0.1.0 |
| Reordering rows does not change any token | Invariance test with a shuffled index map | v0.1.0 |
| Progress and no immediate re-preemption under a tiny pool | Property fuzz test | v0.1.0 |

## Links
- [scheduling-and-batching](../research/domains/scheduling-and-batching.md), [vllm](../research/engines/vllm.md), [sglang](../research/engines/sglang.md), [tensorrt-llm](../research/engines/tensorrt-llm.md)
- [distributed-inference](../research/domains/distributed-inference.md), [reliability](../research/domains/reliability.md)
- [ADR-0016](0016-paged-kv-cache-and-prefix-index.md), [recommended-stack](../research/recommended-stack.md)
