# ADR-0025: Multi-device process model (seams now, built later)

**Owner:** Santhosh · **Status:** accepted · **Last updated:** 2026-11-30 · **Applies to:** v0.1.0 (December 2026)

| Field | Value |
|---|---|
| Status | Accepted (owner direction) |
| Date | 2026-11-30 |
| Decision record | No D-number of its own; supports D32 (any model that fits) in [../decisions.md](../decisions.md). Related: D17 |
| Supersedes / Amends | None. Extends [ADR-0012](0012-staged-process-model.md) |

## Context
- D32: ULIE runs any model that fits. Large models (32B and 70B INT4 and above) will need more
  than one GPU on some machines.
- Tensor parallelism and layer split are after December (D26). But the shape of the engine
  (who schedules, where weights go, how steps reach devices) is cheap to fix now and expensive
  to change later ([improvements §3, §5.4](../research/improvements.md)).
- vLLM and SGLang run one worker per GPU rank, with one scheduler that sends each step plan to all
  ranks ([distributed-inference](../research/domains/distributed-inference.md)).
- NCCL and RCCL calls have rules when captured in graphs, and need a host channel for setup.

## Decision drivers
- Nothing built in December; only seams that cost little.
- No global "current device" anywhere in the core.
- Same scheduler and KV manager for one GPU and many.

## Options considered
| Option | Pros | Cons |
|---|---|---|
| One process drives all GPUs from threads | No IPC | One crash takes all ranks; per-thread device state is fragile |
| **One process per GPU rank later; rank 0 schedules and broadcasts the `StepPlan`** | Proven layout; matches ADR-0012's worker split | IPC and a launcher to build later |
| Decide later | No work now | Loader and runner assume one device; rewrite later |

## Decision
- **Later layout:** one process per GPU rank. Rank 0 runs the scheduler and KV manager (one
  engine thread, D28) and broadcasts each `StepPlan`. Other ranks only run the forward.
- **Two channels:** `host_comm` (control and plans; sockets or pipes) and `device_comm`
  (tensors; NCCL or RCCL, or a CPU fallback). Graph capture of `device_comm` follows the vendor
  rules when graphs land.
- **Seams in December:**
  - every device API takes an explicit device handle; no global current device;
  - the loader returns a weight placement map (tensor to device); in v0.1.0 all entries name one device;
  - `WeightSource` reads byte ranges, so a rank can load only its shard;
  - `StepPlan` stays serialisable (ADR-0017).
- **Not in December:** launcher, IPC, `device_comm`, tensor parallelism, layer split.

## Consequences
- **Good:** multi-GPU becomes new code behind existing seams, not a change to the core loop.
- **Bad:** small extra parameters (device handle, placement map) in v0.1.0 code that uses one device.
- **Risk:** the seams are untested until multi-GPU exists. Mitigation: a unit test loads a model
  with a two-device placement map on CPU devices.

## How we check it
| Check | Method | First milestone |
|---|---|---|
| No global current-device state in core code | Code review and grep check | v0.1.0 |
| Loader builds a placement map; a split map on two CPU devices gives the same output | Unit test | v0.2 |
| `StepPlan` round-trips through serialisation | Unit test | v0.1.0 |
| TP=2 output matches single-device output | Golden test on two GPUs | After December |

## Links
- [ADR-0012](0012-staged-process-model.md), [ADR-0017](0017-token-budget-step-scheduler.md)
- [distributed-inference](../research/domains/distributed-inference.md)
- [improvements](../research/improvements.md) §3, §5.4
