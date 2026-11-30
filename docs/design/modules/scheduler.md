# Module: scheduler

**Owner:** Santhosh · **Status:** planned · **Last updated:** 2026-11-30 · **Applies to:** v0.1.0 (December 2026)

Folder: `src/scheduler/`. Part of [architecture v2](../README.md), section 5.2.

## Purpose

Decide, every step, which requests run and how many tokens each processes, under one token
budget. This gives continuous batching, chunked prefill and preemption from one simple rule. It is
a C++ port of the token-budget design proven in spike S3 (vLLM V1 style, credited).

## Responsibilities

| Area | What it does |
|---|---|
| Token budget | Each step processes at most `max_num_batched_tokens` tokens and `max_num_seqs` requests |
| Order | Running requests first (decode, 1 token each), then waiting requests (FCFS) |
| Chunked prefill | A prompt longer than the remaining budget gets a chunk this step and the rest later |
| KV check | Ask the [KV cache](kv-cache.md) for blocks; use prefix hits to skip computed tokens |
| Preemption | If blocks run out, preempt the newest running request: finish it (free blocks and row) and re-add it to the waiting queue; it is recomputed later (D28) |
| Placeholders | Count a launched-but-not-sampled token as present, so depth 2 works later |
| Output | One plain-data `SchedulerOutput` per step |

## Interface sketch

```cpp
struct ScheduledReq { RequestId id; int row; int num_new_tokens; int num_computed; };

struct SchedulerOutput {
  uint64_t step_id; int total_tokens;
  std::vector<ScheduledReq> reqs;
  std::vector<BlockTableDiff> block_diffs;
  std::vector<RequestId> finished, preempted;
};

class Scheduler {
 public:
  Scheduler(const SchedulerConfig&, BlockPool&, PrefixIndex*);
  void add(Request);                       // from the channel
  void abort(RequestId);
  SchedulerOutput schedule();              // pure CPU logic, no device calls
  void update(const StepResult&);          // append tokens, mark finished
};
```

## Depends on

[core](core.md), [kv-cache](kv-cache.md). Used by [engine-loop](engine-loop.md). No device code,
so it is fully testable on any CPU.

## Build days

| Day | Date | Work |
|---|---|---|
| 6-7 | 2026-12-05 to 2026-12-06 | Port S3; fake-runner tests |
| 8-9 | 2026-12-07 to 2026-12-08 | Chunked prefill, preemption, prefix hits |

## Tests

- Trace replay: the C++ scheduler makes the same decisions as the S3 Python oracle, step by step.
- Fake runner (no model): progress (no livelock), no immediate re-preemption, budget never exceeded.
- Invariance: the same requests give the same tokens batched or alone, chunked or not.
- Runs under ASan and UBSan in CI.

## Not in v0.1.0

Priority policy, cache-aware admission, depth-2 overlap, k-token steps for speculative decoding,
n>1 sequence groups (stretch).

## Decisions

D17, D28, [ADR-0017](../../adr/0017-token-budget-step-scheduler.md) (amended),
[spike S3](../../spikes/s3-paged-scheduler.md).
