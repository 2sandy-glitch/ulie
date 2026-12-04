# Module: engine loop

**Owner:** Santhosh · **Status:** in progress (T11 reference path; loop is T15) · **Last updated:** 2026-11-30 · **Applies to:** v0.1.0 (December 2026)

Folder: `src/engine/`. Part of [architecture v2](../README.md), sections 5.1-5.3.

## Purpose

The heart of ULIE: one engine thread that takes requests from the `EngineChannel`, runs the
scheduler, prepares inputs, runs the model, samples, and sends tokens back. It also holds the
model runner and the request state rows.

## Responsibilities

| Area | What it does |
|---|---|
| `EngineChannel` | In-process, bounded queue for submit and cancel; per-request token streams back |
| Loop | drain channel, schedule, stage, launch, wait on one event, update, emit |
| Depth knob | `--loop-depth 1` in v0.1.0; the code paths allow 2 later (D28) |
| State rows | Each request owns a fixed row in device tables (last token, position, sampling params, block-table row). `idx_mapping` maps batch slot to row each step |
| Staging ring | K >= 2 pinned host slots, each reused only after its step's event fired (D29) |
| Model runner | `forward(StepInputs&)` with fixed-address inputs: one call for warm-up, capture and run |
| Finish and preempt | Stop on EOS, stop ids, `max_tokens`; preempted requests are finished and re-added |
| Ownership | All engine state is touched by this thread only; a debug assert checks it |
| Seams | `ParallelConfig` (all ones), `NullCommunicator`, plain-data step output (ADR-0025) |

## Interface sketch

```cpp
class EngineChannel {
 public:
  virtual SubmitResult submit(SubmitRequest) = 0;     // QueueFull => server answers 503
  virtual void cancel(RequestId) = 0;
  virtual bool next(RequestId, TokenEvent& out, Deadline) = 0;
};

class Engine {
 public:
  static Result<std::unique_ptr<Engine>> create(const EngineConfig&, Device&, Model&);
  EngineChannel& channel();
  void run_until_stopped();                           // the engine thread body
  void request_stop(Drain);
};

class ModelRunner {
 public:
  Status forward(StepInputs&, Stream&);               // never calls device synchronize
};
```

## Depends on

[core](core.md), [scheduler](scheduler.md), [kv-cache](kv-cache.md), [sampler](sampler.md),
[models](models.md), `Device`. Used by [server-api](server-api.md) and `ulie generate`.

## Build days

| Day | Date | Work |
|---|---|---|
| 6-7 | 2026-12-05 to 2026-12-06 | Channel, loop at depth 1 on CPU, state rows, staging ring |
| 8-9 | 2026-12-07 to 2026-12-08 | Continuous batching end to end on CPU; preemption path |
| 10-14 | 2026-12-09 to 2026-12-13 | Same loop on the GPU backend |

## Tests

- Batched output equals single-request output exactly on CPU FP32.
- Cancel at random steps: blocks and rows always return to the pool.
- Staging ring: a test with a slow fake stream proves no slot is overwritten early.
- No device allocation during decode (allocator call counter).

## Not in v0.1.0

Depth 2 (overlap), CUDA/HIP graphs (v0.2), worker process mode, watchdog.

## As built (T11, 2026-12-01)

Not the engine loop yet: T11 adds the single-sequence reference path the loop must reproduce.
Library `ulie::engine`, folder `src/engine/`.

| Item | What it does |
|---|---|
| `greedy_generate(model, prompt, options, on_step)` (`engine/greedy_generate.h`) | One prefill `forward`, then one `forward` per new token on a `ContiguousKvCache` sized `prompt + max_new_tokens - 1`; `argmax` of the logits each step (first id on ties) |
| `GreedyOptions` | `max_new_tokens`; `stop_ids` (empty = never stop, the golden mode; `ulie generate` passes the model's `stop_token_ids()` unless `--ignore-eos`); `prefill_trace` for activations |
| `GreedyStep` callback | Step index, token and the logits it came from; a non-OK `Status` stops generation |
| `GreedyResult` | Tokens, `stopped`, prefill and decode wall time, decode forward count |

Used by `ulie generate` ([running](../../user-guide/running.md)) and the golden tests. The engine
thread, channel, state rows and staging ring (D28, D29) are T15.

## As built (T14, 2026-12-01)

Still not the engine loop. Two additions for the paged CPU path:

| Item | What it does |
|---|---|
| `GreedyOptions::kv_cache`, `block_size` | `KvCacheKind::kPaged` (default; a one-request `KvManager` plus `CpuPagedKvCache`, 16-token blocks) or `kContiguous` (the T11 cache). Same tokens, bit-identical logits; `ulie generate --kv-cache` |
| `greedy_generate_batch` (`engine/batch_generate.h`) | Many prompts, one flattened batch per step through `forward_paged`: decode tokens first, then prefill chunks, in admission order; options for admission order and rate, prefill chunk size, step token budget, block size. A fixed schedule to test batch invariance and measure throughput, not the T13 scheduler. No stop ids, no preemption |

## Decisions

D17, D28, D29, [ADR-0012](../../adr/0012-staged-process-model.md), ADR-0025.
