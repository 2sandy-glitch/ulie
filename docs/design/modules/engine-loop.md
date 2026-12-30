# Module: engine loop

**Owner:** Santhosh · **Status:** built on CPU (T15; GPU loop from T25) · **Last updated:** 2026-12-07 · **Applies to:** v0.1.0 (December 2026)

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

Depth 2 (overlap), CUDA/HIP graphs (v0.2, built in
[ST1](models.md#as-built-st1-branch-featst1-decode-graphs)), worker process mode, watchdog.

## As built (T11, 2026-12-01)

Not the engine loop yet: T11 adds the single-sequence reference path the loop must reproduce.
Library `ulie::engine`, folder `src/engine/`.

| Item | What it does |
|---|---|
| `greedy_generate(model, prompt, options, on_step)` (`engine/generate/greedy_generate.h`) | One prefill `forward`, then one `forward` per new token on a `ContiguousKvCache` sized `prompt + max_new_tokens - 1`; `argmax` of the logits each step (first id on ties) |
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
| `greedy_generate_batch` (`engine/generate/batch_generate.h`) | Many prompts, one flattened batch per step through `forward_paged`: decode tokens first, then prefill chunks, in admission order; options for admission order and rate, prefill chunk size, step token budget, block size. A fixed schedule to test batch invariance and measure throughput, not the T13 scheduler. No stop ids, no preemption |

## As built (T15, 2026-12-07)

The engine loop at depth 1 on the CPU, in `ulie::engine`. `ulie serve` uses it through
`server::BatchEngine` ([server-api](server-api.md)).

| Item | What it does |
|---|---|
| `Engine` (`engine/engine.h`) | One engine thread owns the scheduler, KV manager, state rows and model runner (D28; a check aborts if another thread steps it). Other threads call `submit`, `cancel`, `begin_drain`, `shutdown`, `stats` through a locked inbox drained at each step start. `step()` runs one iteration on the caller's thread for tests |
| One step | Admit submits (row, then `Scheduler::add`) and apply cancels; `schedule()`; hand the staged block-table diffs to the runner; run the plan; `update()`; finish on a sampled stop id ("stop") or max tokens ("length"); one `EngineOutput` per request with new tokens |
| `EngineConfig` | Scheduler limits (CPU default admission no-evict, ADR-0017), KV blocks and block size, `max_waiting`, `loop_depth` (only 1; 2 is T55 and is refused). `submit` refuses with `kResourceExhausted` once not-yet-admitted plus waiting requests reach `max_waiting` plus the free running slots (from the last step's stats) |
| Times (T18) | Each request's queued, first scheduled and first-token times live in its state row and go out on every `EngineOutput` |
| `RowTable` (`engine/state_rows.h`) | State rows separate from batch slots: a request keeps one row (sampling params, resolved seed, stop ids) from admission to finish; each step maps slot -> row |
| `CpuModelRunner` (`engine/model_runner.h`) | The `scheduler::Executor`: flattens the plan into one `PagedBatch`, builds the page table from its own mirror, which only the KV manager's staged diffs change (D28), runs `forward_paged` once and samples each completed item with `DrawKey{seed, 0, position}` |
| Outputs | `EngineOutput`: new ids, finish reason, error, completion count, seed. Every accepted request gets exactly one final output, also on cancel, error and shutdown |
| Errors | A bad request fails at `submit` (prompt, ids, sampling params, positions). A forward or sampler error fails the requests of that step; a scheduler that cannot make progress fails the live requests with `kResourceExhausted` |

Tests (`tests/unit/engine/engine_test.cpp`, tiny Qwen3, blocked GEMM): every request of a
continuous batch with a waiting queue, chunked prefill and mixed greedy and seeded sampling gets
exactly the tokens `sample_generate` gives it alone; the same under recompute preemption with a
small pool; a stop id finishes with "stop"; cancels at random steps (5 seeds) always give back
every block and row; four threads submitting to the threaded engine; refused configs and
requests, a full queue and draining. After every step the scheduler, KV and row invariants hold
and the diff-built page table equals the KV manager's.

Not yet: the staging ring and fixed-address `StepInputs` (D29) and "no allocation during decode"
are GPU concerns and come with the GPU loop (T25); on the CPU the step buffers are reused vectors.
Output placeholders matter only at depth 2 (T55).

## As built (T25, branch feat/T25-gpu-forward)

The same engine loop drives a GPU model. `ulie serve --device cuda:N` (or `hip:N`) uses it.

| Item | What it does |
|---|---|
| `ModelRunner` (`engine/model_runner.h`) | The runner interface: `scheduler::Executor` plus `apply_diffs` and `mirror`. `CpuModelRunner` and `GpuModelRunner` implement it |
| `StepBatch` | Host code shared by both runners: flattens the plan into one `PagedBatch`, builds the page table from the diff-built mirror (D28), keeps the logit rows, and samples each completed item with `DrawKey{seed, 0, position}` |
| `Engine::RunnerFactory` | `Engine::create(config, model_config, factory, sink, log)` builds the runner from the engine's `RowTable`. The old CPU `create` wraps it; its behaviour is unchanged |
| `GpuModelRunner` (`engine/gpu/`) | `create` checks that the model's KV pool has the engine's block count and size. `execute`: `StepBatch::build`, then `GpuLlamaModel::forward_paged`, then `StepBatch::sample` |
| Sampling | On the host with the CPU sampler, over logits copied back once per step. The T24 GPU sampler is not wired in yet |
| `server::BatchEngine` | New `create` overload that takes a `RunnerFactory` |

Fixed addresses (D29): `GpuLlamaModel` allocates its step inputs (ids, positions, page table,
slots, tiles) once, at fixed device addresses, and fills them with one copy from pinned staging per
step. Nothing is allocated during a step. The ring at depth 2 is still T55.

Tests (`tests/integration/models/gpu_golden_forward_test.cpp`, RTX A4000): through the engine,
8 prompts at once, chunked prefill with a 64-token budget, greedy: every request's ids equal the
Hugging Face goldens. That holds for qwen3-0.6b, tiny-qwen3, tiny-qwen2.5 and tiny-llama3.2, plus
a one-time run on Qwen2.5-3B-Instruct, with 0 near-ties. The `openai` SDK test passes against
`ulie serve --device cuda:0` (`sdk.openai_tiny_qwen3_gpu`).

## As built (ST3): several choices per request

`EngineRequest::n` takes one state row per choice at submit (same settings, seed + choice). The runner
samples one token per choice from the logits row that ends the prompt, and runs the plan's
copy-on-write block copies, in order, before the forward: `CpuPagedKvCache::copy_block` on the CPU,
`GpuLlamaModel::copy_kv_block` (`kernels/kv_copy.cu`) on the GPU. Outputs carry the caller's request id
and `choice`; choices after the first have internal scheduler ids from 2^63 up. `cancel(id)` ends all
choices, `cancel_choice(id, c)` one that has produced output. `max_waiting`, `waiting` and `running`
count sequences. Interfaces and the seed rule: [RFC-0005](../../rfcs/0005-choices-as-sequences.md).

## As built (T40): admission at the door

`Engine::submit` answers at once, on the caller's thread. In this order:

| Check | Refused with | Why |
|---|---|---|
| The request alone needs more KV blocks than the pool has (`kv_need`: prompt + `max_tokens`, choices share the full prompt blocks) | `kInvalidArgument`, HTTP 400 | Waiting cannot help. Before T40 it was accepted and failed later with a 500 |
| More than `max_waiting` sequences would wait | `kResourceExhausted`, reason `queue` | Bounds the queue. Counted exactly under the lock, not from the counters of the last step (#177) |
| The accepted requests would need more than `admission_kv_percent` of the pool | `kResourceExhausted`, reason `kv` | Bounds the wait for KV blocks, which the queue length does not show: ten waiting requests may need one pool or ten |

- A request is charged its need, but at most a quarter of the pool, so a few long ones cannot shut out
  the rest. The charge is given back when its last choice ends, at the end of that step.
- The scheduler's no-evict admission still decides when an accepted request starts; an accepted request
  is never refused later for lack of KV.
- An idle engine accepts anything that fits the pool. `admission_kv_percent` 0 turns the KV budget off.
- The KV pool is one allocation at start-up, so load never grows it; what admission bounds is the queue.

Not built: admission by predicted time to first token, a caller deadline and a time-based
`Retry-After`. They need the step-time model (#156).

## Decisions

D17, D28, D29, [ADR-0012](../../adr/0012-staged-process-model.md), ADR-0025.
