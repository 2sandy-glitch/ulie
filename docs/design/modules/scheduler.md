# Module: scheduler

**Owner:** Santhosh · **Status:** in progress (T13) · **Last updated:** 2026-12-01 · **Applies to:** v0.1.0 (December 2026)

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

## As built (T13, 2026-12-01, branch feat/T13-scheduler)

Module `ulie::scheduler`, namespace `ulie::scheduler`, headers included as `scheduler/<name>.h`.
A faithful port of spike S3's `Scheduler` (`spikes/s3-paged-scheduler/engine.py`, after vLLM V1,
credited). Pure CPU logic over the T12 `KvManager`; one engine thread owns both (D28).

| File | Job |
|---|---|
| `request.h/.cpp` | `Request`: prompt, output, `max_new_tokens`, `num_computed`, preemption count, state (`kWaiting`, `kRunning`, `kPreempted`, `kFinished`) |
| `scheduler_config.h/.cpp` | `SchedulerConfig`: `max_num_batched_tokens`, `max_num_seqs`, `long_prefill_token_threshold` (0 = off, as in S3), `AdmissionMode`; `validate` |
| `step_plan.h/.cpp` | `StepPlan {step_id, items [id, num_computed, num_tokens], preempted, copies}`, `to_json` (the S3 trace step row), `check_plan_limits` |
| `scheduler.h/.cpp` | `Scheduler`: `add`, `abort`, `schedule`, `update`, `check_invariants` |
| `executor.h` | `Executor` seam (ADR-0017) and `StepResult` (one sampled token per completed chunk) |
| `fake_executor.h/.cpp` | `FakeExecutor`: S3's `FakeRunner`; writes token ids into a slot pool through the block table and samples `crc32(prefix) % vocab` from what it reads back |
| `crc32.h/.cpp` | CRC-32 (IEEE, same as `zlib.crc32`) for the fake token rule |

Step rules (identical to S3):

1. Running requests first, in admission order, while budget is left. Each gets
   `min(remaining tokens, budget left)` (1 for a decode, a chunk for a part-done prefill), capped
   by `long_prefill_token_threshold` when set. If `can_allocate` fails, the last running request
   (latest admitted) is preempted until it fits or the request itself is the victim, which ends
   the pass.
2. Only if nothing was preempted this step: waiting requests FCFS while budget is left and
   running < `max_num_seqs`. The first request whose chunk does not fit stops admission.
3. Preemption is recompute (D28): blocks freed through `KvManager::free`, `num_computed = 0`,
   output kept, back to the front of the waiting queue as `kPreempted`.
4. `update` adds each item's tokens to `num_computed`, appends the sampled token of each item
   that reached the end of its tokens, and finishes (frees) requests at `max_new_tokens`. A
   missing, extra or mid-prompt sample, or a plan that does not match the requests, is
   `kInvalidArgument` and changes nothing.

`AdmissionMode::kNoEvict` (TensorRT-LLM's guaranteed-no-evict) admits a waiting request only when
the free and evictable blocks cover every running request at `max_tokens()` plus the new one, so
preemption never happens. ADR-0017 makes it the CPU default; the engine (T15) chooses the mode.
The scheduler default is `kRecompute`, the S3 behaviour the trace replay checks.

`add` rejects at the door a request whose `max_tokens()` could never fit the pool (as S3).
`abort` works on waiting and running requests at a step boundary and frees their blocks.

Tests (`ulie_scheduler_tests`, label `unit`): rule-by-rule unit tests (budget split,
decode-first, chunked prefill, preemption choice and self-preemption, no admission in a step that
preempted, finish frees blocks, `max_num_seqs`, FCFS head-of-line, long-prefill cap, no-evict,
abort, update validation, config and add validation); `StepPlan` JSON and limit checks; CRC-32
and fake-token rule against Python's `zlib`; a seeded random-workload property test (40 trials x
30 requests per admission mode, S3's `fake` stress shapes) with the plan limits and
`Scheduler::check_invariants` (which runs `KvManager::check_invariants`) after every step and
outputs equal to the cache-free reference; and the trace replay.

Trace replay (done-check): `tests/unit/scheduler/trace_replay_test.cpp` reads
`spikes/s3-paged-scheduler/traces/s3_seed1.jsonl` directly (it is already JSON Lines, so no
converter is needed) and runs each trace through a test copy of S3's `run_engine` loop
(`engine_driver.h`). Every executed step must match the oracle row: step, engine step, items
(id, num_computed, num_tokens) and preempted ids; each request must finish at the step it was last
planned, with the oracle's output and preemption count. Result on the laptop (GCC 15): 748 of 748 steps matched over the 5 traces, with 75
recompute preemptions in 74 steps, the same as the oracle; all outputs equal the oracle's.

Planted bugs (S3's mutants, applied by hand on 2026-12-02 and reverted): each one failed the
property test, the trace replay or a unit test.

| Planted bug | Caught by |
|---|---|
| Block index off by one in the fake executor | Wrong outputs (property, replay, unit) |
| Blocks not freed on finish | Invariant: KV holds tables of requests that are not running |
| `num_computed` not reset on preemption | Invariant: a waiting request holds KV |
| Victim = oldest running request, not the latest | Plan check: a request both planned and preempted; unit test |
| Admission in a step that preempted | Plan mismatch and plan check; unit test |
| Double free on finish | Cannot happen silently: `KvManager::free` refuses a second free with `kNotFound` (T12) |

## As built (T30, 2026-12-07, branch feat/T30-chunked-prefill)

Chunked prefill was already the T13 default (a prompt gets `min(remaining, budget left)` tokens).
T30 adds the switch and the proof:

| Item | What |
|---|---|
| `SchedulerConfig::enable_chunked_prefill` | vLLM's name; default on. Off: a request gets all its remaining tokens in one step or waits (FCFS, nobody jumps ahead) |
| Door check | With chunking off, `add()` refuses a request whose `max_tokens()` exceeds `max_num_batched_tokens` (it could never run whole, also not after a recompute preemption); the engine refuses it at `submit` so the server answers 400 |
| Validation | `long_prefill_token_threshold > 0` needs chunking on |
| Config key | `chunked-prefill` (`ULIE_CHUNKED_PREFILL`), `on` or `off` |

Done-check: on the tiny Qwen3, 8 mixed greedy and seeded requests give bit-identical tokens with
chunking off, on with an 8-token budget, and on with a 3-token chunk cap (the chunked runs take
more steps, so chunking really happened). Also checked through `ulie serve` on Qwen3-0.6B (see
the commit). The GPU re-run is part of T34.

## As built (T31, 2026-12-08, branch feat/T31-prefix-cache)

`SchedulerConfig::enable_prefix_caching` (vLLM's name). On admission a request attaches its
longest cached prefix (at most `num_tokens - 1` tokens, whole blocks) and starts from there; after
each step its newly filled blocks are cached. Details and the done-check:
[kv-cache](kv-cache.md#as-built-t31-2026-12-08-branch-featt31-prefix-cache). No-evict admission
now counts only the blocks a request still needs.

## As built (ST3): several choices per request

A `Request` can hold `choices`, the ids of further sequences. Until its prompt is done it is one
request that takes `width()` = 1 + choices running slots. `update()` then forks it: each choice becomes
a running request right behind its parent, with its own first token and the parent's blocks
(`KvManager::fork`). From there the ordinary rules hold for each sequence, preemption included.

| Rule | Detail |
|---|---|
| Admission | Waits until all its slots are free; FCFS, nobody jumps ahead |
| No-evict reserve | `blocks_to_finish`: full prompt blocks once, the rest per choice, plus one block for a pending copy of a shared last block. The last holder needs no copy, so the reserve is one block too high until the choices have written once |
| Refused at `add()` | More choices than `max_num_seqs`; in no-evict mode a group that can never fit |
| Prefix cache | A fork inherits the registered blocks, so nothing is hashed twice |

Why not one group that is preempted together (FR-S19): [RFC-0005](../../rfcs/0005-choices-as-sequences.md).

## Not in v0.1.0

Priority policy, cache-aware admission, depth-2 overlap, k-token steps for speculative decoding,
n>1 sequence groups (v0.2).

## Decisions

D17, D28, [ADR-0017](../../adr/0017-token-budget-step-scheduler.md) (amended),
[spike S3](../../spikes/s3-paged-scheduler.md).
