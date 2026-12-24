# RFC-0005: n > 1 as separate sequences over shared prompt blocks

| Field | Value |
|---|---|
| State | Review |
| Author | Santhosh (drafted with an AI coding agent during ST3) |
| Created | 2026-12-24 |
| Last updated | 2026-12-24 |
| Target release | v0.2.0 |
| Affects | scheduler (`Request::choices`), engine (`EngineRequest::n`, `EngineOutput::choice`, `cancel_choice`), server (`EngineChannel`), backends (KV block copy), config (`max-n`) |
| Changes decisions | Differs from FR-S19 on preemption (one choice at a time, not the whole group) and from the draft of the random stream in `sampler/philox.h` (seed + choice instead of a stream number) |
| Pull request / tracking issue | ST3 branch `feat/ST3-n-choices` |

## Summary
A request may ask for `n` answers. Its prompt is prefilled once. The step that ends the prompt
samples `n` first tokens from the same logits, and the request then becomes `n` normal sequences whose
block tables point at the same prompt blocks. A sequence that writes into a shared, partly filled block
copies it first.

## Motivation
ST3 needs one prefill, `n` answers equal to `n` single runs, and balanced ref counts. The block tables
(T12) can already fork and copy on write; nothing used that yet.

### Goals
- Each choice can be repeated alone through the public API.
- No new kind of object in the step loop: after the fork every sequence is scheduled, preempted,
  cached and finished like any other.

### Non-goals
- Beam search, `best_of` > `n`, several prompts in one request.

## Proposal

| Point | Rule |
|---|---|
| Seeds | Choice `c` of a request with seed `s` draws with seed `s + c` (mod 2^64), so it equals a single request with that seed. Without a seed, one is drawn and the same rule applies |
| Slots | A request counts as `n` running sequences from admission on, so the fork never exceeds `max-num-seqs` |
| KV reserve (no-evict) | Full prompt blocks once, every other block up to `max_tokens` per choice |
| Queue | `max-queue` and the `waiting` / `running` metrics count sequences |
| Preemption (recompute mode) | One sequence at a time. It recomputes its own prompt and output; with the prefix cache it finds the shared blocks again, without it they are no longer shared |
| Cancel | `cancel(id)` ends all choices, `cancel_choice(id, c)` one (a stop string matched) |
| Limit and off switch | `max-n`, default 8; `1` answers `n` > 1 with 400 |

## Design details
- `Scheduler::update()` forks right after it appends the first token: `KvManager::fork` per choice (ref
  count + 1 per block, no copy), a `Request` copy with its own output, placed behind its parent.
- `StepPlan::copies` lists the copy-on-write copies of a step. The runner does them in list order
  before the forward: `CpuPagedKvCache::copy_block`, or device-to-device copies on the step's stream
  (`kernels/kv_copy.cu`). The last holder of a block writes in place.
- The engine gives choices after the first their own scheduler ids from 2^63 up; callers' ids stay
  below that. Every output carries the caller's id and the choice number.

### Portability (D23, D31)
| Question | Answer |
|---|---|
| Which backends and devices does it support? | CPU, CUDA, HIP |
| What is the fallback on a device without that capability? | Not needed: a plain memory copy |
| Any vendor calls? Only in `src/backends/`? | Yes, only there |
| Any warp-size or lane-mask assumptions? | None (no kernel) |
| Windows, macOS, arm64 concerns? | None |

## Test plan
| Test | Level | Oracle | Runs in |
|---|---|---|---|
| `SchedulerChoices.*`, `SchedulerProperty.ChoicesKeepTheirOwnOutputsInEveryMode` | unit | cache-free reference, invariants after every step | CPU |
| `TinyEngine.ChoicesEqualSingleRunsWithTheirSeeds` | unit | single runs, bit for bit | CPU |
| `GpuTwin.ACopiedKvBlockGivesTheSameLogits` | unit | the original block, bit for bit | A4000 |
| `GpuGoldenForward.EveryChoiceMatchesHuggingFaceThroughTheEngine` | golden | Hugging Face ids | A4000 |
| `HttpDisconnect.AStreamWithChoicesClosedMidStreamAbortsEveryChoice` | integration | no block or slot left | CPU, A4000 |

- Golden fixtures or tolerance changes needed? No.

## Rollout and compatibility
Requests with `n` = 1 behave as before. The C++ interfaces are internal.

## Drawbacks and risks
| Risk | Effect | Mitigation |
|---|---|---|
| Seeds `s` and `s + 1` in separate requests repeat a choice of an `n` > 1 request | Fewer different samples than a user expects | Documented in the API page |
| Preempting one choice loses the sharing without the prefix cache | More KV and more work under pressure | The server uses no-evict admission, which never preempts |

## Alternatives considered
| Option | Pros | Cons |
|---|---|---|
| `n` separate requests | No new code in the engine | `n` prefills |
| One group object, preempted as a whole (FR-S19) | Sharing survives preemption | Needs a second fork path for sequences that already differ; the whole group must fit at once to resume |
| Philox stream = choice, same seed | One seed names the whole request | No single request can repeat choice 2 |
| **Separate sequences after the fork** | Reuses every existing path | The two rows above |

## Prior art
vLLM runs `n` as child requests with seed + index and finds the shared prompt through its prefix
cache. ULIE uses the same seed rule but forks the block table, so the sharing does not need the cache
and covers the last, partly filled block.

## Decision
_Santhosh decides._
