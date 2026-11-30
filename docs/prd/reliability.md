# 11. Reliability

**Status:** 🟢 v1.0 draft, 2026-11-24, accepted pending owner review · **Built from:** [reliability](../research/domains/reliability.md), [scheduling-and-batching](../research/domains/scheduling-and-batching.md), [api-and-serving](../research/domains/api-and-serving.md), [hardware-and-accelerators](../research/domains/hardware-and-accelerators.md), [recommended-stack](../research/recommended-stack.md); [D17](../decisions.md) / [ADR-0012](../adr/0012-staged-process-model.md); [NFR section 5](../nfr.md#5-error-handling-and-reliability)

> **Amendment 2026-11-30 (Santhosh; D23-D35).** This PRD is now a detailed requirements reference under the doc freeze ([D25](../decisions.md)). Where it disagrees with the December plan, the plan wins: v0.1.0 scope and dates are in [plan/scope.md](../plan/scope.md) and [plan/timeline.md](../plan/timeline.md) ([D26](../decisions.md)); M1-M5 are now the long-term [roadmap](../plan/roadmap.md).

## 11.1 What this section is

The owner's brief rates reliability as **critical**: a production engine must not crash when one
request fails ([brief](../research/brief.md), domain 11). This is goal 5, "production reliable".

All reliability requirements are **NFR-R01 to NFR-R46**. They live in
[nfr.md section 5](../nfr.md#5-error-handling-and-reliability), together with the failure table
**F-1 to F-13** and the error schema. This section does **not** define or change any requirement.
It shows how the brief maps to those IDs and when each one is first checked. If this page and
`nfr.md` disagree, `nfr.md` wins.

This section owns no requirement IDs.

## 11.2 Principles

These come from [nfr.md section 5](../nfr.md#5-error-handling-and-reliability) and the
[reliability](../research/domains/reliability.md) research note.

| Principle | What it means | Source |
|---|---|---|
| Fail loudly, fail small | A request problem fails only that request. A process problem stops the process with a clear message. Nothing hangs in silence | [reliability](../research/domains/reliability.md) "Recommendation" |
| Some GPU errors need a new process | After an illegal memory access, CUDA says the process must be relaunched. So recovery means a restart, never an in-place reset | [reliability](../research/domains/reliability.md) F1 |
| Out-of-memory is a normal error | A failed allocation is not sticky. ULIE refuses or preempts work and keeps serving | [reliability](../research/domains/reliability.md) F1 |
| No silent fallback | Device, backend and precision never change unless the user asked | [hardware-and-accelerators](../research/domains/hardware-and-accelerators.md); [recommended-stack](../research/recommended-stack.md) |
| The server never retries a generation | The `openai` SDK already retries 429 and 5xx twice by default | [reliability](../research/domains/reliability.md) F6 |
| Process model is staged | v0.x: one process, fail fast, outside restart (Docker, systemd, K8s). v1.0: front process + engine worker with a supervisor (Should) | [D17](../decisions.md); [ADR-0012](../adr/0012-staged-process-model.md) |

## 11.3 The brief's failure list, mapped

The brief lists ten failures and the behaviour it wants ([brief](../research/brief.md), domain 11).
Each one is covered by a row of the failure table and by NFR-R IDs.

| Brief failure | Brief asks for | Failure row | Requirements | First milestone |
|---|---|---|---|---|
| GPU out of memory | Controlled rejection or recovery | F-1 (at start), F-2 (while serving), F-3 (KV pool full) | NFR-R01, NFR-R02, NFR-R03 | M1 (start), M2 (runtime), M3 (KV pool) |
| Model loading failure | Clear error and cleanup | F-4 | NFR-R01, NFR-R28; weight checks are NFR-S01, NFR-S03, NFR-S05, NFR-S10 | M1 |
| CUDA error | Worker isolation or restart where safe | F-5 | NFR-R04, NFR-R05, NFR-R06, NFR-R24, NFR-R40, NFR-R41 | M2 |
| Request timeout | Cancel and release resources | F-9 | NFR-R08, NFR-R22 | M3 |
| Client disconnect | Stop unneeded generation | F-10 | NFR-R09 | M2 |
| Invalid model weights | Validation and safe rejection | F-4 | NFR-S01, NFR-S03, NFR-S05, NFR-S10 (section 2 of nfr.md owns them) | M1 |
| GPU unavailable | Explicit fallback policy | F-12 | NFR-R13, NFR-R14, NFR-R15, NFR-R16 | M2 |
| Worker crash | Health detection and recovery | F-6, F-7 | NFR-R25, NFR-R26, NFR-R27, NFR-R33, NFR-R34 | M3 (watchdog), M5 (worker mode) |
| Queue overload | Backpressure and load shedding | F-11 | NFR-R10, NFR-R11, NFR-R21 | M3 |
| Network failure | Retry only when safe | F-13 | NFR-R17, NFR-R20, NFR-R43 | M3 |

The failure the research added beyond the brief: NaN or Inf in logits (F-8, NFR-R07)
([reliability](../research/domains/reliability.md), failure table). For network failure, ULIE
has no download command in v1 (DP-20, FR-M33), so NFR-R17 applies only if one is added later;
the server never retries a generation (NFR-R20).

## 11.4 Requirement index

Short labels only. The full wording, priority and test are in
[nfr.md section 5](../nfr.md#5-error-handling-and-reliability).

### Failure handling

| ID | Requirement (summary) | Priority | How verified | First milestone | Source |
|---|---|---|---|---|---|
| NFR-R01 | Memory estimate before load; clear exit if the model cannot fit | Must | Fake memory budget test | M1 | [reliability](../research/domains/reliability.md) |
| NFR-R02 | Runtime device OOM fails or preempts only the affected requests | Must | Fault injection `alloc_fail` | M2 | [reliability](../research/domains/reliability.md) F1 |
| NFR-R03 | KV pool full: GPU preempts by recompute, CPU queues (no-evict); never crash | Must | Overfill test and trace replay | M3 | [scheduling-and-batching](../research/domains/scheduling-and-batching.md) F6; [ADR-0017](../adr/0017-token-budget-step-scheduler.md) |
| NFR-R04 | Per-backend table of sticky vs recoverable error codes; unknown = sticky | Must | Classifier unit test | M2 | [reliability](../research/domains/reliability.md) F1 |
| NFR-R05 | Device errors checked at every step's sync point | Must | Code review; OOB-kernel test | M2 | [reliability](../research/domains/reliability.md) F1 |
| NFR-R06 | Sticky error: 503 ready, in-flight requests fail cleanly, one log line, non-zero exit | Must | Fault injection `illegal_address` on T4 | M2 | [reliability](../research/domains/reliability.md) F1, F2 |
| NFR-R07 | NaN or Inf fails only that request | Must | Fault injection `nan` in a batch of 4 | M2 | [reliability](../research/domains/reliability.md) |
| NFR-R08 | Per-request deadlines; 504 or partial text; blocks freed the same step | Must | Deadline test | M3 | [scheduling-and-batching](../research/domains/scheduling-and-batching.md) F2 |
| NFR-R09 | Client disconnect aborts and frees blocks within one step | Must | Disconnect test mid-stream | M2 | [scheduling-and-batching](../research/domains/scheduling-and-batching.md) F8 |
| NFR-R10 | Bounded wait queue; 503 `server_is_overloaded` + `Retry-After` | Must | Load test above the limit | M3 | [reliability](../research/domains/reliability.md) F6 |
| NFR-R11 | Overload does not hurt admitted requests (p99 TPOT within 10%, a target) | Must | Same load test | M3 | [reliability](../research/domains/reliability.md) F6 |
| NFR-R12 | 429 only for per-key rate limits, never for overload | Could | API test | after v1.0 | [api-and-serving](../research/domains/api-and-serving.md) |
| NFR-R13 | Start-up device and driver checks; one-line diagnostic on failure | Must | `CUDA_VISIBLE_DEVICES=""`; BF16 on T4 | M2 | [hardware-and-accelerators](../research/domains/hardware-and-accelerators.md) |
| NFR-R14 | No silent fallback; `--allow-fallback` to opt in | Must | Test per fallback case | M2 | [reliability](../research/domains/reliability.md) F8 |
| NFR-R15 | Effective backend, device and dtypes shown in log, `/v1/models` and a metric | Must | API and metrics test | M2 | [reliability](../research/domains/reliability.md) F8 |
| NFR-R16 | Unsupported op + dtype + device fails at load, never mid-request | Must | Unsupported op registration test | M2 | [hardware-and-accelerators](../research/domains/hardware-and-accelerators.md) |
| NFR-R17 | Model downloads retry with backoff and Range resume. Applies only if ULIE gets a download command, which is Later (DP-20); flagged for nfr.md to mark it Later | Should | Kill network mid-download | M3 | [reliability](../research/domains/reliability.md) |

### Errors seen by clients

| ID | Requirement (summary) | Priority | How verified | First milestone | Source |
|---|---|---|---|---|---|
| NFR-R18 | Every error is JSON in the OpenAI envelope with the right status code | Must | `openai` SDK exception-class tests | M2 | [api-and-serving](../research/domains/api-and-serving.md) |
| NFR-R19 | A failure mid-stream ends with an SSE `error` event, then the stream closes | Must | Fault injection mid-stream | M2 | [api-and-serving](../research/domains/api-and-serving.md) |
| NFR-R20 | The server never retries a generation; docs warn about SDK retries | Must | Code review; docs check | M2 | [reliability](../research/domains/reliability.md) F6 |
| NFR-R21 | `Retry-After` comes from queue state (≥ 1 s) | Should | Load test | M3 | [reliability](../research/domains/reliability.md) F6 |
| NFR-R22 | Timeout ending for a started stream parses cleanly in the `openai` SDK | Must | SDK test | M3 | [api-and-serving](../research/domains/api-and-serving.md) |

### Process model, health and watchdog

| ID | Requirement (summary) | Priority | How verified | First milestone | Source |
|---|---|---|---|---|---|
| NFR-R23 | HTTP and engine talk only through `EngineChannel`; no shared mutable state | Must | Code review; fake-channel tests | M2 | [ADR-0012](../adr/0012-staged-process-model.md) |
| NFR-R24 | Single-process mode fails fast; Docker, systemd and K8s examples shipped | Must | Fault injection in the CUDA image on T4 | M3 | [reliability](../research/domains/reliability.md) F4 |
| NFR-R25 | Worker mode: front + engine worker + supervisor, default on when it lands | Should | `kill -9` the worker under load | M5 | [reliability](../research/domains/reliability.md) F2; [D17](../decisions.md) |
| NFR-R26 | No orphan worker holds device memory after the front dies | Should | `kill -9` the front; check VRAM | M5 | [reliability](../research/domains/reliability.md) F5 |
| NFR-R27 | Crash-loop breaker: more than 3 restarts in 5 minutes stops restarts | Should | Worker that crashes on every start | M5 | [reliability](../research/domains/reliability.md) |
| NFR-R28 | Worker-mode load failure reported as `load_failed`; no restart loop | Should | Corrupted model in worker mode | M5 | [reliability](../research/domains/reliability.md) |
| NFR-R29 | IPC cost of worker mode measured and published | Should | Benchmark both modes | M5 | [reliability](../research/domains/reliability.md) |
| NFR-R30 | SIGTERM drains up to 25 s, then exits 0 | Must | SIGTERM under load | M3 | [reliability](../research/domains/reliability.md) F4, F7 |
| NFR-R31 | Second signal during drain aborts at once | Should | Signal test | M3 | [reliability](../research/domains/reliability.md) |
| NFR-R32 | Graceful shutdown on Windows (console control handler) | Should | Manual and CI test on Windows | M5 | [reliability](../research/domains/reliability.md) (unverified) |
| NFR-R33 | Step heartbeat; watchdog checks it only while work is pending | Must | Idle-time unit test | M3 | [reliability](../research/domains/reliability.md) F2 |
| NFR-R34 | Watchdog soft limit dumps state; hard limit (300 s default) = sticky error | Must | Fault injection `hang` | M3 | [reliability](../research/domains/reliability.md) F2 |

`/health` and `/ready` are defined in the observability part of `nfr.md` (NFR-M09, NFR-M10,
NFR-M11), not here. Restart time is measured by NFR-P27.

### Leak checks and fault injection

| ID | Requirement (summary) | Priority | How verified | First milestone | Source |
|---|---|---|---|---|---|
| NFR-R35 | Host code clean under ASan, LSan and UBSan | Must | Sanitizer CI job | M1 | [reliability](../research/domains/reliability.md) F7 |
| NFR-R36 | GPU code clean under `compute-sanitizer` (leaks and memcheck) | Must | Run on Kaggle T4 at each GPU milestone | M2 | [reliability](../research/domains/reliability.md) F7 |
| NFR-R37 | 1-hour soak: memory and KV blocks grow by less than 1% (a target) | Must | Soak runner at each release | M3 | [testing-and-benchmarking](../research/domains/testing-and-benchmarking.md) |
| NFR-R38 | Debug-only fault-injection flags, absent from release binaries | Must | Release binary rejects the flags | M2 (first flags), M3 (full set) | [reliability](../research/domains/reliability.md) |
| NFR-R39 | Every row F-1 to F-13 has at least one automated test | Must | Mapping table review; CI | M3 | [reliability](../research/domains/reliability.md) |
| NFR-R40 | Crash-and-restart proven on a real T4 | Must | Fault-injection run on T4 | M3 | [reliability](../research/domains/reliability.md) F1 |
| NFR-R41 | HIP sticky-error behaviour checked on MI300X | Should | Test run on rented MI300X | M5 | [reliability](../research/domains/reliability.md) F1 |

### Won't in v1.0

| ID | Requirement (summary) | Priority | How verified | First milestone | Source |
|---|---|---|---|---|---|
| NFR-R42 | In-process recovery after a sticky device error. Reason: CUDA requires a new process | Won't | n/a | n/a | [reliability](../research/domains/reliability.md) F1 |
| NFR-R43 | Server-side retry of generations. Reason: clients already retry | Won't | n/a | n/a | [reliability](../research/domains/reliability.md) F6 |
| NFR-R44 | Idempotency keys. Reason: IETF draft not yet an RFC; revisit after v1 | Won't | n/a | n/a | [reliability](../research/domains/reliability.md) F6 |
| NFR-R45 | Cross-machine high availability. Reason: one node in v1 | Won't | n/a | n/a | [reliability](../research/domains/reliability.md) |
| NFR-R46 | Client-side circuit breakers. Reason: they belong in gateways | Won't | n/a | n/a | [reliability](../research/domains/reliability.md) |

## 11.5 By milestone

| Milestone | What reliability work is first checked |
|---|---|
| M1 | Memory estimate and clean exit (NFR-R01); sanitizers on host code (NFR-R35) |
| M2 | Sticky-error path and fail fast (NFR-R04 to NFR-R07); disconnect (NFR-R09); start-up checks and no silent fallback (NFR-R13 to NFR-R16); error envelope and SSE errors (NFR-R18 to NFR-R20); `EngineChannel` (NFR-R23); `compute-sanitizer` (NFR-R36); first fault-injection flags (NFR-R38) |
| M3 | KV-pool pressure (NFR-R03); deadlines (NFR-R08); bounded queue and overload (NFR-R10, NFR-R11, NFR-R21, NFR-R22); outside-restart examples (NFR-R24); drain (NFR-R30, NFR-R31); watchdog (NFR-R33, NFR-R34); soak (NFR-R37); full fault-injection set and T4 restart proof (NFR-R38 to NFR-R40) |
| M4 | No new reliability requirements. Existing tests keep running as models and quantization are added |
| M5 | Worker mode, orphan kill, crash-loop breaker, IPC cost (NFR-R25 to NFR-R29); Windows shutdown (NFR-R32); HIP check on MI300X (NFR-R41) |

## 11.6 Open points

These are tracked in [nfr.md section 5](../nfr.md#5-error-handling-and-reliability) ("Risks and
open points") and are listed here so the PRD reader sees them.

| Item | Status | Source |
|---|---|---|
| HIP error stickiness is not documented | Treat as sticky; test on MI300X at M5 (NFR-R41) | [reliability](../research/domains/reliability.md) F1 |
| Windows signal handling is unverified | NFR-R32 stays Should until tested | [reliability](../research/domains/reliability.md) |
| Restart time is unknown | Measure with NFR-P27 | [reliability](../research/domains/reliability.md) F3 |
| Watchdog hard limit (300 s) is borrowed from SGLang | Set from measured step times | [reliability](../research/domains/reliability.md) F2 |
| Does the `openai` SDK honour `Retry-After`? | Check in the M3 API tests | [reliability](../research/domains/reliability.md) F6 |
| IPC transport for worker mode | libzmq or own framing (gRPC is one option); decide at M5 | [reliability](../research/domains/reliability.md); [ADR-0012](../adr/0012-staged-process-model.md) |
| Thresholds in NFR-R06, NFR-R11, NFR-R37 (10 s, 10%, 1%) | Our own targets; confirm after the first runs | ULIE's own targets |
