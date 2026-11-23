# ADR-0012: Staged process model (single process, then front + engine worker)

| Field | Value |
|---|---|
| Status | Accepted, pending owner review |
| Date | 2026-11-24 |
| Decision record | D17 in [../decisions.md](../decisions.md) (settles R9) |
| Supersedes / Amends | None |

## Context
Some GPU errors cannot be fixed inside the process. After an illegal memory access, NVIDIA says
"the process must be terminated and relaunched" (CUDA Runtime docs v13.5). HIP docs are vaguer, so
we design as if AMD is the same. A failed allocation is different: it is not sticky, and the
engine can refuse the request and carry on
([reliability](../research/domains/reliability.md) F1).
So the real question is who restarts the process, and whether `/health` stays up meanwhile.

## Decision drivers
- Production reliability (brief goal 5): a kernel bug must not leave a zombie server.
- Environment agnostic (goal 3): a hand-run `ulie.exe` on Windows has no supervisor.
- One developer: IPC, a wire protocol and a supervisor are a lot of plumbing before the engine works.
- No orphan worker may hold VRAM after the front dies.

## Options considered
| Option | Pros | Cons |
|---|---|---|
| One process forever, fail fast, external restart | Least code; what llama-server does | Front goes down with the engine; no restart without Docker/systemd/K8s |
| Front + worker from day one (vLLM / SGLang layout) | Isolation early | IPC before the engine exists; vLLM and SGLang split for speed and still shut the whole server down on an engine crash |
| Front + worker with restart in place (Ollama, llama.cpp router, Triton Python backend) | Front keeps answering while the worker restarts | Most code: supervisor, IPC, orphan cleanup on two OSes |
| **Staged: one process with a message-passing boundary, then front + worker by v1.0** | Cheap start; the boundary makes the split small later | Two modes to test once worker mode lands |

## Decision
- **v0.x:** one process. HTTP threads and the engine thread talk only through `EngineChannel`
  (bounded queue + per-request streams, message passing, no shared state). On a sticky GPU error
  the process fails fast with a clear log line; Docker, systemd or Kubernetes restarts it.
- **v1.0 (Should):** front-end process + engine-worker process with a small supervisor in the
  front, **on by default** when it lands. The front keeps answering `/health`, returns 503 for
  new requests while the worker restarts, and fails in-flight requests cleanly.
- `EngineChannel` gets an IPC implementation; the engine request API (submit, stream, cancel,
  stats) does not change. An internal gRPC or similar protocol is allowed here only (ADR-0011).
- Orphan cleanup: `PR_SET_PDEATHSIG` on Linux (spawn from a long-lived thread), a Job Object with
  `KILL_ON_JOB_CLOSE` on Windows, and the worker exits on channel EOF.

## Consequences
**Good**
- v0.x stays simple; the split is a new `EngineChannel` backend, not a rewrite.
- v1.0 recovers from a kernel crash without an outside supervisor, on any OS.

**Bad**
- Until v1.0, a sticky error drops all in-flight requests and `/health` with them.
- Worker restart still means reloading weights (seconds to minutes).

**Risks**
- Worker mode slips (it is a Should). Mitigation: external restart still works; the brief's
  reliability goal is met at a lower level.
- Hidden shared state creeps across the boundary. Mitigation: message-passing rule plus a test
  that runs the engine behind a fake IPC channel.

## How we check it
| Check | Method | First milestone |
|---|---|---|
| All front-engine traffic goes through `EngineChannel` | Code review + fake-engine test | Phase 3 |
| Forced out-of-bounds kernel on T4: process exits non-zero with a clear message, Docker restarts it | Fault-injection test | Phase 3 |
| GPU OOM on one request: 4xx/503 for that request, server keeps serving | Fault-injection test | Phase 3 |
| `kill -9` of the worker: front stays up, returns 503, worker restarts, no orphan holds VRAM | Fault-injection test on Linux and Windows | Phase 4 (v1.0) |

## Links
- [reliability](../research/domains/reliability.md): F1 sticky errors, F2 what other engines do, F4 supervisors and orphans
- [api-and-serving](../research/domains/api-and-serving.md): process model options
- [scheduling-and-batching](../research/domains/scheduling-and-batching.md): bounded admission and cancellation
- [recommended-stack](../research/recommended-stack.md): section 2, "Front ↔ engine boundary"
- [feasibility](../research/feasibility.md): phase 3 and phase 4 done-checks
