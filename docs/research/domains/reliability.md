# Domain 11: Reliability and fault tolerance

**Priority:** Critical · **Status:** ✅ researched 2026-11-24 (draft, awaiting owner review) · **Feeds PRD sections:** Reliability; Non-functional; Architecture

Scope as given: [brief.md, domain 11](../brief.md). This note holds the analysis.

## Plain-English summary
- **Some GPU errors cannot be fixed inside the process.** NVIDIA's own docs say that after an illegal memory access or a kernel crash, "the process must be terminated and relaunched". So the real question for R9 is not "can we recover in place?" (we can't) but "**who restarts the process**, and does the HTTP front stay up while that happens?"
- **Out-of-memory is different.** A failed GPU allocation is a normal, non-sticky error. The engine can refuse the request and carry on. The best defence is to reserve the KV cache up front, as vLLM does, so the engine rarely allocates while serving.
- **The big engines split into processes for speed, not for recovery.** vLLM and SGLang run the API server and the GPU engine as separate processes, but when the engine dies **the whole server shuts down** and an outside supervisor (Docker, Kubernetes, systemd) restarts it. They do not restart the engine in place by default.
- **Restart-in-place does exist,** in tools that manage several models: Ollama, llama.cpp's "router mode" and Triton's Python backend. In all three, a small front process keeps serving while a child process that holds the model is restarted.
- **Recommendation for R9 (medium confidence): do it in stages.** Start with one process that fails fast and is restarted from outside (the earlier decision). From day one, put a message-passing boundary between the HTTP front and the engine. By v1.0, add a **front + engine-worker** mode in which the front restarts a crashed worker and keeps answering `/health`. Most of the cost is the IPC layer, and the boundary design keeps that cost small.
- **Overload:** keep the wait queue bounded. When it is full, answer 503 with `Retry-After` for server overload and 429 for per-key rate limits. Never let new arrivals slow down requests that are already running.
- **Never retry a generation on the server.** Remember that the OpenAI SDK already retries 5xx and 429 responses twice by default, so the same request can arrive more than once. Idempotency keys can wait until after v1.
- **Every failure in the brief's table gets a test.** That includes a deliberate "bad kernel" fault you can trigger on a free Kaggle/Colab T4 to prove the crash-and-restart path works.

## Questions to answer
- For each failure in the brief's table: detection, behaviour, cleanup, and how to test it
- Process model: in-process vs worker processes; what isolation buys
- Health and readiness checks; watchdogs; graceful shutdown
- Resource leak detection; idempotency; circuit breakers
- Rule: fallback never silently changes precision or behaviour; how to enforce and report it

## Sources to start from
Primary sources used (all checked 2026-11-24):

| # | Source | What it gave |
|---|---|---|
| S1 | [CUDA Runtime API, Data types (`cudaError`)](https://docs.nvidia.com/cuda/cuda-runtime-api/group__CUDART__TYPES.html), docs v13.5 | Which errors are sticky and which are not |
| S2 | [HIP error codes](https://rocm.docs.amd.com/projects/HIP/en/latest/reference/error_codes.html), HIP 7.17.0 docs | AMD equivalents |
| S3 | [vLLM architecture overview](https://docs.vllm.ai/en/latest/design/arch_overview.html) (page dated 29 Oct 2026) | V1 process layout |
| S4 | vLLM source, [`v1/engine/core_client.py`](https://github.com/vllm-project/vllm/blob/main/vllm/v1/engine/core_client.py) and [`entrypoints/serve/instrumentator/health.py`](https://github.com/vllm-project/vllm/blob/main/vllm/entrypoints/serve/instrumentator/health.py), `main` branch | What happens when the engine core dies |
| S5 | [vLLM `serve` CLI reference](https://docs.vllm.ai/en/latest/cli/serve/) and [`v1/fault_tolerance` API docs](https://docs.vllm.ai/en/latest/api/vllm/v1/fault_tolerance/) | Shutdown timeout, opt-in fault tolerance |
| S6 | [vLLM V1 alpha blog, Jan 2025](https://vllm.ai/blog/2025-01-27-v1-alpha-release) | Why V1 split the processes |
| S7 | [vLLM issue #19849](https://github.com/vllm-project/vllm/issues/19849) and [forum thread](https://discuss.vllm.ai/t/v1-engine-child-process-dies-unnoticed-check-health-is-a-no-op/856) | Request for automatic engine restart, and the maintainers' reply |
| S8 | [SGLang server arguments](https://docs.sglang.io/advanced_features/server_arguments.html); SGLang source [`scheduler.py`](https://github.com/sgl-project/sglang/blob/main/python/sglang/srt/managers/scheduler.py), [`engine.py`](https://github.com/sgl-project/sglang/blob/main/python/sglang/srt/entrypoints/engine.py), [`http_server.py`](https://github.com/sgl-project/sglang/blob/main/python/sglang/srt/entrypoints/http_server.py) | Watchdog, crash propagation, health endpoints |
| S9 | [llama.cpp server README](https://github.com/ggml-org/llama.cpp/blob/master/tools/server/README.md) | `/health`, router mode with child processes |
| S10 | Ollama source, [`server/sched.go`](https://github.com/ollama/ollama/blob/main/server/sched.go) | Runner subprocess, OOM-crash retry |
| S11 | [Triton Python backend](https://github.com/triton-inference-server/python_backend) | Stub process per model, automatic stub restart |
| S12 | Kubernetes docs: [probes](https://kubernetes.io/docs/concepts/configuration/liveness-readiness-startup-probes/), [pod lifecycle](https://kubernetes.io/docs/concepts/workloads/pods/pod-lifecycle/) (v1.37 docs) | Liveness, readiness and startup probes; grace period; restart backoff |
| S13 | [Google SRE book, "Handling Overload"](https://sre.google/sre-book/handling-overload/) | Load shedding, retry budgets |
| S14 | [openai-python README](https://github.com/openai/openai-python/blob/main/README.md) | Default client retries and timeouts |
| S15 | [IETF draft-ietf-httpapi-idempotency-key-header-09](https://datatracker.ietf.org/doc/draft-ietf-httpapi-idempotency-key-header/) | Idempotency-Key semantics |
| S16 | [Compute Sanitizer docs](https://docs.nvidia.com/compute-sanitizer/ComputeSanitizer/index.html), v2026.4.0 | Device leak check |
| S17 | [Linux `PR_SET_PDEATHSIG`](https://man7.org/linux/man-pages/man2/PR_SET_PDEATHSIG.2const.html); [Windows Job Objects](https://learn.microsoft.com/en-us/windows/win32/api/winnt/ns-winnt-jobobject_basic_limit_information) | Killing orphaned workers on both OSes |
| S18 | [Saereesitthipitak et al., "Fast Recovery for LLM Serving ... in Dynamo", arXiv:2609.25451 (Sep 2026)](https://arxiv.org/abs/2609.25451) | How long recovery takes, and what kind of failures dominate |
| S19 | [NVIDIA Xid catalog](https://docs.nvidia.com/deploy/xid-errors/latest/analyzing-xid-catalog.html) | Driver-level GPU faults and the action for each |

## Findings

### F1. Sticky vs non-sticky GPU errors (this drives R9)
| Error | Sticky? | What the vendor says | Source |
|---|---|---|---|
| `cudaErrorIllegalAddress` (700) | **Yes** | "This leaves the process in an inconsistent state and any further CUDA work will return the same error. To continue using CUDA, the process must be terminated and relaunched." | S1 (checked 2026-11-24) |
| `cudaErrorLaunchFailure` (719) | **Yes** | Same wording as above | S1 (checked 2026-11-24) |
| `cudaErrorMemoryAllocation` (2) | No | "unable to allocate enough memory ... to perform the requested operation". Nothing says the process must restart | S1 (checked 2026-11-24) |
| `cudaErrorECCUncorrectable` (214) | Unclear in the runtime docs | Hardware fault. Treat it as fatal and alert someone | S1; handling is our own judgement |
| `hipErrorIllegalAddress` (700) | Not stated | "typically terminates the kernel execution". The HIP docs never use the words "sticky" or "unrecoverable" | S2 (checked 2026-11-24) |
| `hipErrorPriorLaunchFailure` | Effectively yes | "it may be necessary to reset the device or create a new context" | S2 (checked 2026-11-24) |
| `hipErrorOutOfMemory` | No | Plain allocation failure | S2 (checked 2026-11-24) |

What this means:
- On NVIDIA, a bug in our own kernels (out-of-bounds access) **kills the CUDA context for the whole process**. No `try/catch`, `cudaDeviceReset` or retry inside that process is officially supported as a way back. The only supported path is a new process.
- On AMD the docs are vaguer. Forum reports show the same "keeps failing until restart" behaviour ([ComfyUI issue](https://github.com/Comfy-Org/ComfyUI/issues/10369)), but that evidence is anecdotal. **Unverified** that HIP is officially sticky. Design as if it is.
- Intel GPU (Level Zero / SYCL) device-loss behaviour was not researched here (**unverified**). R5 decides whether Intel GPU is in scope at all.
- Driver-level faults are reported as "Xid" events. In NVIDIA's catalog, Xid 13 (graphics engine exception, "general user application faults") has the immediate action **RESTART_APP**. Other Xids call for a GPU reset or a node reboot, which are out of the engine's hands (S19, checked 2026-11-24; the table extraction was partial, so the per-Xid actions are **partly unverified**).
- CUDA errors are reported **asynchronously**: the failing call is often a later, unrelated one. Detection therefore happens at the next sync point, such as the end of a step.

### F2. What other engines do about process model and crashes
| Engine | Processes | Why split | When the GPU side dies | Source |
|---|---|---|---|---|
| **vLLM V1** (v0.34.0, released 2026-11-16) | API server(s), one engine core per DP rank, one worker per GPU. Communication over ZMQ. `-tp=4` means 6 processes | To overlap CPU work (tokenising, detokenising, streaming) with the GPU loop. The blog gives a throughput reason, not a reliability one | A monitor thread marks the engine dead and shuts the client down. Later calls raise `EngineDeadError` ("Unrecoverable"). `/health` returns **503**. No in-place restart | S3, S4, S6; [release list](https://github.com/vllm-project/vllm/releases) (checked 2026-11-24) |
| vLLM, opt-in | `--enable-fault-tolerance` (default False) with `engine_recovery_timeout_sec=120`, `request_failure_policy='fail'` | Scale down faulty **data-parallel** engine cores, evict possibly corrupted KV blocks, retry | Aimed at multi-GPU DP/EP clusters, not a single-GPU sticky error | S5 (checked 2026-11-24) |
| vLLM, the ask for automatic restart | Issue #19849, "Subprocess health check / automatic restart for V1 EngineCore" | n/a | Maintainer: by design, subprocess failures "propagate to AsyncLLM so the server shuts down". The issue was **closed as not planned** (stale bot, 18 Feb 2026) | S7 (checked 2026-11-24) |
| **SGLang** | HTTP server + TokenizerManager in the main process; Scheduler (owns the GPU) and Detokenizer as subprocesses, over ZMQ | Same overlap reason (community docs) | The scheduler sends `SIGQUIT` to its parent and the parent calls `kill_process_tree`, so **the whole tree dies**. A `SubprocessWatchdog` detects dead children. `--watchdog-timeout` (default 300 s): "If a forward batch takes longer than this, the server will crash to prevent hanging." A soft watchdog dumps debug info instead of crashing. `/health_generate` runs a real generation. Returns 503 during shutdown | S8 (checked 2026-11-24) |
| **llama.cpp** `llama-server`, single model | One process | n/a | `/health` returns 503 "Loading model" while loading. No isolation | S9 (checked 2026-11-24) |
| **llama.cpp router mode** | Router process + **one `llama-server` child per model**. "The router itself never touches a GPU" | Multi-model loading and unloading | The child is a separate process, so a crash cannot take the router with it. Exact crash-handling behaviour: **unverified** | S9 (checked 2026-11-24) |
| **Ollama** | Go server + a runner subprocess per loaded model | Multi-model; C++ code isolated from the Go server | After a load crash (often OOM) it evicts the other models and **retries once**, then fails fast (`oomRetryAttempted`) | S10 (checked 2026-11-24) |
| **Triton Inference Server**, Python backend | One stub process per model instance | Isolation of Python and user code | Supports automatic restart of unhealthy stubs (PR "Add automatic restart for Python backend stubs"). The effect on `/v2/health/ready` is **unverified** | S11 (checked 2026-11-24, secondary detail) |
| **TGI** | Rust launcher + router, Python shards | Rust front, Python model code | Logs show "Shutting down shards" when one shard fails, so the whole server stops ([forum example](https://discuss.huggingface.co/t/sagemaker-instances-do-not-restart-after-tgi-container-crashses/47093)). Secondary source | Community reports (checked 2026-11-24) |

Two patterns stand out:
1. **Serving engines with one model per server** (vLLM, SGLang, TGI) split into processes for performance and then **fail fast as a whole**. Restarting is delegated to Kubernetes or Docker.
2. **Multi-model managers** (Ollama, llama.cpp router, Triton) keep a front process that **outlives** model workers and restarts or reloads them.

### F3. Restart cost
- NVIDIA's Dynamo team: recovering a failed replica "takes minutes even when weights and compilation artifacts are cached". In 18 weeks of their production failures, **most failures were "device-preserving"**: the engine process failed but the GPU stayed healthy. Their shadow-engine approach recovers in under 7 s, 13 to 29 times faster than a warm restart (S18, checked 2026-11-24).
- For this project's models (0.5B to 8B, no CUDA graphs or `torch.compile` at first), restart time should be loading safetensors from page cache plus KV pool allocation. That is **estimated at seconds to tens of seconds; unverified** and must be measured (Domain 14).
- Lesson: restart is cheap enough to be the main recovery tool for small models. Keeping the front alive mainly buys **clean errors and continuity of `/health`**, not speed.

### F4. Supervisors and probes
- Kubernetes (S12, v1.37 docs, checked 2026-11-24):
  - The **startup probe** holds off the other probes while a slow model loads.
  - The **liveness probe** restarts the container. The docs warn it should "truly indicate unrecoverable application failure, for example a deadlock", or it causes cascading restarts under load.
  - The **readiness probe** removes the pod from Service endpoints without restarting it.
  - Termination: SIGTERM, then a grace period that "defaults to 30 seconds", then SIGKILL.
  - Restart backoff: 10 s, 20 s, 40 s and so on, capped at 300 s, reset after 10 minutes of healthy running. A configurable maximum has been beta since v1.35.
- Docker restart policies and systemd `Restart=on-failure` give the same "external restart" in non-Kubernetes setups. That is standard behaviour, not re-verified here.
- On a Windows desktop (`tinyserve.exe` run by hand) there is **no supervisor by default**. That is a point for an internal supervisor (goal 3, environment agnostic).

### F5. Killing orphans across OSes
- If the front dies, a GPU worker left behind holds VRAM. vLLM's #19849 lists exactly this ("Clean up orphaned EngineCore processes ... so GPU memory is released"). SGLang uses `kill_itself_when_parent_died` (S7, S8).
- Linux: `prctl(PR_SET_PDEATHSIG)` sends the child a signal when its parent dies. Caveat: "parent" means the **thread** that created the child, so spawn workers from a long-lived thread (S17, checked 2026-11-24).
- Windows: put the worker in a Job Object with `JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE`, which terminates all processes "when the last handle to the job is closed" (S17, checked 2026-11-24).
- Belt and braces: the worker also watches its IPC channel and exits on EOF.

### F6. Overload, retries and idempotency
- Google SRE (S13, checked 2026-11-24): shed load early and cheaply. Use criticality classes. Retry budget: at most 3 attempts per request and retries "below 10%" of a client's requests. Return an "overloaded; don't retry" signal when retries are futile. Only the layer directly above should retry.
- OpenAI Python SDK (S14, checked 2026-11-24): retries "2 times by default" on connection errors, 408, 409, 429 and >=500, "only when their body can be safely resent". Stream consumption "is not automatically retried". The default timeout is 10 minutes. **Consequence:** a 500 or 503 from us can cause the same prompt to be generated again. That is safe (generation has no side effects) but costs capacity. Whether the SDK honours `Retry-After` is **unverified**.
- `Retry-After` with 503 is standard HTTP ([RFC 9110 §10.2.3](https://www.rfc-editor.org/rfc/rfc9110#section-10.2.3)). 429 is defined in [RFC 6585](https://www.rfc-editor.org/rfc/rfc6585#section-4). SGLang maps 503 to `"overloaded_error"` (S8).
- Idempotency-Key: IETF draft **-09**, dated 21 Nov 2026, still an Internet-Draft and not an RFC. Rules: a duplicate key while the first request is in flight gets 409; a reused key with a different payload gets 422 (S15, checked 2026-11-24).
- vLLM has no queue-length limit flag in its visible CLI docs (S5). SGLang has `--max-queued-requests` (default None) (S8).

### F7. Shutdown, timeouts, leaks
- vLLM: `--shutdown-timeout`, "0 = abort, >0 = wait", default 0 (S5, checked 2026-11-24). SGLang returns 503 from health checks during shutdown (S8).
- No per-request timeout appears in vLLM's visible CLI (S5). llama.cpp has a socket read/write timeout `--timeout`, default 3600 s (S9). That is a socket timeout, not a generation deadline.
- Device leaks: `compute-sanitizer --leak-check full` "Prints information about all allocations that have not been freed via cudaFree at the point when the context was destroyed" (S16, v2026.4.0, checked 2026-11-24). Host leaks: AddressSanitizer/LeakSanitizer (standard GCC and Clang, not re-verified).
- A KV pool allocated up front makes leaks visible as **block accounting** (free + used = total). This is a cheap invariant to assert after every drain.

### F8. The "no silent fallback" rule
None of the engines studied has a single documented policy here. llama.cpp quietly runs layers on CPU when they don't fit on the GPU, which is the opposite of the brief's rule (described in the llama.cpp README as partial offload; detail **unverified** here). The rule has to be designed by us (see Recommendation).

## Options

### R9: process model
| Option | What it is | Effort | Performance | Portability | Reliability gained | Learning / portfolio value |
|---|---|---|---|---|---|---|
| **A. One process, fail fast, external supervisor** (earlier decision D6, PRD NFR-R14) | HTTP + engine thread in one process. A sticky error leads to 503, failing in-flight requests and `exit(≠0)`. Docker, K8s or systemd restarts it | Lowest | Best (no IPC hop) | Fine on Linux and K8s. On a bare Windows desktop there is no automatic restart | Matches what vLLM, SGLang and TGI do. The listening socket goes away during restart, so clients see "connection refused" instead of a clean 503 | Medium |
| **B. One process, in-place recovery** (catch the error, reset the device, reload) | Try to keep the process alive after a CUDA fault | Medium | Best | n/a | **Not viable for sticky errors**: CUDA docs say the process must be relaunched (F1). Works only for non-sticky errors such as OOM, which every option handles anyway | Low (it teaches a wrong pattern) |
| **C. Front + one engine-worker process, internal supervisor** | The front owns HTTP, auth, tokenising, the bounded queue and health. The worker owns the scheduler, KV and device. The front restarts the worker with backoff and a crash-loop limit | Medium: IPC framing, spawn and kill on 2 OSes, abort and stream messages, shutdown ordering. **Estimated 1 to 3 weeks for this developer; unverified** | Small IPC cost per token batch. vLLM and SGLang accept it at much higher rates. Our C++ front has no GIL, so we gain no overlap benefit and only pay the cost | Works on Windows and Linux (Job Objects / PDEATHSIG, F5). Also helps on a bare desktop | Front stays up, `/health` keeps answering, and clients get clean 503s. Also isolates segfaults in **our own** CPU/GPU kernels, which is likely while learning. Still restarts in seconds, as in A | High: it is the shape of vLLM V1, llama.cpp router and Ollama, and a good interview topic |
| **D. Full vLLM-style tree** (N API servers, engine core, a worker per GPU, DP coordinator) | Multi-GPU-ready process tree | High | Needed only for multi-GPU or very high request rates | Complex on Windows | Same as C for one GPU | High, but premature (Domain 8 says design the interfaces now, build later) |

### Supporting choices
| Topic | Options | Trade-off |
|---|---|---|
| IPC transport (for C) | (1) own length-prefixed frames over loopback TCP / Unix socket / named pipe; (2) libzmq + cppzmq (MPL-2.0, Windows supported per its [README](https://github.com/zeromq/libzmq), checked 2026-11-24; used by vLLM and SGLang); (3) shared-memory ring buffer | (1) is small and teaches framing. (2) is mature and matches the references. (3) is fastest but hard and not needed for token-sized messages |
| Process spawn | Raw `posix_spawn` / `CreateProcess` (~200 lines) vs a library such as [reproc](https://github.com/DaanDeMeyer/reproc) (cross-platform C/C++, licence **unverified**, assumed MIT) or Boost.Process | Same binary re-executes itself as `tinyserve --worker`, so there is one build and no version skew |
| Hang detection | Engine heartbeat per step, plus a watchdog in the front (or a thread in mode A) | Like SGLang: a hard timeout kills, a soft timeout dumps diagnostics |
| Overload signal | 503 + `Retry-After` vs 429 | 429 means "you, slow down" (rate limit). 503 means "the server is full". Use both, for those two meanings |

## Recommendation

### R9 decision (confidence: **medium**)
**Staged: Option A first, Option C by v1.0, with the boundary built for C from day one. Option B rejected. Option D deferred.**

Why, on the evidence:
1. **The sticky-error fact makes "recover in place" impossible on NVIDIA** (F1). Both the earlier decision and the brief accept a restart. They differ only on *who* restarts and whether the front survives.
2. **Option A is what the leading engines actually do** (F2). That makes the earlier decision defensible for early milestones. Don't over-build before there is anything to protect.
3. **But the brief's "worker isolation/restart where safe" has real precedent** (Ollama, llama.cpp router, Triton) and three concrete benefits for *this* project:
   - The owner will write his own kernels, which will crash.
   - Goal 3 includes bare Windows, where there is no supervisor.
   - The front can keep returning clean, typed errors and metrics while the worker restarts.
4. **The cost is mostly the IPC layer.** If the engine is built from day one behind a message interface (submit / abort / token events / health), going from A to C is a transport swap, not a rewrite. That also serves goal 6 (extensible) and Domain 8 (distributed later).
5. If R1 lands on a **Python front + C++ engine**, Option C arrives almost for free, because the two halves live in different processes anyway. This note's recommendation holds under either R1 outcome.

What would change this: if measured restart time for target models is under ~5 s *and* the owner drops bare-Windows-without-supervisor from scope, then C can slip past v1.0 (it becomes "Could"). If R1 picks Python front + C++ worker, C becomes the default from the first API milestone.

### Failure-by-failure behaviour (the brief's table, made concrete)
| Failure | Detect | Behaviour | Cleanup | Test (runs on CPU or a free T4) |
|---|---|---|---|---|
| Device OOM at start | Allocation fails during KV-pool sizing or a profile run | Clear message: needed vs free, suggestions; exit ≠ 0 | Free everything allocated so far (RAII) | Fake memory budget flag |
| Device OOM while serving | `cudaErrorMemoryAllocation` / `hipErrorOutOfMemory` (non-sticky) | Fail or preempt the affected request(s), keep serving; count it in a metric | Release that batch's scratch memory | Inject an allocation failure via debug hook |
| KV pool exhausted | Scheduler block accounting | Preempt (recompute) or queue; never crash | Blocks back to the pool | Overfill test |
| Sticky device error / Xid | Error at the next sync point; error code in the sticky set | Mark not-ready (503); fail in-flight requests with 500 `engine_restarting`; worker exits ≠ 0. **A:** process exits. **C:** front restarts the worker | OS frees the device context with the process | Debug-only kernel that writes out of bounds (`--fault-inject=illegal_address`) on a T4 |
| Worker crash (segfault, abort) | **C:** child exit / IPC EOF. **A:** process dies | Same as above | **C:** PDEATHSIG / Job Object so no orphan holds VRAM | `kill -9` the worker; check that VRAM is freed with `nvidia-smi` |
| Engine hang (no exception) | Step heartbeat older than `--watchdog-timeout` while work is pending | Soft limit: dump state. Hard limit: treat as a crash | As a crash | Debug hook that sleeps inside a step |
| Model load failure / invalid weights | Header, dtype, shape and size-vs-file-length checks; optional sha256 against hub metadata | Error names file and tensor; exit ≠ 0 (or **C:** worker reports `load_failed`, front stays not-ready, no restart loop) | RAII frees partial allocations | Corrupted-file suite (truncate, flip header byte, wrong shape) |
| GPU unavailable | Device discovery at start | Fail with diagnostics. CPU only if `--device cpu` or `--allow-fallback` | n/a | Run the GPU build with `CUDA_VISIBLE_DEVICES=""` |
| Request timeout | Per-request deadline (total, and optionally TTFT) checked each step | Abort; return partial text with a timeout finish reason, or 504 if nothing was sent | KV blocks freed the same step | Deadline test |
| Client disconnect | Socket write fails or closes (SSE) | Abort within one step | KV blocks freed | Disconnect test |
| Queue overload | Bounded wait queue (requests and queued tokens) | 503 + `Retry-After`; running requests keep their latency | n/a | Load test above the limit, then check p99 of admitted requests |
| NaN/Inf logits | Cheap check on sampled logits (debug: full check) | Fail that request (500), log step; others continue | Free its blocks | Inject NaN |
| Network failure (model download) | HTTP errors | Retry GETs with exponential backoff and Range resume (idempotent) | Partial file kept as `.part` and verified | Kill the network mid-download |
| Network failure (generation) | n/a | **Never retry on the server.** Clients may retry | n/a | n/a |

### Lifecycle rules
- **`/health` (liveness):** the front's event loop is alive. In mode **A** it also fails when the engine is dead, which in practice means the process exits. In mode **C** it stays 200 while the front supervises a restart, so Kubernetes does not kill a front that is already recovering. This follows the K8s warning about liveness probes (F4).
- **`/ready` (readiness):** model loaded, worker alive, not draining, not in crash-loop. 503 otherwise. Use a K8s **startup probe** for long loads.
- **Graceful shutdown:** SIGTERM / Ctrl-C (console control handler on Windows; Windows details **unverified**). Then ready = 503, stop accepting, drain up to `drain_timeout` (default **25 s**, under K8s's 30 s grace period), abort the rest, stop the worker, exit 0.
- **Crash-loop breaker (the engine's "circuit breaker"):** more than N worker restarts in M minutes (e.g. 3 in 5 min) means stop restarting, stay not-ready, and exit ≠ 0 so the outer supervisor or a human takes over. Client-side circuit breakers belong to gateways, not to this engine.
- **Idempotency:** **Won't for v1.** Document that SDK retries may duplicate work. Revisit once the IETF draft becomes an RFC.
- **No silent fallback:** the engine fixes backend, device, weight dtype, KV dtype and quant format at start. Any deviation from what was requested is **either an error or opt-in** (`--allow-fallback`). The actual values are shown in the start-up log, `GET /v1/models` metadata (or `/info`) and a metric label. A runtime change of precision is never allowed.

### Reuse / abstract / build
| Component | Approach | Choice | Why |
|---|---|---|---|
| Restart supervisor in production | **Reuse** | Kubernetes / Docker restart policy / systemd | Mature, standard. All reference engines rely on it |
| Internal worker supervisor (mode C) | **Build** | Small: spawn, watch, backoff, crash-loop limit | ~hundreds of lines; core learning piece; no fitting library |
| Engine ↔ front boundary | **Abstract** | `EngineChannel` interface: submit / abort / events / health. In-process queue first, IPC second | Makes A→C (and later multi-GPU) a transport swap |
| IPC transport | **Reuse or build (decide at the C milestone)** | libzmq + cppzmq, or own framing over local sockets | Both are fine for token-sized messages. ZMQ matches vLLM and SGLang |
| Process spawn and orphan kill | **Build** (thin) | `posix_spawn` + `PR_SET_PDEATHSIG`; `CreateProcess` + Job Object | Small, OS-specific. Libraries are optional |
| Health / ready / drain endpoints | **Build** | In the HTTP layer | Trivial and engine-specific |
| Watchdog | **Build** | Step heartbeat + soft/hard timeouts (SGLang pattern) | Small; GPU hangs don't throw |
| Load shedding / bounded queue | **Build** | Admission control in the scheduler front | Tied to the scheduler (Domain 6) |
| Device error classification | **Build** | Table of sticky vs recoverable codes per backend | Backend-specific; part of the backend interface |
| Leak detection | **Reuse** | compute-sanitizer `--leak-check full`, ASan/LSan, plus our own KV accounting assertions | Mature tools; the invariant is ours |
| Fault injection | **Build** | Debug-only flags (OOB kernel, alloc fail, NaN, hang, kill) | Needed to prove each row of the table |
| Idempotency keys | **Defer** | Revisit after v1 | Draft standard; generation has no side effects |
| Multi-process DP/TP tree (option D) | **Defer** | Domain 8 | Premature for one GPU |

## Impact on the PRD
Changes to [../../prd/reliability.md](../../prd/reliability.md) and [../../prd/architecture.md](../../prd/architecture.md):

- **Change NFR-R14** from "one process, supervisor restarts" to:
  - (a) **Must, early:** the engine sits behind a message-passing `EngineChannel`, and the HTTP layer and engine share no mutable state.
  - (b) **Must:** fail fast with exit ≠ 0 on sticky errors. Restart is external in single-process mode.
  - (c) **Should, v1.0:** front + engine-worker mode with an internal supervisor (backoff, crash-loop limit), default on when it lands; `--single-process` kept for debugging.
- **Add** NFR: orphaned workers never hold device memory after the front dies (PDEATHSIG / Job Object). Test: `kill -9` the front.
- **Add** NFR: watchdog with soft (dump) and hard (crash) step timeouts; default hard timeout to be measured, SGLang uses 300 s.
- **Add** NFR: crash-loop breaker (N restarts / M minutes → not-ready, exit ≠ 0).
- **Add** NFR: runtime device OOM (non-sticky) fails or preempts only the affected requests; the server keeps serving.
- **Change NFR-R10:** 503 + `Retry-After` for server overload; 429 only for per-key rate limits (Domain 9). Bounded queue by requests **and** queued tokens.
- **Change NFR-R9:** default drain timeout 25 s, so it fits K8s's 30 s default grace period. Document `terminationGracePeriodSeconds` for longer drains.
- **Clarify NFR-R8:** liveness semantics differ between modes A and C (see Lifecycle rules). Add a K8s startup probe to the deployment docs.
- **Add** NFR: "no silent fallback". The effective backend, dtype and quant format are exposed in the log, the API metadata and metrics. Any deviation is an error unless `--allow-fallback` is given.
- **Add** test requirement (Domain 14): debug-only fault-injection flags covering every row of the failure table, including an out-of-bounds kernel on a T4.
- **Keep** the non-goals: no automatic server-side retry of generations; no cross-machine HA in v1. **Add** a non-goal: no idempotency keys in v1.
- **Risks:**
  - The IPC layer adds per-token latency. Measure it in mode C against mode A and publish the number.
  - HIP stickiness is not documented, so the AMD behaviour must be tested when AMD lands (R4).
  - Windows signal and console handling for graceful shutdown is unverified.
- **Open questions:**
  - The R1 outcome (a Python front would make C the default early).
  - Measured restart time for target models.
  - Whether bare Windows without a supervisor is a v1 target (goal 3 vs R11).
  - Which IPC transport to use at the C milestone (libzmq vs own framing).
