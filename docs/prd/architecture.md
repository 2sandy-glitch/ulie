# 5. Architecture

**Status:** 🟢 v1.0 draft, 2026-11-24, accepted pending owner review · **Built from:** [architecture v1.0](../design-history/architecture.md), [ADR-0001 to ADR-0022](../adr/README.md), [decisions D8-D21](../decisions.md), [recommended-stack](../research/recommended-stack.md), [hardware-and-accelerators](../research/domains/hardware-and-accelerators.md), [model-architectures](../research/domains/model-architectures.md), [memory-and-kv-cache](../research/domains/memory-and-kv-cache.md), [scheduling-and-batching](../research/domains/scheduling-and-batching.md), [distributed-inference](../research/domains/distributed-inference.md), [reliability](../research/domains/reliability.md)

> **Amendment 2026-11-30 (Santhosh; D23-D35).** This PRD is now a detailed requirements reference under the doc freeze ([D25](../decisions.md)). Where it disagrees with the December plan, the plan wins: v0.1.0 scope and dates are in [plan/scope.md](../plan/scope.md) and [plan/timeline.md](../plan/timeline.md) ([D26](../decisions.md)); M1-M5 are now the long-term [roadmap](../plan/roadmap.md). The current design is [architecture v2](../design/README.md) (D23, D28-D31, ADR-0023 to ADR-0025).

This section is short on purpose. The full design lives in [architecture.md](../design-history/architecture.md)
and the reasons live in the [ADRs](../adr/README.md). This section does two things:

1. It gives a one-page summary, so a PRD reader knows the shape of the system.
2. It **owns the AR- architecture rules**: the structural rules every part of the code must
   follow, each with a check.

**In short**
- Serving, runtime and hardware backends are separate layers with small interfaces.
- Vendor code (CUDA, HIP) stays inside two folders; the rest of the code never sees it.
- Every op has a CPU reference; every GPU kernel is tested against it.
- One engine thread owns all scheduler and KV state; serving talks to it only by messages.
- Nothing changes device or precision silently.
- New models and new hardware are added through registries, not by changing the core.

If this section and [architecture.md](../design-history/architecture.md) disagree, architecture.md wins for
design detail and this section wins for the AR- rule text, priority and milestone. A design change
needs a new ADR first ([ADR-0001](../adr/0001-record-architecture-decisions.md)).

## 5.1 Summary

### The layers
The brief's key rule holds: **serving, runtime and hardware backend are separate**
([brief](../research/brief.md) section 1). Each layer talks only to the one below it, through a
small interface ([architecture §3](../design-history/architecture.md)).

![ULIE architecture v1.0](../images/ulie-architecture-v1.png)

| Layer | What it does | Talks down through | Main ADRs |
|---|---|---|---|
| Client / API | OpenAI-compatible HTTP/1.1 + JSON + SSE; the official `openai` SDK is the client | HTTP | [0011](../adr/0011-openai-compatible-http-api.md) |
| Serving | Auth, limits, chat template, tokenize, admission (503 when full), detokenize, stop strings, cancel, health/ready/drain | `EngineChannel` (messages only) | [0012](../adr/0012-staged-process-model.md), [0020](../adr/0020-security-model.md) |
| Runtime | One engine thread: token-budget step scheduler, paged KV cache + prefix index, model registry, model runner, sampler | `StepPlan` to an `Executor`; ops registry | [0009](../adr/0009-model-architecture-registry-and-scope.md), [0016](../adr/0016-paged-kv-cache-and-prefix-index.md), [0017](../adr/0017-token-budget-step-scheduler.md) |
| Ops registry | op × dtype × device capability → own kernel, vendor library or CPU reference; chosen once at load | Launch functions | [0004](../adr/0004-kernel-strategy-split-hybrid.md), [0005](../adr/0005-backend-abstraction.md) |
| Backends | `Device`, `Buffer`, `Stream`, `Event`; CPU (x86, ARM), CUDA, HIP | Vendor runtimes | [0005](../adr/0005-backend-abstraction.md), [0007](../adr/0007-gpu-backend-order-cuda-first-hip-portable.md), [0008](../adr/0008-platform-support-tiers.md) |
| Cross-cutting | Metrics, logs, security, config, model files, build, test | Used by every layer | [0013](../adr/0013-configuration-flags-env-yaml.md), [0018](../adr/0018-build-and-dependencies.md), [0019](../adr/0019-observability-metrics-and-profiling-markers.md), [0021](../adr/0021-testing-and-benchmarking-approach.md) |

One request, step by step, is in [architecture §5](../design-history/architecture.md) and
[Figure 2](../images/ulie-request-flow-v1.png).

### Reuse, abstract, build
The split follows [recommended-stack](../research/recommended-stack.md) and D10.

| We reuse | We build | Behind our own interface |
|---|---|---|
| Vendor GEMM (cuBLAS, hipBLAS, oneDNN/OpenBLAS), HF `tokenizers`, cpp-httplib, nlohmann::json, a C++ Jinja subset, FlashInfer (if spike S1 passes), Prometheus/Grafana, fuzzers | Scheduler, KV manager and prefix index, model registry and layer blocks, safetensors and GGUF readers, memory-bound kernels, paged decode attention, sampler, metrics registry, auth, limits, admission | `Tokenizer`, `HttpServer`, `WeightSource`, `Device`, ops registry, `Policy`, `Executor`, `Communicator`, `GrammarBackend` (v1.x) |

### Processes and threads
From D17 and [ADR-0012](../adr/0012-staged-process-model.md).

| Mode | Shape | On a sticky GPU error | Priority |
|---|---|---|---|
| Single process (v0.x) | HTTP threads + one engine thread + watchdog, joined by an in-process `EngineChannel` | Exit non-zero; Docker, systemd or Kubernetes restarts it | Must |
| Front + engine worker (v1.0) | Front: HTTP, auth, tokenizer, supervisor. Worker: engine thread, KV, device. IPC `EngineChannel` | Front stays up, answers 503, restarts the worker | Should, default on when it lands |

Failure behaviour is specified in [nfr.md §5](../nfr.md) (NFR-R). It is not repeated here.

### Support tiers
From D13 and [ADR-0008](../adr/0008-platform-support-tiers.md). Detail and checks are in
[section 6](backends-and-compatibility.md) (BC-).

| Tier | Platforms |
|---|---|
| Tier 1 | Linux x86-64 CPU; Linux + NVIDIA sm_75 (T4) and newer |
| Tier 2 | Linux arm64, Windows x64 and macOS arm64 CPU; Windows + CUDA (built, not GPU-tested); Linux AMD ROCm (MI300X) once a milestone run passes |
| Designed for, not built | Intel GPU (SYCL), Apple Metal, Vulkan, NPUs |
| Not in v1 / never | OpenVINO, QNN, TensorRT (not in v1); pre-Turing NVIDIA (never) |

### How the shape meets the brief's six goals
Full table: [architecture §8](../design-history/architecture.md).

| Goal | Main architectural means | Rules |
|---|---|---|
| Hardware agnostic | Two-layer backend interface; ops registry with capability checks; HIP-portable kernels; CPU reference for every op | AR-01, AR-03, AR-04, AR-05, AR-07, AR-14 |
| Model agnostic | Architecture registry; config normaliser; per-layer cache spec; `WeightSource` | AR-06, AR-15, FR-K10 |
| Environment agnostic | One native binary, no Python at run time; no database | AR-02, AR-22 |
| Performance | Paged KV, token-budget scheduler, no allocation on the token path, shared page-table format | AR-09, AR-18, FR-K09 |
| Production reliability | Message-only engine boundary; one owner thread; RAII device resources; invalid input never crashes | AR-08, AR-11, AR-12, AR-20, AR-21 |
| Extensibility | Registries and small interfaces with world-size-1 parallel seams | AR-10, AR-23, FR-S08, FR-S09 |

## 5.2 Architecture rules (AR-)

These rules hold across the whole code base. AR-01 to AR-12 started in
[architecture §6.4](../design-history/architecture.md) with the same IDs; the text is extended here, and this
section now owns them. Where the two differ, this section wins. AR-13 onward are added here. Where
a rule overlaps an NFR, the NFR is linked and owns the detailed test; the AR- row owns the
structural rule.

Rows are grouped by topic, not by number. A row marked **Removed** duplicated a requirement owned
elsewhere; it stays so its ID is never reused.

| AR index | Group |
|---|---|
| AR-01, AR-02, AR-11, AR-13, AR-22, AR-23 | Layering and boundaries |
| AR-03, AR-04, AR-05, AR-06, AR-07, AR-14 | Hardware abstraction |
| AR-09, AR-15, AR-16, AR-17 | Models and memory |
| AR-08, AR-10, AR-18, AR-19, AR-20 | Runtime and concurrency |
| AR-12, AR-21 | Robustness |
| AR-24 to AR-27 | Later and Won't |

**Milestones.** M1 to M5 are defined in [nfr.md](../nfr.md) and [section 17](milestones.md).
architecture.md and the ADRs use Phase labels. Here they are mapped by when the code a rule
governs first exists: CPU foundations are M1, the first GPU path and the server are M2, the
serving core is M3. "M1 (M5)" means first checked at M1, fully checked at M5.

### Layering and boundaries
| ID | Requirement | Priority | How verified | First milestone | Source |
|---|---|---|---|---|---|
| AR-01 | CUDA, HIP and other vendor headers (NVTX, ROCTx, NVML, ITT) appear only under `src/backends/` and `src/kernels/`. Everything else depends only on our interfaces | Must | CI include/grep check on every PR. Marker headers also covered by NFR-M14 | M1 | [ADR-0005](../adr/0005-backend-abstraction.md), [ADR-0019](../adr/0019-observability-metrics-and-profiling-markers.md) |
| AR-02 | No Python is needed at run time. Python lives only in `tools/` and tests | Must | Release check: no interpreter in the tar/zip or Docker image; CI grep under `src/` | M1 | [ADR-0003](../adr/0003-language-cpp-core-and-server.md), [D9](../decisions.md) |
| AR-11 | Serving and runtime talk only through `EngineChannel` (submit, stream, cancel, stats), by messages, with no shared mutable state | Must | Code review; engine tests run behind a fake channel. Detailed test owned by NFR-R23 | M2 | [ADR-0012](../adr/0012-staged-process-model.md) |
| AR-13 | Dependencies point down the layers only: `api`/`server` → `engine` → `cache`/`models`/`weights`/`tokenizer` → `ops` → `kernels`/`backends`. `core` and `obs` may be used by all and depend on nothing above them | Must | CMake: each folder is its own target with declared links; a CI script fails on an upward or sideways link (for example `server` linking `kernels`) | M1 | [architecture §3, §7](../design-history/architecture.md), [ADR-0005](../adr/0005-backend-abstraction.md) |
| AR-22 | v1 has no database. Live state is in process memory; a restart always starts clean; results live in git and metrics in Prometheus | Must | Dependency list review (no DB client in the SBOM); restart test starts clean. Replica side owned by NFR-SC24 | M1 | [ADR-0015](../adr/0015-no-database-in-v1.md) |
| AR-23 | Every reused library sits behind our own interface, so it can be swapped without touching callers: tokenizer (`Tokenizer`), HTTP (`HttpServer`), GEMM and attention libraries (ops registry entries), grammar engine (`GrammarBackend`, v1.x) | Must | Code review + include check: library headers only in the wrapper's folder. HTTP case owned by NFR-SC16 | M1 | [recommended-stack](../research/recommended-stack.md), [ADR-0006](../adr/0006-tokenizer-hf-tokenizers-via-c-shim.md), [ADR-0011](../adr/0011-openai-compatible-http-api.md) |

### Hardware abstraction
| ID | Requirement | Priority | How verified | First milestone | Source |
|---|---|---|---|---|---|
| AR-03 | Every op has a CPU reference, and every GPU kernel is tested against it over a shape grid | Must | Kernel-vs-CPU test grid in CI (CPU side on every PR; GPU side on T4) | M1 | [ADR-0004](../adr/0004-kernel-strategy-split-hybrid.md), [ADR-0021](../adr/0021-testing-and-benchmarking-approach.md) |
| AR-04 | Op selection is fixed at model load. A missing op or dtype fails at load with a clear message; there is no per-token dispatch | Must | Unit test with a fake device that has limited capabilities | M1 | [ADR-0005](../adr/0005-backend-abstraction.md) |
| AR-05 | No silent change of device or precision. The device is explicit (`auto` logs its choice); a fallback needs a flag (`--allow-fallback`, `--dtype fp16`); a running model never moves to CPU. The effective backend, device and dtype are logged and in metrics labels. Detail owned by NFR-R14 and NFR-R15; the BF16-on-T4 case is owned by BC-16 | Must | Test: BF16 model on T4 caps (or fake sm75 caps) refuses without the flag; with it, runs FP16 and logs it | M1 (M2 on a real T4) | [ADR-0005](../adr/0005-backend-abstraction.md), [hardware-and-accelerators](../research/domains/hardware-and-accelerators.md) |
| AR-06 | Backends never parse model files. Only `WeightSource` (safetensors, GGUF) reads them and hands out named tensors | Must | Code review + include check: no reader headers under `src/backends/` | M1 | [ADR-0010](../adr/0010-model-formats-safetensors-then-gguf.md) |
| AR-07 | Shared GPU kernels compile with HIP: no inline PTX, no literal warp size 32, vendor calls only through the `gpu_compat.h` wrapper | Must | ROCm compile-only CI job + grep | M2 | [ADR-0007](../adr/0007-gpu-backend-order-cuda-first-hip-portable.md), [D12](../decisions.md) |
| AR-14 | The backend interface has two layers: layer 1 is `Device`, `Buffer`, `Stream`, `Event` with an `api_version`; layer 2 is the ops registry. New hardware is added as a new `Device` plus registry entries, with no change above the ops layer | Must | CPU fake device runs the layer-1 test suite (M1). When the HIP backend is enabled for MI300X, the diff touches only `src/backends/`, `src/kernels/` and build files (M5) | M1 (M5) | [ADR-0005](../adr/0005-backend-abstraction.md), [hardware-and-accelerators F8](../research/domains/hardware-and-accelerators.md) |

### Models and memory
| ID | Requirement | Priority | How verified | First milestone | Source |
|---|---|---|---|---|---|
| AR-15 | A new model architecture is added through the registry (config normaliser, weight-name map, layer builder, RoPE layout) without changing the scheduler, KV manager or server. A new Llama-layout model is a registry entry plus a golden test | Must | When the second model (Qwen2.5-1.5B) is added after Qwen3-0.6B, the diff touches only `src/models/`, tests and docs. Re-checked for each M4 family | M2 | [ADR-0009](../adr/0009-model-architecture-registry-and-scope.md), [model-architectures](../research/domains/model-architectures.md) |
| AR-16 | **Removed:** duplicate of FR-K10 (per-layer cache spec), which owns the rule, its priorities and its milestones | Removed | n/a | n/a | [section 8](functional-requirements.md) FR-K10 |
| AR-09 | No device memory allocation on the per-token path. The KV pool and one workspace arena are allocated once at start-up through `Device` | Must | Test: allocator call count reads zero across decode steps after warm-up. Sizing owned by NFR-SC08 | M3 | [ADR-0016](../adr/0016-paged-kv-cache-and-prefix-index.md) |
| AR-17 | **Removed:** duplicate of FR-K09 (CSR page-table format, Must, M3) | Removed | n/a | n/a | [section 8](functional-requirements.md) FR-K09 |

### Runtime and concurrency
| ID | Requirement | Priority | How verified | First milestone | Source |
|---|---|---|---|---|---|
| AR-08 | One engine thread owns all scheduler and KV state; there are no locks on it | Must | Debug-build thread-owner assert; ThreadSanitizer run on the CPU path; trace-replay tests | M3 | [ADR-0017](../adr/0017-token-budget-step-scheduler.md), [scheduling-and-batching](../research/domains/scheduling-and-batching.md) |
| AR-18 | The scheduler's only output is a serialisable `StepPlan` (`{request: num_tokens}` per step) run by an `Executor`, which returns sampled tokens per sequence. `LocalExecutor` runs on one device; `FakeExecutor` backs the scheduler tests (FR-S13), so the scheduler can be tested on CPU with no model | Must | Trace-replay tests on CPU with the fake runner; `StepPlan` round-trips through serialisation unchanged; both executors pass the same scheduler suite | M3 | [ADR-0017](../adr/0017-token-budget-step-scheduler.md) |
| AR-19 | **Removed:** duplicate of FR-S08 (`Policy` interface) and FR-S09 (k-token steps), both Must, M3 | Removed | n/a | n/a | [section 8](functional-requirements.md) FR-S08, FR-S09 |
| AR-10 | Parallel seams exist with world size 1: `ParallelConfig`, `Communicator` (`NullCommunicator`), per-weight sharding rules, `StepPlan`/`Executor` | Must | Unit test with an all-ones config (M3). CPU TP = 2 with a thread communicator matches TP = 1, owned by NFR-SC04 (M4) | M3 (M4) | [distributed-inference](../research/domains/distributed-inference.md), NFR-SC03 |
| AR-20 | The engine request API (submit, stream, cancel, stats) is versioned and does not change between single-process and worker mode. Only the `EngineChannel` implementation changes | Should | The same API test suite passes on the in-process and the IPC channel | M5 | [ADR-0012](../adr/0012-staged-process-model.md), [D17](../decisions.md) |

### Robustness
| ID | Requirement | Priority | How verified | First milestone | Source |
|---|---|---|---|---|---|
| AR-12 | Invalid input gives a typed error and a 4xx (or a clear load error for model files). No `assert` uses a value derived from input. Detail owned by NFR-S21 | Must | Fuzz targets (NFR-S04) + one negative API test per limit | M1 (M2 for the API) | [ADR-0020](../adr/0020-security-model.md) |
| AR-21 | Every device resource (buffers, streams, events, graphs, library handles) is owned by an RAII type inside `src/backends/`. No raw free or destroy calls elsewhere | Must | Code review + grep; ASan/LeakSanitizer in CPU CI (M1); `compute-sanitizer --tool memcheck --leak-check full` on T4 (M2); no growth in the soak test, NFR-R37 (M3) | M1 (M3) | [architecture §4.7](../design-history/architecture.md), [reliability](../research/domains/reliability.md) |

### Later and Won't
Listed so nobody builds them by accident, and so the design leaves room.

| ID | Requirement | Priority | How verified | First milestone | Source |
|---|---|---|---|---|---|
| AR-24 | **Removed:** duplicate of BC-26 (loadable backends, Later) | Removed | n/a | n/a | [section 6](backends-and-compatibility.md) BC-26 |
| AR-25 | **Removed:** duplicate of BC-27 (whole-model `ModelBackend` kind, Later) | Removed | n/a | n/a | [section 6](backends-and-compatibility.md) BC-27 |
| AR-26 | Use ggml (or any full engine) as ULIE's execution layer. It would own the KV layout and kernels, which are the core of the project | Won't | Scope review | n/a | [ADR-0005](../adr/0005-backend-abstraction.md), [llama-cpp](../research/engines/llama-cpp.md) |
| AR-27 | A frozen public plugin ABI in v1. New backends and models are added in-tree until the interfaces settle | Won't | Scope review | n/a | [ADR-0005](../adr/0005-backend-abstraction.md), [licensing-and-maintainability §8](../research/domains/licensing-and-maintainability.md), [architecture §8](../design-history/architecture.md) |

## 5.3 Rules by milestone
| Milestone | Rules first checked |
|---|---|
| M1 | AR-01, AR-02, AR-03, AR-04, AR-05, AR-06, AR-12, AR-13, AR-14, AR-21, AR-22, AR-23 |
| M2 | AR-07, AR-11, AR-15 (and the T4 parts of AR-03, AR-05, AR-12, AR-21) |
| M3 | AR-08, AR-09, AR-10, AR-18; soak part of AR-21 |
| M4 | AR-15 re-checked per new family; CPU TP = 2 part of AR-10 (NFR-SC04) |
| M5 | AR-20; full check for AR-14 |

## 5.4 Where to read more
| Topic | Read |
|---|---|
| Parts of each layer, reuse/build per part | [architecture §4](../design-history/architecture.md) |
| Life of a request | [architecture §5](../design-history/architecture.md), [Figure 2](../images/ulie-request-flow-v1.png) |
| Threads, worker mode, interface sketches | [architecture §6](../design-history/architecture.md) |
| Source tree | [architecture §7](../design-history/architecture.md) |
| Why each choice was made | [ADR index](../adr/README.md) |
| Speed, security, logs, metrics, failure handling, limits | [nfr.md](../nfr.md) |
