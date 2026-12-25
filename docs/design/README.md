# ULIE architecture v2

**Owner:** Santhosh · **Status:** accepted · **Last updated:** 2026-12-03 · **Applies to:** v0.1.0 in detail; v0.2.0-v0.6.0 as seams (D37)

This is the design home for ULIE (Universal LLM Inference Engine): what the parts are, how a
request moves through them, and the rules that keep the engine general across GPUs, CPUs and
operating systems. One page per module is listed in [section 9](#9-module-pages). For a plain-language
introduction, read [getting-started/overview.md](../getting-started/overview.md) first.

| Field | Value |
|---|---|
| Replaces | [design-history/architecture.md](../design-history/architecture.md) (v1.0, 2026-11-24, 878 lines). Kept for history; this page takes precedence where they differ |
| Built from | Decisions D1-D37 in [decisions.md](../decisions.md), [ADR-0001 to ADR-0025](../adr/README.md), evidence in [research/improvements.md](../research/improvements.md), spikes [S1-S3](../spikes/README.md) |
| Scope | v0.1.0 in detail. v0.2.0-v0.6.0 are also built in December (D37), but each is designed in its own RFC or module page; here they appear only as seams (an interface that exists now, filled later). See [section 12](#12-not-in-v010-with-the-seam-that-keeps-it-open) |
| How it changes | An interface change, a new dependency or a changed decision needs an [RFC](../rfcs/README.md) first; the outcome is recorded as an ADR, then this page is updated (D35) |
| Release plan | [plan/scope.md](../plan/scope.md) (what ships), [plan/timeline.md](../plan/timeline.md) (dates) |
| Goals and non-goals | [prd/goals-and-non-goals.md](../prd/goals-and-non-goals.md); December non-goals in [plan/scope.md](../plan/scope.md#6-not-a-goal-in-december) |
| Security | v0.1.0 is single-tenant. Auth, limits, `/metrics` access and TLS (at a reverse proxy): [ADR-0020](../adr/0020-security-model.md) |
| Risks | [risks.md](../risks.md) and the cut order in [plan/scope.md](../plan/scope.md#7-honest-risk-cut-order-and-the-slip-rule) |
| Alternatives | Options considered and rejected for each decision are in the ADRs: [adr/README.md](../adr/README.md) |

## 1. ULIE in ten lines

1. A client sends an OpenAI-style request over HTTP (`/v1/chat/completions` or `/v1/completions`).
2. The **server** checks the key and limits, renders the chat template and turns text into token ids.
3. It passes the ids to the engine through one interface, the **`EngineChannel`**. A full queue returns HTTP 503.
4. One **engine thread** runs a loop. Each turn is a **step**.
5. The **scheduler** picks, each step, which requests run and how many tokens each gets, under one
   token budget. New requests join at any step (continuous batching).
6. The **KV manager** gives each request numbered memory blocks and lets equal prompt openings
   share blocks (prefix cache).
7. The **model runner** runs the model's layers. Each maths op is looked up in the **ops registry**,
   which picks the highest-ranked implementation the device supports and falls back step by step.
8. The **backends** (CPU, CUDA, HIP) create memory and streams. Only they and the kernels touch vendor code.
9. The **sampler** picks the next token. The server turns tokens into text and streams it (SSE).
10. A **test kit** (`ulie doctor`, `selftest`, `bench`) checks a machine and records the results.

## 2. Design principles

| # | Principle | Source |
|---|---|---|
| P1 | **General first.** Nothing is tied to one GPU. Every hardware feature is detected at run time. No development machine is the target; machines and their roles are in [plan/scope.md](../plan/scope.md#3-hardware) | D23, [ADR-0023](../adr/0023-generality-first.md) |
| P2 | **Fall back, never crash, for lack of a fast kernel.** Each op has an ordered chain of implementations; every step down is logged | D23 |
| P3 | **Correct before fast.** Tests and locked golden outputs come before code; only Santhosh changes goldens | D27 |
| P4 | **Shape the loop for later speed now.** Depth knob, state rows, graph-safe inputs and a fixed KV hash are cheap now and expensive to retrofit | D28, D29, D30 |
| P5 | **Vendor code stays in one folder.** `src/backends/` only | D31; checked by `scripts/check_vendor_isolation.sh` |
| P6 | **Honest numbers.** Performance is reported as a percentage of each device's measured roofline, not as absolute numbers from one GPU | D23, [ADR-0021](../adr/0021-testing-and-benchmarking-approach.md) |
| P7 | **Readable.** Small files, one job per module, interfaces named in this page | [coding standards](../developer-guide/coding-standards.md) |

## 3. The picture

![ULIE architecture v2](../images/ulie-architecture-v2.svg)

*Figure 1. Five layers from clients to hardware, plus the cross-cutting services every layer uses (on the right).*

| Layer | Modules | Talks to the layer below through |
|---|---|---|
| 1. Clients | any OpenAI client, `ulie` CLI, test kit | HTTP + JSON + SSE |
| 2. Server + API | [server-api](modules/server-api.md), [tokenizer](modules/tokenizer.md) | `EngineChannel` (token ids in, token events out) |
| 3. Engine | [engine-loop](modules/engine-loop.md), [scheduler](modules/scheduler.md), [kv-cache](modules/kv-cache.md), [sampler](modules/sampler.md), [models](modules/models.md), [loader](modules/loader.md) | `forward(StepInputs&)` and the ops registry |
| 4. Ops registry | [ops-registry](modules/ops-registry.md), [kernels](modules/kernels.md) | the backend's function for the selected `OpImpl`, on a `Stream` |
| 5. Backends | [backend-cpu](modules/backend-cpu.md), [backend-cuda-hip](modules/backend-cuda-hip.md) | vendor runtimes and BLAS |
| Cross-cutting | [core](modules/core.md), [observability](modules/observability.md), [test-kit](modules/test-kit.md) | used by all |

## 4. Generality: build targets, detection, fallback

![How ULIE stays portable](../images/ulie-portability.svg)

*Figure 2. One source, many build targets, detection at start-up, a fallback chain per op, and a
test kit that checks each machine.*

### 4.1 Build targets (v0.1.0)

| Backend | Targets compiled | OS | CI (v0.1.0) |
|---|---|---|---|
| CPU | x86-64 baseline + AVX2 + AVX-512 variants; arm64 NEON. One binary, variant picked at run time | Linux, Windows, macOS | Build + tests on Linux, Windows, macOS (x64 and arm64) |
| CUDA | `sm_75, sm_80, sm_86, sm_89, sm_90, sm_100, sm_120` + PTX for the newest arch (newer GPUs JIT from PTX) | Linux, Windows | Compile only, with register and spill reports |
| HIP | `gfx90a, gfx942, gfx1030, gfx1100, gfx1151` | Linux (Windows HIP later) | Compile only, with register and spill reports |
| Metal, SYCL, Vulkan | Not built. The `Device` interface allows them | - | - |

Exact CMake presets are task T01 ([developer-guide/building.md](../developer-guide/building.md)).
Which machines were tested is recorded in
[testing/compatibility-matrix.md](../testing/compatibility-matrix.md), not here.

### 4.2 Capability detection

At start-up each backend fills one `DeviceCaps` per device. Nothing below reads a GPU model name
to decide behaviour; it reads caps.

| Field | CPU source | CUDA source | HIP source |
|---|---|---|---|
| vendor, arch name | CPUID / HWCAP / sysctl | `cudaGetDeviceProperties` (`sm_XY`) | `hipGetDeviceProperties` (`gcnArchName`) |
| warp size | 1 | 32 | 32 or 64 (must match the compiled `ULIE_WARP`) |
| memory total / free | OS | `cudaMemGetInfo` | `hipMemGetInfo` |
| shared memory per block, SM/CU count | caches, cores | device props | device props |
| dtype support: FP16, BF16, FP8, INT8 dot | ISA flags (F16C, AVX512_BF16, NEON FP16) | from arch | from arch |
| matrix units (tensor cores / MFMA / WMMA) | - | from arch | from arch |
| SIMD level | `scalar`, `avx2`, `avx512`, `neon` | - | - |
| driver and runtime versions | - | driver vs runtime check | driver vs runtime check |

`ulie doctor` prints all of it. The precision default is `--dtype auto`: BF16 if the device
supports it, else FP16; FP32 on CPU. The chosen dtype is logged and shown in `/v1/models`. An
explicit `--dtype bf16` on a device without BF16 fails at load with a message that names the
device, the missing support and what to use instead; ULIE never
changes precision or device silently ([ADR-0005](../adr/0005-backend-abstraction.md), amended).

### 4.3 The per-op fallback chain

Each op (for example `rms_norm`, `paged_decode_attention`) registers several implementations
(`OpImpl`) per device kind and dtype. Each has a rank and its needs as data (`ImplNeeds`: SIMD
level, minimum compute capability, warp size, shared memory, dtype and matrix-unit flags). At model
load the registry tries them in rank order, starting at rank 1 (most preferred), and picks the
first whose needs this device's caps meet. The backend maps the chosen name to its own function.

Shape limits (head size, block size, GQA ratio) are not part of `ImplNeeds` yet, so today every
implementation must handle every shape of the models it runs. How a kernel declares shape limits
is decided by RFC before the first shape-dependent GPU kernel (tasks T22-T23).

| Rank | Kind | Example | v0.1.0 |
|---|---|---|---|
| 1 | Fast path | vendor library (cuBLAS / hipBLAS GEMM), later FlashInfer | GEMM only |
| 2 | Own tuned | tensor-core or wide-SIMD variant | Where a benchmark shows a gain over rank 3 |
| 3 | Own generic | plain CUDA C++ kernel, works on every target of its backend | Every GPU op |
| after 3 | CPU twin | scalar C++ reference | Every op; used by tests, and as the CPU backend's floor (on CPU it is the rank-3 entry) |

Rules:

- The generic kernel is the floor for a GPU backend, so a supported dtype never fails for lack of
  a fast kernel. Each step down writes one log line (`op`, `wanted`, `chosen`, `reason`) and a
  counter in `/metrics`.
- Selection happens once per op at load. The hot path does not branch on caps.
- A running model never moves between devices. Device choice is explicit (`--device`).
- `ULIE_FORCE_IMPL=op:impl` forces a choice for tests and A/B runs.

### 4.4 Portability code rules (D31)

| Rule | Check |
|---|---|
| Vendor headers (CUDA, HIP, BLAS, NVTX) only in `src/backends/` | CI include grep |
| One `vendor.h` maps CUDA names to HIP names; no other file differs between the two builds | CI builds both; spike S2 pattern |
| Warp size is a compile-time constant `ULIE_WARP` from the arch macros; run-time caps must agree | `static_assert` + doctor check |
| Lane masks are 64-bit (`lane_mask_t`) on HIP; no literal `32` or `0xffffffff` in shared kernels | CI grep |
| No inline PTX in shared kernels | CI grep |
| CUDA and HIP compile in CI with `-Werror` and register / spill reports per arch | CI job |

## 5. Engine design

### 5.1 Threads

| Thread | Count | Owns | Talks to |
|---|---|---|---|
| HTTP threads | a fixed pool; a streaming request holds one thread until it ends (pool size and timeouts: [server-api](modules/server-api.md)) | one request: parse, auth, template, tokenize, detokenize, SSE | engine, only through `EngineChannel` |
| Engine thread | 1 | scheduler, KV pool, prefix index, model runner; the only user of the device streams | devices; channel for messages |
| Main thread | 1 | start-up, signals, drain | everything at start and stop only |

No locks guard engine state: only the engine thread touches it. A debug build asserts the owner
thread. The `EngineChannel` is the one synchronised boundary between HTTP threads and the engine.
Metrics are atomics that any thread may write.

### 5.2 The engine loop and the depth knob (D28)

One step at depth 1 (v0.1.0):

```text
drain channel  -> admit new requests, apply cancels
schedule       -> SchedulerOutput {req: num_tokens}, new blocks, preemptions
stage          -> write StepInputs into a pinned ring slot; block-table diffs
launch         -> forward(StepInputs&) on the compute stream; sampler writes into state rows
wait           -> event on the sampled-ids copy (the only sync in a step)
update + emit  -> append tokens, check stop / length, send TokenEvents, free finished
```

At depth 2 (v0.4.0, D37) the scheduler plans step n+1 while step n runs. To make that a knob,
not a rewrite, v0.1.0 code follows these rules:

| Rule | Why |
|---|---|
| **Output placeholders.** After launch, the scheduler counts each running request as one token longer, with a placeholder id. Input prep reads the real id on the device from the request's state row | Step n+1 can be planned before step n's token is on the host |
| **State rows are not batch slots.** Each request owns a fixed row in persistent device tables (last token, position, sampling params, block-table row). Each step sends an `idx_mapping` from batch slot to row | Batch order can change without copying request state |
| **Staged block-table diffs.** The host records `(row, index, block)` changes; one copy applies them before the forward | No full table rebuild per step |
| **Preemption = finish + re-add.** A preempted request frees its blocks and row and goes back to the waiting queue with its tokens so far; it is recomputed later | One code path; no swap |
| **The engine never calls device synchronize.** It waits only on events | Overlap stays possible |
| Requests that need host state each step (grammar masks, v0.6.0) run at depth 1 | Host-side state stays in step with the device without extra synchronisation |

### 5.3 Graph-safe forward (D29)

CUDA/HIP graphs come in v0.2.0 (D37), but the forward is written so they can be added without
changing kernel contracts.

- **Fixed-address inputs.** Token ids, positions, `idx_mapping`, page-table arrays and sizes live in
  device buffers allocated once at their maximum size. Own kernels read sizes from device memory.
  Vendor GEMM (cuBLAS, hipBLAS) takes its sizes as host arguments, which a graph records at
  capture, so there is one graph per step shape: batch size, logit rows and split-KV range count
  ([models, ST1](modules/models.md#as-built-st1-branch-featst1-decode-graphs)).
- **One `forward(StepInputs&)`** is used for warm-up, for graph capture and for normal runs.
- **Pinned staging ring.** Host-written inputs go into one of K >= 2 pinned slots. A slot is reused
  only after the event of the step that read it has fired. This avoids the race where the host
  overwrites inputs the GPU has not read yet.
- **Counter-based RNG.** Sampling uses Philox, keyed from the seed, the sequence and the position
  (D29). Results do not depend on batch order or on how many steps ran before. The exact key and
  what a user `seed` guarantees are defined in [sampler](modules/sampler.md).
- **No allocation on the per-token path.** All device memory comes from start-up arenas.

### 5.4 KV layout and block hash (D30)

- **Page table:** one engine-wide table. Each request has an ordered list of block ids (CSR form:
  `indptr`, `indices`, `last_page_len`), the same for every backend and every layer.
- **Bytes inside a block** belong to the backend: a `kv_layout()` call on the device returns the
  strides. The default is all layers of a block in one contiguous region where the backend allows
  it. `kv_layout()` is not in the built `Device` yet; it is added with the other missing device
  calls (see section 7).
- **Block size** is a setting; each backend reports a preferred size (start at 16).
- **Block hash:** deterministic and versioned, SipHash-2-4 under a fixed key, no per-process
  randomness. The exact version-1 byte layout is owned by `src/kv_cache/hashing/block_hash.h` and locked
  by test vectors: hash version, parent hash, token count, token ids, then the extras
  `tenant_salt`, `adapter_id` and `multimodal_key`. The extras are all 0 in v0.1.0 (single
  tenant; `tenant_salt` is kept for ADR-0020).
- **Hash hits:** a hit is accepted only when the stored key compares equal: the block's own
  tokens, its extras and its parent hash. A collision on one block is therefore a miss. The link
  to the parent is checked by hash only, so the integrity of a whole cached prefix rests on the
  64-bit parent hash. Whether a hit should also compare the parent block id is open (before T31).

### 5.5 Multi-device seams (ADR-0025)

v0.1.0 builds only these seams, with world size 1: `ParallelConfig` (all ones),
`NullCommunicator`, a plain-data `StepPlan` that could be sent to another process, and weight
placement as a tensor-to-device map in the loader. ADR-0025 describes the multi-device model:
one process per GPU rank, with rank 0 scheduling ([ADR-0025](../adr/0025-multi-device-process-model.md)).

Layer split and TP=2 are v0.5.0 Musts (D37), but ADR-0025 and D32 still say nothing multi-device
is built in December. The communicator RFC (task T57) settles the process model for v0.5.0 and
amends ADR-0025, D32 and this section. Until then, no multi-device code is written.

## 6. Life of a request

![Life of a request](../images/ulie-request-flow.svg)

*Figure 3. One streaming chat request. Step numbers match the table.*

| Step | Where | What happens |
|---|---|---|
| 1 | server | An HTTP thread accepts `POST /v1/chat/completions` with `"stream": true` |
| 2 | server | Key, body size and limits are checked. Bad input gives 4xx, never a crash |
| 3 | server, tokenizer | The chat template renders the messages; HF tokenizers turns the text into ids. A prompt that can never fit gives 400 |
| 4 | server | `EngineChannel::submit`. Queue full: 503 + `Retry-After` |
| 5 | scheduler | At the next step, running requests are served first, then waiting ones, under the token budget. A long prompt gets a chunk (chunked prefill). If blocks run out, the scheduler preempts the newest running request here: it is finished and re-added to the waiting queue |
| 6 | kv-cache | The prefix index finds cached full blocks for the opening tokens; new blocks come from the pool |
| 7 | engine-loop | Inputs go into a pinned ring slot; block-table diffs are staged |
| 8 | model runner, ops | `forward(StepInputs&)`: per layer RMSNorm, QKV GEMM, RoPE, paged KV write, attention, MLP GEMMs, SiLU-mul, residual adds; then logits |
| 9 | sampler | Greedy or temperature / top-k / top-p with Philox; the id goes into the request's state row and a small device-to-host copy |
| 10 | engine-loop | The engine sends a `TokenEvent`: the new ids and, if the request finished, a finish reason |
| 11 | server | The HTTP thread turns ids into text with a streaming decoder and holds back text that might start a stop string |
| 12 | server | It writes an SSE `data:` chunk |
| 13 | server | On finish it writes the usage chunk and `data: [DONE]`; full blocks stay in the prefix cache until evicted |
| 14 | server | If the client disconnects, the server sends `cancel`; the engine frees blocks at the next step |

Steps 5-10 repeat every step for all running requests together.

## 7. Key interfaces (sketches)

Sketches show shape and ownership, not final code. Where an interface is built, its header is the
source of truth and the sketch here is a short summary. Errors use `Status` / `Result<T>`
([coding standards](../developer-guide/coding-standards.md)).

**Device and capabilities**: built in T19. Source of truth: `src/ops/device.h`; details in
[ops-registry](modules/ops-registry.md), [backend-cpu](modules/backend-cpu.md) and
[backend-cuda-hip](modules/backend-cuda-hip.md).

```cpp
// As built (summary). DeviceCaps also holds name, family, compute capability, PCI bus id,
// cpu_features and the usability flags ulie_target, code_for_device and warp_matches.
class Device {
 public:
  const std::string& id() const;
  const DeviceCaps& caps() const;
  virtual Result<Buffer> alloc(size_t bytes) = 0;                  // start-up only
  virtual Result<std::unique_ptr<Stream>> create_stream() = 0;
  virtual Result<std::unique_ptr<Event>> create_event() = 0;     // Event::record(Stream&)
  virtual MemoryStats memory_stats() const = 0;
  virtual Status last_error() const = 0;                          // sticky => fail fast
};
```

Added in T20 by [RFC-0002](../rfcs/0002-device-api-copies-pinned-memory.md) (`kDeviceApiVersion`
2): `alloc_host` (pinned host memory), `copy_to_device` / `copy_to_host` (synchronous or on a
stream) and `Stream::wait(Event&)`. Still to come: `kv_layout()` (T23, D30).

**Ops registry with fallback chain**: built in T19. Source of truth: `src/ops/ops_registry.h`;
details in [ops-registry](modules/ops-registry.md).

```cpp
// As built (summary).
struct OpImpl { OpKind op; DeviceKind device; DType dtype;
                std::string_view name; int rank; ImplNeeds needs; };  // lower rank = preferred
class OpsRegistry {
 public:
  void add(const OpImpl&);
  std::vector<OpImpl> chain(OpKind, DeviceKind, DType) const;        // best first
  // Walks the chain; logs each skipped entry and the chosen one. ULIE_FORCE_IMPL applies.
  Result<Selection> select(OpKind, DType, const Device&, const SelectOptions&) const;
};
// `ulie doctor` prints one Selection per op and device.
```

`WeightSource`, `ArchSpec` / `ModelRegistry` and `Tokenizer` are sketched in their module pages:
[loader](modules/loader.md), [models](modules/models.md), [tokenizer](modules/tokenizer.md).

**Serving to engine** ([server-api](modules/server-api.md), [engine-loop](modules/engine-loop.md))

```cpp
class EngineChannel {                        // in-process queue in v0.1.0
 public:
  virtual SubmitResult submit(SubmitRequest) = 0;          // QueueFull => 503
  virtual void cancel(RequestId) = 0;
  virtual bool next(RequestId, TokenEvent& out, Deadline) = 0;
  virtual EngineStats stats() const = 0;
};
```

**Scheduler, KV and forward** ([scheduler](modules/scheduler.md), [kv-cache](modules/kv-cache.md), [engine-loop](modules/engine-loop.md))

```cpp
struct SchedulerOutput {                     // plain data, one per step
  uint64_t step_id; int total_tokens;        // <= token budget
  std::vector<ScheduledReq> reqs;            // {id, row, num_new_tokens, num_computed}
  std::vector<BlockTableDiff> block_diffs;   // staged, applied before forward
  std::vector<RequestId> finished, preempted;
};

// BlockPool and PrefixIndex: see modules/kv-cache.md

struct StepInputs {                          // fixed device addresses (D29)
  DeviceSpan<int32_t> token_ids, positions, idx_mapping;
  PageTableView pages;                       // CSR: indptr, indices, last_page_len
  DeviceScalar<int32_t> num_tokens, num_reqs;
};

class ModelRunner {
 public:
  Status forward(StepInputs&, Stream&);      // warm-up, capture and run use this one call
};
```

## 8. Source tree

The layout in the repo. Each folder has a `README.md` with purpose and status. Vendor headers
(CUDA, HIP, BLAS) are allowed only under `src/backends/` (section 4.4).

```text
include/ulie/        public C++ headers: status, dtype, tensor view, log, config, loader,
                     tokenizer and model interfaces
apps/ulie/           the ulie CLI: generate, doctor, later serve
src/
  core/              dtypes, tensor view, Status/Result, JSON logs, CLI and config
  loader/            WeightSource, safetensors reader (mmap, sharded, strict)
  models/            config normaliser, architecture registry, Llama-layout family (cpu/)
  tokenizer/         Tokenizer interface, Rust C shim (shim/), chat template
  ops/               vendor-neutral device contract (Device, DeviceCaps, device registry,
                     GPU arch tables), ops registry and fallback chain
  backends/cpu/      CPU Device, SIMD dispatch, reference kernels, BLAS GEMM
  backends/cuda/     GPU Device from one source for CUDA and HIP (vendor.h maps the names);
                     kernels/ holds the shared GPU kernels
  backends/hip/      HIP build of the same sources (CMake only)
  kv_cache/          block pool, block hash, KV manager, prefix hits
  scheduler/         token-budget scheduler, policy, preemption
  engine/            engine loop, model runner, state rows, staging ring
  sampler/           sampling params, Philox RNG, stop rules
  server/            HTTP + SSE, OpenAI endpoints, auth, limits, admission, detokenizer
  observability/     metrics registry, Prometheus text, health/ready, profiling markers
  testkit/           selftest, bench, results JSON writer
tests/               unit/, golden/, fuzz/ and the other test levels
benchmarks/          roofline probes, end-to-end load scripts
tools/               Python only: HF reference outputs (never needed at run time)
examples/            client and config examples
cmake/  scripts/  third_party/   build helpers, dev scripts, pinned dependency policy
```

Third-party code at run time: cpp-httplib (HTTP and SSE), nlohmann/json and CLI11, pinned in
`cmake/UlieDependencies.cmake`; a system BLAS library for the CPU GEMM; and the Hugging Face
`tokenizers` library through a Rust C shim. Policy: [third_party/README.md](../../third_party/README.md).

## 9. Module pages

| Module | Folder | Page |
|---|---|---|
| Core | `src/core/` | [core](modules/core.md) |
| Loader | `src/loader/` | [loader](modules/loader.md) |
| Models | `src/models/` | [models](modules/models.md) |
| Tokenizer | `src/tokenizer/` | [tokenizer](modules/tokenizer.md) |
| Ops registry and device contract | `src/ops/` | [ops-registry](modules/ops-registry.md) |
| CPU backend | `src/backends/cpu/` | [backend-cpu](modules/backend-cpu.md) |
| KV cache | `src/kv_cache/` | [kv-cache](modules/kv-cache.md) |
| Scheduler | `src/scheduler/` | [scheduler](modules/scheduler.md) |
| Engine loop | `src/engine/` | [engine-loop](modules/engine-loop.md) |
| Sampler | `src/sampler/` | [sampler](modules/sampler.md) |
| Server and API | `src/server/` | [server-api](modules/server-api.md) |
| Observability | `src/observability/` | [observability](modules/observability.md) |
| CUDA/HIP backend | `src/backends/cuda/` (HIP build: `src/backends/hip/`) | [backend-cuda-hip](modules/backend-cuda-hip.md) |
| Kernels | `src/backends/cuda/kernels/` (GPU); CPU twins in `src/backends/cpu/` | [kernels](modules/kernels.md) |
| Test kit | `src/testkit/`, `apps/ulie/` (doctor) | [test-kit](modules/test-kit.md) |

Build days and task order: [plan/timeline.md](../plan/timeline.md) and
[plan/tasks.md](../plan/tasks.md). They are not repeated here, so the two cannot drift.

## 10. Testing in the design (D27)

| Level | Oracle | Gate |
|---|---|---|
| Unit | hand-written expectations | every module |
| Kernel | CPU twin over a shape grid, with NaN poison and canary bytes | GPU kernel vs CPU twin within its tolerance |
| Golden | Hugging Face transformers outputs, generated by `tools/`, locked (D27) | CPU FP32: exact greedy tokens + per-layer diffs. GPU: 100% greedy token match, except recorded near-ties |
| Invariance | the engine itself | same output batched or alone, chunked or not, cache on or off, any batch order. Open: BLAS GEMM may change its reduction order with batch size, so whether CPU invariance is exact or allows recorded near-ties is decided before the T15 done-check (D27) |
| Mutation | `ulie selftest --mutants` (test builds only) | the tests must fail for each deliberately broken kernel |

Tests are written before the code they check. Details: [developer-guide/testing.md](../developer-guide/testing.md).
The machine-level kit: [developer-guide/test-kit.md](../developer-guide/test-kit.md).

## 11. Failure handling

| Failure | Behaviour |
|---|---|
| Bad request | HTTP 4xx with an OpenAI-style error body |
| Queue full | HTTP 503 + `Retry-After` |
| No fast kernel for an op | next implementation in the chain; one log line; counter |
| Unsupported dtype requested explicitly | fail at load; the message names the device and the missing support |
| Model does not fit in memory | fail at load with the numbers (weights, KV, free) |
| KV blocks run out mid-run | preempt the newest request; it is recomputed later |
| A request whose prompt plus `max_tokens` can never fit, or the only running request runs out of blocks | Open: preempting it would repeat forever. The rule (reject or clamp at admission, finish with `length`) is decided before T13/T15 and written in [scheduler](modules/scheduler.md) |
| Sticky GPU error (for example illegal address) | log, exit non-zero; a supervisor (systemd, Docker) restarts the process. Open streams are cut |
| Client disconnects | cancel; blocks freed at the next step |

## 12. Not in v0.1.0, with the seam that keeps it open

Versions and their Musts are owned by [plan/scope.md](../plan/scope.md#4-versions); this table
owns only the seam. "Design source" is where the detailed design is written before code (D35).

| Item | Seam | Version | Design source |
|---|---|---|---|
| CUDA/HIP graphs, int8 KV, n>1 with copy-on-write, logprobs, admission control | graph-safe forward; ref counts in the pool | v0.2.0 | module pages (engine-loop, kv-cache, sampler, server-api) |
| Sliding-window attention (Mistral) | per-layer attention spec; block freeing in the KV manager | v0.2.0 | models, kv-cache |
| INT4 weight-only (GPTQ, AWQ), Marlin-style GEMM | ops registry entries; `WeightSource` | v0.3.0 | RFC task T45 |
| GGUF | `WeightSource`; until T45 adds quantised dtypes to selection, GGUF weights are dequantised at load | v0.3.0 | loader |
| FP8 KV (experimental on Ampere) | `KvLayout` | v0.3.0 | kv-cache |
| FlashInfer fast path, own FlashAttention-style prefill | rank-1 entries in the fallback chain | v0.4.0 | RFC task T52 |
| Overlap scheduling at depth 2, radix prefix index | depth knob, placeholders, state rows; `PrefixIndex` interface | v0.4.0 | engine-loop, kv-cache |
| MoE | per-layer spec; grouped GEMM op | v0.5.0 | models |
| Tensor parallelism TP=2, layer split | `ParallelConfig`, `Communicator`, placement map (ADR-0025) | v0.5.0 | RFC task T57 |
| Structured outputs, one tool-call family | server endpoint table; depth-1 rule for host state | v0.6.0 | RFC task T64 |
| Anthropic Messages, Responses API subset | server endpoint table | v0.6.0 | server-api |
| Speculative decoding | k tokens per request per step in `SchedulerOutput` | v0.7+ | - |
| Intel, Apple Metal, Vulkan backends | `Device` + registry entries | later | - |

Later versions: [plan/roadmap.md](../plan/roadmap.md).

## 13. Glossary

| Term | Meaning |
|---|---|
| ADR / RFC | Decision record (what was decided) / proposal (a decision still open). See [adr/](../adr/README.md), [rfcs/](../rfcs/README.md) |
| Backend | Code for one kind of hardware (CPU, CUDA, HIP) behind the `Device` interface |
| BF16 / FP16 / FP32 / FP8 / INT8 | Number formats of 16, 16, 32, 8 and 8 bits |
| Block, block table | Fixed-size piece of KV memory; a request's ordered list of block ids |
| Capability (caps) | A hardware fact detected at run time: warp size, memory, dtypes, SIMD level |
| Chunked prefill | Splitting a long prompt over several steps so others keep moving |
| Continuous batching | Adding and removing requests at every step |
| CSR | Compressed sparse row: one flat list of block ids plus an offset per request (`indptr`, `indices`) |
| CPU twin | Plain C++ version of a GPU kernel, used as its test reference |
| Depth (loop) | How many steps may be in flight at once: 1 now, 2 later |
| Fallback chain | Ordered list of implementations for one op; the first that fits the device wins |
| GEMM | General matrix multiply; most of the maths in a transformer layer |
| Golden test | Compare ULIE's output with a locked reference output from Hugging Face |
| Graph (CUDA/HIP) | A recorded set of GPU launches replayed with one call |
| KV cache | Stored attention keys and values for tokens already read |
| Near-tie | A step where the top two token scores are so close that rounding can swap them |
| Philox | A counter-based random number generator: the same key and counter always give the same number |
| Pinned memory | Host memory the GPU can copy from directly, without a staging copy |
| Placeholder | A token slot whose value is still being computed on the device |
| Preemption | Removing a running request to free memory; here it is recomputed later |
| Prefix cache | Reusing KV blocks for identical opening tokens |
| PTX | NVIDIA's portable GPU assembly; the driver compiles it for newer GPUs |
| Roofline | The speed limit set by peak maths or memory bandwidth; results are reported as % of measured peak |
| Seam | An interface that exists now and is filled later, so a later feature needs no rewrite |
| SSE | Server-sent events: the HTTP streaming format used to send tokens as they are made |
| State row | A request's fixed row in device tables; separate from its batch slot this step |
| Step | One turn of the engine loop |
| Token budget | Max tokens processed in one step across all requests |
| Warp / wavefront | GPU threads that run together: 32 on NVIDIA, 32 or 64 on AMD |

Fuller glossary (v1 terms): [design-history/architecture.md](../design-history/architecture.md) section 10.
