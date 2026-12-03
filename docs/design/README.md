# ULIE architecture v2

**Owner:** Santhosh · **Status:** accepted · **Last updated:** 2026-12-03 · **Applies to:** v0.1.0 in detail; v0.2.0-v0.6.0 as seams (D37)

This is the design home for ULIE (Universal LLM Inference Engine): what the parts are, how a
request moves through them, and the rules that keep the engine general across GPUs, CPUs and
operating systems. One page per module lives in [modules/](#9-module-pages). For a plain-language
introduction, read [getting-started/overview.md](../getting-started/overview.md) first.

| Field | Value |
|---|---|
| Replaces | [design-history/architecture.md](../design-history/architecture.md) (v1.0, 2026-11-24, 878 lines). Kept for history; this page wins where they differ |
| Built from | Decisions D1-D37 in [decisions.md](../decisions.md), [ADR-0001 to ADR-0025](../adr/README.md), evidence in [research/improvements.md](../research/improvements.md), spikes [S1-S3](../spikes/README.md) |
| Scope | v0.1.0 in detail. v0.2.0-v0.6.0 are also built in December (D37), but each is designed in its own RFC or module page; here they appear only as seams (an interface that exists now, filled later). See [section 12](#12-not-in-v010-with-the-seam-that-keeps-it-open) |
| How it changes | An interface change, a new dependency or a changed decision needs an [RFC](../rfcs/README.md) first; the outcome is recorded as an ADR, then this page is updated (D35) |
| Release plan | [plan/scope.md](../plan/scope.md) (what ships), [plan/timeline.md](../plan/timeline.md) (dates) |

## 1. ULIE in ten lines

1. A client sends an OpenAI-style request over HTTP (`/v1/chat/completions` or `/v1/completions`).
2. The **server** checks the key and limits, renders the chat template and turns text into token ids.
3. It passes the ids to the engine through one door, the **`EngineChannel`**. A full queue gives 503.
4. One **engine thread** runs a loop. Each turn is a **step**.
5. The **scheduler** picks, each step, which requests run and how many tokens each gets, under one
   token budget. New requests join at any step (continuous batching).
6. The **KV manager** gives each request numbered memory blocks and lets equal prompt openings
   share blocks (prefix cache).
7. The **model runner** runs the model's layers. Each maths op is looked up in the **ops registry**,
   which picks the best implementation the device supports and falls back step by step.
8. The **backends** (CPU, CUDA, HIP) own memory and streams. Only they and the kernels touch vendor code.
9. The **sampler** picks the next token. The server turns tokens into text and streams it (SSE).
10. A **test kit** (`ulie doctor`, `selftest`, `bench`) proves any machine works and records it.

## 2. Design principles

| # | Principle | Source |
|---|---|---|
| P1 | **General first.** Nothing is tied to one GPU. Every hardware feature is detected at run time. The Kaggle T4 is only a cheap development GPU | D23, [ADR-0023](../adr/0023-generality-first.md) |
| P2 | **Fall back, never crash, for lack of a fast kernel.** Each op has an ordered chain of implementations; every step down is logged | D23 |
| P3 | **Correct before fast.** Tests and locked golden outputs come before code; only Santhosh changes goldens | D27 |
| P4 | **Shape the loop for later speed now.** Depth knob, state rows, graph-safe inputs and a fixed KV hash are cheap now and expensive to retrofit | D28, D29, D30 |
| P5 | **Vendor code stays in one folder.** `src/backends/` only | D31, rule NFR-X6 |
| P6 | **Honest numbers.** Performance is reported as % of each device's measured roofline, never one GPU's absolute numbers | D23, [ADR-0021](../adr/0021-testing-and-benchmarking-approach.md) |
| P7 | **Readable.** Small files, one job per module, interfaces named in this page | D24 |

## 3. The picture

![ULIE architecture v2](../images/ulie-architecture-v2.svg)

*Figure 1. Six layers from clients to hardware, with the services every layer uses on the right.*

| Layer | Modules | Talks to the layer below through |
|---|---|---|
| 1. Clients | any OpenAI client, `ulie` CLI, test kit | HTTP + JSON + SSE |
| 2. Server + API | [server-api](modules/server-api.md), [tokenizer](modules/tokenizer.md) | `EngineChannel` (token ids in, token events out) |
| 3. Engine | [engine-loop](modules/engine-loop.md), [scheduler](modules/scheduler.md), [kv-cache](modules/kv-cache.md), [sampler](modules/sampler.md), [models](modules/models.md), [loader](modules/loader.md) | `forward(StepInputs&)` and the ops registry |
| 4. Ops registry | [ops-registry](modules/ops-registry.md), [kernels](modules/kernels.md) | `OpImpl::launch()` on a `Stream` |
| 5. Backends | [backend-cpu](modules/backend-cpu.md), [backend-cuda-hip](modules/backend-cuda-hip.md) | vendor runtimes and BLAS |
| Cross-cutting | [core](modules/core.md), [observability](modules/observability.md), [test-kit](modules/test-kit.md) | used by all |

## 4. Generality: build targets, detection, fallback

![How ULIE stays portable](../images/ulie-portability.svg)

*Figure 2. One source, many build targets, detection at start-up, a fallback chain per op, and a
test kit that proves each machine.*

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
| matrix units (tensor cores / MFMA / WMMA) | AMX, SME (not used yet) | from arch | from arch |
| SIMD level | `scalar`, `avx2`, `avx512`, `neon` | - | - |
| driver and runtime versions | - | driver vs runtime check | driver vs runtime check |

`ulie doctor` prints all of it. The precision default is `--dtype auto`: BF16 if the device
supports it, else FP16; FP32 on CPU. The chosen dtype is logged and shown in `/v1/models`. An
explicit `--dtype bf16` on a device without BF16 fails at load with a clear message; ULIE never
changes precision or device silently ([ADR-0005](../adr/0005-backend-abstraction.md), amended).

### 4.3 The per-op fallback chain

Each op (for example `rms_norm`, `paged_decode_attention`) registers several implementations, each
with a rank and a `supports(caps, desc)` check. At model load the registry walks them from the
highest rank down and picks the first that supports this device, dtype and shape.

| Rank | Kind | Example | v0.1.0 |
|---|---|---|---|
| 1 | Fast path | vendor library (cuBLAS / hipBLAS GEMM), later FlashInfer | GEMM only |
| 2 | Own tuned | tensor-core or wide-SIMD variant | Where measured worth it |
| 3 | Own generic | plain CUDA C++ kernel, works on every target of its backend | Every GPU op |
| ref | CPU twin | scalar C++ reference | Every op; used by tests, and as the CPU backend's floor |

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
| HTTP threads | one per open connection (pool) | one request: parse, auth, template, tokenize, detokenize, SSE | engine, only through `EngineChannel` |
| Engine thread | 1 | scheduler, KV pool, prefix index, model runner, device streams | devices; channel for messages |
| Main thread | 1 | start-up, signals, drain | everything at start and stop only |

No locks guard engine state: only the engine thread touches it. A debug build asserts the owner
thread. Metrics are atomics that any thread may write.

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
| Requests that need host state each step (grammar masks, later) run at depth 1 | Keeps correctness simple |

### 5.3 Graph-safe forward (D29)

CUDA/HIP graphs come in v0.2.0 (D37), but the forward is written so they can be added without
changing kernel contracts.

- **Fixed-address inputs.** Token ids, positions, `idx_mapping`, page-table arrays and sizes live in
  device buffers allocated once at their maximum size. Kernels read sizes from device memory.
- **One `forward(StepInputs&)`** is used for warm-up, for graph capture and for normal runs.
- **Pinned staging ring.** Host-written inputs go into one of K >= 2 pinned slots. A slot is reused
  only after the event of the step that read it has fired. This avoids the race where the host
  overwrites inputs the GPU has not read yet.
- **Counter-based RNG.** Sampling uses Philox keyed by `(seed xor request_id, position)`. Results do
  not depend on batch order or on how many steps ran before.
- **No allocation on the per-token path.** All device memory comes from start-up arenas.

### 5.4 KV layout and block hash (D30)

- **Page table:** one engine-wide table. Each request has an ordered list of block ids (CSR form:
  `indptr`, `indices`, `last_page_len`), the same for every backend and every layer.
- **Bytes inside a block** belong to the backend: `backend.kv_layout()` returns the strides. The
  default is all layers of a block in one contiguous region where the backend allows it.
- **Block size** is a setting; each backend reports a preferred size (start at 16).
- **Block hash:** deterministic and versioned. Fields in fixed order:
  `(hash_version, parent_hash, tenant_salt, adapter_id, token_ids)`. Fixed seed, no per-process
  randomness. A test vector locks the output. Every hash hit is also token-compared, so a
  collision is a miss, never wrong output.
- A `State` layer kind is reserved for future linear-attention models; not built.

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
| 5 | scheduler | At the next step, running requests are served first, then waiting ones, under the token budget. A long prompt gets a chunk (chunked prefill) |
| 6 | kv-cache | The prefix index finds cached full blocks for the opening tokens; new blocks come from the pool |
| 7 | engine-loop | Inputs go into a pinned ring slot; block-table diffs are staged |
| 8 | model runner, ops | `forward(StepInputs&)`: per layer RMSNorm, QKV GEMM, RoPE, paged KV write, attention, MLP GEMMs, SiLU-mul, residual adds; then logits |
| 9 | sampler | Greedy or temperature / top-k / top-p with Philox; the id goes into the request's state row and a small device-to-host copy |
| 10 | engine-loop | The engine sends a `TokenEvent` (ids, maybe a finish reason). If blocks ran out, the newest request is preempted |
| 11 | server | The HTTP thread turns ids into text with a streaming decoder and holds back text that might start a stop string |
| 12 | server | It writes an SSE `data:` chunk |
| 13 | server | On finish it writes the usage chunk and `data: [DONE]`; full blocks stay in the prefix cache until evicted |
| 14 | server | If the client disconnects, the server sends `cancel`; the engine frees blocks at the next step |

Steps 5-10 repeat every step for all running requests together.

## 7. Key interfaces (sketches)

Sketches show shape and ownership, not final code. Errors use `Status` / `Result<T>`
([coding standards](../developer-guide/coding-standards.md)); no exception crosses the C ABI.

**Device and capabilities** ([backend-cpu](modules/backend-cpu.md), [backend-cuda-hip](modules/backend-cuda-hip.md))

```cpp
enum class DeviceKind { Cpu, Cuda, Hip };
enum class SimdLevel { Scalar, Avx2, Avx512, Neon };

struct DeviceCaps {
  DeviceKind kind; std::string vendor, arch;   // "sm_89", "gfx1100", "x86-64"
  int warp_size;                               // 1 on CPU
  uint64_t mem_total, mem_free;
  int smem_per_block, compute_units;
  bool fp16, bf16, fp8, int8_dot, matrix_units;
  SimdLevel simd;                              // CPU only
  std::string driver_version, runtime_version;
};

class Device {
 public:
  virtual const DeviceCaps& caps() const = 0;
  virtual Result<Buffer> alloc(BufferKind kind, size_t bytes) = 0;  // start-up only
  virtual Stream& compute_stream() = 0;
  virtual Result<Event> record(Stream&) = 0;
  virtual Status copy_async(Buffer& dst, const void* src, size_t n, Stream&) = 0;
  virtual KvLayout kv_layout(const KvShape&) const = 0;              // D30
  virtual MemoryStats memory_stats() const = 0;
  virtual Status last_error() const = 0;                             // sticky => fail fast
  virtual ~Device() = default;
};
```

**Ops registry with fallback chain** ([ops-registry](modules/ops-registry.md))

```cpp
struct OpImpl {
  OpKind op; DeviceKind device; std::string_view name; int rank;  // lower rank = preferred
  bool (*supports)(const DeviceCaps&, const OpDesc&);
  void (*launch)(const OpArgs&, Stream&);
};

class OpsRegistry {
 public:
  void add(const OpImpl&);
  // Walks impls by rank; returns the first that supports caps + desc.
  // Logs each skipped impl with the reason. Error only if no impl at all.
  Result<const OpImpl*> select(OpKind, const DeviceCaps&, const OpDesc&) const;
  std::vector<Selection> report() const;   // used by `ulie doctor`
};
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

Planned layout. Each folder gets a `README.md` with purpose, owner, build day and status.
Vendor headers are allowed only where marked.

```text
include/ulie/        public C++ headers and the C ABI header (ulie.h)
src/
  core/              dtypes, tensor view, Status/Result, JSON logs, CLI and config
  loader/            WeightSource, safetensors reader (mmap, sharded, strict)
  models/            config normaliser, architecture registry, Llama-layout family
  tokenizer/         Tokenizer interface, Rust C shim wrapper, chat template
  ops/               ops registry, op descriptors, fallback chain (vendor-neutral)
  backends/cpu/      CPU Device, SIMD dispatch, BLAS GEMM            <- vendor headers allowed
  backends/cuda/     CUDA Device, cuBLAS, capability detection       <- vendor headers allowed
  backends/hip/      HIP Device, hipBLAS, capability detection       <- vendor headers allowed
  kernels/           CPU reference kernels; GPU kernels (one source, CUDA + HIP); vendor.h
                                                                     <- vendor headers allowed
  kv/                block pool, page table, block hash, prefix index
  sched/             token-budget scheduler, policy, preemption
  engine/            engine loop, EngineChannel, model runner, state rows, staging ring
  sampler/           sampling params, Philox RNG, host side of the sampler
  server/            HTTP + SSE, OpenAI endpoints, auth, limits, admission, detokenizer
  obs/               metrics registry, Prometheus text, health/ready, profiling markers
  testkit/           ulie doctor, selftest, bench, results JSON writer
tests/
  unit/  kernels/  golden/  integration/  fuzz/
benchmarks/          roofline probes, end-to-end load scripts
tools/               Python only: HF reference outputs, converters (never needed at run time)
examples/            client examples, config examples (old REF-* configs live here)
cmake/  scripts/  third_party/   build helpers, dev scripts, pinned dependency policy
```

## 9. Module pages

| Module | Folder | Build days (Day 1 = 2026-11-30) | Page |
|---|---|---|---|
| Core | `src/core/` | 1-2 | [core](modules/core.md) |
| Loader | `src/loader/` | 2-5 | [loader](modules/loader.md) |
| Models | `src/models/` | 2-5 | [models](modules/models.md) |
| Tokenizer | `src/tokenizer/` | 2-5 | [tokenizer](modules/tokenizer.md) |
| Ops registry | `src/ops/` | 2-5 | [ops-registry](modules/ops-registry.md) |
| CPU backend | `src/backends/cpu/` | 2-5 | [backend-cpu](modules/backend-cpu.md) |
| KV cache | `src/kv_cache/` | 6-9 | [kv-cache](modules/kv-cache.md) |
| Scheduler | `src/scheduler/` | 6-9 | [scheduler](modules/scheduler.md) |
| Engine loop | `src/engine/` | 6-9 | [engine-loop](modules/engine-loop.md) |
| Sampler | `src/sampler/` | 6-9 | [sampler](modules/sampler.md) |
| Server and API | `src/server/` | 8-10 | [server-api](modules/server-api.md) |
| Observability | `src/observability/` | 9-15 | [observability](modules/observability.md) |
| CUDA/HIP backend | `src/backends/cuda/`, `src/backends/hip/` | 10-14 | [backend-cuda-hip](modules/backend-cuda-hip.md) |
| Kernels | `src/backends/cuda/kernels/` | 10-14 | [kernels](modules/kernels.md) |
| Test kit | `src/testkit/` | 13-15 | [test-kit](modules/test-kit.md) |

Days 16-18 (2026-12-15 to 2026-12-17) are integration and fixes. Day-by-day tasks:
[plan/tasks.md](../plan/tasks.md).

## 10. Testing in the design (D27)

| Level | Oracle | Gate |
|---|---|---|
| Unit | hand-written expectations | every module |
| Kernel | CPU twin over a shape grid, with NaN poison and canary bytes | GPU kernel vs CPU twin within its tolerance |
| Golden | Hugging Face transformers outputs, generated by `tools/`, locked; only Santhosh changes them | CPU FP32: exact greedy tokens + per-layer diffs. GPU: 100% greedy except recorded near-ties |
| Invariance | the engine itself | same output batched or alone, chunked or not, cache on or off, any batch order |
| Mutation | `ulie selftest --mutants` | a deliberately broken kernel must fail the tests |

Tests are written before the code they check. Details: [developer-guide/testing.md](../developer-guide/testing.md).
The machine-level kit: [developer-guide/test-kit.md](../developer-guide/test-kit.md).

## 11. Failure handling

| Failure | Behaviour |
|---|---|
| Bad request | 4xx with an OpenAI-style error body |
| Queue full | 503 + `Retry-After` |
| No fast kernel for an op | next implementation in the chain; one log line; counter |
| Unsupported dtype requested explicitly | fail at load, clear message |
| Model does not fit in memory | fail at load with the numbers (weights, KV, free) |
| KV blocks run out mid-run | preempt the newest request; it is recomputed later |
| Sticky GPU error (for example illegal address) | log, exit non-zero; a supervisor (systemd, Docker) restarts |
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
| ADR / RFC | Decision record (what was decided) / proposal (what we want to decide). See [adr/](../adr/README.md), [rfcs/](../rfcs/README.md) |
| Backend | Code for one kind of hardware (CPU, CUDA, HIP) behind the `Device` interface |
| BF16 / FP16 / FP32 / FP8 / INT8 | Number formats of 16, 16, 32, 8 and 8 bits |
| Block, block table | Fixed-size piece of KV memory; a request's ordered list of block ids |
| Capability (caps) | A hardware fact detected at run time: warp size, memory, dtypes, SIMD level |
| Chunked prefill | Splitting a long prompt over several steps so others keep moving |
| Continuous batching | Adding and removing requests at every step |
| CPU twin | Plain C++ version of a GPU kernel, used as its test reference |
| Depth (loop) | How many steps may be in flight at once: 1 now, 2 later |
| Fallback chain | Ordered list of implementations for one op; the first that fits the device wins |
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
| Roofline | The speed limit set by peak maths or memory bandwidth; we report % of measured peak |
| State row | A request's fixed row in device tables; separate from its batch slot this step |
| Step | One turn of the engine loop |
| Token budget | Max tokens processed in one step across all requests |
| Warp / wavefront | GPU threads that run together: 32 on NVIDIA, 32 or 64 on AMD |

Fuller glossary (v1 terms): [design-history/architecture.md](../design-history/architecture.md) section 10.
