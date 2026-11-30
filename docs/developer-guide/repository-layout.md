# Repository layout

**Owner:** Santhosh · **Status:** accepted · **Last updated:** 2026-11-30 · **Applies to:** v0.1.0 (December 2026)

Every source directory has a short `README.md` with its purpose, owner, planned build day and
status. On 2026-11-30 all of them are "planned": no code exists yet. Module designs are in
[docs/design/modules/](../design/README.md).

## 1. Top level

| Path | Contents |
|---|---|
| `include/ulie/` | Public headers (the stable C++ API; a C ABI comes later) |
| `src/` | Engine source, one folder per module (below) |
| `tests/` | All tests, by level (below) |
| `benchmarks/` | Micro-benchmarks and bench scenario definitions |
| `tools/` | Developer tools, for example the Python script that makes Hugging Face golden files. Never needed at run time |
| `examples/` | Small client examples and sample configs |
| `cmake/` | CMake modules: toolchain checks, GPU targets, dependency pins |
| `scripts/` | Helper scripts (CI, doc checks) |
| `third_party/` | Policy only; dependencies are fetched and pinned by CMake |
| `docs/` | Documentation ([docs/README.md](../README.md)) |
| `.github/` | Issue forms, PR template, CI workflows, CODEOWNERS |

## 2. `src/` modules

| Folder | Responsibility | Depends on | Design page |
|---|---|---|---|
| `core/` | dtypes, tensor view, errors, JSON logs, CLI and config | nothing inside ULIE | [core](../design/modules/core.md) |
| `loader/` | safetensors reader (mmap, sharded, strict checks) | core | [loader](../design/modules/loader.md) |
| `models/` | config normaliser, architecture registry, Llama-layout forward | core, ops | [models](../design/modules/models.md) |
| `tokenizer/` | C++ wrapper over the Rust shim, chat template | core | [tokenizer](../design/modules/tokenizer.md) |
| `ops/` | operation registry and fallback chain | core | [ops-registry](../design/modules/ops-registry.md) |
| `backends/cpu/` | CPU device, reference kernels, BLAS GEMM, SIMD dispatch | core, ops | [backend-cpu](../design/modules/backend-cpu.md) |
| `backends/cuda/` | CUDA device layer, capability detection, cuBLAS | core, ops, kernels | [backend-cuda-hip](../design/modules/backend-cuda-hip.md) |
| `backends/hip/` | HIP device layer (same sources where possible), hipBLAS | core, ops, kernels | [backend-cuda-hip](../design/modules/backend-cuda-hip.md) |
| `kernels/` | Own GPU kernels in CUDA C++, built for CUDA and HIP | core | [kernels](../design/modules/kernels.md) |
| `kv/` | Paged KV block pool, block tables, prefix hash cache | core | [kv-cache](../design/modules/kv-cache.md) |
| `sched/` | Token-budget scheduler, continuous batching, chunked prefill, preemption | core, kv | [scheduler](../design/modules/scheduler.md) |
| `engine/` | Engine loop (one thread), step inputs, model runner | all of the above | [engine-loop](../design/modules/engine-loop.md) |
| `sampler/` | Greedy, temperature, top-k/top-p, Philox RNG | core, ops | [sampler](../design/modules/sampler.md) |
| `server/` | HTTP + SSE, OpenAI endpoints, health, metrics endpoint | engine, obs | [server-api](../design/modules/server-api.md) |
| `obs/` | Metrics, structured logs, profiling markers | core | [observability](../design/modules/observability.md) |
| `testkit/` | `ulie doctor`, `selftest`, `bench`, results JSON | everything | [test-kit](../design/modules/test-kit.md) |

Dependency rule: arrows only point down this table, except `engine`, `server` and `testkit`, which
sit on top. A module never includes another module's private headers. Vendor headers appear only
in `backends/` and `kernels/` (D31).

## 3. `tests/`

| Folder | Level | Runs in CI |
|---|---|---|
| `tests/unit/` | One class or function, no model files | Yes, all OS |
| `tests/kernels/` | Each kernel vs its CPU twin over a shape grid | CPU side yes; GPU side on GPU machines |
| `tests/golden/` | Model output vs locked Hugging Face goldens. **Protected** (D27) | Yes (CPU), GPU machines |
| `tests/integration/` | Server, scheduler with a fake model, end-to-end requests | Yes |
| `tests/fuzz/` | Fuzzers for file parsers and request parsing | Short runs in CI |

Details: [testing.md](testing.md).

## 4. Naming

| Item | Convention | Example |
|---|---|---|
| Folders | lower case, short | `kv/`, `sched/` |
| Files | `snake_case.h` / `.cpp` / `.cu` | `block_pool.h` |
| Tests | `<unit>_test.cpp` | `block_pool_test.cpp` |
| Kernels | `<op>.cu` with a `<op>_ref.cpp` CPU twin | `rms_norm.cu`, `rms_norm_ref.cpp` |

No numbered file names (except ADRs and RFCs, which are numbered by design).
