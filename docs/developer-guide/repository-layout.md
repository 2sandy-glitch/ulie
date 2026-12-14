# Repository layout

**Owner:** Santhosh · **Status:** accepted · **Last updated:** 2026-12-14 · **Applies to:** v0.1.0 (December 2026)

Every source directory has a short `README.md` with its purpose, owner, planned build day and
status. On 2026-11-30 all of them are "planned": no code exists yet. Module designs are in
[docs/design/modules/](../design/README.md).

## 1. Top level

The layout follows common C++ project practice (the "Pitchfork" convention, LLVM and llama.cpp):
public headers in `include/`, implementation in `src/`, executables in `apps/`, tests mirror `src/`.

| Path | Contents |
|---|---|
| `include/ulie/` | Small public API (engine entry points, request/output types, `Status`). A C ABI (`ulie.h`) comes later |
| `src/` | The library, one folder per module (section 2). Private headers live next to their `.cpp` |
| `apps/ulie/` | The `ulie` program: `main()` and the sub-commands `serve`, `generate`, `doctor`, `selftest`, `bench` |
| `tests/` | All tests, by level; unit tests mirror `src/` (section 3) |
| `benchmarks/` | Benchmark scenarios and micro-benchmarks |
| `examples/` | Small client examples and sample configs |
| `tools/` | Developer tools, for example the Python script that makes Hugging Face golden files. Never needed at run time |
| `scripts/` | Helper scripts for CI and doc checks |
| `cmake/` | CMake modules: toolchain checks, GPU targets, dependency pins |
| `third_party/` | Dependency policy only; dependencies are fetched and pinned by CMake |
| `docker/` | Dockerfiles for CPU, CUDA and ROCm images |
| `docs/` | Documentation ([docs/README.md](../README.md)) |
| `spikes/` | Phase 0 throwaway experiments; not built with the engine |
| `.github/` | Issue forms, PR template, CI workflows, CODEOWNERS |
| `CMakeLists.txt`, `CMakePresets.json` | Root build files (task T01) |

```
include/ulie/            public API
src/
  core/                  dtypes, tensor view, errors, logs, config
  loader/                safetensors reader
    common/              mapped files, strict JSON, header handler, weight source
    integrity/           SHA-256, file integrity, manifests, pickle refusal
    safetensors/         safetensors parser, weights, shard index
    gguf/                GGUF reader: cursor, metadata, parser, file
  models/                model registry and forward pass
  tokenizer/             tokenizer shim wrapper, chat template
  ops/                   op registry and fallback chain
  backends/
    cpu/                 CPU device, reference kernels, BLAS, SIMD dispatch
      kernels/<op>/      one op's reference, AVX2, AVX-512 and NEON variants
      gemm/              reference, blocked and BLAS GEMM
      attention/         dense and paged attention, paged KV storage
      simd/              SIMD math and target helpers
      quant/             dequantisers for quantised formats (GGUF)
    cuda/                GPU device layer (CUDA), cuBLAS
      blas/              run-time vendor BLAS loader and GPU GEMM
      kernels/           own GPU kernels (.cu), also compiled by the HIP backend
    hip/                 HIP build of the GPU sources, hipBLAS, AMD specifics
  kv_cache/              paged KV block pool, block tables, prefix cache
    blocks/              block list, pool, tables and staged diffs
    hashing/             SipHash and the block hash
    page_table/          CSR page table export
  scheduler/             token-budget scheduler, batching, chunked prefill, preemption
  engine/                engine loop and model runner
    generate/            greedy, sampled and batched generation
    gpu/                 GPU model runner
  sampler/               sampling and Philox RNG
  server/                HTTP + SSE, OpenAI endpoints
    http/                HTTP server, auth, error envelope
    openai/              OpenAI JSON, request parsing and types
    text/                text codecs, stop strings
    runners/             engine channel and the engines behind it
  observability/         metrics, logs, profiling markers
  testkit/               doctor, selftest, bench
apps/ulie/               the ulie program
tests/{unit,kernels,golden,integration,fuzz}/
```

## 2. `src/` modules

Each module builds one static library target named `ulie::<module>` (for example `ulie::kv_cache`).
The `apps/ulie` program links them into one binary.

| Folder | Responsibility | Depends on | Design page |
|---|---|---|---|
| `core/` | dtypes, tensor view, errors, JSON logs, config | nothing inside ULIE | [core](../design/modules/core.md) |
| `loader/` | safetensors reader (mmap, sharded, strict checks) | core | [loader](../design/modules/loader.md) |
| `models/` | config normaliser, architecture registry, Llama-layout forward | core, ops | [models](../design/modules/models.md) |
| `tokenizer/` | C++ wrapper over the Rust shim, chat template | core | [tokenizer](../design/modules/tokenizer.md) |
| `ops/` | operation registry and fallback chain | core | [ops-registry](../design/modules/ops-registry.md) |
| `backends/cpu/` | CPU device, reference kernels, BLAS GEMM, SIMD dispatch | core, ops | [backend-cpu](../design/modules/backend-cpu.md) |
| `backends/cuda/` | GPU device layer, capability detection, cuBLAS | core, ops | [backend-cuda-hip](../design/modules/backend-cuda-hip.md) |
| `backends/cuda/kernels/` | Own GPU kernels in CUDA C++, compiled for CUDA and HIP | core | [kernels](../design/modules/kernels.md) |
| `backends/hip/` | HIP build of the same GPU sources, hipBLAS | core, ops, backends/cuda sources | [backend-cuda-hip](../design/modules/backend-cuda-hip.md) |
| `kv_cache/` | Paged KV block pool, block tables, prefix hash cache | core | [kv-cache](../design/modules/kv-cache.md) |
| `scheduler/` | Token-budget scheduler, continuous batching, chunked prefill, preemption | core, kv_cache | [scheduler](../design/modules/scheduler.md) |
| `engine/` | Engine loop (one thread), step inputs, model runner | all of the above | [engine-loop](../design/modules/engine-loop.md) |
| `sampler/` | Greedy, temperature, top-k/top-p, Philox RNG | core, ops | [sampler](../design/modules/sampler.md) |
| `server/` | HTTP + SSE, OpenAI endpoints, health, metrics endpoint | engine, observability | [server-api](../design/modules/server-api.md) |
| `observability/` | Metrics, structured logs, profiling markers | core | [observability](../design/modules/observability.md) |
| `testkit/` | `ulie doctor`, `selftest`, `bench`, results JSON | everything | [test-kit](../design/modules/test-kit.md) |

Dependency rule: dependencies only point down this table, except `engine`, `server` and `testkit`,
which sit on top. A module never includes another module's private headers. Vendor headers (CUDA,
HIP, BLAS) appear only under `src/backends/` (D31). The HIP backend compiles the CUDA kernel sources
through one `vendor.h`, as llama.cpp does with its CUDA and HIP backends.

### Subfolders inside a module (#49)

Split a module into subfolders once it holds more than one format or concern, or about 15 files.
Each format or concern gets its own folder (for example `loader/safetensors/`, `loader/integrity/`),
so related code lives together. Small modules stay flat until they grow.

- File names keep their prefix inside a folder (`loader/safetensors/safetensors_parser.h`), so a
  file name alone still says what it is.
- Move files with `git mv` in a commit of their own and fix paths in the next commit, so history and
  blame follow each file.
- Include a module's private headers by their path from the module's include root: from `src/` for
  modules that publish it (`"kv_cache/blocks/block_pool.h"`), from the module folder for the ones
  that publish their own folder (`"safetensors/safetensors_parser.h"` in `loader`, `"blas/..."` in
  `backends/cuda`).

## 3. `tests/`

| Folder | Level | Runs in CI |
|---|---|---|
| `tests/unit/<module>/` | One class or function, no model files; mirrors `src/` | Yes, all OS |
| `tests/kernels/` | Each kernel vs its CPU twin over a shape grid | CPU side yes; GPU side on GPU machines |
| `tests/golden/` | Model output vs locked Hugging Face goldens. **Protected** (D27) | Yes (CPU), GPU machines |
| `tests/integration/` | Server, scheduler with a fake model, end-to-end requests | Yes |
| `tests/fuzz/` | Fuzzers for file parsers and request parsing | Short runs in CI |

Details: [testing.md](testing.md).

## 4. Naming

| Item | Convention | Example |
|---|---|---|
| Folders | lower case, short | `kv_cache/`, `scheduler/` |
| Files | `snake_case.h` / `.cpp` / `.cu` | `block_pool.h` |
| Tests | `<unit>_test.cpp` | `block_pool_test.cpp` |
| Kernels | `<op>.cu` in `backends/cuda/kernels/`; CPU twin `<op>_ref.cpp` in `backends/cpu/kernels/<op>/` | `rms_norm.cu`, `rms_norm_ref.cpp` |
| Namespaces | `ulie::<module>` | `ulie::kv_cache::BlockPool` |
| CMake targets | `ulie::<module>` | `ulie::scheduler` |

No numbered file names (except ADRs and RFCs, which are numbered by design).
