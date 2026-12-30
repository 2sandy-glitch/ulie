# Module: CUDA and HIP backend

**Owner:** Santhosh · **Status:** in progress (T19 device layer) · **Last updated:** 2026-12-02 · **Applies to:** v0.1.0 (December 2026)

Folders: `src/backends/cuda/`, `src/backends/hip/` (vendor headers allowed). Part of
[architecture v2](../README.md).

## Purpose

Run ULIE on NVIDIA and AMD GPUs from one source. The CUDA backend is written first; the same files
build with HIP through `vendor.h`. Nothing assumes one GPU model.

## Responsibilities

| Area | What it does |
|---|---|
| `GpuDevice` | Device memory arenas, one compute stream, a copy stream, events, pinned host buffers |
| Detection | Fill `DeviceCaps` from device properties: arch name, warp size, memory, shared memory, SM/CU count, dtype and matrix-unit support, driver and runtime versions |
| Checks before load | The compiled code includes this arch (or PTX can JIT); driver is new enough; `ULIE_WARP` equals the device warp size; the model fits |
| GEMM | cuBLAS / hipBLAS behind the `Gemm` op (rank 1) |
| KV layout | `kv_layout()` returns the byte strides inside a block for this device (D30) |
| Errors | Sticky errors (illegal address, ECC) are reported by `last_error()`; the process exits non-zero |

## Build targets

| Vendor | Targets |
|---|---|
| NVIDIA | `sm_75, sm_80, sm_86, sm_89, sm_90, sm_100, sm_120` + PTX |
| AMD | `gfx90a, gfx942, gfx1030, gfx1100, gfx1151` |

CI compiles both with `-Werror` and records registers and spills per kernel and arch. No GPU runs
in CI; GPU runs are on Santhosh's machines and the Kaggle T4 (D31, D33).

## Interface sketch

```cpp
class GpuDevice final : public Device {          // one class, two builds (CUDA, HIP)
 public:
  static Result<std::unique_ptr<GpuDevice>> create(int ordinal, const GpuOptions&);
  const DeviceCaps& caps() const override;
  Stream& compute_stream() override;
  KvLayout kv_layout(const KvShape&) const override;
  // alloc, record, copy_async, memory_stats, last_error
};

void register_gpu_ops(OpsRegistry&, const DeviceCaps&);
```

## As built (T19, branch feat/T19-device-layer)

The device side of the backend: discovery, caps, memory, streams, events. No GPU kernels or
cuBLAS yet (T20, T21). One source, `src/backends/cuda/gpu_device.cu`, built as CUDA by
`ulie::backend_cuda` and as HIP by `ulie::backend_hip`; every vendor name goes through `vendor.h`.

| Part | Where | Notes |
|---|---|---|
| Probe | `gpu_device.{h,cu}` | `gpu::device_probe()`: `cudaGetDeviceCount`. `cudaErrorInsufficientDriver` (no driver, or older than the runtime) and `cudaErrorNoDevice`: zero devices plus a one-line note; any other error: `kDeviceError`, which the registry logs once and skips. Never aborts |
| Caps | same + `src/ops/gpu_arch_caps.cpp` | `cudaGetDeviceProperties` (name, major/minor, `gcnArchName` on HIP, warp size, SM/CU count, shared memory per block: the opt-in maximum on CUDA), `cudaMemGetInfo`, `cudaDeviceGetPCIBusId`, `cudaDriverGetVersion` / `cudaRuntimeGetVersion`. Dtype and matrix-unit flags come from the arch tables below, not from the name |
| Code check | same | `cudaFuncGetAttributes` on an empty kernel: fails when the binary has no SASS for the device and no PTX it can JIT. Such a device is reported `unusable` |
| Warp check | `gpu_device_caps` | The reported warp size must equal the size ULIE compiles for the arch (`ULIE_WARP`, D31): 64 on gfx9, 32 elsewhere. A mismatch makes the device `unusable` |
| Memory | `GpuDevice::alloc` | `cudaMalloc` into an RAII `Buffer`; out of memory is `kResourceExhausted`; bytes held are counted for `memory_stats()` |
| Streams, events | `GpuStream`, `GpuEvent` | Non-blocking stream; events without timing; `query()` maps `cudaErrorNotReady` to false |
| Sticky errors | `GpuDevice::check` | `cudaErrorIllegalAddress`, `cudaErrorLaunchFailure`, `cudaErrorECCUncorrectable` are kept and returned by `last_error()`; other errors are cleared |

### Capability tables

Lookup: CUDA takes the last row at or below the device's compute capability; AMD takes the exact
gfx name, else the family prefix with warp size and FP16 only. An arch with no row gets no flags,
so nothing fast is picked for it by mistake. "Target" means it is in ULIE's compiled list (D23).

| CUDA arch | Family | Warp | FP16 | BF16 | INT8 dot | FP8 | Tensor cores | Target |
|---|---|---|---|---|---|---|---|---|
| sm_61 | Pascal | 32 | yes | no | yes (dp4a) | no | no | no |
| sm_70 | Volta | 32 | yes | no | yes | no | yes | no |
| sm_75 | Turing | 32 | yes | no | yes | no | yes (FP16, INT8) | yes |
| sm_80, sm_86 | Ampere | 32 | yes | yes | yes | no | yes | yes |
| sm_89 | Ada | 32 | yes | yes | yes | yes | yes | yes |
| sm_90 | Hopper | 32 | yes | yes | yes | yes | yes | yes |
| sm_100, sm_120 | Blackwell | 32 | yes | yes | yes | yes | yes | yes |

| AMD arch | Family | Wave | FP16 | BF16 | INT8 dot | FP8 | Matrix units | Target |
|---|---|---|---|---|---|---|---|---|
| gfx906 | GCN5 | 64 | yes | no | yes | no | no | no |
| gfx908 | CDNA1 | 64 | yes | yes | yes | no | MFMA | no |
| gfx90a | CDNA2 | 64 | yes | yes | yes | no | MFMA | yes |
| gfx940, gfx941, gfx942 | CDNA3 | 64 | yes | yes | yes | yes (FNUZ) | MFMA | gfx942 |
| gfx950 | CDNA4 | 64 | yes | yes | yes | yes | MFMA | no |
| gfx1030 | RDNA2 | 32 | yes | no | yes | no | no | yes |
| gfx1100, gfx1101, gfx1102 | RDNA3 | 32 | yes | yes | yes | no | WMMA | gfx1100 |
| gfx1150, gfx1151 | RDNA3.5 | 32 | yes | yes | yes | no | WMMA | gfx1151 |
| gfx1200, gfx1201 | RDNA4 | 32 | yes | yes | yes | yes | WMMA | no |
| other gfx9 / gfx10 / gfx11 / gfx12 | family only | 64 / 32 / 32 / 32 | yes | no | no | no | no | no |

Sources (vendor documentation; the rows were written from them on 2026-12-01 and have not been
checked on hardware): NVIDIA CUDA C++ Programming Guide, "Compute Capabilities"; NVIDIA PTX ISA,
"Warp Level Matrix Multiply-Accumulate Instructions" (BF16 `mma` needs sm_80, E4M3/E5M2 needs
sm_89, `dp4a` needs sm_61); LLVM "User Guide for AMDGPU Backend" processor table (wavefront size,
dot instructions); AMD ROCm "Data types and precision support" and the CDNA3, RDNA3 and RDNA4 ISA
guides (MFMA, WMMA, FP8 formats). Tests: `tests/unit/ops/gpu_arch_caps_test.cpp`.

### Checked on the laptop (no GPU, no driver)

- `cuda` preset with nvcc 13.5.37 from NVIDIA's pip wheels (`nvidia-cuda-nvcc`, `-crt`, `nvvm`,
  `-runtime`, `-cccl`), GCC 15 host, `CMAKE_CUDA_ARCHITECTURES=75-real;86-real`: builds with
  `-DULIE_WERROR=ON` and no warnings; 482 tests pass (Qwen3-0.6B tests left out to save time).
  The probe reports zero CUDA devices with the note "no NVIDIA driver found, or it is older than
  the CUDA 13.5 runtime this binary was built with (cudaErrorInsufficientDriver: ...)". Real GPU
  runs: Santhosh's A4000 and 3050, in the testing window.
- HIP: not built here (no ROCm on the laptop). The same file is meant to compile in the CI
  `hip` job; the HIP names in `vendor.h` (`hipDeviceProp_t`, `hipErrorECCNotCorrectable`, ...)
  are unchecked until that job runs.

## As built (T20, branch feat/T20-cuda-hip-base)

| Part | Where | Notes |
|---|---|---|
| Device helpers | `gpu_compat.h` | `shfl_xor`, `ballot` (returns `lane_mask_t`: 64-bit on HIP), `lane_id`, `warp_sum`, `warp_max`, `block_reduce<kIsMax>`; templated on the warp width, default `ULIE_WARP`. `ULIE_MAX_WARP` (64) sizes shared scratch. Block size must be a multiple of the warp. From spike S2 |
| Error classes | `gpu_errors.h` | `classify(cudaError_t)`: ok, not-ready, out-of-memory, no-driver, no-device, no-code-for-device, bad-launch, sticky, other. `to_status` maps them to `kResourceExhausted`, `kUnsupported`, `kInternal` (a ULIE bug) and `kDeviceError`; the message ends with `[class]`. `GpuDevice::check` uses it |
| Lazy driver load | link setup | cudart is static and opens the driver at run time: `readelf -d ulie` lists only libc/libstdc++/libm/libgcc, so a CPU-only machine starts. T21 must keep this for cuBLAS (static link or dlopen) |
| Copies, pinned host, stream wait | `gpu_device.cu`, `ops/device.{h,cpp}` | [RFC-0002](../../rfcs/0002-device-api-copies-pinned-memory.md), accepted (issue #28). `copy_to_device` / `copy_to_host` check the buffer, pointer and range once in `ops::Device`, then `cudaMemcpy` (no stream) or `cudaMemcpyAsync`. `alloc_host` is `cudaMallocHost`, counted in `MemoryStats::pinned`. `Stream::wait` is `cudaStreamWaitEvent`. `kDeviceApiVersion` 2 |

Checked on the RTX A4000 (sm_86, CUDA 13.5, GCC 13, `-DULIE_WERROR=ON`, `86-real`): 747/747
tests, including `GpuCompat.*` (warp sum/max, ballot, int shuffle; block reduce for every warp
multiple up to 1024), `GpuErrors.*` and `GpuDevice.*` (round trips sync and on a stream, pinned
and pageable; a compute stream waiting for a 64 MiB upload on a copy stream; pinned counting). GCC 13 needs `-Wno-error=null-dereference` (a false
report inside libstdc++). HIP: the CI `hip-compile` job was reproduced on the same machine in the
`rocm/dev-ubuntu-24.04:7.2.4` container (AMD clang 22, CMake 4.4.5, Rust 1.100.1,
`-DULIE_WERROR=ON`, gfx90a and gfx1100): the whole tree, including `gpu_device.cu`,
`gpu_compat_test.cu` and the Device API v2 names, compiles and links (55 s). No AMD GPU run.

## As built (T21, branch feat/T21-vendor-gemm)

| Part | Where | Notes |
|---|---|---|
| BLAS loader | `blas/blas_loader.{h,cu}` | [RFC-0003](../../rfcs/0003-load-gpu-blas-at-run-time.md): cuBLAS (`libcublas.so.<runtime major>`, then `libcublas.so`; Windows `cublas64_<major>.dll`) or hipBLAS (`libhipblas.so.3`, `libhipblas.so`) opened once with `dlopen`, each name tried first in `<exe dir>/lib/` and then on the system path. Binds create, destroy, set-stream and SGEMM; no BLAS header or library at build time. `blas_note()` says what loaded or what was tried |
| GEMM | `blas/gpu_gemm.cu`, `gpu_ops.h` | `gemm_vendor` (row-major via swapped column-major SGEMM, one handle per device, default math mode: no TF32) and `gemm_generic` (16x16 shared-memory tiles, FP32, not tuned). Registry: `cublas`/`hipblas` rank 1 only when loaded, `generic` rank 3 always |
| CPU-twin harness | `tests/unit/backend_gpu/twin_harness.h` | Poison NaN (`0x7FC0DEAD`) in every device buffer plus guard zones; reports unwritten outputs, reads of padding (NaN leaks) and writes outside the output. Uses only the Device API, so it serves HIP too |

Checked on the RTX A4000: both GEMMs pass the grid of 1730 cases (m, n, k in {1, 3, 16, 17, 64,
100}, four transposes, padded leading dimensions, two alpha/beta pairs, two larger shapes) against
`gemm_ref` within the doubled length-k rounding bound. With cuBLAS hidden the vendor entry is
absent and the loader note names every path tried; with cuBLAS in `<exe dir>/lib/` it loads from
there. `readelf -d ulie` lists no CUDA, HIP or BLAS library. Full ctest 756/756; HIP compiles
and links for gfx90a and gfx1100 in the ROCm 7.2.4 container.

## As built (T25, branch feat/T25-gpu-forward)

The Llama-family forward on the GPU, built from the T21-T24 ops. The model code is plain C++
in `src/models/gpu/` and calls only `gpu_ops.h` and the Device API, so no CUDA or HIP header
appears outside `src/backends/` (D31).

| Part | Where | Notes |
|---|---|---|
| `GpuLlamaModel` | `models/gpu/gpu_llama_model.{h,cpp}` | `create(host model, device, limits)`: uploads the FP32 weights once (a tied lm_head reuses the embedding) and allocates the paged KV per layer, the workspace and the step inputs. Nothing is allocated per step. `forward_paged(PagedBatch, logits)` matches `LlamaCpuModel::forward_paged`, trace points included |
| Limits | `GpuModelLimits` | max tokens per step, sequences, blocks per sequence, pool blocks and block size. A batch over a limit is refused with `kInvalidArgument`; zero limits are refused at `create` |
| Linear + bias | `linear()` | The bias is copied into every output row with the embedding op (a 1-row table, ids all zero), then GEMM with beta = 1. Same order of operations as `cpu::linear` |
| Attention | `layer_forward()` | Tiles are runs of up to 8 tokens of one sequence. The decode kernel runs when every tile has one token, otherwise the prefill kernel. Qwen3 q/k-norm, Qwen2 qkv bias, Llama 3 rope scaling and sliding windows come from the CPU config |
| GEMM choice | `create` | The vendor GEMM (cuBLAS/hipBLAS, default math mode, no TF32) if a 1x1x1 probe works; else the generic GEMM, with a log line. `gemm_name()` says which. Since T27 the choice goes through the ops registry and `force-impl` ([ops-registry](ops-registry.md)) |
| Errors | device counters | Kernel input checks count into device memory. A non-zero counter after a step gives `kInternal` |
| `device` key | `core/config_keys.cpp`, `apps/ulie/serve_command.cpp` | `auto` (first GPU, else CPU), `cpu`, `cuda:N`, `hip:N`. A wrong backend, a missing device or a non-FP32 checkpoint on the GPU gives a clear error. The model card and `/metrics` show the device |

Checked on the RTX A4000 (cuBLAS):

| Check | Result |
|---|---|
| Twin test against `LlamaCpuModel` (4 families, mixed prefill and decode, shuffled block tables) | logits and every trace point within 5e-5 x max(1, max abs). 9/9 |
| Goldens: model alone and through the engine | ids equal Hugging Face, 0 near-ties: qwen3-0.6b, tiny-qwen3, tiny-qwen2.5, tiny-llama3.2. 8/8 |
| Qwen2.5-3B-Instruct, one-time reference (not a locked golden) | ids equal Hugging Face for 8/8 prompts, alone and through the engine, 0 near-ties. Top-k logit error 5.3e-5 (0.23 x the CPU FP32 limit, information only). 14.9 GB of GPU memory at peak |
| Planted bugs | gate/up swap caught by the goldens. Dropping the q bias is caught only by the twin test, because the tiny-qwen2.5 biases are all zero |

There is no GPU activation tolerance yet (the owner sets it), so logit errors are reported for
information only. FP32 weights only; 16-bit, INT8 and INT4 weights came later (ST8, T39, T47; see [models](models.md)).

## As built (ST8, branch feat/ST8-bf16-weights)

16-bit weights on the GPU (#59). Merged into `dev/dec-2026` on 2026-12-22 (PR #167).

| Part | Where | What |
|---|---|---|
| `GemmEx` binding | `blas/blas_loader.{h,cu}` | `cublasGemmEx` / `hipblasGemmEx` bound as an optional symbol, with the data-type, compute-type and algorithm values from the cuBLAS 13 and hipBLAS 3 headers (16-bit A and B, FP32 C, FP32 compute). A library without it still loads and serves FP32 |
| Shared handle | `blas/gpu_gemm.cu` | The per-device handle cache is now `blas_handle_for()`, so the FP32 and 16-bit GEMMs share one handle per device |
| 16-bit ops | `blas/gpu_gemm_w16.cu`, `kernels/weights16.cu`, `kernels/half_bits.cuh` | `gemm_w16_vendor`, `gemm_w16_generic`, `embedding_w16` ([kernels](kernels.md#as-built-st8-branch-featst8-bf16-weights)) |
| GPU model | `models/gpu/gpu_llama_model.{h,cpp}` | Stores the projections, embedding and LM head in BF16 or FP16 when asked ([models](models.md#as-built-st8-branch-featst8-bf16-weights)) |

The T25 line "FP32 weights only" above no longer holds: the GPU model takes FP32, BF16 or FP16
weights. Checked on the RTX A4000 (CUDA 13.5, `-Werror`): `ulie_backend_gpu_tests` 42/42, 0
skipped; the FP32 paths unchanged.

## As built (ST1, branch feat/ST1-decode-graphs)

Graph capture and replay of queued ops (#60). The model side is on the
[models](models.md#as-built-st1-branch-featst1-decode-graphs) page.

| Part | Where | What |
|---|---|---|
| Current device | `gpu_device.cu`, `use_device()` | Each thread remembers its device, so an op calls `cudaSetDevice` only when the device changes (about 20 us per call under WSL2) |
| `capture_graph` | `gpu_graph.{h,cu}` | Puts a stream in capture mode (thread-local mode, so other threads cannot break it), runs a callback that queues ops and copies, ends the capture and instantiates the graph. On any error the capture is still ended, so the stream works again at once |
| `StepGraph::launch` | same | One `cudaGraphLaunch` for the whole graph; `nodes()` counts kernels, copies and memory nodes |
| Range length on the device | `SplitKvWork::split_len` | A graph freezes by-value kernel arguments. The split-KV range length grows with the context, so the kernel reads it from device memory when this pointer is set |
| HIP names | `vendor.h` | The `hipGraph*` and `hipStream*Capture` twins. Compiled, never run on an AMD card |

**The vendor GEMM is capturable.** cuBLAS documents that its routines can be captured, with
host-pointer coefficients stored in the graph. Test `GpuGraph.VendorGemmReplaysExactly` checks FP32
and 16-bit `GemmEx`: replay equals the eager call bit for bit. For some shapes (seen from batch
size 4 on, FP32 and BF16) cuBLAS adds one memory-allocation and one free node per GEMM for its
workspace, as its documentation says; four GEMMs per layer on Qwen3-0.6B.

## Depends on

[core](core.md), [ops-registry](ops-registry.md), [kernels](kernels.md), CUDA toolkit or ROCm at
build time. Used by the [engine loop](engine-loop.md) through `Device`.

## Build days

| Day | Date | Work |
|---|---|---|
| 10 | 2026-12-09 | `GpuDevice`, detection, arenas, cuBLAS GEMM |
| 11-12 | 2026-12-10 to 2026-12-11 | Kernels wired in; Qwen3-0.6B greedy on the development GPU (Kaggle T4) |
| 13-14 | 2026-12-12 to 2026-12-13 | HIP build green in CI; fallback-chain tests with fake caps |

## Tests

- Golden: GPU greedy matches Hugging Face 100% except recorded near-ties (D27).
- Engine output on GPU equals CPU output for the golden corpus (same near-tie rule).
- Detection: `ulie doctor` output parsed in a test on any machine with a GPU.

## Not in v0.1.0

CUDA/HIP graphs (v0.2, ST1 above), FlashInfer, multi-GPU, Windows HIP, NVML/amd-smi telemetry.

## Decisions

D12, D23, D31, [ADR-0007](../../adr/0007-gpu-backend-order-cuda-first-hip-portable.md) (amended),
[ADR-0005](../../adr/0005-backend-abstraction.md). Spike: [S2](../../spikes/s2-cuda-hip-one-source.md).
How to add a backend: [developer-guide/adding-a-backend.md](../../developer-guide/adding-a-backend.md).
