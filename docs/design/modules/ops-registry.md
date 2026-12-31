# Module: ops registry

**Owner:** Santhosh · **Status:** in progress (T10, T19) · **Last updated:** 2026-12-02 · **Applies to:** v0.1.0 (December 2026)

Folder: `src/ops/`. Part of [architecture v2](../README.md), section 4.3.

## Purpose

For every maths op, pick the best implementation the device supports, once at model load, and
fall back step by step when a faster one does not fit. This is how ULIE stays general (D23).

## Responsibilities

| Area | What it does |
|---|---|
| Op descriptors | `OpKind` plus an `OpDesc` (dtype, shapes, head dim, block size) |
| Registration | Each backend and kernel file adds `OpImpl` entries at start-up |
| Selection | Walk entries for this device kind by rank; first whose `supports(caps, desc)` is true wins |
| Logging | One line per skipped entry: op, wanted, chosen, reason. A `/metrics` counter per fallback |
| Report | `report()` lists the chosen impl per op for `ulie doctor` |
| Override | `ULIE_FORCE_IMPL=op:name` for tests and A/B runs |

## Fallback chain

| Rank | Kind | Example |
|---|---|---|
| 1 | Fast path | cuBLAS / hipBLAS GEMM; FlashInfer later |
| 2 | Own tuned | tensor-core or wide-SIMD variant |
| 3 | Own generic | plain kernel, runs on every target of the backend |
| ref | CPU twin | scalar reference; used by tests; the floor on CPU |

A supported dtype never fails for lack of a fast kernel: rank 3 exists for every GPU op in
v0.1.0. Selection fails only when no entry exists for the op on that device kind at all, which
is a bug caught by a CI test that checks every op on every backend.

## Interface sketch

```cpp
enum class OpKind { Embedding, RmsNorm, Rope, SiluMul, Add, Gemm,
                    KvWrite, PagedDecodeAttn, PagedPrefillAttn, Sample };

struct OpImpl {
  OpKind op; DeviceKind device; std::string_view name; int rank;
  bool (*supports)(const DeviceCaps&, const OpDesc&);
  void (*launch)(const OpArgs&, Stream&);
};

class OpsRegistry {
 public:
  void add(const OpImpl&);
  Result<const OpImpl*> select(OpKind, const DeviceCaps&, const OpDesc&) const;
  std::vector<Selection> report() const;
};
```

The hot path calls the stored `launch` pointer. It never re-checks caps.

## As built (T10 first part, branch feat/T10-cpu-kernels)

T10 builds the selection walk and its logging; the `OpsRegistry` class with `DeviceCaps`,
`OpDesc` and per-dtype entries comes with T19.

| Part | Files (`src/ops/`) | Notes |
|---|---|---|
| Op names | `op_kind.{h,cpp}` | `OpKind`: `kEmbedding`, `kRmsNorm`, `kRope`, `kSiluMul`, `kAdd`, `kSoftmax`, `kGemm`, `kDot`, `kAxpy`, `kArgmax`; `kAllOpKinds`; `op_kind_name()` |
| SIMD levels | `simd_level.{h,cpp}` | `SimdLevel` (`kScalar`, `kAvx2`, `kAvx512`, `kNeon`), names, `parse_simd_request()` (`""`/`auto` = none), `SimdSet` (scalar always in it) |
| Walk | `impl_select.{h,cpp}` | `select_impl(op, chain, ctx)`: chain best first, last entry must need only scalar (`ULIE_CHECK`). Skips entries the CPU cannot run; with a forced level, also skips other wide levels, so the op runs that level or its scalar twin. A forced level the CPU lacks is ignored (`fell_back`) |
| Logging | same | Debug line per skipped entry (`kernel skipped`: op, variant, reason); one line per choice (`kernel selected`: op, variant, wanted, reason, cpu_features) at info, or warn after a fallback |
| Tests | `tests/unit/ops/` | Fake CPUs: best variant wins, skip reasons, forced levels, unsupported forced level warns, library entry stays first, missing scalar floor aborts |

Example line (laptop, AVX2 CPU, `ULIE_CPU_SIMD=avx512`):

```json
{"ts":"...","level":"warn","module":"ops","msg":"kernel selected","op":"rms_norm","variant":"avx2","wanted":"avx512","reason":"requested avx512 is not supported by this CPU; fell back to the best supported variant","cpu_features":"avx,avx2,fma,f16c"}
```

## As built (T19, branch feat/T19-device-layer)

T19 adds the device layer (layer 1 of [ADR-0005](../../adr/0005-backend-abstraction.md)) and
the registry with caps checks, dtypes and `ULIE_FORCE_IMPL`. Everything here is vendor-neutral
(D31) and tested on CPU with fake devices.

| Part | Files (`src/ops/`) | Notes |
|---|---|---|
| Device interface | `device.{h,cpp}` | `DeviceKind` (`cpu`, `cuda`, `hip`), `DeviceCaps` (vendor, name, arch, family, compute capability, warp size, compute units, memory total/free, shared memory per block, FP16/BF16/INT8-dot/FP8/tensor-core flags, ULIE target, code for device, warp matches build, SIMD set and CPU features, driver/runtime versions, PCI bus id, note), `MemoryStats`, move-only RAII `Buffer`, abstract `Stream`, `Event`, `Device` (`id()`, `caps()`, `alloc`, `alloc_host`, `copy_to_device`, `copy_to_host`, `create_stream`, `create_event`, `memory_stats` with pinned bytes, `last_error`), `Stream::wait`, `kDeviceApiVersion = 2` (RFC-0002) |
| GPU arch tables | `gpu_arch_caps.{h,cpp}` | `cuda_arch_caps(major, minor)`, `hip_arch_caps(gcnArchName)`, `GpuProps` to `DeviceCaps` (`gpu_device_caps`), `format_gpu_version`. Rows and sources: [backend-cuda-hip](backend-cuda-hip.md) |
| Device registry | `device_registry.{h,cpp}` | `DeviceProbe` per backend; `DeviceRegistry::create` runs them in order. No driver or no GPU: zero devices, one `info` line (`backend has no devices`); a probe error: one `warn` line (`backend unavailable; continuing without it`). Never fails; the CPU is always there |
| Registry and walk | `ops_registry.{h,cpp}` | `ImplNeeds` (SIMD level, min compute capability, warp size, shared memory, dtype and tensor-core flags), `OpImpl` (op, device kind, dtype, name, rank 1 fast path / 2 tuned / 3 generic), `missing_caps`, `select_chain`, `OpsRegistry` (`add`, `chain`, `select`). T10's `select_impl` is now an adapter over `select_chain`, so there is one walk |
| Override | same | `parse_force_impl("gemm:blocked,rms_norm:scalar")`; config key `force-impl` / `ULIE_FORCE_IMPL`. Unknown op, empty name, missing `:` or a repeated op: `kInvalidArgument` (exit 2). A forced impl the device cannot run, or a name the op does not have on that device: best entry, `fell_back`, `warn`. Wins over `ULIE_CPU_SIMD` for its op |
| Dtype at load | same | `resolve_dtype(registry, caps, id, requested, ops, logger)`: explicit dtype the hardware lacks (BF16 on sm_75) or that some op has no runnable entry for: `kUnsupported` naming the device, the gap and what to use. `auto`: GPU bf16, f16, f32; CPU f32; logged as `dtype selected` |

Log line for every choice (one per op and device; `warn` after a forced fallback):

```json
{"level":"info","module":"ops","msg":"kernel selected","op":"gemm","device":"cuda:0","dtype":"f16","variant":"big_tile","wanted":"auto","reason":"best variant this device supports","skipped":"library: needs compute capability 8.0, device has 7.5; mma_bf16: device lacks bf16","arch":"sm_75"}
```

(That line is from the fake sm_75 device in `tests/unit/ops/ops_registry_test.cpp`; no GPU kernels
are registered yet.) CPU lines carry `cpu_features` instead of `arch`.

Deviations from the sketch above:

- `OpImpl` has no `supports` or `launch` function pointer. Needs are data (`ImplNeeds`), checked by
  one function, so `ulie doctor` and the error messages can say what is missing. The backend keeps
  its own function table and maps the chosen name to it (`select_cpu_kernels`).
- An unsupported forced impl falls back with a warning instead of failing (owner direction for
  T19, same as `ULIE_CPU_SIMD`); a malformed `ULIE_FORCE_IMPL` is still an error.
- `report()` is `ulie doctor` itself (`apps/ulie/doctor_command.cpp`), which calls `select` per op
  per device.
- No `/metrics` fallback counter yet (T18).
- Tests: `tests/unit/ops/{gpu_arch_caps,ops_registry,device_registry}_test.cpp`,
  `tests/unit/backend_cpu/cpu_device_test.cpp`, `tests/unit/app/doctor_test.cpp`, smoke tests
  `doctor_*`, and `tests/unit/backend_gpu/gpu_probe_test.cpp` in CUDA/HIP builds.

## As built (T27, branch feat/T27-gpu-fallback)

The GPU model now picks its kernels through the registry, like the CPU, and the fallbacks are
tested on a real GPU.

| Part | Where | Notes |
|---|---|---|
| GPU selection | `GpuLlamaModel::create` | `register_gpu_ops`, then `select` for embedding, RMSNorm, RoPE, SiLU-mul, add and GEMM with `force-impl`. One "kernel selected" line per op; `warn` when a forced kernel does not exist. `gemm_name()` is the chosen entry ("cublas", "hipblas", "generic") |
| Vendor GEMM check | same | The vendor entry exists only when the library loaded. A 1x1x1 product then checks it runs; if not (`kUnsupported`), the generic GEMM runs with a `warn` line |
| Attention switch | `GpuKernelOptions::decode_kernel` | `false` runs the tiled prefill kernel for decode steps too. Logged as "attention selected". A model option, not `force-impl`: attention is not an `OpKind` yet (that needs an RFC, D35) |
| Serve | `apps/ulie/serve_command.cpp` | `--force-impl` reaches the GPU model, so `--device cuda:0 --force-impl gemm:generic` runs without cuBLAS |

Checked on the RTX A4000 (`tests/integration/models/gpu_golden_forward_test.cpp`,
`GpuFallbackGolden`): with the vendor GEMM off, the decode kernel off, both off, and an unknown
forced GEMM, the greedy ids equal the Hugging Face goldens for qwen3-0.6b, tiny-qwen3,
tiny-qwen2.5 and tiny-llama3.2, alone and through the engine, with 0 near-ties (32/32), and the
choice is in the log. The GPU twin test runs each family with the generic kernels too (17/17).
Top-k logit error on qwen3-0.6b, against the CPU FP32 limit (information only):

| Kernels | Error |
|---|---|
| cuBLAS + decode kernel | 0.12x |
| decode kernel off | 0.14x |
| generic GEMM | 0.25x |
| generic GEMM + decode kernel off | 0.37x |

Planted bug: ignoring `force-impl` in the GPU model fails all 8 generic twin cases and the 6
forced-GEMM golden cases checked (tiny-qwen3). Not caught: ignoring the attention switch, because
both kernels are correct and the log reports the setting, not the kernel that ran.

Not done: the RTX 3050 half of the done-check (Santhosh's PC-2, testing days 2026-12-20..24).
On a GPU serve the CPU kernels are still chosen once while the host model loads, so a forced
name the CPU lacks (the CPU's GEMMs are `blas` and `blocked`) also logs a CPU `warn`.

## As built (ST8, branch feat/ST8-bf16-weights)

The GPU registry gains 16-bit weight entries (#59). The `dtype` of an entry is now the weight
format; activations stay FP32.

| Op | dtype | Entries (rank) | Needs |
|---|---|---|---|
| GEMM | `bf16` | `cublas`/`hipblas` (1), only when the loaded library has `GemmEx`; `generic` (3) always | vendor: BF16 maths on the device |
| GEMM | `f16` | same | vendor: FP16 maths on the device |
| Embedding | `bf16`, `f16` | `generic` (3) | nothing: the kernel only widens bits |

`GpuLlamaModel` selects the 16-bit chain for its weight type with `force-impl`, then probes the
vendor entry once with a 1x1x1 product, as for FP32; if it fails, the generic kernel runs with a
`warn` line. A BLAS library without `GemmEx` still loads and serves FP32. The FP32 entries are
unchanged. Weight-type choice: [models](models.md#as-built-st8-branch-featst8-bf16-weights).

## As built (T47, branch feat/T47-int4-direct)

GEMM has two entries for `I4` weights, `q4_direct` and `q4_widen`. `choose_q4` (`src/ops/q4_pick.h`) takes
`q4_direct` up to 32 rows and `q4_widen` above. The 32 is the INT8 value, not a measurement. Forcing
`gemm:q4_direct` or `gemm:q4_widen` uses that kernel for every row count.

## As built (T48, branch feat/T48-int4-prefill)

A new entry for `I4` weights serves the steps with more than 32 rows on NVIDIA GPUs from Ampere on.

| Entry | Rank | Needs |
|---|---|---|
| `q4_tensor_core` | 2 | Compute capability 8.0, BF16 maths, tensor cores |
| `q4_widen` | 3 | Nothing |
| `q4_direct` | 3 | Nothing. Up to 32 rows, chosen by `choose_q4` |
| `q4_widen_bf16` | 3 | As `q4_tensor_core`. Only above an upper switch point, which is off, or by name |

A GPU without one of the needs gets `q4_widen`, and the "kernel selected" line has the reason, for example
`"variant":"q4_widen","skipped":"q4_tensor_core: needs compute capability 8.0, device has 7.5"`. The order is the
one of RFC-0008. It is not measured yet that `q4_tensor_core` is the faster one: `ulie bench` has the scenario
`kernel.gemm_q4` for that. Forcing `gemm:q4_tensor_core` uses it for every row count. `Q4SwitchPoints` holds the
points at 32 rows and above; a change of kernel at either can change the last bits of a row.

## Depends on

[core](core.md), the `DeviceCaps` type from the device layer. No vendor headers.
Used by [models](models.md), [kernels](kernels.md), [backend-cpu](backend-cpu.md),
[backend-cuda-hip](backend-cuda-hip.md).

## Build days

| Day | Date | Work |
|---|---|---|
| 2-3 | 2026-12-01 to 2026-12-02 | Registry, selection, logging, CPU entries |
| 10-14 | 2026-12-09 to 2026-12-13 | GPU entries added with the CUDA/HIP backend |

## Tests

- Fake devices with limited caps (no BF16, warp 64, small shared memory): the expected entry wins
  and each skip is logged.
- Every `OpKind` has an entry for every built backend (CI check).
- `ULIE_FORCE_IMPL` forces an entry; forcing an unsupported one falls back with a warning (T19).

## Decisions

D10, D23, [ADR-0004](../../adr/0004-kernel-strategy-split-hybrid.md),
[ADR-0005](../../adr/0005-backend-abstraction.md), [ADR-0023](../../adr/0023-generality-first.md).
