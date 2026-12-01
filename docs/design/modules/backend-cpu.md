# Module: CPU backend

**Owner:** Santhosh · **Status:** in progress (T10) · **Last updated:** 2026-12-01 · **Applies to:** v0.1.0 (December 2026)

Folder: `src/backends/cpu/` (vendor headers allowed). Part of [architecture v2](../README.md).

## Purpose

Run every op on any x86-64 or arm64 CPU, on Linux, Windows and macOS. It is the reference for
correctness and a real serving path for small models.

## Responsibilities

| Area | What it does |
|---|---|
| `CpuDevice` | Host memory buffers, a stream that runs work in order, events that are already done |
| Detection | CPUID (x86), HWCAP (Linux arm64), `sysctl` (macOS): SIMD level, cores, cache sizes |
| SIMD dispatch | One binary; scalar, AVX2 and AVX-512 builds of the hot kernels on x86, NEON on arm64; chosen at start-up from caps |
| GEMM | BLAS (OpenBLAS or the platform BLAS, e.g. Accelerate on macOS) behind the `Gemm` op; a plain C++ GEMM as the CPU twin |
| Threads | A small worker pool for ops; size from `--threads` or cores |
| Reference role | The scalar kernels are the CPU twins for every GPU kernel test |

## Interface sketch

```cpp
class CpuDevice final : public Device {
 public:
  static Result<std::unique_ptr<CpuDevice>> create(const CpuOptions&);
  const DeviceCaps& caps() const override;   // kind=Cpu, warp_size=1, simd=...
  // alloc, compute_stream, record, copy_async, kv_layout, memory_stats, last_error
};

void register_cpu_ops(OpsRegistry&, const DeviceCaps&);  // adds entries per SIMD level
```

## Fallback on CPU

AVX-512 entry if caps allow, else AVX2, else scalar. NEON on arm64, else scalar. Each step down
is logged by the [ops registry](ops-registry.md).

## As built (T10, branch feat/T10-cpu-kernels)

| Part | Files (`src/backends/cpu/`) | Notes |
|---|---|---|
| Detection | `cpu_features.{h,cpp}` | `detect_cpu_features()`: CPUID leaves 1 and 7 plus XGETBV (XCR0) on x86 with GCC, Clang or MSVC; macOS x86 reads AVX-512 from `sysctl hw.optional.avx512f` (the OS enables that state lazily); arm64 reports NEON (base ISA). A flag is true only when the CPU has it and the OS saves its registers. `simd_set()`: `avx2` level = AVX + AVX2 + FMA, `avx512` = that + AVX-512F |
| Build switch | `simd_target.h` | One binary per architecture: the build targets the base ISA; each x86 SIMD function carries `__attribute__((target("avx,avx2,fma")))` or `("avx,avx2,fma,avx512f")` (GCC, Clang). NEON needs no attribute. MSVC: no x86 SIMD kernels yet, scalar runs (TODO: per-ISA translation units with `/arch:AVX2`, `/arch:AVX512`) |
| Scalar references | `<op>_ref.cpp`, `cpu_kernels.h` | `embedding_ref`, `rms_norm_ref`, `rope_ref`, `rope_inv_freq` (default and Llama 3 scaling), `silu_mul_ref`, `add_ref`, `softmax_ref` (valid length + optional additive mask), `dot_ref`, `axpy_ref`, `argmax_ref`, `gemm_ref`, `convert_bf16_to_f32`, `convert_f16_to_f32`. Plain loops; reductions in double. FP32 buffers only |
| SIMD variants | `<op>_avx2.cpp`, `<op>_avx512.cpp`, `<op>_neon.cpp`; helpers `simd_math_{avx2,avx512,neon}.h`, `simd_exp_constants.h` | RMSNorm, SiLU-mul, add, softmax, dot, axpy. Tails: masked loads/stores on AVX2 (`vmaskmov`) and AVX-512 (`k` masks); a padded 4-lane buffer or scalar loop on NEON. Vector exp: Cephes `expf` method (polynomial + 2^n), as in avx_mathfun by J. Pommier (zlib licence); constants from Cephes (S. Moshier). Measured on the laptop: largest relative error 8.2e-8 vs a double exp on [-87, 88] |
| GEMM | `gemm_blas.cpp`, `gemm_blocked.cpp`, `gemm_ref.cpp`, `gemm_check.h` | Row-major `GemmArgs` (transposes, leading dimensions, alpha, beta; beta 0 never reads C). `cblas_sgemm` when CMake found a BLAS that links it (`ULIE_USE_BLAS`, [building §4.1](../../developer-guide/building.md)); else `gemm_blocked`: 64 x 256 x 512 cache blocks with packed panels, plain C++ inner loop (Goto and van de Geijn, 2008, without a micro-kernel) |
| Dispatch table | `cpu_kernels.{h,cpp}` | `select_cpu_kernels(features, simd_request, logger)` fills `CpuKernels` (one function pointer per op plus the chosen variant name) by walking each op's chain with `ops::select_impl`. `cpu_kernels()` builds the process table once from `detect_cpu_features()` and `ULIE_CPU_SIMD`. Logs one `cpu features` line (arch, features, levels, compiled levels, BLAS) and one `kernel selected` line per op |
| Attention | `attention.cpp` | `attention_causal()`: dense causal GQA for one sequence (q `[n_q, H, d]`, k/v `[n_kv, H_kv, d]`, past = `n_kv - n_q`), per head: GEMM with strided rows and `trans_b` for `QK^T`, per-row softmax with the causal visible length, GEMM for `PV`. Reference for T14 paged attention |
| Tests | `tests/unit/backend_cpu/` | Every SIMD variant vs its scalar twin on sizes 1, 3, 7, 8, 15, 16, 17, 63, 64, 65, 1000, 4096 with seeded data (tolerances in `simd_variants_test.cpp`); known values (RMSNorm, RoPE unit vectors = cos/sin, HF rotate_half formula, Llama 3 inv_freq table, softmax, SiLU, BF16/FP16); blocked and BLAS GEMM vs a double triple loop for all transposes, padded strides, alpha/beta, block edges; attention vs a naive per-head loop (4 heads over 2 KV heads, prefill and decode); dispatch with fake CPUs, `ULIE_CPU_SIMD` per level (levels this CPU or build cannot run are `GTEST_SKIP`ped after checking the fallback) |

Deviations from the sketch above:

- `CpuDevice` and `DeviceCaps` arrived with the device layer (T19): `cpu_device.{h,cpp}` (caps from
  `CpuFeatures`, RAM from `/proc/meminfo`, `GlobalMemoryStatusEx` or `sysctl`, logical threads,
  64-byte aligned host buffers, a stream that runs at once, events already done) and
  `register_cpu_ops()`, which adds the same chains `select_cpu_kernels()` walks to the ops registry. The kernels take raw
  `float*` plus sizes, not `TensorView`, so the hot path has no checks per call; shape checks
  belong at model load (T11).
- The forcing switch is `ULIE_CPU_SIMD=auto|scalar|avx2|avx512|neon` (also the `cpu-simd` config
  key). Since T19 `ULIE_FORCE_IMPL=op:impl` (`force-impl`) also works here and wins over
  `ULIE_CPU_SIMD` for its op; CPU impl names are `avx512`, `avx2`, `neon`, `scalar`, `blas`, `blocked`.
- GEMM is one op with two variants (`blas`, `blocked`), both tagged "scalar" for the SIMD walk:
  BLAS picks its own kernels at run time, so forcing a SIMD level does not switch BLAS off.
- ThreadSanitizer builds never link BLAS (false races inside OpenBLAS threads, seen with
  OpenBLAS 0.3.32). ASan builds do.
- No worker pool yet: every kernel runs on the calling thread. OpenBLAS uses its own threads.
- Verified on the laptop: scalar and AVX2 variants, BLAS (OpenBLAS 0.3.32) and blocked GEMM.
  AVX-512 and NEON compile (NEON checked with `clang --target=aarch64-linux-gnu -fsyntax-only`)
  but have not run on hardware yet; their tests skip on this laptop.

### Changed by T11 (2026-12-01)

The forward-pass goldens showed two numeric differences; both were fixed here, not by loosening a
tolerance.

| Kernel | Before | After | Why |
|---|---|---|---|
| `rope_inv_freq` | Double, rounded once | Float32 in Hugging Face's order (float exponent, power rounded to float, float `1/x`; Llama 3 scaling in float) | transformers computes `inv_freq` as float32 tensors; the double values differed in the last bit for 24 of Qwen3-0.6B's 64 frequencies. Now bit-exact except one value where torch's vector `pow` is itself 1 ulp off (test `RopeInvFreq.BitExactWithHuggingFaceFloat32`) |
| `gemm_blocked` | Float running sum, alpha folded into A | Double accumulator per 64 x 512 block of C, C rounded once (`beta * C + alpha * sum`); loop order jc, ic, pc | A float sum over k = 3072 (no FMA in the base ISA) put Qwen3-0.6B's layer outputs 2.5x over the proposed tolerance (emoji prompt, last layer); with double sums the worst is 0.51 of the limit and all goldens pass. B panels are now packed once per 64-row block of A (slower for large m; it is the no-BLAS fallback) |

## Depends on

[core](core.md), [ops-registry](ops-registry.md), [kernels](kernels.md) (CPU kernels), a BLAS
library. Used by everything that runs a model on CPU and by all kernel tests.

## Build days

| Day | Date | Work |
|---|---|---|
| 2-3 | 2026-12-01 to 2026-12-02 | `CpuDevice`, detection, scalar reference ops, BLAS GEMM |
| 4-5 | 2026-12-03 to 2026-12-04 | Qwen3-0.6B greedy exactly matches Hugging Face; AVX2/NEON variants of the hot ops |

## Tests

- Each SIMD variant equals the scalar twin within tolerance on a shape grid.
- Forced scalar (`ULIE_FORCE_IMPL`) still passes the golden test.
- CI runs on Linux, Windows, macOS, x64 and arm64.

## Not in v0.1.0

AMX, SME, KleidiAI, oneDNN, NUMA pinning, CPU KV offload tier.

## Decisions

D13, D23, [ADR-0008](../../adr/0008-platform-support-tiers.md), ADR-0008 amendment (2026-11-30).
