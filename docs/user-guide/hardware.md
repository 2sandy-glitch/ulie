# Hardware

**Owner:** Santhosh · **Status:** in progress (T19: detection, fallback chain, `ulie doctor`) · **Last updated:** 2026-12-02 · **Applies to:** v0.1.0-v0.6.0 (December 2026)

> **Planned for v0.1.0 to v0.6.0.** ULIE is general: no part of it is tied to one GPU (D23,
> [ADR-0023 and later](../adr/README.md)). What is actually tested lives in the
> [compatibility matrix](../testing/compatibility-matrix.md).

## 1. Build targets

| Backend | Targets compiled into the release build | OS |
|---|---|---|
| CPU x86-64 | Baseline x86-64 plus AVX2 and AVX-512 paths, chosen at run time | Linux, Windows, macOS |
| CPU ARM64 | NEON | Linux, Windows, macOS (Apple silicon) |
| NVIDIA CUDA | sm_75 (Turing), sm_80/86 (Ampere), sm_89 (Ada), sm_90 (Hopper), sm_100/120 (Blackwell), plus PTX | Linux, Windows |
| AMD HIP | gfx90a (CDNA2), gfx942 (CDNA3), gfx1030 (RDNA2), gfx1100 (RDNA3), gfx1151 (RDNA3.5 APU) | Linux (Windows to be checked) |

Not supported: NVIDIA GPUs older than Turing. Intel GPU, Apple Metal and Vulkan are after v1.0.

## 2. Run-time detection

At start ULIE reads each device's capabilities. Nothing is assumed from the GPU name.

| Capability | Why it matters |
|---|---|
| Architecture (sm_XY / gfxNNNN) | Which compiled code runs |
| Memory size and free memory | KV pool size, fit check |
| Warp/wavefront size (32 or 64) | Kernel variant |
| Tensor cores / matrix cores | GEMM and attention path |
| FP16, BF16, FP8, INT8 support | Allowed dtypes |
| Shared memory per block | Tile sizes |
| Driver and runtime version | Compatibility check |
| CPU SIMD level (AVX2, AVX-512, NEON) | CPU kernel variant |

`ulie doctor` prints all of these ([test kit](../developer-guide/test-kit.md)). See section 6.

No GPU driver, a driver older than the CUDA runtime ULIE was built with, or no GPU is not an
error: ULIE logs one line and runs on the CPU.

## 3. Fallback chain

Each operation has an ordered list of implementations. ULIE takes the first one the device supports.

```text
fast device kernel  ->  generic device kernel  ->  CPU reference (only for tests and tiny models)
```

- A missing fast kernel is never a crash. ULIE logs one line per fallback: operation, wanted
  kernel, chosen kernel, reason.
- `ulie doctor` and the results JSON list the chosen kernel for every operation.
- If no device implementation exists for a required operation, ULIE refuses to start on that
  device with a clear message.
- An explicit `--dtype` the device cannot run (for example `bf16` on a Turing GPU, or anything but
  `f32` on the CPU today) fails at load with a message naming the device, what is missing and what
  to use. `--dtype auto` picks the best supported one (BF16, then FP16, then FP32 on a GPU; FP32 on
  the CPU) and logs it. ULIE never changes the dtype silently.
- Forcing kernels, for tests and A/B runs: `ULIE_FORCE_IMPL=gemm:blocked,rms_norm:scalar` (or
  `--force-impl`). A forced kernel the device cannot run falls back to the best one and logs a
  warning. `ULIE_CPU_SIMD=scalar|avx2|avx512|neon` still forces a CPU SIMD level.

## 4. Performance expectations

Speed is reported as a **percentage of each device's measured roofline** (memory bandwidth for
decode, compute for prefill), not as one GPU's tokens per second. Method:
[benchmarking](../developer-guide/benchmarking.md). Targets per release are in
[plan/scope.md](../plan/scope.md). No measured numbers exist yet.

## 5. Development and validation hardware

These are the machines ULIE is built and checked on. They are examples, not targets: ULIE is not
tuned for any of them (D23). Results go into the [compatibility matrix](../testing/compatibility-matrix.md).

| Machine | Hardware | What it validates |
|---|---|---|
| PC-1 | NVIDIA RTX A4000 16 GB (Ampere, sm_86) | Main development GPU. All single-GPU features of v0.1 to v0.6; the Qwen3-14B INT4 proof point; the small MoE proof (v0.5) |
| PC-2 | NVIDIA RTX 3050 6 GB (Ampere, sm_86) | Small memory: fit checks, clear refusals, a 4B-8B INT4 model with a stated context limit. Also the fallback-path checks |
| Laptop | 6-core CPU, ~14 GB RAM, no GPU | CPU backend and all CPU work; exact greedy match vs Hugging Face |
| Kaggle 2x T4 (free) | Two NVIDIA T4 16 GB (Turing, sm_75) | Multi-GPU: layer split and TP=2 (v0.5). The two owned GPUs are in different PCs |

Notes:

- Both owned GPUs are Ampere: BF16 and INT8 are present, FP8 math is not. FP8 KV (v0.3) is
  therefore experimental on these cards.
- There is no AMD card. AMD is compile-only (HIP build in CI), plus an optional short rented run.
- Other targets stay "untested" until someone runs the test kit on them.

## 6. `ulie doctor`

`ulie doctor` loads no model. It prints the ULIE build, OS, RAM, what each backend found, and for
each device: its capabilities, a verdict (`usable`, `usable-with-fallbacks`, `unusable` with the
reason), the dtype it would run, and the kernel each operation would use, with the faster ones it
skipped and why. `ulie doctor --json` prints the same as one JSON object. It honours `--dtype`,
`--cpu-simd` and `--force-impl`.

| Exit code | Meaning |
|---|---|
| 0 | At least one device is usable |
| 2 | Malformed `--force-impl` |
| 3 | No device is usable (for example `--dtype bf16` on a CPU-only machine) |

Verdicts:

| Verdict | When |
|---|---|
| `usable` | Every operation has a kernel for the chosen dtype |
| `usable-with-fallbacks` | Usable, but a forced kernel could not run, or the GPU is not in the tested target list |
| `unusable` | No code in this binary for the GPU, warp size differs from the build, a sticky device error, or the dtype or an operation has no kernel |

Example on the development laptop (Intel Core i5-9500, no GPU; CPU build with OpenBLAS; T19,
2026-12-02; `--log-level warn` hides the info log lines on stderr):

```text
ULIE 0.1.0 (backends built: cpu)
OS       Linux 7.0.0-44-generic x86_64
RAM      15.0 GiB total, 5.2 GiB available

Backends
  cpu   1 device(s)

Device cpu: usable
  name           Intel(R) Core(TM) i5-9500 CPU @ 3.00GHz
  arch           x86-64
  compute units  6
  warp size      1
  memory         15.0 GiB total, 5.2 GiB free
  simd levels    scalar,avx2
  cpu features   avx,avx2,fma,f16c
  fp16 yes, bf16 no, int8 dot no, fp8 no, tensor cores no
  dtype          f32
  kernels
    embedding scalar
    rms_norm  avx2     skipped avx512 (cpu lacks avx512)
    rope      scalar
    silu_mul  avx2     skipped avx512 (cpu lacks avx512)
    add       avx2     skipped avx512 (cpu lacks avx512)
    softmax   avx2     skipped avx512 (cpu lacks avx512)
    gemm      blas
    dot       avx2     skipped avx512 (cpu lacks avx512)
    axpy      avx2     skipped avx512 (cpu lacks avx512)
    argmax    scalar
```

The same laptop with a CUDA build (no NVIDIA driver installed) adds one backend line and keeps
running on the CPU:

```text
ULIE 0.1.0 (backends built: cpu, cuda)
...
Backends
  cpu   1 device(s)
  cuda  0 device(s): no NVIDIA driver found, or it is older than the CUDA 13.5 runtime this binary was built with (cudaErrorInsufficientDriver: CUDA driver version is insufficient for CUDA runtime version)
```

`ulie doctor` is extended by T28 (results file, `selftest`, `bench`).

