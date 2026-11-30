# 6. Backends and compatibility

**Status:** 🟢 v1.0 draft, 2026-11-24, accepted pending owner review · **Built from:**
[hardware-and-accelerators](../research/domains/hardware-and-accelerators.md),
[deployment-and-environments](../research/domains/deployment-and-environments.md),
[quantization-and-optimization](../research/domains/quantization-and-optimization.md),
[llama-cpp](../research/engines/llama-cpp.md), [onnx-runtime](../research/engines/onnx-runtime.md),
[recommended-stack](../research/recommended-stack.md) sections 6-8,
[feasibility](../research/feasibility.md); decisions [D10, D12, D13](../decisions.md);
[ADR-0004](../adr/0004-kernel-strategy-split-hybrid.md),
[ADR-0005](../adr/0005-backend-abstraction.md),
[ADR-0007](../adr/0007-gpu-backend-order-cuda-first-hip-portable.md),
[ADR-0008](../adr/0008-platform-support-tiers.md); [architecture](../design-history/architecture.md) 4.6, 4.7, 9;
[nfr](../nfr.md) sections 3, 5, 6.

> **Amendment 2026-11-30 (Santhosh; D23-D35).** This PRD is now a detailed requirements reference under the doc freeze ([D25](../decisions.md)). Where it disagrees with the December plan, the plan wins: v0.1.0 scope and dates are in [plan/scope.md](../plan/scope.md) and [plan/timeline.md](../plan/timeline.md) ([D26](../decisions.md)); M1-M5 are now the long-term [roadmap](../plan/roadmap.md). Tiers become validation status (validated by owner / built only / untested) in the [compatibility matrix](../testing/compatibility-matrix.md) ([D33](../decisions.md), [ADR-0024](../adr/0024-portable-test-kit-and-compatibility-matrix.md)). Build targets now include Radeon gfx1030, gfx1100 and gfx1151 next to gfx90a and gfx942, and NVIDIA sm_75 to sm_120 plus PTX. Features are detected at run time, with a logged fallback chain ([D23](../decisions.md), [ADR-0023](../adr/0023-generality-first.md)). The T4 is a development GPU only.

This section owns the **BC-** IDs. It says which hardware ULIE runs on, how well each platform is
supported, how the engine finds out what a machine can do, and what happens when a machine cannot
do what was asked. The pre-research v0.1 text of this section is discarded.

## Plain-English summary
- **One engine, many adapters.** Each kind of hardware (CPU, NVIDIA, AMD) is a *backend* behind
  one small interface in two layers: a `Device` layer (memory, streams, events) and an *ops
  registry* (which kernel runs each operation) ([ADR-0005](../adr/0005-backend-abstraction.md)).
- **Tiers keep the claims honest.** Tier 1 is Linux x86-64 CPU and Linux + NVIDIA sm_75 (T4) or
  newer. Tier 2 is other CPUs and OSes, Windows + CUDA (build only) and AMD MI300X (once a
  milestone run passes). Intel GPU, Apple Metal, Vulkan and NPUs are designed for, not built
  ([D13](../decisions.md), [ADR-0008](../adr/0008-platform-support-tiers.md)).
- **Read the label before plugging in.** At start-up ULIE detects the CPU, GPUs, drivers and
  capability flags, and checks them *before* loading the model. `ulie info` prints the same report.
- **No silent fallback.** Device, backend and precision never change unless the user asked. A BF16
  model on a T4 refuses to start until the user says `--dtype fp16`. ONNX Runtime falls back to CPU
  silently by default; we deliberately do not ([onnx-runtime](../research/engines/onnx-runtime.md)).
- **Honest limit:** v1 *validates* only CPU, NVIDIA and (at milestones) AMD MI300X. Everything else
  in the brief's hardware list is a seam in the code, not a working backend
  ([recommended-stack](../research/recommended-stack.md), "How the six goals are met").

## Who owns what
Several rules about backends are already stated elsewhere. They are **referenced here, never
redefined**.

| Topic | Owner ID | Where |
|---|---|---|
| Vendor headers only in `src/backends/` and `src/kernels/` | AR-01 | [section 5](architecture.md) |
| Every op has a CPU reference; GPU kernels tested against it | AR-03 | [section 5](architecture.md) |
| Op selection fixed at load; missing op fails at load | AR-04, NFR-R16 | [section 5](architecture.md), [nfr](../nfr.md) 5 |
| No silent change of device or precision (the principle) | AR-05, NFR-R14 | [section 5](architecture.md), [nfr](../nfr.md) 5 |
| Shared kernels HIP-portable (no inline PTX, no literal warp 32) | AR-07 | [section 5](architecture.md) |
| A new backend touches only `src/backends/`, `src/kernels/` and build files | AR-14 | [section 5](architecture.md) |
| Refuse unsupported setup with found / needed / fix diagnostic | NFR-R13 (failure F-12) | [nfr](../nfr.md) 5 |
| Effective backend, device, dtypes in log, `/v1/models` and metrics | NFR-R15, NFR-LG17, NFR-LG18, `ulie_engine_info` | [nfr](../nfr.md) 3, 4, 5 |
| `Backend::memory_stats()` feeds memory metrics | NFR-M08 | [nfr](../nfr.md) 4 |
| Sticky GPU error table; never move a running model to CPU | NFR-R04, NFR-R06 | [nfr](../nfr.md) 5 |
| Platform tiers as testable requirements | NFR-SC26 to NFR-SC32 | [nfr](../nfr.md) 6 |
| Toolchain pins, CUDA 12/13 dual build, re-checks | NFR-SC33 to NFR-SC35 | [nfr](../nfr.md) 6 |
| One model on one device per process | NFR-SC01, NFR-SC02 | [nfr](../nfr.md) 6 |
| Kernel choice per op (split hybrid) | FR-G (kernels) | [functional requirements](functional-requirements.md) |

What this section adds: the backend interface contract, capability detection, `ulie info`, device
and dtype selection, the exact fallback cases, the precision and feature matrix per hardware, the
support-matrix document, and the path for adding backends later.

## 6.1 Support tiers
From [D13](../decisions.md) and [ADR-0008](../adr/0008-platform-support-tiers.md). The testable
form of each row is the NFR-SC ID shown.

| Tier | Platforms | What it means | Where it is proven | NFR ID |
|---|---|---|---|---|
| **Tier 1** | Linux x86-64 CPU (AVX2 baseline, AVX-512 variant) | Built and tested on every push; benchmarks published | GitHub Actions Linux x64; owner's laptop | NFR-SC26 |
| **Tier 1** | Linux + NVIDIA sm_75 (T4) to sm_90, plus PTX | Tested at each milestone and release; benchmarks published | Kaggle T4 (free); rented RTX 3090/4090/L4 | NFR-SC27 |
| **Tier 2** | Linux arm64, Windows x64 (MSVC), macOS arm64: CPU only | Built and tested in CI; no performance claims | Free GitHub runners | NFR-SC28 |
| **Tier 2** | Windows + CUDA | Built in CI, not GPU-tested | GitHub runner, compile job | NFR-SC29 |
| **Tier 2** | Linux + AMD ROCm, MI300X (gfx942) | Compile-only CI from M2; Tier 2 only after the MI300X run passes | ROCm container job; rented MI300X ($2.39/h) at M5 | NFR-SC30 |
| Designed for, not built | Intel GPU (SYCL), Apple Metal, Vulkan, NPUs | Interface allows them; no code in v1 | n/a | BC-28 |
| Not in v1 | OpenVINO, QNN, TensorRT as backends | Possible whole-model delegate after v1 | n/a | BC-27 |
| Not tiered | AMD RDNA (wave32) consumer GPUs | Code reads warp size from caps; untested, not claimed | n/a | NFR-SC32 |
| Never | Pre-Turing NVIDIA (Maxwell, Pascal, Volta; includes Kaggle P100) | CUDA 13 cannot target them | n/a | BC-30 |

"Tested" means the full test suite passes on that platform. Performance claims are made only for
Tier 1 ([nfr](../nfr.md) 6).

## 6.2 Compatibility matrix (v1.0 target)
Versions are from the research, checked 2026-11-24. They move fast and are re-checked before each
milestone closes (NFR-SC35).

| OS | CPU | Accelerator | Tier | Toolchain | Minimum runtime on the user's machine | First milestone | Source |
|---|---|---|---|---|---|---|---|
| Linux (Ubuntu 22.04 / 24.04 / 26.04) | x86-64 with AVX2 | none | 1 | GCC or Clang, C++20 (exact versions pinned at M1) | none | M1 | [deployment F1, F6](../research/domains/deployment-and-environments.md) |
| Linux | x86-64 | NVIDIA Turing sm_75 to Hopper sm_90 | 1 | CUDA 13.x (primary); CUDA 12.x second package if Kaggle's driver is below 580 | Driver ≥ 580 (CUDA 13 build) or ≥ 525 (CUDA 12 build) | M2 | [deployment F1](../research/domains/deployment-and-environments.md), [ADR-0007](../adr/0007-gpu-backend-order-cuda-first-hip-portable.md) |
| Linux | arm64 (NEON) | none | 2 | GCC or Clang | none | M1 | [deployment F3, F6](../research/domains/deployment-and-environments.md) |
| Windows 11 | x86-64 | none | 2 | MSVC, latest Visual Studio (no MinGW) | none | M1 | [deployment F4](../research/domains/deployment-and-environments.md), [api-and-serving](../research/domains/api-and-serving.md) |
| macOS | arm64 | none (Metal not built) | 2 | Apple Clang | none | M1 | [ADR-0008](../adr/0008-platform-support-tiers.md) |
| Windows 11 | x86-64 | NVIDIA sm_75+ | 2 (build only) | MSVC + CUDA 13.x | Driver ≥ 580 | M5 | [deployment F4](../research/domains/deployment-and-environments.md) |
| Linux | x86-64 | AMD MI300X (CDNA3, gfx942) | 2 after the M5 run | ROCm 10.x (10.2.0), hipcc, hipBLAS(Lt) | `amdgpu` kernel driver | M2 (compile), M5 (run) | [deployment F2](../research/domains/deployment-and-environments.md), [hardware F7](../research/domains/hardware-and-accelerators.md) |
| WSL2 | x86-64 | NVIDIA | Not tiered | Same as Linux CUDA | Windows driver only | n/a | [deployment F4](../research/domains/deployment-and-environments.md) |
| any | any | Intel GPU, Apple GPU, Vulkan, NPUs | Designed for | n/a | n/a | after v1.0 | [ADR-0008](../adr/0008-platform-support-tiers.md) |

Notes:
- **WSL2** has limited pinned memory and partial NVML. It may work like Linux + NVIDIA, but it is
  not tiered and never used for benchmarks ([deployment F4](../research/domains/deployment-and-environments.md); NFR-SC out-of-scope list).
- **The T4 has a limited life.** GCP stops supporting it on 2027-08-01; the L4 (sm_89) is already
  in the test set. A future CUDA major may drop Turing (unverified)
  ([deployment F1](../research/domains/deployment-and-environments.md)).
- **Kaggle's driver version is unverified.** The phase 0b driver check records `nvidia-smi`
  first; that result decides whether the CUDA 12 package is needed (NFR-SC34).
- **Compiling ROCm without an AMD GPU** is believed to work but is unverified
  ([hardware-and-accelerators](../research/domains/hardware-and-accelerators.md), Impact on the PRD).

### The brief's test matrix, mapped

The [brief](../research/brief.md) §7 lists ten test dimensions as targets, not promises. This
table says what v1.0 tests for each. Rows marked untested are listed as untested in the support
matrix (BC-25), never as supported.

| Dimension | Brief asks for | v1.0 tests | Not tested in v1.0 | Owner |
|---|---|---|---|---|
| OS | Ubuntu, Debian, Windows, macOS | Ubuntu (Tier 1); Windows 11 and macOS arm64 CPU in CI (Tier 2) | Debian (expected to work like Ubuntu; untested) | Table above, NFR-SC26 to NFR-SC29 |
| CPU | Intel, AMD, ARM | x86-64 AVX2 (GitHub runners, laptop), arm64 (CI runner) | AVX-512 speed only where a runner has it | BC-18, BC-19, NFR-SC31 |
| GPU | NVIDIA, AMD, Intel, Apple | NVIDIA T4, L4, RTX 3090/4090; AMD MI300X once at M5 | Intel and Apple GPUs (designed for, NG-08); consumer AMD | BC-21 to BC-23 |
| Memory | 8, 16, 32, 64 GB | 14 GB laptop; 16 GB T4; 24 GB L4 and RTX 3090/4090; 192 GB MI300X | 8 GB hosts (NG-28); 32 and 64 GB hosts not planned | NFR-SC09 |
| Model sizes | 0.5B, 1.5B, 3B, 7B, 14B | 0.1B to 1.5B in CI and on the T4; 7B (Mistral, OLMoE) on rented GPUs at M4 | 3B (Qwen2.5-3B is research-licensed); 14B (out of budget) | [section 7.11](model-support.md) |
| Precision | FP32, FP16, BF16, INT8, INT4 | All five: FP32 on CPU, FP16 on T4, BF16 on L4, int8 KV, INT4 weights | FP8 compute (Later) | 6.3 below, [section 7.9](model-support.md) |
| Formats | Safetensors, GGUF | Both | ONNX, MLX (NG-11) | FR-M31, FR-M36 |
| Deployment | Native, Docker, Kubernetes | Archive and source build; CPU and CUDA images; Kubernetes example on kind (Should, M5) | Helm, operator (NG-21) | [section 15](deployment.md) |
| Workloads | Single request, concurrent, long context | All three, in the stress suite and benchmark protocol | Context beyond the model's trained length | TB-19, [benchmarking.md](../design-history/benchmarking.md) |
| Reliability | OOM, timeout, crash, disconnect | All four, by fault injection | None | NFR-R38, NFR-R39 |

## 6.3 Precision and features by hardware
What each device can run in v1. "Refuse" means start-up fails with a diagnostic (NFR-R13) unless
the user passes the flag named in 6.6. Hardware facts are from
[quantization-and-optimization](../research/domains/quantization-and-optimization.md) section 2,
checked 2026-11-24.

| Feature | x86 / ARM CPU | T4 (Turing, sm_75) | Ampere sm_80/86 (RTX 3090, A100) | Ada sm_89 (L4, RTX 4090) | Hopper sm_90 | MI300X (gfx942) |
|---|---|---|---|---|---|---|
| FP32 compute | ✅ CPU reference | not a target | not a target | not a target | not a target | not a target |
| FP16 weights + compute | ✅ weights (REF-C variant) | ✅ main path | ✅ | ✅ | ✅ built, rarely run | ✅ |
| BF16 weights + compute | widened to FP32 (lossless, logged) | **Refuse** (no BF16 compute); `--dtype fp16` to run | ✅ | ✅ | ✅ | ✅ |
| int8 KV cache | ✅ own kernel | ✅ | ✅ | ✅ | ✅ | ✅ via HIP (M5) |
| FP8 KV cache (E4M3) | **Refuse** | **Refuse**; use int8 KV | **Refuse**; use int8 KV | ✅ (Should, M4) | ✅ | Not in v1 (MI300 uses FP8 FNUZ, not OCP) |
| INT4 weight-only (GPTQ/AWQ) | Not in v1 | Per kernel `supports()`; Marlin is partial on Turing | ✅ Marlin-style | ✅ | ✅ | Not in v1 |
| GGUF F32/F16/BF16/Q8_0/Q4_K/Q5_K/Q6_K | ✅ first (M4) | dequant to FP16 at load first, then own kernels | same | same | same | later via HIP |
| Paged decode attention | own | own | own; FlashInfer if spike S1 passes | same | same | own via HIP |
| Prefill attention | own | own simple; FlashInfer if S1 passes on sm_75 (unverified); FlashAttention-2 does not run on Turing | FlashInfer if S1 passes; own fallback | same | same | own via HIP; CK / aiter later |
| GPU graphs | n/a | CUDA graphs (M4, NFR-P19) | same | same | same | HIP graphs (after M5) |
| Warp / wavefront size | n/a | 32 | 32 | 32 | 32 | 64 |

Sources: [recommended-stack](../research/recommended-stack.md) sections 6 and 8,
[memory-and-kv-cache](../research/domains/memory-and-kv-cache.md),
[quantization-and-optimization](../research/domains/quantization-and-optimization.md) sections 2-3,
[llama-cpp](../research/engines/llama-cpp.md), [D10, D15](../decisions.md),
[ADR-0004](../adr/0004-kernel-strategy-split-hybrid.md).

Two facts drive most of this table:
1. **The only free GPU (T4) has no BF16, no FP8 and no FlashAttention-2.** Most new models ship in
   BF16. On the T4 they run in FP16, which can overflow for some models, so the FP16-on-T4 config
   must pass the correctness gate before any number is published (NFR-P03).
2. **FP8 is two encodings on AMD.** MI300 uses FNUZ; MI350 and RDNA4 use OCP. An FP8 checkpoint
   is not portable bit for bit, so FP8 on AMD is not in v1.

## 6.4 Capability detection
ULIE reads the hardware once, at start-up, **before** it loads the model. Kernel choice and dtype
checks use **capability flags, never GPU names**
([hardware-and-accelerators F4](../research/domains/hardware-and-accelerators.md)).

| Platform | What is read | How | Source |
|---|---|---|---|
| x86 CPU | AVX2, FMA, F16C, AVX-512 (+VNNI, BF16), AMX; cores; RAM | CPUID; `/proc/meminfo`, `GlobalMemoryStatusEx`, `sysctl hw.memsize` | [hardware F4](../research/domains/hardware-and-accelerators.md), [deployment F6](../research/domains/deployment-and-environments.md) |
| ARM CPU | NEON, SVE/SVE2 (logged only in v1) | HWCAP (Linux), sysctl (macOS) | same |
| NVIDIA | Name, compute capability, total and free memory, driver and runtime versions | `cudaGetDeviceProperties`, `cudaMemGetInfo`, `cudaDriverGetVersion`, `cudaRuntimeGetVersion`; NVML | [hardware F4](../research/domains/hardware-and-accelerators.md) |
| AMD | `gcnArchName` (e.g. gfx942), memory, driver and runtime versions | `hipGetDeviceProperties`, `hipMemGetInfo`, `hipDriverGetVersion`; amd-smi | same |
| Build | Compiled-in backends, CUDA arch list and PTX, ROCm targets, CPU variants, toolchain versions | Baked in at build time | NFR-SC33 |

The result is one `DeviceCaps` record per device ([architecture](../design-history/architecture.md) 6.3):
device kind, arch, warp size, `fp16` / `bf16` / `fp8` flags, ISA and memory. Everything later
(op selection, dtype checks, memory sizing) reads this record.

## 6.5 `ulie info`
A subcommand that prints what ULIE sees and what it would do, without loading a model. It is the
first thing a user runs on a new machine and the first thing asked for in a bug report.

| Block | Contents |
|---|---|
| Build | ULIE version, commit, compiled-in backends, CUDA arch list + PTX, ROCm targets, CPU variants, toolchain versions (NFR-SC33) |
| Host | OS, CPU model, ISA flags, cores, RAM |
| Devices | One row per device: index (`cuda:0`, `hip:0`, `cpu`), name, arch, memory total/free, driver and runtime versions, capability flags |
| Verdict | Per device: "Tier N, usable" or "unusable: found X, need Y, fix Z" (same wording as NFR-R13) |
| With `--model <path or repo@commit>` | The dtype and KV dtype that would be used, and the op → implementation table (own / library / CPU ref) that load would pick. Weights are not loaded |

`--json` gives the same report in a stable, versioned JSON shape for scripts and for
`environment.json` in benchmark results (NFR-P02).

## 6.6 Device and dtype selection: the fallback rules
**The rule** (NFR-R14, [ADR-0005](../adr/0005-backend-abstraction.md)): what the user asked for is
what runs, or ULIE refuses to start. A change is allowed only when the user asked for it with an
explicit flag, and then it is logged as a `warn` line (NFR-LG18) and shown in `ulie_engine_info`.

Settings involved (final names live with the config keys in [api](api.md)):
- `--device cpu | cuda:N | hip:N | auto`. `auto` picks the first usable GPU, else the CPU, and
  logs what it picked and every device it skipped, with the reason.
- `--dtype auto | fp32 | fp16 | bf16`. `auto` means the checkpoint's dtype.
- `--kv-dtype auto | fp16 | bf16 | int8 | fp8`. `auto` means the same as the compute dtype.
- `--allow-fallback`. Permits the whole-model changes marked below, each with a `warn` line.

| # | Case | Example | Without a flag | With an explicit flag | Test |
|---|---|---|---|---|---|
| 1 | Requested GPU missing | `--device cuda:0`, no GPU or `CUDA_VISIBLE_DEVICES=""` | Refuse | `--allow-fallback`: whole model on CPU, `warn` | CPU CI with the GPU build |
| 2 | Driver older than the build needs | CUDA 13 build, driver 550 | Refuse; fix names the CUDA 12 package or a newer driver | `--allow-fallback`: CPU, `warn` | Mocked driver query |
| 3 | GPU arch not in the build | Tesla P100 (sm_60) | Refuse; names "pre-Turing is never supported" | `--allow-fallback`: CPU, `warn` | Mocked caps |
| 4 | Checkpoint dtype not supported on the device | BF16 model on a T4 | Refuse; fix names `--dtype fp16` | `--dtype fp16`: runs FP16, `info` line (user chose it). `--allow-fallback`: FP16 with `warn` | Fake sm_75 caps on CPU; real T4 at M2 |
| 5 | KV dtype not supported | `--kv-dtype fp8` on a T4 | Refuse; fix names `--kv-dtype int8` | Only by choosing another KV dtype; never automatic | Fake caps |
| 6 | An op has no entry for this device and dtype | New model needs an op with no HIP kernel | Refuse at load, naming op, dtype and device (AR-04) | `--allow-fallback`: whole model on CPU, `warn`. Mixing devices per op is **Won't** in v1 | Deliberately unregistered op |
| 7 | A library fast path does not support this device | FlashInfer entry's `supports()` false on sm_75 | **Not a fallback.** The next entry for the same device and dtype runs (own kernel); the choice is in the op table at `info` level | n/a | Registry unit test |
| 8 | CPU lacks the preferred ISA variant | No AVX-512 | AVX2 variant runs (NFR-SC31); logged at `info`. AVX2 is the baseline, so this is not a fallback | n/a | AVX2-only laptop |
| 9 | x86 CPU lacks AVX2 | Very old x86 | Refuse; names the missing ISA | None in v1 | Mocked CPUID |
| 10 | Lossless widening on CPU | BF16 or FP16 checkpoint on `--device cpu` | Weights widened to FP32 (the CPU reference), logged in `model_loaded`. Lossless, so not a fallback | n/a | CPU CI |
| 11 | Sticky GPU error while serving | CUDA error 700 | Never moves to CPU. Exits for restart (NFR-R06) | None | Fault injection (NFR-R06) |

Why rows 7, 8 and 10 are not fallbacks: they keep the device and do not lose precision, and the
choice is visible. Rows 1-6 change the device or lose range or precision, so they need the user.

## 6.7 Requirements

### Backend interface
| ID | Requirement | Priority | How verified | First milestone | Source |
|---|---|---|---|---|---|
| BC-01 | Every backend implements the two-layer contract. **Layer 1:** `Device` (caps, `alloc` by buffer kind: weights / KV / scratch / host-pinned, `Stream`, `Event`, async copy, `memory_stats()`, `last_error()`). **Layer 2:** ops registry entries keyed by op x dtype x device kind, each with `supports(caps, op_desc)`, a launch function and an `impl` tag (own / library / CPU ref). The brief's single `execute()` class is not used | Must | Unit tests run the CPU backend and a fake device through the same interface. Code review against [architecture](../design-history/architecture.md) 6.3 | M1 | [ADR-0005](../adr/0005-backend-abstraction.md), [hardware F8](../research/domains/hardware-and-accelerators.md) |
| BC-02 | The `Device` interface carries an `api_version`. A backend built against another version is refused at registration with a clear message. This keeps the later move to loadable backends (BC-26) a packaging change, not a redesign | Should | Unit test registers a fake backend with a wrong version and expects the refusal | M1 | [ADR-0005](../adr/0005-backend-abstraction.md), [recommended-stack](../research/recommended-stack.md) section 7 |
| BC-03 | Kernels and dtype checks key off `DeviceCaps` flags (arch, warp size, `fp16` / `bf16` / `fp8`, ISA), never off device-name strings | Must | CI grep: no comparisons against GPU or CPU product names outside detection code. Unit tests drive selection with fake caps | M1 | [hardware F4](../research/domains/hardware-and-accelerators.md) |
| BC-04 | Selection runs once at model load: for each op, the highest-ranked entry whose `supports()` is true. The chosen implementation per op is logged at `info` and shown by `ulie info --model`. No per-token dispatch | Must | Registry unit tests (rank order, `supports()` false skips an entry). Snapshot of the op table on CPU; on T4 at M2 | M1 | [ADR-0005](../adr/0005-backend-abstraction.md), [architecture](../design-history/architecture.md) 4.6 |
| BC-05 | Library fast paths (FlashInfer, Marlin-style INT4, later CK / aiter) are separate, optional registry entries. Each op they cover also has an own or portable entry, so ULIE runs with them turned off. A build option and a run-time setting exclude library entries | Must | Model correctness suite passes with library entries off, within the same tolerance. CI build without FlashInfer | M2 | [ADR-0004](../adr/0004-kernel-strategy-split-hybrid.md), [ADR-0007](../adr/0007-gpu-backend-order-cuda-first-hip-portable.md), [feasibility](../research/feasibility.md) risk 3 |
| BC-06 | **Removed:** duplicate of AR-14 (a new backend changes nothing above the ops layer; diff check at M5), which owns the rule | Removed | n/a | n/a | [ADR-0005](../adr/0005-backend-abstraction.md), [recommended-stack](../research/recommended-stack.md) "How the six goals are met" |

### Capability detection and `ulie info`
| ID | Requirement | Priority | How verified | First milestone | Source |
|---|---|---|---|---|---|
| BC-07 | At start-up, before model load, ULIE detects the items in 6.4 for every compiled-in backend and builds one `DeviceCaps` per device. Logging is NFR-LG17; refusal is NFR-R13 | Must | CPU CI checks the detected ISA against `/proc/cpuinfo`. On T4, values match `nvidia-smi`. Detection is behind an interface so tests can mock it | M1 (CPU), M2 (CUDA), M5 (HIP run) | [hardware F4](../research/domains/hardware-and-accelerators.md), [deployment F6](../research/domains/deployment-and-environments.md) |
| BC-08 | A GPU build loads the vendor driver library lazily. On a machine without the driver, `--device cpu` works and `--device cuda:0` gives the NFR-R13 diagnostic ("no CUDA driver found"), not a dynamic-loader error | Should | CI runs the CUDA build's binary on a runner with no NVIDIA driver | M2 | [hardware F4](../research/domains/hardware-and-accelerators.md) (llama.cpp `GGML_BACKEND_DL` as evidence) |
| BC-09 | `ulie info` prints the blocks in 6.5, including a per-device verdict, without loading weights. Exit code 0 if at least one device is usable, non-zero otherwise | Must | Snapshot tests with mocked CPU, CUDA and HIP queries. Manual check on Kaggle T4 at M2 and MI300X at M5 | M1 (CPU), M2 (GPU) | [ADR-0005](../adr/0005-backend-abstraction.md), [ADR-0008](../adr/0008-platform-support-tiers.md), [hardware](../research/domains/hardware-and-accelerators.md) Impact on the PRD |
| BC-10 | `ulie info --json` gives the same report in a versioned JSON schema. The benchmark scripts copy it into `environment.json` (NFR-P02) | Must | Schema test in CI; benchmark script refuses to run without it | M1 | [testing-and-benchmarking](../research/domains/testing-and-benchmarking.md), [NFR-SC33](../nfr.md#toolchain-matrix) |
| BC-11 | `ulie info --model <path or repo@commit>` adds the effective dtype, KV dtype and the op → implementation table that load would choose, reading only the config and tensor headers | Should | Test on CPU with Qwen3-0.6B; on T4 with a BF16 model it reports the case-4 refusal | M2 | [ADR-0005](../adr/0005-backend-abstraction.md) |
| BC-12 | Each build states its compatibility contract: minimum driver (580 for CUDA 13, 525 for CUDA 12), arch list and PTX, ROCm targets, CPU baseline. It appears in `ulie info` and in the release notes | Must | Release checklist; `ulie info` test compares against the CMake preset | M2 | [deployment F1, F2](../research/domains/deployment-and-environments.md), [NFR-SC34](../nfr.md#toolchain-matrix) |

### Device and dtype selection
| ID | Requirement | Priority | How verified | First milestone | Source |
|---|---|---|---|---|---|
| BC-13 | Device is chosen with `--device cpu \| cuda:N \| hip:N \| auto`. `auto` logs its pick and every skipped device with the reason. Nothing assumes device 0 | Must | CLI tests with mocked devices. On Kaggle 2× T4, `--device cuda:1` serves correctly (NFR-SC01 checks GPU 0 is untouched) | M1 (`cpu`, `auto`), M2 (`cuda:N`) | [ADR-0005](../adr/0005-backend-abstraction.md), [hardware F5](../research/domains/hardware-and-accelerators.md) |
| BC-14 | The fallback cases in the 6.6 table behave exactly as written. Each row has its own test | Must | One test per row; rows 1-6 assert refusal without the flag and the `warn` line with it | M2 (rows 1-4, 6, 8-11 with fake caps), M3 (row 7), M4 (row 5 with FP8 KV) | [ADR-0005](../adr/0005-backend-abstraction.md), NFR-R14, [onnx-runtime](../research/engines/onnx-runtime.md) |
| BC-15 | `--allow-fallback` only ever moves the **whole model** to CPU, or narrows the dtype; it never splits a model across devices and never acts after load | Must | Code review of the selection path; test that a sticky error with the flag set still exits (NFR-R06) | M2 | [ADR-0005](../adr/0005-backend-abstraction.md) |
| BC-16 | Dtype resolution: `--dtype auto` uses the checkpoint dtype. A device without it refuses (case 4). On CPU, lossless widening to FP32 is the documented default and is logged (case 10) | Must | Tests per dtype x fake device caps. BF16 Qwen model on fake sm_75 caps refuses; with `--dtype fp16` it loads | M1 (CPU), M2 (T4) | [recommended-stack](../research/recommended-stack.md) section 8, [quantization-and-optimization](../research/domains/quantization-and-optimization.md) section 2 |
| BC-17 | Any config that narrows precision (FP16 run of a BF16 checkpoint) is treated as its own config by the correctness suite and must pass it before results are published (gate is NFR-P03) | Must | Correctness run for Qwen2.5-1.5B FP16 on T4 is committed before any T4 number | M2 | [quantization-and-optimization](../research/domains/quantization-and-optimization.md) section 2 (FP16 overflow risk) |

### Backends per platform
| ID | Requirement | Priority | How verified | First milestone | Source |
|---|---|---|---|---|---|
| BC-18 | **x86 CPU backend:** runs every op needed by the first models (CPU reference plus AVX2 kernels; GEMM through oneDNN or OpenBLAS). A CPU without AVX2 is refused (case 9) | Must | Full test suite on GitHub Linux x64 and the laptop | M1 | [recommended-stack](../research/recommended-stack.md) section 7, [deployment F6](../research/domains/deployment-and-environments.md) |
| BC-19 | **Portable CPU path:** the same CPU backend builds and passes the suite on Linux arm64, Windows x64 and macOS arm64 (Tier 2, NFR-SC28) using portable C++ where no NEON kernel exists yet | Must | Free GitHub runners on every push | M1 | [ADR-0008](../adr/0008-platform-support-tiers.md) |
| BC-20 | **ARM NEON kernels** for the memory-bound ops; KleidiAI for GEMM later. SVE / SME not in v1 | Should | Op tests on the arm64 runner; outputs match the CPU reference | M4 | [recommended-stack](../research/recommended-stack.md) section 7, [deployment F3](../research/domains/deployment-and-environments.md) |
| BC-21 | **CUDA backend:** implements layer 1 and all ops for Llama-layout models in FP16 on sm_75, with cuBLAS(Lt) for GEMM and own kernels for the rest. BF16 on sm_80+ from M3 | Must | Kernel-vs-CPU test grid and model correctness on Kaggle T4 (M2) and a rented L4 or RTX 4090 (M3) | M2 | [D10, D12](../decisions.md), [ADR-0004](../adr/0004-kernel-strategy-split-hybrid.md), [ADR-0007](../adr/0007-gpu-backend-order-cuda-first-hip-portable.md) |
| BC-22 | **HIP backend:** built from the same kernel sources through one thin `gpu_*` wrapper header, with hipBLAS(Lt) for GEMM. Compile-only CI from M2 (NFR-SC30) | Must | ROCm container compile job on every push | M2 | [ADR-0007](../adr/0007-gpu-backend-order-cuda-first-hip-portable.md), [llama-cpp](../research/engines/llama-cpp.md) |
| BC-23 | **AMD validation:** on a rented MI300X (gfx942), op tests and golden outputs match the CPU reference within the standard tolerance. Results and costs are published. ROCm becomes Tier 2 only after this passes | Must | MI300X run log committed under `results/`. This row owns the MI300X kernel grid and golden-output run (FR-G20 is a link to it) | M5 | [ADR-0007](../adr/0007-gpu-backend-order-cuda-first-hip-portable.md), [ADR-0008](../adr/0008-platform-support-tiers.md), [hardware F7](../research/domains/hardware-and-accelerators.md) |
| BC-24 | **Optional features are capability-gated** per the 6.3 table: FP8 KV only where `fp8` is set (sm_89+); INT4 Marlin-style entries only where their `supports()` is true. Asking for an unsupported feature refuses at start-up and names the alternative | Must | Fake-caps tests per feature; real check on L4 for FP8 KV | M4 | [quantization-and-optimization](../research/domains/quantization-and-optimization.md) sections 2-3, [memory-and-kv-cache](../research/domains/memory-and-kv-cache.md) |

### Support matrix and claims
| ID | Requirement | Priority | How verified | First milestone | Source |
|---|---|---|---|---|---|
| BC-25 | A published support matrix (README section or `docs/support-matrix.md`) lists each platform row, its tier, the CI job or run log that proves it, the last tested date and the ULIE version. "Designed for" rows say plainly that no code exists | Must | Milestone checklist: every row has a link and a date no older than the current milestone | M1 (CPU rows), M2 (T4), M5 (all rows) | [ADR-0008](../adr/0008-platform-support-tiers.md) |
| BC-26 | Loadable backends (`.so` / `.dll`, chosen at run time): the interface is ABI-ready now (BC-02); loading is added after the CPU and CUDA backends exist | Later | Design review when started | after v1.0 | [recommended-stack](../research/recommended-stack.md) section 7, [licensing-and-maintainability](../research/domains/licensing-and-maintainability.md) |
| BC-27 | Whole-model `ModelBackend` kind for OpenVINO, QNN or TensorRT, beside layer 1. Not in v1, because graph runtimes bypass our KV manager and scheduler | Later | n/a in v1 | after v1.0 | [ADR-0005](../adr/0005-backend-abstraction.md), [onnx-runtime](../research/engines/onnx-runtime.md), [hardware](../research/domains/hardware-and-accelerators.md) |
| BC-28 | Intel GPU (SYCL / oneDNN), Apple Metal, Vulkan and NPUs: designed for (a new `Device` plus registry entries), not built. A "ggml adapter backend" for breadth is a later spike | Later | Listed as "designed for" in BC-25 | after v1.0 | [ADR-0008](../adr/0008-platform-support-tiers.md), [llama-cpp](../research/engines/llama-cpp.md) |
| BC-29 | Several devices in one model (per-op device mixing, as ONNX Runtime and ggml do) | Won't | n/a | n/a | [ADR-0005](../adr/0005-backend-abstraction.md); tensor parallelism is NFR-SC05 (Later) |
| BC-30 | Pre-Turing NVIDIA (sm < 7.5), including Kaggle P100. `ulie info` names it as never supported, with the reason | Won't | Mocked sm_60 caps give the "never supported" verdict | M2 | [deployment F1](../research/domains/deployment-and-environments.md), [D13](../decisions.md) |

## 6.8 How the goals are met here
| Brief goal | How this section serves it | Honest limit |
|---|---|---|
| 1. Hardware agnostic | Two-layer interface, capability flags, CPU reference for every op, HIP-portable kernels, tiers | v1 validates CPU, NVIDIA and MI300X only |
| 3. Environment agnostic | Tier 2 CPU builds on Linux arm64, Windows and macOS; CUDA 12/13 pair; `ulie info` | Windows GPU is build-only; WSL2 not tiered |
| 5. Production reliable | Refuse early with a diagnostic; no silent fallback; never move a running model | More start-up errors on odd setups, by design |
| 6. Extensible | New hardware is additive (BC-06); `api_version`; whole-model kind later | No frozen plugin ABI in v1 |

Source: [recommended-stack](../research/recommended-stack.md), "How the six goals are met";
[brief](../research/brief.md).

## 6.9 Retired pre-research IDs

The pre-research IDs of this section (`BC-1` to `BC-8`, `NFR-X1` to `NFR-X7`) are retired. Some
research notes still cite them. The old-to-new table is in the
[README](README.md#retired-ids-cited-in-research-notes).

## 6.10 Open points for owner review
| # | Point | Proposal |
|---|---|---|
| 1 | Default value of `--device` | `auto`: it always logs its pick and skipped devices, so it is not silent. The alternative is `cpu`, which is safest but surprises GPU users |
| 2 | Is lossless widening on CPU (case 10) acceptable without a flag? | Yes: no range or precision is lost, and it is logged. Narrowing (BF16 → FP16) always needs the user |
| 3 | [recommended-stack](../research/recommended-stack.md) section 8 says "BF16 (automatic FP16 on sm75, logged, never silent)"; ADR-0005 and NFR-R13/R14 say refuse unless a flag is given | This section follows ADR-0005: refuse, and name `--dtype fp16` in the fix. The stack note should be read as "with the flag" |
| 4 | Exact flag names (`--kv-dtype`, the switch that excludes library kernels) | Settled with the config keys in [api](api.md) and [D18](../decisions.md); semantics here do not change |
| 5 | Windows + CUDA: build only in v1 (NFR-SC29) | Keep unless the owner has a Windows machine with an NVIDIA GPU ([deployment](../research/domains/deployment-and-environments.md) open question 2) |
