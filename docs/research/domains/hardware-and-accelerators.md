# Domain 1: Hardware and accelerator compatibility

**Priority:** Critical · **Status:** ✅ researched 2026-11-24 (draft, awaiting owner review) · **Feeds PRD sections:** Backends and compatibility matrix; Architecture; Non-functional

Scope as given: [brief.md, domain 1](../brief.md). This note holds the analysis.

## Plain-English summary
- Every vendor has its own GPU programming stack: CUDA (NVIDIA), ROCm/HIP (AMD), oneAPI/SYCL and OpenVINO (Intel), Metal/MLX (Apple), QNN (Qualcomm NPUs). Every one of them is a C or C++ API. So the layer that talks to hardware has to be C++, whatever language the server is written in.
- NVIDIA is the cheapest and easiest GPU to learn on. A free Kaggle T4 (about 30 GPU-hours a week) and a rented RTX 3090/4090 cost $0 to about $0.45 per hour. AMD data-centre GPUs start at about $2.39 per hour, and there is no free AMD tier.
- AMD's HIP is close to a copy of CUDA. Code written carefully for CUDA can be compiled for AMD later at modest cost; llama.cpp does exactly this. So "CUDA first, kept HIP-portable, AMD validated at a milestone" gets most of the benefit of "both from day one" for much less money and debugging.
- Intel GPUs, Apple Metal and Qualcomm NPUs can't be tested cheaply by the owner. Promising them in v1 would break the brief's own rule: "don't promise universal compatibility". Design the interface so they can be added later; don't build them now.
- The brief's example backend interface (`execute(inputs)`) is too coarse. Real engines (llama.cpp's ggml, ONNX Runtime) split it into two parts. One part handles the device: memory, streams, copies and sync. The other is an operator registry that answers "can you run this op?". This note proposes that shape.
- The T4 (free GPU) is an old Turing card. It has no BF16 and is not supported by FlashAttention-2. That limits what can be reused on free hardware, and it is one honest argument for writing some kernels yourself.
- Fallback rule: never silently switch device or precision. If the GPU or a dtype is missing, refuse with a clear message unless the user explicitly allowed the fallback.

## Questions to answer
- For each row of the brief's hardware table: what the execution stack is, what our engine would call, and what we would write ourselves
- Which backends are realistic for v1 given one developer and rented GPUs? Which are later or never?
- How to detect devices, VRAM/RAM, compute capability / GPU arch, and driver/runtime versions on each platform
- Multi-GPU topology (NVLink, PCIe) detection: needed in v1 or only interface-ready?
- GPU memory allocation strategy and fragmentation: pool design used by vLLM, llama.cpp, TensorRT-LLM
- Host-device transfer: pinned memory, async copies, overlap
- Fallback policy when an accelerator is missing: what is allowed, what must fail loudly
- What the backend interface (ExecutionBackend contract) should contain; compare ONNX Runtime execution providers and the ggml backend interface
- Which GPUs can be rented cheaply by the hour today, and at what price

## Sources
Primary sources used (all checked 2026-11-24 unless marked):

| # | Source | Used for |
|---|---|---|
| S1 | [CUDA Toolkit release notes (current, 13.5)](https://docs.nvidia.com/cuda/cuda-toolkit-release-notes/) | Current CUDA version, driver branch, Windows notes |
| S2 | [CUDA 13.0 release notes](https://docs.nvidia.com/cuda/archive/13.0.0/cuda-toolkit-release-notes/index.html) | Architectures dropped in CUDA 13 |
| S3 | [ROCm 7.14.1 compatibility matrix](https://rocm.docs.amd.com/en/docs-7.14.1/compatibility/compatibility-matrix.html) | AMD GPUs, gfx targets, OSes, frameworks |
| S4 | [HIP SDK for Windows 7.2.0 release notes](https://rocm.docs.amd.com/projects/install-on-windows/en/docs-7.2/about/releasenotes.html) | HIP on Windows |
| S5 | [ggml-backend.h (llama.cpp master)](https://raw.githubusercontent.com/ggml-org/llama.cpp/master/ggml/include/ggml-backend.h) | Backend interface design |
| S6 | [llama.cpp build docs](https://raw.githubusercontent.com/ggml-org/llama.cpp/master/docs/build.md) | Backend list, dynamic backend loading |
| S7 | [llama.cpp SYCL backend doc](https://github.com/ggml-org/llama.cpp/blob/master/docs/backend/SYCL.md) | Intel GPU status |
| S8 | [ONNX Runtime execution providers](https://onnxruntime.ai/docs/execution-providers/) | EP model, GetCapability, EP status |
| S9 | [vLLM installation docs](https://docs.vllm.ai/en/latest/getting_started/installation/) | vLLM platforms and hardware plugins |
| S10 | [FlashAttention README](https://raw.githubusercontent.com/Dao-AILab/flash-attention/main/README.md) | Which GPUs the main attention kernels support |
| S11 | [OpenVINO release notes](https://docs.openvino.ai/releasenotes) | OpenVINO version (2026.4) |
| S12 | [oneDNN release notes 2026 (Intel)](https://www.intel.com/content/www/us/en/developer/articles/release-notes/onednn/2026.html), [Phoronix on oneDNN 3.14](https://phoronix.com/news/oneDNN-3.14-Released), [Phoronix on ZenDNN 6.1](https://phoronix.com/news/AMD-ZenDNN-6.1) | CPU libraries |
| S13 | [Qualcomm QAIRT SDK page](https://www.qualcomm.com/developer/software/qualcomm-ai-runtime-sdk-qairt), [Dragonwing QAIRT install guide](https://dragonwingdocs.qualcomm.com/Key-Documents/AI-Developer-Workflow/topic/qairt-install.md) | QNN / QAIRT |
| S14 | [Arm Kleidi](https://www.arm.com/kleidi), [ExecuTorch 1.0 + KleidiAI (Arm)](https://developer.arm.com/community/arm-community-blogs/b/ai-blog/posts/executorch-1-0-is-here-and-with-sme2-optimizations-through-kleidiai) | Arm CPU kernels |
| S15 | [RunPod pricing](https://www.runpod.io/pricing), [RunPod MI300X](https://www.runpod.io/gpu-models/mi300x) | Rental prices |
| S16 | Vast.ai public offers API (`https://console.vast.ai/api/v0/bundles/`), queried 2026-11-24 | Live marketplace prices |
| S17 | [AMD Developer Cloud pricing (DigitalOcean)](https://docs.digitalocean.com/products/amd/details/pricing/) | AMD cloud price (page dated 2025, stale) |
| S18 | [NVIDIA: how Kaggle makes GPUs accessible](https://developer.nvidia.com/blog/how-kaggle-makes-gpus-accessible-to-5-million-data-scientists/), [Colab FAQ](https://research.google.com/colaboratory/faq.html) | Free GPU tiers |
| S19 | [NVML API reference](https://docs.nvidia.com/deploy/nvml-api/index.html) | NVIDIA device and topology queries |
| S20 | [MLX on PyPI](https://pypi.org/project/mlx/), [Apple ML research: MLX on M5](https://machinelearning.apple.com/research/exploring-llms-mlx-m5) | Apple stack |

## Findings

### F1. The execution stack for each row of the brief's table

| Hardware | Stack today | What an engine calls | Notes (checked 2026-11-24) |
|---|---|---|---|
| NVIDIA GPU | CUDA 13.5 (driver branch R620; 13.x runs on drivers ≥ 580) [S1] | CUDA runtime/driver API, cuBLAS(Lt), NCCL, NVML; kernels in CUDA C++ | CUDA 13.0 removed offline compilation and library support for Maxwell, Pascal and Volta. "CUDA 13.0 supports all NVIDIA architectures from Turing through Grace Blackwell" [S2]. So the **T4 (Turing, sm_75) is still supported**. Driver no longer bundled with the toolkit (Windows since 13.1, Linux since 13.4) [S1]. TensorRT and Triton are optional on top. |
| AMD GPU | ROCm 7.14.1 (2 Sep 2026) [S3] *(Correction 2026-11-27, from the cross-check: the latest is **ROCm 10.2.0, 18 Nov 2026**; numbering jumped from 7.14 to 10.0. [Release notes](https://rocm.docs.amd.com/en/docs-10.2.0/about/release-notes.html). ROCm 10.2.0 also lists Windows 11 for Radeon GPUs and Ryzen APUs, not Instinct.)*; HIP SDK for Windows 7.2.0 (31 Jul 2026) [S4] | HIP runtime (near 1:1 with CUDA runtime), hipBLAS(Lt)/rocBLAS, RCCL, amd-smi | Supported: Instinct MI100/MI200/MI300/MI350 (gfx908/90a/942/950); Radeon RDNA4 (RX 9060/9070), RDNA3 (RX 7600-7900, W7900); a few RDNA2 pro cards; Ryzen AI APUs [S3]. Windows is listed for Radeon RX 9000/7000 and Ryzen AI, **not for Instinct** [S3]. HIP SDK 7.x for Windows is not backward compatible with earlier versions (runtime DLL renamed `amdhip64_7.dll`) [S4]. |
| Intel GPU | oneAPI (2026.2 latest verified by llama.cpp) + SYCL; OpenVINO 2026.4 (16 Sep 2026) [S7, S11] | SYCL/Level Zero, oneMKL/oneDNN; or OpenVINO as a whole runtime | llama.cpp's SYCL backend verifies Arc A770/A750, Arc B580, Data Center Max 1550/1100, Flex 170 and recent iGPUs; Windows 11 verified [S7]. OpenVINO is a **graph compiler/runtime**, not a kernel library: you hand it a model, not single ops. |
| Intel CPU | oneDNN 3.14 (≈23 Oct 2026; AMX, AVX10.2 work) [S12]; OpenVINO CPU plugin | oneDNN matmul, or oneMKL BLAS | AMX gives large INT8/BF16 matmul speed-ups on Xeon Sapphire Rapids and newer (per oneDNN notes) [S12]. |
| AMD CPU | ZenDNN 6.1 (4 Nov 2026) [S12]; AOCL BLAS | ZenDNN or plain BLAS; AMD now also upstreams Zen work into oneDNN [S12] | llama.cpp has a `GGML_ZENDNN` option for EPYC [S6]. |
| Apple Silicon | Metal; MLX 0.32.x (Aug 2026; unverified as latest) [S20] | Metal compute shaders (MSL), MPS | MLX also has a Linux CUDA backend (`mlx[cuda]`) [S20]. Metal is on by default in llama.cpp on macOS [S6]. |
| ARM CPU | Arm Compute Library; KleidiAI micro-kernels [S14] | NEON/SVE/SME2 kernels via KleidiAI, or BLAS | KleidiAI is already inside XNNPACK, ONNX Runtime and llama.cpp (`GGML_CPU_KLEIDIAI`, AArch64 only) [S6, S14]. It is a drop-in kernel library, the easy kind of reuse. |
| Qualcomm NPU | QAIRT SDK (bundles QNN, SNPE, Genie); 2.47 seen in Qualcomm's own install guide (unverified as latest) [S13] | QNN graph APIs with **ahead-of-time compiled context binaries** | Compiled models are locked to the QAIRT version they were built with, and to the Hexagon version [S13]. llama.cpp has a Hexagon backend [S6]. |
| Other NPUs | Vendor SDKs (Ascend CANN, Moore Threads MUSA, ...) | Vendor graph APIs | llama.cpp has CANN and MUSA backends [S6]. |

**Pattern:** every stack is a C or C++ API. Some are *kernel-level* (CUDA, HIP, SYCL, Metal, KleidiAI, BLAS/oneDNN): you launch your own ops. Others are *graph-level* (OpenVINO, QNN, TensorRT, MIGraphX): you hand over a whole compiled model. A kernel-level engine (like ours) maps naturally onto the first group. The second group needs a different, model-level backend contract.

### F2. What other engines support, and how much it costs them

| Engine | Backends (checked 2026-11-24) | Lesson |
|---|---|---|
| llama.cpp / ggml | CUDA, HIP, MUSA, SYCL, Vulkan, Metal, OpenCL (Adreno), CANN, BLAS (Accelerate/OpenBLAS/BLIS/AOCL/oneMKL), KleidiAI, ZenDNN, Hexagon, OpenVINO, WebGPU [S6] | Widest coverage, but with hundreds of contributors. The **HIP backend reuses the CUDA source** (built with `-DGGML_HIP=ON`) [S6]. Backends can be built as dynamic libraries and loaded at run time (`GGML_BACKEND_DL`), so one binary runs on machines with different GPUs [S6]. |
| vLLM | NVIDIA CUDA, AMD ROCm, Intel XPU, Apple via vLLM-Metal; CPU on x86, AArch64, Apple, IBM Z; out-of-tree hardware plugins [S9] | Even vLLM moved extra hardware into **out-of-tree plugins**. A core team does not maintain every vendor. |
| ONNX Runtime | CPU, CUDA, TensorRT, oneDNN, OpenVINO, DirectML, MIGraphX, QNN, CoreML, XNNPACK, WebGPU, ...; **ROCm EP marked deprecated** *(Correction 2026-11-27, from the cross-check: it was **removed in ORT 1.23**; users are pointed to MIGraphX. [ORT ROCm EP page](https://onnxruntime.ai/docs/execution-providers/ROCm-ExecutionProvider.html).)*; ACL, Arm NN, CANN, CoreML and others "preview" [S8] | Even Microsoft dropped a backend (ROCm EP) for a graph-level replacement (MIGraphX). Backends cost real upkeep. |

Two takeaways:
1. Many backends is a community-scale effort. One developer should own very few, and make adding more cheap.
2. CUDA→HIP sharing one source is a proven, cheap pattern (llama.cpp). Separate code paths per vendor are not.

### F3. Kernel libraries and the free T4
- FlashAttention-2 supports Ampere, Ada and Hopper only. BF16 needs Ampere or newer. Turing (T4) is pointed to a separate repo with "a core subset" [S10]. FA3 needs H100/H800 with CUDA ≥ 12.3. FA4 targets Hopper and Blackwell [S10].
- On AMD, FlashAttention's CK backend supports MI200/MI250/MI300/MI355 and RDNA3/4; a Triton backend covers CDNA and RDNA [S10].
- **Consequence:** on the free T4, the best-known reused attention kernels mostly do not apply. The engine needs its own (or a simpler reused) attention path for Turing anyway. On rented Ampere+ GPUs, reuse is possible. This matters for R2.
- T4 has no BF16. Many Hugging Face checkpoints are stored in BF16. Running them on a T4 means converting to FP16. That changes numerics, and the brief says precision must not change silently (domain 11).

### F4. Device and capability detection

| Platform | Device list, memory, arch | Driver/runtime version | Topology |
|---|---|---|---|
| NVIDIA | `cudaGetDeviceCount`, `cudaGetDeviceProperties` (major/minor = compute capability, totalGlobalMem), `cudaMemGetInfo` for free memory; NVML for monitoring [S19] | `cudaDriverGetVersion`, `cudaRuntimeGetVersion`; NVML driver version | NVML has "NvLink Methods" and "CPU and Memory Affinity" groups [S19]; `nvidia-smi topo -m` shows the PCIe/NVLink matrix |
| AMD | `hipGetDeviceProperties` (`gcnArchName`, e.g. gfx942), `hipMemGetInfo`; amd-smi for monitoring | `hipDriverGetVersion`, `hipRuntimeGetVersion` | amd-smi / `rocm-smi --showtopo` (XGMI links) |
| Intel GPU | `sycl::device::get_info`, Level Zero `zeDeviceGetProperties` | oneAPI runtime version | n/a for v1 |
| Apple | `MTLCreateSystemDefaultDevice`, `recommendedMaxWorkingSetSize`; unified memory | macOS version | n/a |
| CPU | CPUID for AVX2 / AVX-512 / AMX / AVX10 (x86); HWCAP for NEON / SVE / SME (Linux AArch64); core count and caches | n/a | NUMA nodes via `/sys/devices/system/node` or hwloc |
| System RAM | `/proc/meminfo` (Linux), `GlobalMemoryStatusEx` (Windows), `sysctl hw.memsize` (macOS) | | |

Function names in this table come from the vendors' standard API references. Only S19 was re-fetched today; the rest are long-stable APIs (not re-checked today).

Design points that follow:
- **Load vendor libraries lazily** (`dlopen`/`LoadLibrary` of the CUDA driver or HIP runtime). Then a machine without the driver still runs the CPU path and prints "no CUDA driver found" instead of failing to start. llama.cpp's `GGML_BACKEND_DL` is the evidence that this works in practice [S6].
- **Version checks at start-up:** compare the driver version with the minimum the build needs. For CUDA 13.x that is driver ≥ 580 [S1]. On failure, print a clear diagnostic (brief, domain 10: "fail with clear diagnostics").
- **Capability flags, not GPU names:** e.g. `has_bf16`, `has_fp8`, `tensor_core_gen`, `max_shared_mem`, `warp_size` (32 on NVIDIA, 64 on CDNA, 32 on RDNA). Kernel choice and dtype checks key off these.

### F5. Multi-GPU topology
- Free Kaggle offers a **2× T4** option [S18]. That gives a real (PCIe, no NVLink) two-GPU box for $0, enough to test device enumeration, per-device memory, peer copies and a later tensor-parallel prototype.
- NVLink/XGMI only exist on data-centre nodes (H100 SXM, MI300X 8× nodes). Multi-GPU rentals cost multiples of the prices in F7.
- The brief (domain 8) says multi-node is not v1, but interfaces must be ready. For this domain that means: devices carry an id and a topology description (PCIe/NVLink/XGMI peer matrix). Memory and streams are always per device. Nothing assumes "device 0".

### F6. Memory allocation and host-device transfer
Known patterns (from engine sources and docs; these are design facts, not version claims; not re-checked today):
- **Allocate once, sub-allocate yourself.** vLLM measures free memory after loading weights, then pre-allocates the whole KV cache as fixed-size blocks (the `gpu_memory_utilization` setting). That removes fragmentation from the hot path. llama.cpp does a "measure" pass (`ggml_backend_sched_reserve` with a worst-case graph) and then reuses the buffers [S5].
- **ggml tags buffers by use** (weights / compute / any) and has buffer types that describe alignment, max size and host-vs-device [S5]. That is a good model for our allocator interface.
- **Caching allocators** (PyTorch's CUDA caching allocator; CUDA's stream-ordered `cudaMallocAsync` pools) avoid `cudaMalloc`/`cudaFree` per step. Calling those per token is slow and synchronising.
- **Host-device copies:** use pinned (page-locked) host buffers plus async copies on a separate stream, so input upload and output download overlap compute. ggml exposes `tensor_set_async`/`tensor_get_async` and events for cross-backend sync [S5]. Per decode step the data moved is tiny: token ids in, logits or sampled ids out. Sampling on the GPU and copying back only ids keeps this cheap.
- **Unified memory machines** (Apple, Ryzen AI APUs, Intel iGPUs) report as "IGPU" in ggml (they use host memory) [S5]. Copies become no-ops; the interface must allow that.

### F7. What can be rented today, and for how much
All prices are on-demand, per GPU, USD, checked 2026-11-24. Vast.ai prices are a live marketplace snapshot (cheapest single-GPU offers returned by its public API, sample sizes shown) and move daily.

| GPU (arch) | VRAM | Vast.ai min / median (n) [S16] | RunPod community / secure [S15] | Good for |
|---|---|---|---|---|
| Tesla T4 (Turing) | 16 GB | $0.15 / $0.15 (2) | not listed | **Free on Kaggle/Colab**; FP16 kernels, no BF16 |
| Tesla V100 (Volta) | 16/32 GB | $0.08 / $0.21 (7) | n/a | **Avoid:** CUDA 13 cannot target Volta [S2] |
| RTX 3090 (Ampere) | 24 GB | $0.10 / $0.21 (63) | $0.22 / $0.50 | Cheapest Ampere: BF16, FA2, 7B FP16 fits |
| RTX 4090 (Ada) | 24 GB | $0.14 / $0.45 (64) | $0.34 / $0.89 | FP8 tensor cores; main dev box |
| RTX 5090 (Blackwell) | 32 GB | $0.26 / $0.64 (64) | $0.69 / $1.39 | Newest consumer arch |
| L4 (Ada) | 24 GB | $0.10 / $0.34 (10) | $0.44 / $0.69 | Data-centre Ada, low power |
| L40S (Ada) | 48 GB | $0.47 / $0.80 (9) | $0.79 / $1.09 | 14B FP16 fits |
| A100 PCIe / SXM (Ampere) | 40/80 GB | $0.36 / $0.67 (19); SXM $0.40 / $0.82 (26) | $1.19 / $2.09; SXM $1.39 / $2.19 | Data-centre baseline, HBM bandwidth |
| H100 SXM (Hopper) | 80 GB | $1.50 / $2.22 (6) | $2.69 / $4.39 (PCIe $1.99 / $2.89) | Final benchmark runs only |
| H200 / B200 | 141 / 180 GB | $3.27 / $4.61 (7); B200 $4.50 / $7.08 (4) | $3.59 / $5.29; B200 $5.98 / $7.99 | Out of budget |
| **AMD MI300X** (CDNA3) | 192 GB | none listed (0) | secure $2.39 [S15] | Only realistic AMD rental |
| AMD Radeon RX 7900 XTX | 24 GB | none listed (0) | n/a | Not rentable on these markets |
| Intel Data Center GPU Max | 48/128 GB | n/a | n/a | Intel Tiber AI Cloud post says $0.39/hr/card ([Intel community](https://community.intel.com/t5/Blogs/Tech-Innovation/Artificial-Intelligence-AI/Getting-Started-with-Intel-Tiber-AI-Cloud/post/1688524)), **undated, unverified** |

Other AMD prices: Hot Aisle MI300X from about $2.99/GPU-hr per a tracker dated Aug 2026 ([computeprices.com](https://computeprices.com/providers/hotaisle/gpus/mi300x)), unverified on Hot Aisle's own site. AMD Developer Cloud lists MI300X at $2.59/hr, but that page was last updated 3 Jun 2025, so treat it as stale [S17]. AMD says it may grant 25 free credit hours to qualified developers ([AMD cloud access](https://www.amd.com/en/developer/resources/cloud-access.html)); the current terms are unverified (the page timed out).

Free tiers:
- **Kaggle:** about 30 GPU-hours a week (can vary; shown in account settings), T4 ×2 or P100, 12-hour sessions [S18]. Note: P100 is Pascal, which CUDA 13 cannot target [S2]; use the T4.
- **Colab free:** T4 usually, limits not published, 12-hour sessions max ([Colab FAQ](https://research.google.com/colaboratory/faq.html)). A third-party 2026 estimate puts a paid T4 at about 1.19 compute units/hour ≈ $0.12/hr ([gpuperhour.com](https://gpuperhour.com/blog/google-colab-alternatives)), unverified.

**Budget arithmetic (illustrative):** 100 h of RTX 4090 at the ~$0.45 median ≈ $45. 20 h of MI300X at $2.39 ≈ $48. 10 h of H100 SXM for final benchmarks at ~$2.2-2.7 ≈ $25. "CUDA daily, AMD at milestones" costs roughly $100-150 for phase 1-3. "AMD daily from day one" would cost about 5× more per hour of AMD work, with no free option.

**No Apple or Qualcomm rental** fits this budget. Cloud Macs exist (e.g. AWS EC2 Mac), but they are billed in long minimum blocks; no price verified. Qualcomm hardware means buying a Snapdragon device.

### F8. Backend interface: ggml vs ONNX Runtime vs the brief
| | Brief's `ExecutionBackend` | ggml backend [S5] | ONNX Runtime EP [S8] |
|---|---|---|---|
| Unit of work | `execute(inputs)`: the whole model | a compute graph of ops | sub-graphs claimed by `GetCapability()` |
| Device vs stream | one object | separate **device** (props, memory, type CPU/GPU/IGPU/ACCEL), **backend** (stream), **buffer type**, **buffer**, **event** | EP plus allocator |
| Op support | not modelled | `dev_supports_op`, `dev_offload_op` | `GetCapability()` partitions the graph |
| Multi-backend | not modelled | **scheduler** splits a graph across backends; lower index = higher priority; inserts copies | ordered provider list; node goes to the first EP that can run it, else CPU EP |
| Loading | n/a | registries, `ggml_backend_load_all()` from shared libraries | plugin EP libraries |

The brief's contract is a good start for a *model-level* backend (it would fit OpenVINO or QNN, which take whole models). For a kernel-level engine it is missing four things: memory types, streams/events, per-op capability queries, and explicit device enumeration. ggml's split (device / backend / buffer / scheduler) is the most relevant prior art, because it is C, small, and LLM-specific.

## Options

### For R4 (GPU backends at start)
| Option | Effort | Cost | Portability | Learning value | Risk |
|---|---|---|---|---|---|
| A. NVIDIA and AMD from day one (D6/R4 earlier decision) | High: two toolchains, two sets of bugs, every kernel validated twice | AMD only at ~$2.39+/hr, no free tier (F7) | Best on paper | High (wavefront 64 vs warp 32, LDS, MFMA) | Slows phase 1 a lot; AMD debugging on paid time |
| B. CUDA only first; AMD in phase 4 (brief) | Low early | Cheapest | Risk of CUDA-only habits (inline PTX, warp-size 32 assumptions) that make the later port expensive | Medium | Port may become a rewrite |
| **C. CUDA first, written HIP-portable from day one, AMD compile in CI, AMD runs at milestones** | Low-medium: a portability header (as llama.cpp's HIP build reuses its CUDA sources [S6]), no warp-size-32 hard-coding | ~$50 of MI300X per milestone | Good | High: the portability discipline itself is a skill | Compiling is not the same as running correctly; MI300X (wave64) behaves differently from RDNA (wave32) |

### For R5 (platform scope)
| Option | What it means | Testable by owner? |
|---|---|---|
| A. Earlier decision: NVIDIA, AMD, CPU; Metal later; no Intel GPU or NPU | Narrow, honest | Yes (CPU locally, NVIDIA free/cheap, AMD paid) |
| B. Brief: also Intel GPU/CPU (OpenVINO), Apple Metal/MLX, ARM libraries, Qualcomm QNN | Wide | No hardware for Intel GPU, Apple or Qualcomm; OpenVINO and QNN are graph-level, which conflicts with a kernel-level design (F1) |
| **C. Tiers: v1 = CPU (x86 + ARM via reused kernels) + NVIDIA; Tier 2 = AMD; later = Metal, Vulkan or Intel SYCL as out-of-tree backends; graph-level runtimes (OpenVINO, QNN) only as a possible "model-level backend" plugin, never v1** | Matches vLLM's plugin approach (F2) and D3 tiers | Yes for v1 and Tier 2 |

### For R2 (GPU kernels)
| Option | Effort | Performance | Learning value | Fit to hardware facts |
|---|---|---|---|---|
| A. All own kernels, including GEMM | Very high | Below vendors for years | Highest | Each new GPU generation needs new tuning |
| B. Reuse everything (cuBLAS + FlashAttention/FlashInfer + vendor sampling) | Low | Best on Ampere+ | Low; weak portfolio story ("glue code") | FA2 does not run on the free T4 (F3); AMD needs different libraries |
| **C. D7 as written plus an op registry: vendor BLAS for GEMM; own kernels for norms, RoPE, sampling, KV-cache ops and a baseline paged attention; reused attention kernels allowed as a second implementation per op, picked by capability** | Medium | Close to state of the art where reuse applies; own kernels measured against it honestly | High, and shows judgement | Own kernels cover T4/AMD gaps; reuse covers Hopper-class speed |

### For R1 (core language), hardware angle only
| Option | Hardware-layer view |
|---|---|
| A. All C++, no Python at run time (D6) | Matches every vendor API (F1). Native on Windows. No Triton dependency (official Triton is Linux-only, D2). |
| B. Python + C++ hybrid (brief) | Python above the backend is common (vLLM). But Python-native kernel paths (Triton, PyTorch) bring a ~GB dependency and weaker Windows/ARM support. A C++ backend under Python works fine. |
| **C. C++ core (backends, runtime, scheduler) behind a small C API; Python only as optional bindings and tools** | Same hardware benefits as A. Leaves room for a Python SDK (domain 9) without making the hot path Python. |

## Recommendation

**R1, core language: C++ for everything from the scheduler down, with a C API at the boundary. Whether the API server is C++ or Python is for domains 9 and 10 to settle. Confidence: high for the backend layer, medium overall.**
Every hardware stack in scope is a C/C++ API (F1). The best portable prior art (ggml) is C/C++ with run-time loadable backends (F2). Python kernel paths (Triton) are Linux-only (D2). Nothing in the hardware evidence needs Python at run time. A thin binding layer (e.g. nanobind or pybind11) keeps the brief's "Python SDK" possible. So on this domain's evidence, the hybrid's main benefit can be had without its run-time cost.

**R2, GPU kernels: keep D7 (vendor BLAS, own LLM-specific kernels), but add a per-op kernel registry so a reused kernel can sit beside ours and be chosen by capability. Confidence: medium.**
The free T4 is outside FlashAttention-2's support, and AMD needs different libraries (F3). So "reuse everything" doesn't run on the owner's main test GPU. "Build everything" can't keep up with Hopper/Blackwell tuning. The registry lets the owner write and learn kernels, compare them honestly against reused ones on Ampere+, and ship the faster one. The brief's warning is respected: GEMM, comms (NCCL/RCCL) and the fastest attention stay reused.

**R4, GPU backends at start: Option C. CUDA first, but HIP-portable from the first kernel. HIP build compiled in CI from early on. AMD run and validated on rented MI300X at each milestone (from phase 2), not daily. Confidence: medium-high.**
This sits between the two earlier positions and leans to the brief on timing. The deciding facts: NVIDIA costs $0-0.45/hr while AMD costs $2.39+/hr with no free tier and almost no consumer AMD cards for rent (F7). The CUDA→HIP single-source pattern is proven (F2). Writing portably from day one is what stops the brief's "AMD in phase 4" from turning into a rewrite. Concrete rules: no inline PTX in shared kernels; warp/wavefront size as a constant from the capability struct; vendor calls only through a thin `gpu_*` macro or wrapper header; any CUDA-only fast path (e.g. Hopper features) lives in a separate, optional kernel.

**R5, platform scope: Option C (tiers). Confidence: high.**

| Tier | Platforms | Status |
|---|---|---|
| 1 (v1, tested every release) | Linux x86-64 CPU (AVX2, AVX-512 where present); NVIDIA Turing (T4) to Ada/Hopper | Built and tested |
| 1b (v1, best effort) | ARM64 CPU via reused kernels (KleidiAI or BLAS); Windows x86-64 CPU + CUDA | Built; tested when hardware is available |
| 2 (from phase 2-4) | AMD ROCm (MI300X; RDNA3/4 if a card is available) | HIP build in CI; run at milestones |
| 3 (later, plugin) | Apple Metal; Vulkan (cross-vendor); Intel SYCL | Interface-ready only |
| Not planned | OpenVINO, QNN, TensorRT as model-level plugins | Possible "model backend" plugin; never v1 |
| Never | Pre-Turing NVIDIA (Maxwell/Pascal/Volta) | CUDA 13 cannot target them [S2] |

The brief's own rule ("don't promise universal compatibility; define a tested matrix") outweighs its wish list here. The owner cannot test Intel GPU, Apple or Qualcomm (F7). OpenVINO and QNN take whole compiled models, which a kernel-level engine can't simply plug in (F1).

**Backend interface (proposed shape for the PRD).** Two layers, modelled on ggml [S5] and ONNX Runtime [S8], not on the brief's single class:

```cpp
// Layer 1: device (one per physical device), loaded from a shared library
struct DeviceInfo { std::string name, arch; DeviceKind kind; /* CPU, GPU, IGPU */
                    size_t total_mem; Caps caps; /* bf16, fp8, warp_size, smem, ... */
                    std::string driver_version, runtime_version; };
class Device {
  virtual DeviceInfo info() = 0;
  virtual MemInfo    mem_info() = 0;                        // free / total now
  virtual Buffer*    alloc(size_t bytes, BufferUse use) = 0; // weights | kv | scratch | host_pinned
  virtual Stream*    create_stream() = 0;
  virtual Event*     create_event() = 0;
  virtual void       copy_async(Buffer* dst, const Buffer* src, size_t n, Stream*) = 0;
  virtual Status     last_error() = 0;                       // sticky errors -> worker restart (domain 11)
};
// Layer 2: operator registry, one entry per (op, device kind, dtype, impl)
struct KernelEntry { OpKind op; DeviceKind dev; DTypeSet dtypes;
                     bool (*supports)(const Caps&, const OpDesc&);
                     void (*launch)(const OpArgs&, Stream*); const char* impl; /* "own" | "flashattn" ... */ };
```

The model runner (domain 2) builds each step as a list of ops. Kernel choice is decided once at load time from `supports()`, then fixed. No per-token dispatch. Unsupported op + dtype + device fails at load time with a clear message. A model-level `ModelBackend` (load whole model → `step()`) can be added later for OpenVINO/QNN/TensorRT without touching layer 1.

**Fallback policy.** The device is chosen explicitly (`--device cuda:0 | cpu | auto`). `auto` picks a GPU if present and logs the choice. If the chosen device is missing → refuse to start. If the model's dtype is not supported (BF16 on T4) → refuse, unless the user passes an explicit `--dtype fp16`, and then log it. Never move a running model to CPU silently. This follows the brief's domain 11 rule.

### Reuse / abstract / build

| Component | Decision | What exactly | Why |
|---|---|---|---|
| GEMM (NVIDIA / AMD) | **Reuse** | cuBLAS(Lt), hipBLAS(Lt) | Competitive GEMM is a project of its own (D7); own GEMM only as a later learning comparison |
| CPU matmul / quantised dot products | **Reuse** | oneDNN or OpenBLAS (x86), KleidiAI (ARM); ZenDNN optional | Mature, licence-friendly, already used by llama.cpp/ORT [S6, S12, S14] |
| Collective comms | **Reuse** (later) | NCCL / RCCL | Brief: never build comms; multi-GPU not v1 |
| Device detection and monitoring | **Reuse APIs, build the wrapper** | CUDA runtime + NVML, HIP + amd-smi, CPUID/HWCAP | Small code, big diagnostic value |
| Backend interface (Device, Buffer, Stream, Event) | **Build (abstract)** | Two-layer interface above | The core of the brief's architecture; small; modelled on ggml |
| Op/kernel registry and capability-based selection | **Build** | Per-op entries with `supports()` | Enables R2's "own + reused side by side" |
| GPU memory allocator (weights, KV blocks, scratch) | **Build** | Allocate once at start-up, sub-allocate; caching for scratch | LLM-specific; key learning; domain 5 builds on it |
| Pinned host buffers and async copies | **Build on vendor APIs** | `cudaHostAlloc`/`hipHostMalloc`, streams, events | Thin layer |
| LLM-specific kernels (RMSNorm, RoPE, SiLU-mul, sampling, KV write, baseline paged attention) | **Build** | CUDA C++ written HIP-portable | Learning goal; covers T4 and AMD gaps (F3) |
| Fast attention on Ampere+/Hopper | **Reuse, optional** | FlashAttention / FlashInfer behind the registry (licences checked in domain 15) | State of the art; not worth rebuilding |
| CUDA→HIP portability layer | **Build** (small) | Macro/wrapper header, as llama.cpp does | Makes R4 option C cheap |
| Dynamic backend loading | **Build** (small) | `dlopen` per backend library | One binary runs with or without GPU drivers [S6] |
| Metal, Vulkan, SYCL backends | **Defer** | Interface-ready | Not testable on budget |
| OpenVINO, QNN, TensorRT | **Skip for v1** | Possible model-level plugin later | Graph-level runtimes; untestable; version-locked binaries [S13] |

## Impact on the PRD
**Requirements to add or change**
- Compatibility matrix with tiers as in the R5 table. Explicitly drop Intel GPU, Apple Metal and Qualcomm NPU from v1. List pre-Turing NVIDIA as never supported (CUDA 13).
- Minimum NVIDIA arch = Turing (sm_75). Build targets at least sm_75, sm_80, sm_86, sm_89, sm_90. Minimum driver = the one the chosen CUDA version needs (≥ 580 for CUDA 13.x).
- AMD target for v1-phase-4: gfx942 (MI300X) validated; HIP build compiled in CI from phase 1 or 2.
- Backend interface requirement: the two-layer Device + op-registry contract; vendor libraries loaded at run time; load-time capability check per op and dtype.
- Device report command (e.g. `tinyserve devices`): lists devices, arch, memory, driver/runtime versions, capability flags, topology. Also exposed in health/metrics (domain 12).
- Fallback requirement: explicit device selection; refuse on missing device or unsupported dtype; no silent precision change.
- Memory requirement: pre-allocation at start-up with a configurable memory fraction; no device malloc on the per-token path.
- Test hardware plan: Kaggle T4 (and 2× T4 for multi-device tests) for CI-like runs; rented RTX 3090/4090 for daily GPU dev; MI300X and H100 only for milestone runs. Budget line in the PRD.

**Requirements to drop or soften**
- "NVIDIA and AMD from the start" becomes "NVIDIA first, HIP-portable, AMD validated at milestones".
- Any wording that implies Intel GPU, Apple or NPU support in v1.

**Risks**
- HIP portability rots if it is not compiled continuously. Mitigation: HIP compile job early (ROCm toolchain in a container). Whether hipcc can build without an AMD GPU in CI needs checking (believed yes; unverified).
- MI300X (wave64, CDNA) differs from RDNA (wave32). Validating on one doesn't cover the other.
- Rental prices and availability move daily (marketplace data); MI300X has very few sellers.
- Kaggle/Colab quotas are not guaranteed and may change (S18).
- T4's lack of BF16 forces FP16 conversions on the free GPU, which can change outputs; needs an accuracy check in domain 14.
- CUDA 13 dropped Pascal, so the Kaggle P100 option is unusable with a CUDA 13 build.

**Open questions**
- Which CUDA version will the Kaggle T4 image provide, and can a self-built CUDA 13.x binary run there (driver ≥ 580)? Unverified; test in the first GPU session.
- Does the owner want Windows + CUDA in Tier 1 or 1b? (Domain 10.)
- Are FlashAttention / FlashInfer licences and binary sizes acceptable as optional dependencies? (Domain 15.)
- Is any AMD consumer card (RX 7900 XTX / RX 9070) rentable anywhere at low cost? None found on Vast.ai today.
- Current terms of AMD Developer Cloud free credits (page did not load).

**Unverified claims in this note**
- MLX 0.32.x as latest release; QAIRT 2.47 as latest; Intel Max GPU $0.39/hr; Hot Aisle $2.99/hr; Colab T4 burn rate; that hipcc compiles without an AMD GPU present; the exact API function names in F4 other than those in S5 and S19 (standard and long-stable, but not re-fetched today).
