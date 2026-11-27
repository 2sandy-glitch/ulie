# Domain 10: Deployment and environment compatibility

**Priority:** High · **Status:** ✅ researched 2026-11-24 (draft, awaiting owner review) · **Feeds PRD sections:** Backends and compatibility matrix; Deployment

Scope as given: [brief.md, domain 10](../brief.md). This note holds the analysis.

## Plain-English summary
- **The GPU driver is the user's job; everything above it is ours.** NVIDIA, AMD and Intel all work the same way in containers: the host has the kernel driver, the container brings the user-space libraries. Our engine must check the driver version at start-up and explain clearly when it is too old.
- **CUDA 13 needs driver 580 or newer and dropped pre-Turing GPUs.** The free T4 (Turing, sm_75) is still supported. The old Kaggle P100 (Pascal) is not. Building for both CUDA 12.9 and CUDA 13.x keeps old drivers working. llama.cpp ships both builds, so this is a known, workable pattern.
- **AMD (ROCm) is real but narrower.** It is mainly for Linux Instinct cards and recent Radeons (RDNA3/RDNA4). Windows and WSL2 get a subset, with no RCCL and no MIOpen on Windows. No free AMD GPUs exist, and the owner's laptop iGPU (gfx1035) is not on AMD's support list. That is the main reason to do **CUDA first, with kernels written so HIP can port them later** (R4).
- **Ship one binary per backend and choose CPU code at run time.** Modern CPUs differ (AVX2, AVX-512, AMX on x86; NEON, SVE on ARM). llama.cpp builds several CPU variants and picks the best one when it starts. We should copy that idea, at a smaller scale.
- **Configuration: flags first, plus one optional config file using the same names.** vLLM does this with YAML. CLI11, the flag parser we would use anyway, reads TOML files natively (R10).
- **Docker is a "Must" for Linux (CPU + CUDA images). Kubernetes is a "Later" example** with probes, not an operator or Helm chart (R11). Note that Kaggle and Colab cannot run Docker images, so testing images needs a cheap rented pod (RunPod L4 from $0.44/h, checked 2026-11-24).
- **Deployment evidence favours a native core binary with no Python needed to run it** (R1, deployment side only). Python serving images are 7–15 GB. A C++ binary can be a few hundred MB. It also makes "no admin rights" and "air-gapped" easy. Whether to write the *server* in Python first is decided mainly by Domains 9 and 1.
- **Promise a small tested matrix, not "runs everywhere".** Tier 1 is Linux x86-64 with CPU and NVIDIA (Turing or newer). Everything else is Tier 2/3 or "later", and the engine must refuse unsupported setups with a clear message.

## Questions to answer
- CUDA and ROCm version matrices; driver compatibility rules
- Ubuntu/Debian, Windows (native + WSL2), macOS specifics
- Docker with GPU passthrough (NVIDIA Container Toolkit, ROCm containers); Kubernetes device plugins
- CPU instruction sets (AVX2, AVX-512, AMX, NEON) and runtime dispatch
- Cross-compilation; ARM64; installation without admin rights; offline and air-gapped installs
- How unsupported combinations fail with clear diagnostics
- Configuration format: flags vs YAML vs TOML (R10); Docker/Kubernetes order (R11); what deployment says about R1, R4, R5

## Sources to start from
- CUDA and ROCm release notes and compatibility docs
- NVIDIA Container Toolkit; Kubernetes device plugins
- llama.cpp build matrix

**Sources actually used (all checked 2026-11-24):**

| # | Source | Used for |
|---|---|---|
| S1 | [CUDA Toolkit release notes (13.5)](https://docs.nvidia.com/cuda/cuda-toolkit-release-notes/index.html) | Versions, driver branches, deprecations |
| S2 | [CUDA forward compatibility](https://docs.nvidia.com/deploy/cuda-compatibility/forward-compatibility.html) | cuda-compat rules, which GPUs |
| S3 | [CUDA installation guide, Linux (13.5)](https://docs.nvidia.com/cuda/cuda-installation-guide-linux/index.html) | Supported distros, runfile install |
| S4 | [NVIDIA blog: GPU architecture support guide](https://developer.nvidia.com/blog/navigating-gpu-architecture-support-a-guide-for-nvidia-cuda-developers) | Pre-Turing removal in CUDA 13.0 |
| S5 | [CUDA on WSL user guide](https://docs.nvidia.com/cuda/wsl-user-guide/index.html) | WSL2 rules and limits |
| S6 | [ROCm compatibility matrix (10.2.0)](https://rocm.docs.amd.com/en/latest/compatibility/compatibility-matrix.html) | ROCm OS/GPU matrix |
| S7 | [ROCm release history](https://rocm.docs.amd.com/en/latest/release/versions.html) and [Phoronix: ROCm 7.14 → 10.0](https://phoronix.com/news/AMD-ROCm-10.0) | Version numbering |
| S8 | [HIP SDK for Windows: components](https://rocm.docs.amd.com/projects/install-on-windows/en/latest/reference/component-support.html), [system requirements](https://rocm.docs.amd.com/projects/install-on-windows/en/latest/reference/system-requirements.html) | Windows subset |
| S9 | [ROCm on WSL how-to](https://rocm.docs.amd.com/projects/radeon-ryzen/en/latest/docs/install/installrad/wsl/howto_wsl.html) | WSL2 support |
| S10 | [ROCm in Docker](https://rocm.docs.amd.com/projects/install-on-linux/en/latest/how-to/docker.html) | `/dev/kfd`, `/dev/dri`, AMD Container Toolkit |
| S11 | [NVIDIA Container Toolkit install guide](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html), [supported platforms](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/supported-platforms.html), [1.20.1 release notes](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/1.20.1/release-notes.html) | Docker GPU passthrough, CDI |
| S12 | [Kubernetes v1.34: DRA GA](https://kubernetes.io/blog/2025/09/01/kubernetes-v1-34-dra-updates/), [Kubernetes 1.36 release](https://kubernetes.io/releases/1.36/), [NVIDIA DRA driver docs](https://docs.nvidia.com/datacenter/cloud-native/gpu-operator/26.7/dra-intro-install.html) | K8s GPU scheduling |
| S13 | [AMD k8s device plugin](https://instinct.docs.amd.com/projects/k8s-device-plugin/en/latest/index.html), [AMD GPU Operator 1.5.0](https://rocm.blogs.amd.com/software-tools-optimization/gpu-operator-1.5.0/README.html) | AMD on K8s |
| S14 | [Intel device plugins: GPU plugin README](https://www.github.com/intel/intel-device-plugins-for-kubernetes/blob/main/cmd/gpu_plugin/README.md) | Intel on K8s |
| S15 | [llama.cpp build docs](https://github.com/ggml-org/llama.cpp/blob/master/docs/build.md), [releases (b12651)](https://github.com/ggml-org/llama.cpp/releases), [server README](https://raw.githubusercontent.com/ggml-org/llama.cpp/HEAD/tools/server/README.md) | Build matrix, dispatch, env vars |
| S16 | [oneDNN CPU dispatcher control](https://uxlfoundation.github.io/oneDNN/dev_guide_cpu_dispatcher_control.html) | x86 ISA levels |
| S17 | [AWS Graviton technical guide](https://aws.github.io/graviton/) | ARM SVE/SVE2 |
| S18 | [vLLM serve args (`--config`)](https://docs.vllm.ai/en/latest/configuration/serve_args.html), [vLLM Docker deployment](https://docs.vllm.ai/en/latest/deployment/docker/), [vllm-openai tags](https://hub.docker.com/r/vllm/vllm-openai/tags) | Config precedence, image sizes |
| S19 | [CLI11](https://github.com/CLIUtils/CLI11), [toml++](https://github.com/marzer/tomlplusplus), [yaml-cpp](https://github.com/jbeder/yaml-cpp) | Config libraries |
| S20 | [RunPod pricing](https://www.runpod.io/pricing), [GCP T4 end of support](https://docs.cloud.google.com/compute/docs/eol/t4-eos) | GPU rental cost, T4 lifetime |
| S21 | [Hugging Face hub env vars](https://huggingface.co/docs/huggingface_hub/package_reference/environment_variables), [CMake FetchContent](https://cmake.org/cmake/help/latest/module/FetchContent.html), [Ollama Linux install](https://docs.ollama.com/linux) | Offline, vendored builds, installs |
| S22 | [PEP 817 wheel variants](https://peps.python.org/pep-0817/) | Python GPU packaging status |

## Findings

### F1. NVIDIA CUDA: versions and driver rules
| Fact | Detail | Source (checked 2026-11-24) |
|---|---|---|
| Latest toolkit | CUDA **13.5** (driver branch R620). 13.0 → R580, 13.1 → R590, 13.2 → R595, 13.3 → R610, 13.4 → R615 | S1 |
| Driver floor by major | 13.x needs driver **≥ 580**; 12.x needs ≥ 525; 11.x needs ≥ 450. Inside one major, older drivers run newer minors ("minor version compatibility"), but some features are missing | S1 |
| Driver no longer bundled | Not in the toolkit on Windows from 13.1, and on Linux from 13.4 | S1, S5 |
| Pre-Turing dropped | CUDA 13.0 removed offline compilation **and library support** for compute capability < 7.5 (Maxwell, Pascal, Volta). NVIDIA's advice for those GPUs: stay on CUDA 12.9 + driver branch 580 | S4 |
| Forward compatibility | The `cuda-compat` package lets a newer toolkit run on an older driver, but **only on data-centre GPUs, some NGC-ready RTX cards and Jetson**. Not on GeForce | S2 |
| Linux distros (13.5, x86-64) | Ubuntu 22.04 / 24.04 / 26.04, Debian 12 (deprecated; dropped after 13.5) and 13, RHEL/Rocky/Alma 8–10, SLES 15 SP6+/16, Fedora 44, Amazon Linux 2023, Azure Linux 3. arm64 (SBSA): Ubuntu, Debian, RHEL, SLES and others | S3 |
| No-root toolkit install | The runfile only needs root for system paths or the `/usr/local/cuda` symlink. `--toolkitpath` sets a custom location. The guide does not say outright that this works without root: **partly verified** | S3 |
| T4 lifetime | GCP stops supporting T4 on **2027-08-01**. Suggested replacement: L4 (Ada, sm_89) | S20 |

**What this means here:** the T4 (sm_75) is the oldest GPU CUDA 13 supports. That is fine for now, but Turing could be dropped next (NVIDIA hints at this; **unverified**). If Kaggle/Colab drivers are older than 580, CUDA 13 binaries **will not run there** out of the box. The T4 is a data-centre GPU, so the `cuda-compat` package might bridge the gap, but that is **unverified on Kaggle/Colab**. The Kaggle/Colab driver versions themselves are **unverified**: the first GPU session must record `nvidia-smi` output. A secondary source says Kaggle retired the P100 on 2026-09-15 (**unverified**; [AIMultiple](https://aimultiple.com/gpu-cluster)).

### F2. AMD ROCm: versions and support
| Fact | Detail | Source (checked 2026-11-24) |
|---|---|---|
| Version numbering | ROCm jumped from 7.x to **10.0** (Aug 2026). 7.9–7.13 were previews, 7.14 was stable, and both are built with "TheRock". Latest: **10.2.0 (2026-11-18)**. A 7.14.1 point release also shipped in Sep 2026 | S7 |
| Instinct (Linux only) | MI350 (gfx950), MI300 (gfx942), MI200 (gfx90a), MI100 (gfx908). Ubuntu, RHEL, SLES, plus Debian/Oracle/Rocky on some series | S6 |
| Radeon (Linux + Windows) | RDNA4 (gfx1200/1201), RDNA3 (gfx1100–1102), RDNA2 Pro W6000 (gfx1030). Ubuntu, RHEL and Windows 11 25H2 | S6 |
| Ryzen APUs | gfx1103, gfx1150–1153 only. **The owner's Ryzen 7 7735HS iGPU (Radeon 680M, gfx1035) is not listed** | S6; local `/proc/cpuinfo` |
| Windows (HIP SDK) | Math libraries, including hipBLASLt (gfx1101 from 6.4.2), are available. **RCCL, MIOpen and rocprof are Linux-only**. RDNA2 and older are not supported | S8 |
| WSL2 | Production support since Adrenalin 26.2.2 + ROCm 7.2.1 (ROCDXG) for RX 9000 / RX 7900 / W7000 class cards. AMD says native Windows ROCm (beyond the HIP SDK) has no path yet *(Correction 2026-11-27, from the cross-check: ROCm 10.2.0 lists **Windows 11 25H2 as supported for Radeon GPUs and Ryzen APUs**, not Instinct; PyTorch on Windows only for some gfx targets. [Release notes](https://rocm.docs.amd.com/en/docs-10.2.0/about/release-notes.html).)* | S9 |
| Docker | Pass `--device /dev/kfd --device /dev/dri` (or single `renderD*` nodes). The host needs only the `amdgpu` kernel driver. The AMD Container Toolkit adds CDI injection (optional) | S10 |

**What this means here:** AMD is a solid Linux target on Instinct (rentable) and RDNA3/4 (consumer). It cannot be tested for free. The owner's own hardware cannot run ROCm.

### F3. Intel GPU, Apple, ARM, edge
| Platform | Facts | Source (checked 2026-11-24) |
|---|---|---|
| Intel GPU | Containers pass `/dev/dri` and add the host's `render` group. K8s resources are `gpu.intel.com/i915` or `gpu.intel.com/xe` (one kernel driver per node). Arc B580 in Docker has user reports of Level Zero failures (**anecdotal**) | S14, [Intel forum](https://community.intel.com/t5/Intel-Distribution-of-OpenVINO/OpenVINO-from-openvino-ubuntu20-dev-latest-does-not-detect/m-p/1690355) |
| Intel / cross-vendor in llama.cpp | SYCL, OpenVINO (CPU/GPU/NPU) and **Vulkan** backends. Vulkan runs on NVIDIA, AMD and Intel GPUs, including iGPUs | S15 |
| macOS | No CUDA on macOS. llama.cpp enables Metal by default there and ships macOS arm64 and x64 builds | S15 |
| ARM64 Linux | Graviton3 has SVE, Graviton4/5 have SVE2 and SVE (Graviton4 vector width: sources conflict, 128-bit most likely, **unverified**). llama.cpp ships Ubuntu arm64 CPU, Vulkan and CUDA 13.5 builds | S17, S15 |
| Edge / mobile | llama.cpp ships Android arm64 builds and Snapdragon (Adreno GPU, Hexagon NPU) builds. KleidiAI micro-kernels for AArch64 | S15 |

### F4. Windows native vs WSL2
| Topic | Native Windows | WSL2 | Source (checked 2026-11-24) |
|---|---|---|---|
| NVIDIA | CUDA + MSVC 2022 work (llama.cpp ships win-x64 CUDA 12.4 and 13.5 zips with DLLs) | Windows driver only; **never install a Linux driver inside WSL**. Standard `cuda-toolkit` package from 13.4 | S15, S5 |
| WSL2 limits | – | Limited pinned memory, partial unified memory, partial NVML (no GPU utilisation query), Docker only with `--gpus all`, GeForce/RTX in WDDM mode only (no data-centre GPUs) | S5 |
| AMD | HIP SDK subset (F2) | RX 7900 / 9000 class | S8, S9 |
| Multi-GPU comms | NCCL has no official Windows build (forum answers + Linux-only install guide; **not confirmed by an official statement**) | Works as Linux | [NVIDIA forum](https://forums.developer.nvidia.com/t/nccl/144995) |
| Triton | Not official; community `triton-windows` wheels exist (up to 3.8.0.post29) | Works | [triton-windows](https://github.com/triton-lang/triton-windows/releases) |

### F5. Containers and Kubernetes
| Fact | Detail | Source (checked 2026-11-24) |
|---|---|---|
| NVIDIA Container Toolkit | Install guide pins **1.20.2**. Supports Docker, containerd, CRI-O and Podman. Rootless Docker is supported (with `no-cgroups`). Since 1.18 the default mode is **just-in-time CDI**; legacy mode is deprecated. Supported platforms list is Linux only (Ubuntu 22.04–26.04, RHEL 8–10, Debian 11, Amazon Linux, others) | S11 |
| How passthrough works (all vendors) | The host kernel driver stays on the host. The runtime injects device nodes and driver user-space libraries (NVIDIA) or you pass device nodes (AMD `/dev/kfd` + `/dev/dri`, Intel `/dev/dri`). The image carries the CUDA/ROCm runtime libraries | S10, S11, S14 |
| Kubernetes version | 1.36 "Haru" released 2026-04-22; 1.36.5 is the latest patch I found. A 1.37 may exist (**unverified**) | S12 |
| GPU scheduling | **Dynamic Resource Allocation (DRA) is GA since 1.34.** NVIDIA's DRA driver moved to kubernetes-sigs (v0.5.0 in GPU Operator 26.7) and needs K8s ≥ 1.34.2 and driver ≥ 580. A cluster uses either the classic device plugin (`nvidia.com/gpu`) or DRA, not both | S12 |
| AMD on K8s | Device plugin exposes `amd.com/gpu`. GPU Operator 1.5.0 adds a DRA driver (exclusive with the device plugin) and manages ROCm 7.2.1 | S13 |
| LLM routing on K8s | Gateway API Inference Extension (InferencePool) is marked GA in its README. llm-d and KServe build on it. These route to engines that expose metrics such as queue length and KV-cache use | [GAIE README](https://raw.githubusercontent.com/kubernetes-sigs/gateway-api-inference-extension/main/README.md) |
| Image sizes (comparison) | vLLM `cu130` image about **7.1–7.3 GB** compressed (amd64). ROCm nightlies **9.7–15.7 GB** | S18 |

### F6. CPU instruction sets and run-time dispatch
| ISA family | Where it appears | Notes | Source (checked 2026-11-24) |
|---|---|---|---|
| AVX2 + FMA + F16C | Practically every x86-64 since about 2015, **including the owner's Ryzen 7 7735HS** (no AVX-512; checked locally) | The safe x86 baseline | local `/proc/cpuinfo` |
| AVX-512 (+VNNI, BF16) | Xeon since Skylake-SP, AMD Zen 4/5. Not on most Intel client CPUs | oneDNN orders levels AVX2 → AVX2_VNNI → AVX512_CORE → … → AVX10_2 | S16 |
| AMX (tile matrix ops) | Xeon Sapphire Rapids and newer (oneDNN level `AVX512_CORE_AMX`, alias `AVX10_1_512_AMX`) | Big int8/bf16 GEMM speed-ups; needs OS permission (Linux `arch_prctl`, **not re-checked**) | S16 |
| NEON | Every AArch64 CPU | The ARM baseline | S17 |
| SVE / SVE2 / SME | Graviton3 (SVE), Graviton4/5 (SVE2) | Vector length differs per chip, so code must be length-agnostic | S17 |

**How others dispatch:** oneDNN JIT-generates code for the detected ISA and lets you cap it with `ONEDNN_MAX_CPU_ISA` (S16). llama.cpp's `GGML_BACKEND_DL` + `GGML_CPU_ALL_VARIANTS` builds several CPU backends as shared libraries (for example `libggml-cpu-alderlake.so`), scores each against the CPU at start-up and loads the best one. `GGML_NATIVE` is rejected in that mode ([llama.cpp CMake](https://huggingface.co/datasets/echodict/llama.cpp/blob/main/ggml/src/CMakeLists.txt), [issue #17491](https://github.com/ggml-org/llama.cpp/issues/17491); secondary mirrors, checked 2026-11-24). A known trap: the variant libraries must sit next to the executable, or the CPU backend fails to load (issue #17491).

### F7. Build matrix and cross-compilation: what llama.cpp proves is possible
Release **b12651** (23 Nov 2026) ships **40 assets** (S15, checked 2026-11-24):
- Linux x64: CPU, Vulkan, CUDA 12.8, CUDA 13.5, ROCm 10.0, OpenVINO, SYCL FP32/FP16.
- Linux arm64: CPU, Vulkan, CUDA 13.5.
- Windows x64: CPU, CUDA 12.4, CUDA 13.5, Vulkan, OpenVINO, SYCL, ROCm 10.0. Windows arm64: CPU, CUDA 13.5, Vulkan, OpenCL Adreno.
- macOS arm64 and x64, iOS, Android, s390x.

Cross-compilation (S15): Android via the NDK toolchain file, Windows-on-ARM from x64 via a Clang toolchain file. `GGML_NATIVE=OFF` is required when cross-compiling. This is a project with many maintainers. For one developer the lesson is the **pattern** (CMake presets, a CUDA 12 + CUDA 13 pair, CPU variants), not the breadth.

### F8. No-admin install and air-gapped use
| Aspect | Evidence | Source (checked 2026-11-24) |
|---|---|---|
| GPU drivers always need admin | Driver install is a system change on every OS (implied by S3, S5, S10) | S3, S5, S10 |
| User-space engine install | llama.cpp ships plain zip/tar archives with the CUDA DLLs inside: unpack and run, no installer. Ollama's documented Linux install extracts into `/usr` with sudo | S15, S21 |
| Python stacks | pip/uv into a venv needs no admin, but GPU wheel selection is still not standardised: PEP 817 wheel variants are not final (PEP 825 provisionally accepted Oct 2026) | S22 |
| Offline at run time | HF tooling has `HF_HUB_OFFLINE=1`: no HTTP calls, cached files only, error if missing | S21 |
| Offline builds | CMake `FETCHCONTENT_FULLY_DISCONNECTED` and `FETCHCONTENT_SOURCE_DIR_<NAME>` build from pre-fetched sources (CMake 4.5.1 docs) | S21 |
| Containers air-gapped | `docker save` / `docker load` of a pinned image (standard Docker; **not re-checked**) | – |

### F9. Configuration: what engines actually do
| Engine | Mechanism | Precedence | Source (checked 2026-11-24) |
|---|---|---|---|
| vLLM | Long flags; `--config file.yaml` whose keys are the long flag names | CLI > config file > defaults | S18 |
| llama.cpp server | Flags; every flag also has an env var `LLAMA_ARG_*`; an INI preset file for router mode; JSON for UI/MCP settings | CLI > env | S15 |
| Ollama | Environment variables (set via systemd overrides on Linux) | – | S21 |
| Kubernetes | Passes `args:` and `env:` to containers, or mounts a ConfigMap as a file | – | general K8s practice |

| Library (C++) | Version | Licence | Notes | Source (checked 2026-11-24) |
|---|---|---|---|---|
| CLI11 | (version not shown on README) | BSD | Header-only flag parser; **reads TOML (and INI) config files** and `->envname()` env vars; CLI beats env | S19 |
| toml++ | 3.5.1 | MIT | TOML 1.1, C++17, header-only | S19 |
| yaml-cpp | 0.9.0 | MIT | YAML 1.2; old 0.3 API stops getting fixes in 2026 | S19 |

YAML trade-off: YAML is the language of Kubernetes and Helm and vLLM's choice, but it has more ways to go wrong (indentation, implicit types). TOML is simpler and has fewer surprises, but it is less familiar to ops people and awkward for deep nesting. JSON has no comments. For a flat list of engine settings, all three work. This is judgement, not a measured fact.

### F10. Testability with the owner's resources
| Target | Where it can be tested | Cost |
|---|---|---|
| Linux x86-64 CPU (AVX2) | Owner's laptop (Ubuntu 26.04) | Free |
| AVX-512 / AMX CPU | Cloud VM (for example AWS/GCP Sapphire Rapids), by the hour | Low (**prices not checked**) |
| ARM64 CPU | Graviton VM, or QEMU locally (slow) | Low (**not checked**) |
| NVIDIA T4 | Kaggle / Colab notebooks (no Docker, no root daemon; **not re-checked**) | Free |
| NVIDIA L4 / 4090 / A100 in a container | RunPod pods run your own image: L4 $0.44/h, RTX 4090 $0.34/h, A100 80GB $1.19–1.39/h (community cloud) | S20 |
| AMD MI300X | Some marketplaces, median ~$2.72/h per a secondary index ([AIMultiple](https://aimultiple.com/cloud-gpu-pricing), **secondary**). RunPod's pricing page lists no AMD GPUs *(Correction 2026-11-27, from the cross-check: RunPod's MI300X page lists **$2.39/GPU-hr on Secure Cloud**. [RunPod MI300X](https://www.runpod.io/gpu-models/mi300x).)* | S20 |
| Windows native | Owner has no Windows machine (**assumed; owner to confirm**). GitHub Actions Windows runners (CPU) | Free for CI (**not checked**) |
| Docker locally | Docker is installed, but the owner's notes say it currently needs sudo. Rootless Docker would fix that | Free |

## Options

### R1 (deployment side only): how the shipped engine runs
| Option | Deploy footprint | No-admin / air-gapped | Windows | Effort | Learning value |
|---|---|---|---|---|---|
| A. All C++, one binary, no Python at run time (D6) | Small (binary + CUDA libs, a few hundred MB; **estimate**) | Easy: unzip and run | Native, as llama.cpp shows | Highest (server plumbing by hand) | High |
| B. C++/CUDA core library + Python server (brief) | Python + deps; vLLM-class images are 7–15 GB (F5) | venv works without admin; offline needs a wheelhouse | Python on Windows is fine, but Triton/NCCL are not official there | Lower for the server | Medium; Python serving is a common skill |
| C. C++ core + native server binary as the product; optional Python bindings later (a pip wheel) for notebooks/tests | Small for the product; the wheel is optional | Easy | Native | Medium-high | High, and shows packaging skill |

### R4: GPU backends at start
| Option | Pros | Cons |
|---|---|---|
| A. NVIDIA + AMD from day one (D6) | One HIP-compatible source from the start; shows portability | No free AMD GPU; owner's iGPU unsupported; ROCm adds a second toolchain, matrix and CI image early; doubles debugging before the core works |
| B. CUDA only; AMD in a late phase (brief) | Focus; free T4 testing | Risk of CUDA-only habits (inline PTX, warp-size 32 assumptions, CUDA-only libraries) that make porting costly |
| C. CUDA first, written HIP-portable (thin `gpu_*` macro layer, no inline PTX in the core path, warp size as a constant), plus a **compile-only ROCm CI job** from early on; real AMD runs on a rented GPU at a milestone | Keeps portability honest at low cost; AMD numbers come later | Compile-only CI does not catch run-time bugs; wave64 (Instinct) vs wave32 (RDNA) differences show up only on real hardware |

### R5: platform scope
| Option | Description |
|---|---|
| A. NVIDIA, AMD, CPU; Metal later; no Intel/NPU (D6) | Close to what can be tested |
| B. Brief's full list: + Intel GPU/CPU (OpenVINO), Apple Metal/MLX, ARM libraries, Qualcomm NPU | Every item is a separate kernel stack and test machine; not testable by one person on this budget |
| C. Tiers: Tier 1 = Linux x86-64 CPU + NVIDIA (sm_75+). Tier 2 = Linux arm64 CPU, Windows x64 CPU + CUDA, macOS arm64 CPU, Linux AMD ROCm (after the milestone). Tier 3 / later = Metal, Intel GPU, Vulkan, NPUs. The backend interface is designed so these can be added | Honest and extensible |

### R10: configuration
| Option | Pros | Cons |
|---|---|---|
| A. Flags only (+ env for secrets) (earlier decision) | Simplest; matches llama.cpp; K8s passes args easily | Long command lines; hard to keep in git for multi-model setups |
| B. YAML file as the main interface (brief) | Familiar to ops; nested model lists; vLLM-compatible style | Extra dependency (yaml-cpp); YAML pitfalls; two ways to set everything unless designed carefully |
| C. **Flags are the source of truth; every flag also has an env var; one optional config file whose keys are the long flag names.** Precedence: CLI > env > file > defaults. The file format is TOML via CLI11's built-in reader (no extra dependency), with YAML possible later behind the same key names | One schema, three inputs; same idea as vLLM's `--config`; fits Docker (env) and K8s (args/ConfigMap) | Owner must accept TOML instead of YAML, or add yaml-cpp for YAML |

### R11: deployment order
| Option | Description |
|---|---|
| A. Docker images as "Should" (earlier decision) | Risks being left until the end |
| B. Docker first, Kubernetes later (brief) | Matches industry practice; K8s needs no engine changes beyond health/readiness/metrics |
| C. B, made concrete: CPU + CUDA images are **Must** from the first serving milestone; a ROCm image when AMD lands; K8s = an example Deployment + Service + probes, tested on a local kind/minikube cluster with the CPU image; no Helm chart, operator or DRA work in v1 | Testable on owner's resources |

## Recommendation

| # | Recommendation | Confidence |
|---|---|---|
| R1 | **From the deployment angle, keep the shipped engine a native binary with no Python needed at run time (option C).** A Python server first is not ruled out by deployment, but it makes images 10–20× bigger and no-admin/air-gapped/Windows installs harder. Python stays for tools, tests and optional bindings. The final R1 call should weigh Domain 9 (how much faster a Python server ships) and Domain 1. | Medium |
| R4 | **CUDA first, written HIP-portable, with a compile-only ROCm CI job early; real AMD validation on a rented GPU at a later milestone (option C).** This settles the disagreement: the brief is right about order (testability and cost), D6 is right that portability must be built in from the start. | High |
| R5 | **Tiered scope (option C).** Tier 1: Linux x86-64, CPU (AVX2 baseline, AVX-512 variant) + NVIDIA sm_75+. Tier 2: Linux arm64 CPU (NEON), Windows x64 CPU + CUDA, macOS arm64 CPU, Linux ROCm (RDNA3/4, MI300) once validated. Later: Metal, Intel GPU (SYCL/OpenVINO), Vulkan, Qualcomm NPU. Intel CPUs are covered by the CPU backend. Reject the brief's full list for v1, but keep the backend interface open for it. | High |
| R10 | **Flags + env + one optional config file using the same keys (option C), TOML via CLI11.** If the owner prefers YAML for familiarity, use the same design with yaml-cpp; the key point is a single schema, not the file syntax. | Medium |
| R11 | **Docker first and concrete (option C): CPU and CUDA images are Must at the first serving milestone; K8s is an example manifest, Later.** This agrees with the brief and upgrades the earlier "Should". | High |

Further concrete choices:
- **CUDA builds:** two builds, like llama.cpp: **CUDA 12.9** (driver ≥ 525, reaches old drivers) and **CUDA 13.x** (driver ≥ 580, newer GPUs). Fat binary for sm_75, sm_80, sm_86, sm_89, sm_90 plus PTX for the newest arch (exact list to confirm in Domain 1). Decide the default after recording the Kaggle/Colab driver version.
- **CPU builds:** an x86 baseline (AVX2+FMA+F16C) and an AVX-512 variant chosen at start-up with `cpuid`; ARM: NEON baseline. AMX and SVE come later, through a reused library (oneDNN / KleidiAI) rather than own code. Start with 2–3 variants, not llama.cpp's full set.
- **Start-up diagnostics (`tinyserve info` + start-up checks):** print and check the driver version against the runtime it was built for; compute capability against compiled archs; CPU ISA against the build variant; free VRAM/RAM against the model size. Fail with a message that says what is wrong and how to fix it ("driver 535 found; this build needs ≥ 580; use the cuda12 build or update the driver").
- **Packaging:** a tar.gz / zip with `RPATH=$ORIGIN` (Linux) or DLLs next to the exe (Windows); installs anywhere without admin. CUDA library redistribution terms (Attachment A of the CUDA EULA) are **unverified** here and go to Domain 15.
- **Offline:** no network calls at run time by default. Models come from a local path. A separate optional `download` command. Builds support `FETCHCONTENT_FULLY_DISCONNECTED`.

### Reuse / abstract / build
| Component | Approach | Choice | Why |
|---|---|---|---|
| GPU driver, kernel modules | Reuse (out of scope) | User installs NVIDIA / amdgpu / Intel driver | Needs admin; vendor-owned |
| Container GPU passthrough | Reuse | NVIDIA Container Toolkit (CDI), AMD `/dev/kfd`+`/dev/dri` or AMD Container Toolkit | Standard, vendor-maintained |
| Base images | Reuse | `nvidia/cuda:*-runtime-ubuntu24.04`, `rocm/dev-*` (exact tags **unverified**) | Correct libraries; we add only our binary |
| K8s GPU scheduling | Reuse, Later | Device plugins (`nvidia.com/gpu`, `amd.com/gpu`); DRA only if needed | GA and vendor-supported; nothing to build |
| Build system | Reuse | CMake 4.x presets + FetchContent with pinned hashes | Industry standard; offline mode built in |
| Flag / env / config parsing | Reuse | CLI11 (+ TOML reader built in); yaml-cpp only if YAML is chosen | Header-only, permissive licences |
| Device and driver detection | Abstract + build | Thin `Device` interface over the CUDA driver API / HIP / cpuid / sysfs | Small, very educational, and the source of good errors |
| CPU ISA dispatch | Build (small) | 2–3 variants chosen at start-up, llama.cpp-style | Learning value; a small amount of code |
| CPU GEMM for AMX/SVE | Reuse, Later | oneDNN / KleidiAI | Not worth building by hand |
| Diagnostics (`info`, start-up checks) | Build | Own | A key part of the brief ("fail clearly") |
| Dockerfiles, K8s example manifest | Build | Multi-stage, non-root, healthcheck; Deployment + Service + probes | Small, needed for the portfolio |
| Helm chart, operator, DRA driver | Skip (v1) | – | No value at this scale |
| Windows / macOS / arm64 release builds | Defer | CI CPU builds first; GPU Windows build later | Testing cost |
| Intel GPU, Metal, Vulkan, NPU backends | Defer | Backend interface allows them | Not testable now |

## Impact on the PRD
**Requirements to add or change** (draft PRD in [../../prd/deployment.md](../../prd/deployment.md) and [../../prd/backends-and-compatibility.md](../../prd/backends-and-compatibility.md)):
- NFR-D3 (Docker): **Should → Must** for CPU and CUDA images at the first serving milestone. ROCm image when AMD lands. Non-root, `/health` and `/ready` probes, model mounted read-only.
- NFR-D7 (K8s manifest): keep **Later**; add "tested on kind/minikube with the CPU image".
- New: **two CUDA builds (12.9 and 13.x)**, with the minimum driver documented per build.
- New: **CPU variant dispatch** (AVX2 baseline + AVX-512), with a clear error on CPUs without AVX2. A "generic" SSE4.2 build is optional.
- New: **start-up compatibility checks** (driver vs runtime, compute capability vs fatbin, ISA, memory). They fail before loading the model with an actionable message. This extends NFR-D8 (`info`).
- Configuration section: precedence **CLI > env > config file > defaults**; one key schema; config file format TOML (or YAML, owner's choice); unknown keys are errors; the effective config is logged with secrets masked.
- NFR-D4 (offline) and NFR-D5 (no admin): keep as Must. Clarify that "no admin" excludes the GPU driver.
- Compatibility matrix: publish Tier 1/2/3 as in R5; "minimum GPU: Turing (sm_75)"; "Pascal/P100 not supported".
- Build presets: add `rocm-compile-check` to CI from early on (R4).

**Risks**
- Kaggle/Colab drivers may be older than 580, so CUDA 13 builds may not run there (unverified; check in the first session).
- T4 leaves GCP on 2027-08-01, and Turing could be dropped by a future CUDA major: the free test GPU has a limited life.
- ROCm moves fast and renumbers (7.x → 10.x); WSL2/Windows support changes between releases.
- WSL2 limits (pinned memory, NVML) can make benchmarks misleading; never benchmark on WSL2.
- Docker needing sudo on the dev machine blocks local image testing until rootless Docker is set up.
- Container images with CUDA libraries are large; registry pushes and pulls on rented pods cost time and money.

**Open questions for the owner**
1. TOML or YAML for the optional config file (same design either way)?
2. Is Windows native GPU support needed for v1, or is Windows CPU + WSL2 enough?
3. Is a few hours of a rented AMD GPU (around $2–3/h) within budget for the AMD milestone?
4. Which minimum NVIDIA driver to promise: 525 (CUDA 12 build) or 580 (CUDA 13 only)?
5. Does the owner have any Windows or Mac machine for Tier 2 checks?
