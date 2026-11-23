# Domain 15: Licensing and long-term maintainability

**Priority:** Medium · **Status:** ✅ researched 2026-11-24 (draft, awaiting owner review) · **Feeds PRD sections:** Licensing; Roadmap; Architecture (plugins, versioned interfaces)

Scope as given: [brief.md, domain 15](../brief.md). This note holds the analysis.

## Plain-English summary
- **Apache-2.0 for our code is still the right choice.** vLLM, SGLang, TensorRT-LLM, FlashInfer, oneDNN and OpenVINO are all Apache-2.0. It gives a patent grant, and it lets us use almost every library we would want. Nothing found argues for changing D5.
- **No licence stops us from reusing the big kernel libraries.** FlashAttention (BSD-3), FlashInfer (Apache-2.0), CUTLASS (BSD-3), ggml / llama.cpp (MIT), oneDNN (Apache-2.0), Composable Kernel (MIT) and AMD's aiter (MIT) are all permissive. So "own kernels vs reuse" (R2) is a learning and effort question, not a legal one.
- **GPL and AGPL code must stay out of the engine.** Apache-2.0 code can go into GPLv3 projects, but not the other way round. The CUDA licence also forbids using the SDK in a way that puts it under a copyleft licence. A CI licence check keeps GPL/AGPL out.
- **CUDA is free to use and to ship, with conditions.** cudart, cuBLAS and cuBLASLt are on NVIDIA's "redistributable" list. Ship them unmodified, only inside our app, and only for NVIDIA GPUs. ROCm (HIP, hipBLAS, hipBLASLt, rocBLAS, CK) is MIT. Intel oneMKL may be redistributed under Intel's simplified licence.
- **Model licences are the trap, not code licences.** Qwen2.5-3B is "research only" while its 0.5B, 1.5B and 7B siblings are Apache-2.0. Some Mistral models are research-only. Llama needs a Hugging Face login and "Built with Llama" if you ship it. Test with Apache/MIT models (GPT-2, SmolLM2, Qwen2.5-0.5B/1.5B/7B, Qwen3, Gemma 4) and never commit weights to the repo.
- **An SBOM is cheap.** vcpkg writes an SPDX file for every C++ package it installs. Syft turns a Docker image into SPDX or CycloneDX. A `THIRD_PARTY_NOTICES` file plus a per-release SBOM is enough for a project this size.
- **A plugin architecture is worth designing early, but kept simple.** llama.cpp's ggml uses a small C struct with an `api_version` number and a `score()` function to pick the best backend. That is the right size for us: compile-time backends in v0.x, a versioned C plugin interface later.
- **CI is free for public repos, except GPUs.** GitHub's standard Linux, ARM, Windows and macOS runners cost nothing on public repos. GPU runners cost money and need a paid plan, so GPU regression tests run by hand on rented GPUs before each release, with saved results.

## Questions to answer
- Licence of our code (Apache-2.0 chosen; confirm)
- Licences of dependencies and vendor SDKs (CUDA, ROCm, cuBLAS redistribution)
- Model licences for the models we test
- SBOM tooling
- Plugin architecture, versioned interfaces, config migrations, reproducible builds, CI/CD, releases, regression tests
- Added during research: Docker base-image terms; the EU Cyber Resilience Act; name collision for "tinyserve" (R12).

## Sources
Primary sources first. All checked 2026-11-24.

| # | Source | Used for |
|---|---|---|
| S1 | LICENSE files on GitHub: [vLLM](https://github.com/vllm-project/vllm/blob/main/LICENSE), [SGLang](https://github.com/sgl-project/sglang/blob/main/LICENSE), [TensorRT-LLM](https://github.com/NVIDIA/TensorRT-LLM/blob/main/LICENSE), [llama.cpp](https://github.com/ggml-org/llama.cpp/blob/master/LICENSE), [ggml](https://github.com/ggml-org/ggml/blob/master/LICENSE) | Engine licences |
| S2 | LICENSE files: [FlashAttention](https://github.com/Dao-AILab/flash-attention/blob/main/LICENSE), [FlashInfer](https://github.com/flashinfer-ai/flashinfer/blob/main/LICENSE), [CUTLASS](https://github.com/NVIDIA/cutlass/blob/main/LICENSE.txt), [CCCL](https://github.com/NVIDIA/cccl/blob/main/LICENSE), [NCCL](https://github.com/NVIDIA/nccl/blob/master/LICENSE.txt), [oneDNN](https://github.com/uxlfoundation/oneDNN/blob/main/LICENSE), [oneMKL interfaces](https://github.com/uxlfoundation/oneMKL/blob/master/LICENSE), [Composable Kernel](https://github.com/ROCm/composable_kernel/blob/develop/LICENSE), [aiter](https://github.com/ROCm/aiter/blob/main/LICENSE), [OpenVINO](https://github.com/openvinotoolkit/openvino/blob/master/LICENSE) | Kernel and math library licences |
| S3 | LICENSE files: [HF tokenizers](https://github.com/huggingface/tokenizers/blob/main/LICENSE), [sentencepiece](https://github.com/google/sentencepiece/blob/master/LICENSE), [tokenizers-cpp](https://github.com/mlc-ai/tokenizers-cpp/blob/main/LICENSE), [safetensors](https://github.com/huggingface/safetensors/blob/main/LICENSE), [xgrammar](https://github.com/mlc-ai/xgrammar/blob/main/LICENSE), [cpp-httplib](https://github.com/yhirose/cpp-httplib/blob/master/LICENSE), [nlohmann/json](https://github.com/nlohmann/json/blob/develop/LICENSE.MIT), [spdlog](https://github.com/gabime/spdlog/blob/v1.x/LICENSE), [fmt](https://github.com/fmtlib/fmt/blob/master/LICENSE), [googletest](https://github.com/google/googletest/blob/main/LICENSE), [prometheus-cpp](https://github.com/jupp0r/prometheus-cpp/blob/master/LICENSE) | Plumbing library licences |
| S4 | [NVIDIA CUDA Toolkit EULA](https://docs.nvidia.com/cuda/eula/index.html) (v13.5 page) | CUDA redistribution terms, Attachment A |
| S5 | [ROCm licensing page](https://rocm.docs.amd.com/en/latest/about/license.html) | ROCm component licences |
| S6 | [Intel oneMKL licence FAQ](https://www.intel.com/content/www/us/en/developer/articles/tool/onemkl-license-faq.html) | oneMKL redistribution under ISSL |
| S7 | [Docker Hub nvidia/cuda](https://hub.docker.com/r/nvidia/cuda), [NVIDIA forum thread](https://forums.developer.nvidia.com/t/does-the-cuda-docker-container-license-allow-distribution/286430), [GitLab issue #37](https://gitlab.com/nvidia/container-images/cuda/-/issues/37) | CUDA base-image terms |
| S8 | [ASF: GPL compatibility](https://www.apache.org/licenses/GPL-compatibility.html), [ASF third-party licence policy](https://www.apache.org/legal/resolved.html) | Which licences mix with Apache-2.0 |
| S9 | [Hugging Face model API](https://huggingface.co/api/models/Qwen/Qwen2.5-3B-Instruct) (licence field per model), [Qwen2.5-3B LICENSE](https://huggingface.co/Qwen/Qwen2.5-3B-Instruct/blob/main/LICENSE), [Qwen2.5-72B LICENSE](https://huggingface.co/Qwen/Qwen2.5-72B-Instruct/blob/main/LICENSE) | Model licences |
| S10 | [Llama 3.1 Community License](https://dev.meta.ai/llama/llama3_1/license) | Llama duties |
| S11 | [Gemma Terms of Use](https://gemma.ai/resources/terms/) (last modified 1 Apr 2026), [Google OSS blog: Gemma 4 under Apache 2.0](https://opensource.googleblog.com/2026/03/gemma-4-expanding-the-gemmaverse-with-apache-20.html) | Gemma licences |
| S12 | [Mistral AI Research License 0.1](https://mistral.ai/licenses/MRL-0.1.md) | Mistral research-only models |
| S13 | [vcpkg SBOM docs](https://learn.microsoft.com/en-us/vcpkg/reference/software-bill-of-materials), [Syft on pkg.go.dev](https://pkg.go.dev/github.com/anchore/syft), [CycloneDX 1.7 release](https://cyclonedx.org/news/cyclonedx-v1.7-released), [SPDX 3.0.1 spec](https://spdx.github.io/spdx-spec/v3.0.1/front/introduction) | SBOM formats and tools |
| S14 | llama.cpp source: [ggml-backend-impl.h](https://github.com/ggml-org/llama.cpp/blob/master/ggml/src/ggml-backend-impl.h), [ggml-backend-reg.cpp](https://github.com/ggml-org/llama.cpp/blob/master/ggml/src/ggml-backend-reg.cpp), [ggml/CMakeLists.txt](https://github.com/ggml-org/llama.cpp/blob/master/ggml/CMakeLists.txt), [PR #10469](https://github.com/ggml-org/llama.cpp/pull/10469) | Backend plugin design |
| S15 | [ONNX Runtime plugin EP libraries](https://onnxruntime.ai/docs/execution-providers/plugin-ep-libraries.html), [packaging guidance](https://onnxruntime.ai/docs/execution-providers/plugin-ep-libraries/packaging.html) | Plugin ABI design |
| S16 | [vLLM plugin system](https://docs.vllm.ai/en/latest/design/plugin_system.html), [vLLM deprecation policy](https://docs.vllm.ai/en/latest/contributing/deprecation_policy) | Python plugins; deprecation stages |
| S17 | [GitHub Actions billing](https://docs.github.com/en/billing/concepts/product-billing/github-actions), [runner pricing](https://docs.github.com/en/billing/reference/actions-runner-pricing) | CI cost |
| S18 | [Travers Smith on CRA reporting](https://www.traverssmith.com/knowledge/knowledge-container/the-eu-cyber-resilience-acts-vulnerability-and-incident-reporting-requirements-are-now-live/), [OpenSSF CRA guide](https://openssf.org/cra-ebook-pdf) | EU Cyber Resilience Act |
| S19 | [Reproducible Builds: SOURCE_DATE_EPOCH](https://reproducible-builds.org/docs/source-date-epoch/), [Semantic Versioning 2.0.0](https://semver.org/), [Keep a Changelog](https://keepachangelog.com/en/1.1.0/) | Build and release practice |
| S20 | [TinyServe paper, arXiv 2509.12211](https://arxiv.org/html/2509.12211v1) | Name collision (R12) |

## Findings

### 1. Licences of the engines we study
Checked from each repo's LICENSE file (S1), 2026-11-24.

| Engine | Licence | Note |
|---|---|---|
| vLLM | Apache-2.0 | |
| SGLang | Apache-2.0 | |
| TensorRT-LLM | Apache-2.0 | Code is open, but it depends on TensorRT, which is NVIDIA proprietary (unverified for current release terms) |
| llama.cpp / ggml | MIT | Copyright "The ggml authors" |
| ONNX Runtime | MIT | From memory and wide use; the raw LICENSE fetch failed (unverified today) |

The whole field uses permissive licences. An Apache-2.0 engine sits comfortably with all of them. Ideas (algorithms, papers) carry no licence. Copied code does: if we copy a kernel from vLLM, its Apache-2.0 notice comes with it; from llama.cpp, its MIT notice.

### 2. Kernel and library licences
All from LICENSE files (S2, S3) and the ROCm licence page (S5), checked 2026-11-24.

| Component | Licence | Can an Apache-2.0 engine use and ship it? |
|---|---|---|
| FlashAttention (Dao-AILab) | BSD-3-Clause | Yes; keep the notice |
| FlashInfer | Apache-2.0 | Yes |
| CUTLASS | BSD-3-Clause | Yes |
| CCCL (Thrust, CUB, libcu++) | Apache-2.0 (libcu++ with LLVM exception) | Yes |
| NCCL | Apache-2.0, parts BSD | Yes |
| ggml | MIT | Yes |
| oneDNN | Apache-2.0 | Yes |
| oneMKL binaries | Intel Simplified Software License (S6) | Yes, redistribution allowed with notice; no reverse engineering |
| OpenVINO | Apache-2.0 | Yes |
| Composable Kernel (CK) | MIT | Yes |
| aiter (AMD) | MIT | Yes |
| HIP, hipBLAS, hipBLASLt, rocBLAS, MIOpen | MIT (S5, page header "ROCm 10.2.0") | Yes |
| ROCR runtime | University of Illinois/NCSA (S5) | Yes (permissive) |
| RCCL | "Custom" licence (S5) | Read before shipping; not needed for single-GPU |
| HF tokenizers | Apache-2.0 (written in Rust) | Yes; but it brings a Rust toolchain into a C++ build |
| sentencepiece | Apache-2.0 | Yes |
| tokenizers-cpp (MLC) | Apache-2.0 | Yes; wraps HF tokenizers (Rust) and sentencepiece |
| xgrammar | Apache-2.0 | Yes |
| safetensors (reference) | Apache-2.0 | Yes |
| cpp-httplib, nlohmann/json, spdlog, fmt, prometheus-cpp | MIT | Yes |
| googletest | BSD-3-Clause | Yes |
| CLI11 | BSD-3-Clause (from memory; not re-checked today, unverified) | Yes |

Finding: **there is no licence barrier to reusing any mature LLM kernel library.** Every one is permissive. The only items needing care are vendor binaries (cuBLAS, oneMKL), covered next.

### 3. Copyleft: GPL, LGPL, AGPL
- The ASF says Apache-2.0 is compatible with GPLv3 "in one direction only": Apache code may go into GPLv3 projects, but GPLv3 code cannot go into Apache projects. Apache-2.0 is not compatible with GPLv2 at all (S8).
- The ASF puts GPL 1-3, LGPL 2-3 and AGPL 3 in "Category X" for its own projects: not shipped in source or binary form. MPL and EPL are "Category B": binary only, clearly labelled (S8).
- Using a GPL tool during the build (GCC, for example) is fine. Linking GPL code into the engine is not (S8).
- AGPL matters most for a server. Its clause covers users who reach the program over a network, so AGPL code inside a public inference server would force source release of the whole engine (general AGPL-3.0 knowledge; not re-checked in this note).
- The CUDA EULA adds a second reason: the SDK "may not be used in a way that makes it subject to an open source license" that requires source disclosure (S4). A GPL engine that links cuBLAS would conflict with this.

Practical rule: **allow** MIT, BSD-2/3, Apache-2.0, Boost, zlib, ISC, NCSA. **Review** MPL-2.0, LGPL (only as a separate, optional, dynamically loaded part). **Block** GPL, AGPL, SSPL, "Commons Clause" and non-commercial licences.

### 4. Vendor SDKs: CUDA, ROCm, oneAPI
**CUDA** (EULA v13.5 page, S4, checked 2026-11-24):

| Topic | What the EULA says |
|---|---|
| Redistributable files | Attachment A lists them. Includes the CUDA runtime (cudart), cuBLAS and cuBLASLt, cuFFT, cuSPARSE, cuSOLVER, cuRAND, NVRTC, NVTX, CUPTI and some headers. Anything not listed (such as nvcc itself) may not be shipped |
| Conditions | Our app must have "material additional functionality" beyond the SDK; the files are "only accessed by your application"; Linux binaries "not modified in any way"; no shipping the SDK "as a stand-alone product" |
| Hardware | "licensed for you to develop applications only for use in systems with NVIDIA GPUs" |
| Translation | No reverse engineering of SDK output "for the purpose of translating such output artifacts to target a non-NVIDIA platform" |
| Copyleft | The SDK may not be put under a source-disclosure open-source licence |

What this means for us:
- Shipping `libcudart` and `libcublas` inside our Docker image or release archive is allowed.
- Our HIP path is fine: we translate **our own source code** with hipify. We do not translate NVIDIA's compiled output. (My reading, not legal advice.)
- **cuDNN** has its own supplement to the EULA (mentioned on Docker's CUDA image page). We do not plan to need cuDNN (unverified that no dependency pulls it in).

**ROCm** (S5): almost all of it is MIT or NCSA. RCCL has a custom licence. Some profiler and AOCC parts are binary-only under separate terms. Proprietary items come only from repo.radeon.com.

**Intel oneAPI** (S6): oneDNN is Apache-2.0. oneMKL binaries are under the Intel Simplified Software License (ISSL). Intel's FAQ says redistribution is allowed, with no royalties, including in a public container. Redistributions must keep Intel's notice.

**CUDA Docker images** (S7): the images fall under NVIDIA licences, including the NVIDIA Deep Learning Container License; the Dockerfiles themselves are BSD-3. That licence appears to allow publishing a derived image that contains the whole original plus our software. But the exact distribution conditions could not be read, and NVIDIA forum and GitLab threads asking this have no clear official answer. **Unverified.** In practice, large projects publish CUDA-based images (for example vLLM's `vllm/vllm-openai` on Docker Hub), but that is common practice, not proof.

### 5. Model licences
From the Hugging Face model API licence field (S9) and licence texts, checked 2026-11-24.

| Model | Licence | Gated on HF? | Use for tests / public benchmarks? |
|---|---|---|---|
| GPT-2 (openai-community) | MIT | No | Yes |
| SmolLM2-135M-Instruct | Apache-2.0 | No | Yes (tiny, ideal for CPU CI) |
| TinyLlama-1.1B-Chat | Apache-2.0 | No | Yes |
| Qwen2.5-0.5B / 1.5B / 7B-Instruct | Apache-2.0 | No | Yes |
| **Qwen2.5-3B-Instruct** | **Qwen Research License: "non-commercial … research or evaluation purposes only"** | No | Avoid; easy to mix up with its Apache siblings |
| Qwen2.5-72B-Instruct | Qwen License (licence needed above 100M MAU; "Built with Qwen" for derived models) | No | Too big for our budget anyway |
| Qwen3-0.6B / 8B / 30B-A3B | Apache-2.0 | No | Yes (30B-A3B is a good MoE target) |
| Llama 3.1-8B / 3.2-1B-Instruct | Llama 3.1 / 3.2 Community License | **Yes (manual approval)** | OK to run; CI needs an HF token; duties if redistributed |
| Llama 4 Scout | Llama 4 licence | Yes | Too big for our budget |
| Mistral-7B-Instruct-v0.3, Mistral-Small-3.1-24B | Apache-2.0 | No | Yes |
| Ministral-8B-2410, Mistral-Large-2411 | Mistral AI Research License (S12) | No | Avoid: "Research Purposes" excludes anything connected to commercial activity, even testing |
| Gemma 3 family | Gemma Terms of Use (S11) | Yes | OK to run; Google may "restrict (remotely or otherwise)" use; notice duties |
| Gemma 4 (e.g. E2B-it) | Apache-2.0 (S11) | No | Yes |
| Phi-4-mini-instruct | MIT | No | Yes |
| gpt-oss-20b | Apache-2.0 | No | Yes |

Key Llama 3.1 duties, only **if we redistribute** Llama weights or a product that contains them (S10): show "Built with Llama"; ship a copy of the licence and a `Notice` file; follow the Acceptable Use Policy; a model trained from Llama outputs must have a name starting with "Llama"; companies above 700 million monthly users need a separate licence.

Important point: **an inference engine that downloads weights at run time does not redistribute them.** The duties land on whoever ships weights. They land on us only if we bake weights into a Docker image, a test fixture in git, or a CI cache we publish.

### 6. SBOM
- Two standard formats: **SPDX** (latest 3.0.1, S13; 2.3 still most widely produced) and **CycloneDX** (1.7, released October 2025, also ECMA-424, S13).
- **vcpkg** writes an SPDX 2.3 file for every installed package at `<installed>/<triplet>/share/<pkg>/vcpkg.spdx.json`, with source origin and file checksums. It has no CycloneDX output; Microsoft suggests converting with `cyclonedx-cli` (S13).
- **Syft** (Apache-2.0; latest seen v1.57.2, published 16 Nov 2026 per pkg.go.dev, S13) scans directories and container images and writes SPDX and CycloneDX in one run. It finds OS packages and language packages well. It does **not** reliably find C++ libraries pulled in by CMake `FetchContent` or vendored source (my understanding of how Syft catalogers work; unverified for C++ specifically).
- So for a C++ engine the honest SBOM is: vcpkg's SPDX files for C++ deps + Syft over the Docker image for OS and CUDA packages + a hand-kept list for anything vendored.
- The security note (domain 13) already recommends Syft + OSV-Scanner + GitHub attestations. This note agrees and adds the vcpkg piece.

### 7. EU Cyber Resilience Act (CRA)
- Manufacturer reporting duties started 11 September 2026. Duties for "open-source software stewards" apply from 11 December 2027 (S18).
- Open source that is **not monetised** is outside the Act according to Travers Smith (S18). The OpenSSF guide warns that "open source is not exempt" once it is part of a commercial activity (S18).
- For a free, non-commercial portfolio project this is not a requirement. But SBOM, a security policy and a vulnerability-reporting route are exactly what the CRA asks of products, so having them is good practice and good portfolio material. (Legal boundaries: unverified; not legal advice.)

### 8. Plugin architectures in real engines
| Engine | Mechanism | Versioning |
|---|---|---|
| llama.cpp / ggml (S14) | `struct ggml_backend_reg { int api_version; iface; context; }`. Backends either compile in and register at start-up, or build as shared libraries (`GGML_BACKEND_DL`, off by default). `ggml_backend_load_all()` scans a folder and calls each library's `ggml_backend_score()`; score 0 means "not supported here", highest score wins. `GGML_CPU_ALL_VARIANTS` builds one CPU library per instruction set | `GGML_BACKEND_API_VERSION` is **3**. A library with a different number is refused: "incompatible API version" |
| ONNX Runtime (S15) | Plugin "execution provider" = a shared library exporting `CreateEpFactories()` and `ReleaseEpFactory()`. App calls `RegisterExecutionProviderLibrary(env, name, path)`. A factory reports which devices it supports | Stable C API; plugin must **not** ship ORT itself; unregister only after all sessions using it are gone |
| vLLM (S16) | Python entry-point group `vllm.platform_plugins`; `register()` returns the platform class name or `None` if the hardware is absent; must be re-entrant. Used by Intel Gaudi, Ascend and others | Out-of-tree; tied to vLLM's Python API and release cadence |

Lessons:
1. **A plain C struct of function pointers plus a version integer** is the proven pattern for a C++ engine (ggml, ORT). C++ classes across shared-library boundaries break when compilers or standard libraries differ, especially on Windows.
2. **A "score" or "is this hardware present?" probe** lets one binary ship many backends and pick at run time.
3. **Start compiled-in, add dynamic loading later.** ggml had compiled-in backends for a long time before PR #10469 added dynamic loading. The interface came first; loading `.so`/`.dll` files came second.

### 9. Backward compatibility, deprecation, config migration
- **vLLM's deprecation policy** (S16) covers env vars, config files, the OpenAI API and the Python API. Stages: deprecated but works → off by default but can be re-enabled → removed. Each stage is a minor release; no removals in patch releases. Notices go in help text, logs, API responses and release notes.
- **Semantic Versioning** (S19): versions below 1.0.0 may change anything at any time. That fits the v0.x roadmap; strict promises start at 1.0.
- **Config migration** only matters once there is a config file (R10). The common pattern (Kubernetes `apiVersion`, Docker Compose) is a `version:` field in the file, and the loader upgrades old versions step by step (v1 → v2 → v3), warning when it does. Command-line flags need the same deprecation stages but no migration code.
- **On-disk formats we own** need the same care. Examples: a KV-cache spill file, a compiled-model cache, a benchmark result JSON. Each should carry a format version from day one, because adding one later is hard.

### 10. Reproducible builds
- The Reproducible Builds project defines `SOURCE_DATE_EPOCH` so build timestamps are fixed (S19).
- Practical steps for us: pin the compiler and CUDA/ROCm versions by using a Docker build image pinned **by digest**; pin vcpkg with a `builtin-baseline` commit; pin GitHub Actions by commit SHA (domain 13 shows why); record versions in a build-info file; strip build paths with `-ffile-prefix-map`.
- Bit-for-bit identical CUDA binaries are harder: whether nvcc output is fully deterministic across machines is **unverified**. Aim for "same inputs → same versions → same test results", and treat bit-identical binaries as a stretch goal.

### 11. CI/CD, releases and regression testing
**CI cost** (S17, checked 2026-11-24):

| Runner | Public repo | Private repo (GitHub Free) |
|---|---|---|
| Linux x64 2-core | Free | $0.006/min from $12/month included compute |
| Linux arm64 2-core | Free | $0.005/min |
| Windows 2-core | Free | $0.010/min |
| macOS | Free | $0.062/min |
| Linux 4-core **GPU** | **Billed even for public repos**; needs Team or Enterprise plan | $0.052/min on the pricing page (a third-party post says it is a T4 with 16 GB; unverified) |
| Self-hosted | Free | Free |

So: the CPU build, unit tests and golden-output tests on Linux, ARM, Windows and macOS cost nothing once the repo is public. While the repo is private (D5), $12/month covers about 2,000 Linux minutes. CUDA and HIP can be **compile-checked** on CPU runners using the vendor Docker images, with no GPU.

**GPU regression tests** have no free automated option. Options: run a script by hand on a rented GPU or Kaggle/Colab before each release and commit the results JSON; or later, a self-hosted runner on a rented box started only for releases. How large projects do it (vLLM on Buildkite with donated GPUs; llama.cpp's `ggml-ci` on contributor machines) is from memory and **unverified**; either way it needs hardware we don't have.

**Kinds of regression test** that fit one developer:

| Test | What it catches | Runs where |
|---|---|---|
| Golden tokens: greedy output for fixed prompts equals saved Hugging Face output | Correctness breaks | CPU CI (tiny model) and GPU before release |
| Logit tolerance: max abs diff vs reference under a set limit | Numeric drift from kernel changes | Same |
| API contract tests (OpenAI schema, SSE format) | Breaking the API | CPU CI |
| Config/flag compatibility: old configs still load, deprecated flags warn | Breaking users | CPU CI |
| Performance: TTFT, TPOT, throughput vs last release, flag > X% slower | Speed regressions | Rented GPU, per release |
| Plugin ABI test: a stub backend built against an old header version is refused or accepted as designed | ABI breaks | CPU CI |

Details of test design belong to domain 14; this note only fixes what maintainability needs from it.

**Releases:** SemVer tags; `CHANGELOG.md` in Keep a Changelog style (S19); a release checklist; release artifacts carry the SBOM, notices and a GitHub build attestation (domain 13).

### 12. Name check (bears on R12)
"TinyServe" is already the name of an ICML 2025 workshop paper and arXiv preprint on query-aware KV-cache selection for LLM inference (S20). There also appear to be at least two GitHub projects with the name (seen only on mirrors; unverified). This is not a legal block (names are not copyright; no trademark search was done), but it hurts search visibility for a portfolio project and invites confusion with a published LLM-serving paper. "ULIE" was not checked (unverified).

## Options

### A. Licence for our code
| Option | Patent grant | Fits with ecosystem | Business-friendly | Note |
|---|---|---|---|---|
| **Apache-2.0** | Yes | Same as vLLM, SGLang, TRT-LLM, FlashInfer | Yes | Needs a NOTICE file; not GPLv2 compatible |
| MIT | No explicit | Same as llama.cpp | Yes | Shortest; no patent clause |
| BSD-3 | No explicit | Same as FlashAttention, CUTLASS | Yes | Similar to MIT |
| GPLv3 / AGPLv3 | Yes | Clashes with CUDA EULA copyleft clause; scares employers' legal teams | No | Rejected |

### B. Plugin / backend architecture
| Option | Effort | Performance | Portability | Learning value |
|---|---|---|---|---|
| B1. No interface: `#ifdef CUDA` everywhere | Lowest at first, highest later | Best | Poor; every backend touches everything | Low |
| **B2. Internal C++ `Backend` interface, backends compiled in, chosen at run time by a probe/score** | Low | Same as B1 (virtual call per op, not per element) | Good | Good |
| B3. B2 + versioned C ABI and dynamic loading (`.so`/`.dll`), ggml style | Medium | Same | Best; one binary + optional backend files | High; real ABI design |
| B4. Python entry-point plugins (vLLM style) | Low if engine is Python | n/a | Only with a Python core | Medium; depends on R1 |

### C. Dependency management and SBOM
| Option | Effort | SBOM quality | Windows | Note |
|---|---|---|---|---|
| C1. Vendor everything (copy source into repo) | Low | Poor unless hand-kept | Good | Hard to update; licences easily lost |
| C2. CMake `FetchContent` pinned by tag/hash | Low | Hand-kept list needed | Good | Simple; Syft won't see these |
| **C3. vcpkg manifest + baseline** | Medium | **Automatic SPDX per package** | Excellent | Microsoft-backed; works on Linux and macOS too |
| C4. Conan | Medium | Has SBOM extensions (unverified detail) | Good | Python tool; less natural for us |

### D. GPU regression testing
| Option | Cost | Automation | Note |
|---|---|---|---|
| **D1. Manual script on rented GPU / Kaggle before each release, results committed** | Few $ per release | Manual | Honest and cheap; fits one developer |
| D2. GitHub GPU runner | $0.052/min + Team plan | Full | Not affordable for the value |
| D3. Self-hosted runner on a rented GPU, started on demand | Rental cost | Semi | Good later step after v1.0 |

## Recommendation

1. **Keep Apache-2.0 (confirm D5). Confidence: high.** It matches the ecosystem, gives a patent grant, and no finding argues against it. Add a `NOTICE` file and SPDX headers (`SPDX-License-Identifier: Apache-2.0`) in every source file.
2. **Dependency licence policy. Confidence: high.** Allow: MIT, BSD-2/3, Apache-2.0, Boost, zlib, ISC, NCSA, Intel ISSL and NVIDIA EULA "redistributable" binaries. Review case by case: MPL-2.0, LGPL (only optional, dynamically loaded). Block: GPL, AGPL, SSPL, Commons Clause, any non-commercial licence. Enforce with a CI check over the vcpkg SPDX files (and ScanCode or `reuse lint` over our own tree).
3. **Vendor SDKs. Confidence: medium-high.** Ship only Attachment A CUDA files, unmodified, inside our app or image; never ship nvcc. Avoid cuDNN unless a dependency needs it. Publish Dockerfiles always; publish built CUDA images only after reading the Deep Learning Container License distribution clause in full (open question).
4. **Models. Confidence: high.** CI and public benchmarks use only Apache-2.0 or MIT models: SmolLM2-135M and GPT-2 on CPU CI; Qwen2.5-0.5B/1.5B/7B, Qwen3-0.6B/8B, Qwen3-30B-A3B (MoE), Gemma 4, Mistral-7B-v0.3 on GPU. Llama 3.x is allowed for comparison runs, with the HF token kept as a CI secret, but never baked into images. Avoid Qwen2.5-3B and Mistral MRL models. Never commit weights; download by pinned revision hash. Record each model's licence and revision with every result (keeps NFR-L4).
5. **SBOM. Confidence: medium-high (SBOM itself); medium (vcpkg vs FetchContent).** The current repo rule (CLAUDE.md) pins plumbing libraries with FetchContent (C2). That works, but then the SBOM and notices list must be kept by hand (a small file next to each `FetchContent_Declare`). The alternative is vcpkg (C3) so C++ deps get SPDX automatically; run Syft over each Docker image; merge into one SPDX 2.3 JSON plus a CycloneDX copy per release. Generate `THIRD_PARTY_NOTICES` from the same data. Start at v0.1 (it is nearly free once vcpkg is in), not v1.0.
6. **Plugin architecture. Confidence: medium.** B2 now, B3 as a planned later step. Design the `Backend` interface as if it will become a C ABI: plain data types at the boundary, an `api_version` integer, a `probe()/score()` function, and explicit create/destroy. Keep it compiled-in until there are at least two real backends (CPU + CUDA). Then add dynamic loading as a showcase milestone. The same pattern serves model architectures (a registry) and quant formats.
7. **Versioning and compatibility. Confidence: high.** SemVer; v0.x may break anything but each break goes in the changelog. Copy vLLM's three-stage deprecation (warn → off by default → removed) from v1.0. Every file format we own carries a version field from day one. If R10 picks a config file, it has a `version:` key and step-by-step migrations from its first release.
8. **Reproducible builds. Confidence: medium.** Pinned build image by digest, vcpkg baseline, Actions pinned by SHA, `SOURCE_DATE_EPOCH`, recorded toolchain versions. Bit-identical CUDA binaries: stretch goal only.
9. **CI/CD and regression. Confidence: high.** Free GitHub runners: Linux x64 and arm64, Windows, macOS build + CPU tests + golden-token tests + API contract tests; CUDA and HIP compile-only jobs in vendor containers. GPU correctness and performance runs by hand on rented GPUs before each release (D1), with results committed and compared to the previous release.

### Reuse / abstract / build
| Component | Approach | Choice | Why |
|---|---|---|---|
| Licence of our code | Reuse | Apache-2.0 + NOTICE + SPDX headers | Ecosystem standard; patent grant |
| Licence scanning | Reuse | vcpkg SPDX + ScanCode or `reuse lint` in CI | Free, mature |
| SBOM generation | Reuse | vcpkg (C++ deps) + Syft (images); SPDX 2.3 + CycloneDX output | Nearly zero effort |
| SBOM merge + notices file | Build (small script) | Python script in `tools/` | No tool merges vcpkg + Syft + vendored list for us |
| C++ dependency manager | Reuse | vcpkg manifest with pinned baseline (or keep FetchContent per current repo rule + hand-kept SBOM list; owner's call) | Automatic SBOM; strong on Windows |
| Backend interface | Build + abstract | Own `Backend` interface, ggml-style versioned C struct later | Core learning value; must fit our scheduler and KV cache |
| Dynamic backend loading | Defer | After CPU + CUDA backends exist | Interface first, loading second (ggml's history) |
| Config migration | Defer (depends on R10) | `version:` key + step-by-step upgraders if config files are adopted | No config file yet |
| Deprecation policy | Reuse (copy the idea) | vLLM's three stages | Proven, simple |
| CI | Reuse | GitHub Actions free runners | Free on public repos |
| GPU regression runs | Build (script) | Manual run on rented GPU, results committed | No affordable automation |
| Release tooling | Reuse | SemVer, Keep a Changelog, GitHub Releases + attestations | Standard |
| Model licence tracking | Build (small) | Licence + revision recorded per result; read from HF model metadata | Cheap; avoids the Qwen2.5-3B trap |
| Kernel libraries (FlashInfer, FA, CUTLASS, CK) | Licence-wise: free to reuse | Decision belongs to R2 | No legal barrier either way |

## Impact on the PRD
Changes to [../../prd/licensing-and-maintenance.md](../../prd/licensing-and-maintenance.md):

**Add**
- NFR-L5 (Must, v0.1): SPDX licence header in every source file; `NOTICE` file.
- NFR-L6 (Must, v0.1): dependency licence policy (allow / review / block list above), checked in CI. Replaces the vaguer NFR-L3 and moves it from v0.6 to v0.1, because with vcpkg it is cheap.
- NFR-L7 (Must, v0.3): test and benchmark models limited to Apache-2.0 / MIT unless a result explicitly says otherwise; weights never committed; revision hash recorded.
- NFR-M1 (Should, v0.4): `Backend` interface carries an `api_version` and a `probe/score` function; a stub-backend test checks version refusal.
- NFR-M2 (Must, v0.1): every file format we own (results JSON, caches) has a format version field.
- NFR-M3 (Must, v1.0): deprecation policy (warn → off by default → removed, one minor release each).
- NFR-M4 (Should, v1.0): dynamic backend loading (`.so` / `.dll`) as a showcase milestone.

**Change**
- NFR-L2 (SBOM): from v1.0 to v0.1 for C++ deps (vcpkg), with images added when Docker images exist.
- Licences table, Models row: replace "Apache-2.0 Qwen2.5 sizes" with "Apache-2.0 Qwen2.5 sizes **0.5B, 1.5B, 7B** (3B is research-only)"; add Qwen3 and Gemma 4 as Apache-2.0 options.
- Vendor SDK row: name the rule: only CUDA EULA Attachment A files, unmodified; no nvcc in runtime images; cuDNN avoided.
- Reproducible builds row: add pinned build image by digest, vcpkg baseline, Actions pinned by SHA.
- CI row: note that GPU runners are not free even for public repos; GPU tests are manual per release.

**Drop**
- Nothing.

**Risks**
- CUDA image redistribution terms not fully read (Deep Learning Container License). Mitigation: publish Dockerfiles; publish images only after review.
- Model licences change over time (Gemma moved to Apache-2.0 in April 2026; Qwen sizes differ). Mitigation: read licence from HF metadata at download time and store it with results.
- A plugin C ABI designed too early becomes a burden. Mitigation: compiled-in backends until the interface has survived two real backends.
- HF tokenizers brings Rust into the C++ build (bears on R3). Mitigation: decide in domain 3; sentencepiece and own BPE avoid it.
- Name collision with the TinyServe paper (R12).

**Open questions for the owner**
1. Publish CUDA Docker images, or only Dockerfiles, until the container licence is read in full?
2. vcpkg (recommended) or FetchContent for C++ dependencies?
3. Is Llama allowed in public benchmark tables (gated, extra duties), or only Apache/MIT models?
4. Keep the name "tinyserve" given the TinyServe paper, or pick another (R12)?
5. When the repo goes public, is a Team plan for GPU runners ever worth it, or always manual GPU runs?
