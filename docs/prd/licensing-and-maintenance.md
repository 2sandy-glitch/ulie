# 16. Licensing and maintenance

**Status:** 🟢 v1.0 draft, 2026-11-24, accepted pending owner review · **Built from:** [licensing-and-maintainability](../research/domains/licensing-and-maintainability.md), [recommended-stack §7 and §12](../research/recommended-stack.md#12-build-ci-deploy-licensing), [feasibility](../research/feasibility.md) risk 10, [security-and-supply-chain](../research/domains/security-and-supply-chain.md) F9 and F11, decisions [D5, D21](../decisions.md), [ADR-0005](../adr/0005-backend-abstraction.md), [ADR-0013](../adr/0013-configuration-flags-env-yaml.md), [ADR-0014](../adr/0014-deployment-and-hosting.md), [ADR-0018](../adr/0018-build-and-dependencies.md), [ADR-0021](../adr/0021-testing-and-benchmarking-approach.md), [ADR-0022](../adr/0022-licence-and-dependency-licence-policy.md), [NFRs](../nfr.md)

> **Amendment 2026-11-30 (Santhosh; D23-D35).** This PRD is now a detailed requirements reference under the doc freeze ([D25](../decisions.md)). Where it disagrees with the December plan, the plan wins: v0.1.0 scope and dates are in [plan/scope.md](../plan/scope.md) and [plan/timeline.md](../plan/timeline.md) ([D26](../decisions.md)); M1-M5 are now the long-term [roadmap](../plan/roadmap.md). Project governance and contribution rules: [GOVERNANCE.md](../../GOVERNANCE.md), [CONTRIBUTING.md](../../CONTRIBUTING.md) ([D34](../decisions.md)). Repo stays private for now (OPEN-2).

## 16.1 What this section is for

This section covers three things:

1. **Licences.** The licence of ULIE's own code, which dependency licences we accept, the vendor SDK rules, and which models we may use.
2. **Supply-chain paperwork.** Notices and the SBOM (software bill of materials).
3. **Upkeep.** Versions, changelog, deprecation, file-format versions, CI and release routine.

This section **owns no requirement IDs** ([PRD README](README.md#ids-the-prd-owns)). Most of the checkable rules live in [nfr.md](../nfr.md), mainly the supply-chain group NFR-S25 to NFR-S31. The tables below index them with a one-line summary, copied from nfr.md; if they differ, nfr.md wins. Licence and release rules that are not NFRs are DP- rows in [section 15](deployment.md); [16.8](#168-rules-owned-by-other-sections) maps each rule to its ID.

## 16.2 In one paragraph

ULIE is Apache-2.0, like vLLM, SGLang, TensorRT-LLM and FlashInfer ([licensing §1](../research/domains/licensing-and-maintainability.md#1-licences-of-the-engines-we-study)). Every kernel library we might reuse is permissive, so "own kernels or reuse" is an effort question, not a legal one ([licensing §2](../research/domains/licensing-and-maintainability.md#2-kernel-and-library-licences)). GPL and AGPL code stays out of the engine ([licensing §3](../research/domains/licensing-and-maintainability.md#3-copyleft-gpl-lgpl-agpl)). The real trap is **model licences**, not code licences: Qwen2.5-3B is research-only while its siblings are Apache-2.0 ([licensing §5](../research/domains/licensing-and-maintainability.md#5-model-licences), [feasibility](../research/feasibility.md) risk 10). For upkeep, one developer needs cheap, boring habits: pinned dependencies, a generated SBOM, SemVer, a changelog, a version field in every file format we own, and free CPU CI with GPU runs by hand at each milestone ([licensing §9-11](../research/domains/licensing-and-maintainability.md#9-backward-compatibility-deprecation-config-migration)).

## 16.3 Our licence

| Item | Rule | Source |
|---|---|---|
| Licence of ULIE code | Apache-2.0. Gives a patent grant; same as most of the field | [D5](../decisions.md), [ADR-0022](../adr/0022-licence-and-dependency-licence-policy.md), [licensing option A](../research/domains/licensing-and-maintainability.md#a-licence-for-our-code) |
| Repo files | `LICENSE` (present), `NOTICE` (to add), `THIRD_PARTY_NOTICES` (generated, NFR-S28) | [ADR-0022](../adr/0022-licence-and-dependency-licence-policy.md) |
| Source headers | `SPDX-License-Identifier: Apache-2.0` in every source file we write | [licensing recommendation 1](../research/domains/licensing-and-maintainability.md#recommendation) |
| Ideas from other projects | Ideas and papers carry no licence. Credit them in the write-up and in a code comment | [licensing §1](../research/domains/licensing-and-maintainability.md#1-licences-of-the-engines-we-study) |
| Code copied from other projects | Keeps its own licence notice (for example the vLLM scheduler port credits vLLM, Apache-2.0; code from llama.cpp keeps its MIT notice) | [ADR-0022](../adr/0022-licence-and-dependency-licence-policy.md), [licensing §1](../research/domains/licensing-and-maintainability.md#1-licences-of-the-engines-we-study) |
| Repo visibility | Private for now. The licence matters once it is public | [D5](../decisions.md) |

Rejected: MIT and BSD-3 (no explicit patent grant); GPLv3 and AGPLv3 (clash with the CUDA EULA's copyleft clause and put off companies that might use it) ([licensing option A](../research/domains/licensing-and-maintainability.md#a-licence-for-our-code)).

## 16.4 Dependency licence policy

From [ADR-0022](../adr/0022-licence-and-dependency-licence-policy.md) and [licensing §3](../research/domains/licensing-and-maintainability.md#3-copyleft-gpl-lgpl-agpl).

| Class | Licences | Rule |
|---|---|---|
| Allow | MIT, BSD-2/3, Apache-2.0, Boost, zlib, ISC, NCSA, Intel ISSL, NVIDIA EULA "redistributable" binaries | Use. Keep the notice |
| Review | MPL-2.0; LGPL (only as an optional, dynamically loaded part); RCCL custom licence | Owner decides case by case. The decision is written down as a follow-up to ADR-0022 |
| Block | GPL, AGPL, SSPL, Commons Clause, any non-commercial licence | Never linked or shipped. GPL build tools (for example GCC) are fine |

The dependencies the stack plans to use are all in the Allow class ([licensing §2](../research/domains/licensing-and-maintainability.md#2-kernel-and-library-licences)):

| Dependency | Licence | Note |
|---|---|---|
| cpp-httplib, nlohmann/json, spdlog, fmt, prometheus-cpp | MIT | Plumbing |
| GoogleTest | BSD-3-Clause | Tests only |
| CLI11 | BSD-3-Clause | From memory in the research; **unverified**. Re-check at M1 |
| HF tokenizers (Rust) via a C shim | Apache-2.0 | Brings a Rust toolchain into the build ([ADR-0006](../adr/0006-tokenizer-hf-tokenizers-via-c-shim.md)) |
| sentencepiece, tokenizers-cpp, xgrammar, safetensors | Apache-2.0 | |
| FlashInfer | Apache-2.0 | |
| FlashAttention, CUTLASS | BSD-3-Clause | |
| Composable Kernel, aiter, HIP, hipBLAS, hipBLASLt, rocBLAS | MIT | |
| CCCL (Thrust, CUB, libcu++) | Apache-2.0 | |
| ggml / llama.cpp code (for example `common/jinja`) | MIT | Chat template engine is reused "after a licence and fit review" ([recommended-stack §2](../research/recommended-stack.md#2-serving-layer)) |

## 16.5 Vendor SDKs and Docker images

From [licensing §4](../research/domains/licensing-and-maintainability.md#4-vendor-sdks-cuda-rocm-oneapi) and [ADR-0022](../adr/0022-licence-and-dependency-licence-policy.md). This is our reading, not legal advice.

| SDK or image | What we may ship | Rule for ULIE |
|---|---|---|
| CUDA Toolkit | Files on the EULA's Attachment A list: cudart, cuBLAS, cuBLASLt, NVRTC, NVTX, CUPTI and others. Unmodified, only used by our app, only for NVIDIA GPUs | Ship only Attachment A files. Never ship nvcc. Avoid cuDNN (it has its own supplement) |
| CUDA EULA copyleft clause | The SDK may not be put under a source-disclosure licence | Another reason the engine stays Apache-2.0 with no GPL code |
| HIP path | We hipify **our own source**, not NVIDIA's compiled output | Allowed under the EULA's translation clause |
| ROCm | Almost all MIT or NCSA; RCCL has a custom licence | RCCL is in the Review class. Not needed for single-GPU v1.0 |
| Intel oneMKL | Intel Simplified Software License: redistribution allowed with Intel's notice | Allow class, if ever used |
| `nvidia/cuda` base images | Covered by NVIDIA licences, including the Deep Learning Container License. The distribution clause could not be read in full (**unverified**) | Publish Dockerfiles always. Publish built CUDA images only after the clause is read (DP-61, owner point 1) |
| Model weights in images | Not allowed by NFR-S30 | Weights are mounted or read from the local HF cache at run time (DP-19, DP-28). ULIE never puts them in images and redistributes none ([licensing §5](../research/domains/licensing-and-maintainability.md#5-model-licences)) |

## 16.6 Models

From [licensing §5](../research/domains/licensing-and-maintainability.md#5-model-licences) (licence field from the Hugging Face API, checked 2026-11-24) and [ADR-0022](../adr/0022-licence-and-dependency-licence-policy.md).

| Use | Models | Licence |
|---|---|---|
| CPU CI | SmolLM2-135M-Instruct, GPT-2 | Apache-2.0, MIT |
| Allowed by licence for GPU tests and public benchmarks (not all in the v1 test set; the test list is [section 7.11](model-support.md)) | Qwen2.5-0.5B / 1.5B / 7B-Instruct, Qwen3-0.6B / 8B / 30B-A3B, Mistral-7B-Instruct-v0.3, Gemma 4 | Apache-2.0 |
| Also allowed (Apache-2.0 or MIT) | TinyLlama-1.1B-Chat, Phi-4-mini-instruct, gpt-oss-20b | Apache-2.0, MIT |
| Comparison runs only | Llama 3.1-8B / 3.2-1B-Instruct | Llama Community License, gated. HF token kept as a CI secret. Never in images. Public tables: owner point 2 |
| **Avoid** | **Qwen2.5-3B-Instruct** (research only, easy to mix up with its Apache siblings); Ministral-8B-2410, Mistral-Large-2411 (Mistral research licence excludes testing linked to commercial work) | Non-commercial |
| Not planned | Gemma 3 (Gemma Terms, gated, Google may restrict use); Qwen2.5-72B, Llama 4 Scout (too large for the budget) | Custom |

What ULIE does about model licences at run time:

| Behaviour | Where it is required |
|---|---|
| Reads the licence from the model card YAML or a GGUF key and logs it in `model_loaded` | [NFR-LG19](../nfr.md#start-up-summary-and-effective-config) |
| Does **not** enforce it. Duties fall on whoever ships weights, and ULIE ships none | [ADR-0022](../adr/0022-licence-and-dependency-licence-policy.md), [security F11](../research/domains/security-and-supply-chain.md#f11-model-licence-compliance) |
| Records licence and revision of the model in `environment.json` with every result | [NFR-P02](../nfr.md#requirements-method-and-fairness) |

Model licences change over time (Gemma 4 moved to Apache-2.0 in 2026). So the licence is read from Hugging Face metadata at download time, not copied from this table ([licensing, risks](../research/domains/licensing-and-maintainability.md#impact-on-the-prd)).

## 16.7 Index of nfr.md rows

Copied from [nfr.md](../nfr.md) as an index, not a definition. Follow the link for the full text. If anything here differs, nfr.md wins.

### 16.7.1 Supply chain and licences

| ID | Requirement (summary) | Priority | How verified | First milestone | Source |
|---|---|---|---|---|---|
| [NFR-S25](../nfr.md#supply-chain) | Every C++ dependency pinned by hash (FetchContent `URL_HASH`); `Cargo.lock` committed; base images pinned by digest | Must | CI fails on an unpinned declare, missing lockfile or `FROM` without digest | M1 | [D21](../decisions.md), [ADR-0018](../adr/0018-build-and-dependencies.md) |
| [NFR-S26](../nfr.md#supply-chain) | Every GitHub Action pinned by full commit SHA | Must | CI lint on `uses:` lines | M1 | [security F9](../research/domains/security-and-supply-chain.md#f9-dependency-scanning-sbom-and-build-provenance) |
| [NFR-S27](../nfr.md#supply-chain) | OSV-Scanner on SBOM, lockfiles and images; high or critical blocks a release unless waived in writing | Must | CI job output kept per release | M1 (source); M3 (images) | [security F9](../research/domains/security-and-supply-chain.md#f9-dependency-scanning-sbom-and-build-provenance) |
| [NFR-S28](../nfr.md#supply-chain) | SBOM per release (SPDX 2.3 JSON + CycloneDX) merged from the hand-kept dependency list, `cargo-cyclonedx` and Syft over images. `THIRD_PARTY_NOTICES` generated from the same data | Must | Script checks every pinned dependency is in the SBOM | M1 (source); M3 (images) | [D21](../decisions.md), [licensing §6](../research/domains/licensing-and-maintainability.md#6-sbom) |
| [NFR-S29](../nfr.md#supply-chain) | Release artifacts carry GitHub artifact attestations | Should (needs a public repo) | `gh attestation verify` | M5 | [security F9](../research/domains/security-and-supply-chain.md#f9-dependency-scanning-sbom-and-build-provenance) |
| [NFR-S30](../nfr.md#supply-chain) | Docker images run as non-root and ship no model weights | Must | Image test: `id -u` ≠ 0; no `.safetensors` or `.gguf` in layers | M3 | [ADR-0014](../adr/0014-deployment-and-hosting.md) |
| [NFR-S31](../nfr.md#supply-chain) | `SECURITY.md` with a private reporting route | Should | Doc review each milestone | M3 | [licensing §7](../research/domains/licensing-and-maintainability.md#7-eu-cyber-resilience-act-cra) |
| [NFR-LG19](../nfr.md#start-up-summary-and-effective-config) | Model licence logged at load when found; not enforced | Should | Test on a Qwen3 model and on a model with no licence field | M4 | [security F11](../research/domains/security-and-supply-chain.md#f11-model-licence-compliance) |
| [NFR-P02](../nfr.md#requirements-method-and-fairness) | Every result saves `environment.json`, including the model's licence and revision | Must | Script checks each result folder | M1 | [benchmarking.md](../design-history/benchmarking.md) |

### 16.7.2 Upkeep, compatibility and builds

| ID | Requirement (summary) | Priority | How verified | First milestone | Source |
|---|---|---|---|---|---|
| [NFR-SC33](../nfr.md#toolchain-matrix) | Every toolchain version pinned, shown by `ulie info`, saved in `environment.json` | Must | CI compares `ulie info` with the pinned list | M1 | [licensing §10](../research/domains/licensing-and-maintainability.md#10-reproducible-builds) |
| [NFR-SC35](../nfr.md#toolchain-matrix) | Toolchain and support facts re-checked before each milestone closes | Should | Milestone checklist | M2 | [feasibility](../research/feasibility.md) risk 8 |
| [NFR-SC26](../nfr.md#platform-tiers), [NFR-SC28](../nfr.md#platform-tiers) | CPU build and tests on Linux x64, Linux arm64, Windows x64 and macOS arm64 on every push, on free runners | Must | GitHub Actions | M1 | [licensing §11](../research/domains/licensing-and-maintainability.md#11-cicd-releases-and-regression-testing) |
| [NFR-SC30](../nfr.md#platform-tiers) | HIP compile-only CI job from early on; full suite on a rented MI300X before v1.0 | Must (compile); Must (MI300X run) | Compile job; milestone run | M2 (compile), M5 (run) | [ADR-0007](../adr/0007-gpu-backend-order-cuda-first-hip-portable.md) |
| [NFR-P29](../nfr.md#requirements-regressions) | Release regression budget: no more than 5% worse throughput, TTFT or TPOT than the previous release | Must | Release benchmark runs on rented GPUs | M2 | [licensing §11](../research/domains/licensing-and-maintainability.md#11-cicd-releases-and-regression-testing) |
| [NFR-P30](../nfr.md#requirements-regressions) | Per-change CPU benchmark check; > 10% drop flags the change | Should | CI job with stored history | M1 | [testing-and-benchmarking](../research/domains/testing-and-benchmarking.md) |
| [NFR-R35](../nfr.md#leak-checks) | Sanitizer CI job (ASan, LSan, UBSan) on the full CPU suite | Must | Zero reports | M1 | [reliability](../research/domains/reliability.md) |
| [NFR-LG05](../nfr.md#format-and-levels) | Log schema versioned; fields follow the deprecation policy | Should | Schema snapshot test | M3 | [licensing §9](../research/domains/licensing-and-maintainability.md#9-backward-compatibility-deprecation-config-migration) |
| [NFR-M21](../nfr.md#4-monitoring-and-observability) | Metric list versioned; deprecated in X, hidden in X+1, removed in X+2 | Should | Golden test; release-notes check | M3 | [observability](../research/domains/observability.md) F1 |
| [NFR-LG22](../nfr.md#start-up-summary-and-effective-config) | Deprecated keys, flags and env vars log one `warn` at start naming the replacement | Should | Test with a key marked deprecated | M5 | [licensing §9](../research/domains/licensing-and-maintainability.md#9-backward-compatibility-deprecation-config-migration) |

## 16.8 Rules owned by other sections

The research and [ADR-0022](../adr/0022-licence-and-dependency-licence-policy.md) add licence and
upkeep rules. This section owns no IDs, so each rule lives in the section named below. The table
is a map, not new requirements.

| Rule | Owned by |
|---|---|
| SPDX header in every source file; `LICENSE` and `NOTICE` in the repo | DP-64 ([section 15](deployment.md)) |
| Blocked licences fail CI; Review-class needs a written owner decision | DP-65 |
| Hand-kept dependency list names licence, version, URL and hash | DP-66 |
| Copied code keeps its notice and is listed in `THIRD_PARTY_NOTICES` | DP-67 |
| Archives and images include `LICENSE`, `NOTICE`, `THIRD_PARTY_NOTICES` and the SBOM | DP-13 |
| Only CUDA Attachment A files, unmodified; no nvcc, no cuDNN | DP-11, DP-25 |
| Built CUDA images published only after the DLC licence clause is read | DP-61, DP-23 |
| Test and benchmark configs name only allowed models; Llama only in comparison runs | FR-M44 ([section 7](model-support.md)) |
| No model weights committed to git | DP-68 |
| SemVer, changelog, three-stage deprecation | DP-15, FR-A05 ([section 9](api.md)), NFR-LG22 |
| Every file format we own carries a version | DP-69 (results and `environment.json`), DP-50 (config file) |
| Backend interface carries an `api_version` and can become a C ABI later | BC-02, AR-14 ([sections 6](backends-and-compatibility.md) and [5](architecture.md)) |
| Dynamic loading of backends (Later) | BC-26 |
| Reproducible release builds (`SOURCE_DATE_EPOCH`, `-ffile-prefix-map`) | DP-70 |

## 16.9 Maintenance routine

### 16.9.1 CI and GPU testing

| Job | Where | Cost | Source |
|---|---|---|---|
| CPU build, unit, golden-token and API contract tests | Free GitHub runners: Linux x64, Linux arm64, Windows, macOS | Free on a public repo. While private, about 2,000 Linux minutes for the included $12/month | [licensing §11](../research/domains/licensing-and-maintainability.md#11-cicd-releases-and-regression-testing) |
| CUDA and HIP compile-only jobs | Vendor containers on CPU runners | Free | [recommended-stack §12](../research/recommended-stack.md#12-build-ci-deploy-licensing) |
| Licence, SBOM, pinning and scanning checks | CPU runners | Free | NFR-S25 to NFR-S28, DP-64 to DP-66 |
| Scheduled GPU job (optional, owner to confirm; Kaggle T4 is the fallback) | Modal T4 (about $0.59/h; $30/month free credit on Starter, checked 2026-11-24) | Near zero | [ADR-0021](../adr/0021-testing-and-benchmarking-approach.md), [recommended-stack §12](../research/recommended-stack.md#12-build-ci-deploy-licensing) |
| Release GPU correctness and benchmark runs | By hand on Kaggle T4 and rented GPUs; results committed and compared with the last release | A few dollars per release | [licensing option D1](../research/domains/licensing-and-maintainability.md#d-gpu-regression-testing), [ADR-0021](../adr/0021-testing-and-benchmarking-approach.md) |
| GitHub GPU runners | Not used | Billed even on public repos and need a paid plan | [licensing §11](../research/domains/licensing-and-maintainability.md#11-cicd-releases-and-regression-testing) |

### 16.9.2 Reproducible builds

Aim: same inputs give the same versions and the same test results. Bit-identical CUDA binaries are a stretch goal only, because nvcc determinism across machines is **unverified** ([licensing §10](../research/domains/licensing-and-maintainability.md#10-reproducible-builds)).

| Step | Covered by |
|---|---|
| Dependencies pinned by hash; base images by digest | NFR-S25 |
| GitHub Actions pinned by SHA | NFR-S26 |
| Toolchain versions pinned and recorded | NFR-SC33 |
| `SOURCE_DATE_EPOCH` and `-ffile-prefix-map` in release builds | DP-70 (Could) |

### 16.9.3 Release checklist

Each milestone release goes through this list. Each line points to the requirement it checks.

| Step | Checks |
|---|---|
| CPU CI green on all Tier 1 and Tier 2 CPU platforms; CUDA and HIP compile jobs green | NFR-SC26, NFR-SC28, NFR-SC30 |
| GPU correctness and benchmark runs done, saved with `environment.json`, compared with the last release | NFR-P02, NFR-P29 |
| No unwaived high or critical vulnerability | NFR-S27 |
| SBOM and `THIRD_PARTY_NOTICES` regenerated; licence check green | NFR-S28, DP-13, DP-64 to DP-67 |
| Images: non-root, no weights, only Attachment A CUDA files; CUDA image publishing decision recorded | NFR-S30, DP-11, DP-61 |
| `CHANGELOG.md` entry, SemVer tag | DP-15 |
| Toolchain facts re-checked | NFR-SC35 |
| Attestations (once the repo is public) | NFR-S29 |
| Milestone write-up: problems hit, decisions and trade-offs, what did not work | [section 17](milestones.md), [ADR-0003](../adr/0003-language-cpp-core-and-server.md) |

## 16.10 Risks

| Risk | Effect | Mitigation | Source |
|---|---|---|---|
| A transitive dependency brings in a blocked licence | Must remove or replace it before release | DP-65 CI check on every push | [ADR-0022](../adr/0022-licence-and-dependency-licence-policy.md) |
| Qwen2.5-3B or a Mistral research model slips into a config | Results we cannot publish | FR-M44 allow-list in CI; licence recorded per result (NFR-P02) | [feasibility](../research/feasibility.md) risk 10 |
| CUDA image terms stay unclear | No published CUDA image | Publish Dockerfiles; users build the image (DP-61) | [licensing §4](../research/domains/licensing-and-maintainability.md#4-vendor-sdks-cuda-rocm-oneapi) |
| Syft does not see FetchContent dependencies | SBOM misses C++ libraries | Hand-kept list (DP-66) merged into the SBOM; vcpkg stays an option if upkeep hurts | [D21](../decisions.md), [licensing §6](../research/domains/licensing-and-maintainability.md#6-sbom) |
| Model licences change upstream | Table above goes stale | Read the licence from HF metadata at download time | [licensing, risks](../research/domains/licensing-and-maintainability.md#impact-on-the-prd) |
| Backend C ABI designed too early | Extra upkeep | Compiled-in backends for v1.0; dynamic loading is Later (BC-02, BC-26) | [licensing §8](../research/domains/licensing-and-maintainability.md#8-plugin-architectures-in-real-engines) |
| EU Cyber Resilience Act | Not a duty for a free, non-commercial project (**unverified**, not legal advice) | SBOM, `SECURITY.md` and a reporting route are in place anyway | [licensing §7](../research/domains/licensing-and-maintainability.md#7-eu-cyber-resilience-act-cra) |

## 16.11 Open points for the owner

Settled and not reopened here: licence Apache-2.0 (D5), FetchContent over vcpkg (D21), the name ULIE (D8).

1. **CUDA images.** Publish built CUDA images, or only Dockerfiles, until the Deep Learning Container License is read in full? (DP-61)
2. **Llama in public tables.** Allowed in published benchmark tables, or only in private comparison runs? (FR-M44)
3. **GPU runners.** Once the repo is public, is a paid plan for GitHub GPU runners ever worth it, or always manual and Modal runs?
4. **Unverified facts to re-check at M1:** CLI11 licence; whether any dependency pulls in cuDNN; ONNX Runtime licence (not used, so low impact).
