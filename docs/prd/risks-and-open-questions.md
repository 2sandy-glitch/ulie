# 18. Risks and open questions

**Status:** 🟢 v1.0 draft, 2026-11-24, accepted pending owner review · **Built from:** [feasibility §5-§7](../research/feasibility.md), [recommended stack](../research/recommended-stack.md), [decisions D8-D21](../decisions.md), [ADR README open items](../adr/README.md#open-items-for-the-owners-review), [ADR-0002](../adr/0002-project-name-ulie.md), [ADR-0018](../adr/0018-build-and-dependencies.md), [ADR-0019](../adr/0019-observability-metrics-and-profiling-markers.md), [ADR-0022](../adr/0022-licence-and-dependency-licence-policy.md), [nfr.md](../nfr.md) open points, [architecture.md](../design-history/architecture.md)

> **Amendment 2026-11-30 (Santhosh; D23-D35).** This PRD is now a detailed requirements reference under the doc freeze ([D25](../decisions.md)). Where it disagrees with the December plan, the plan wins: v0.1.0 scope and dates are in [plan/scope.md](../plan/scope.md) and [plan/timeline.md](../plan/timeline.md) ([D26](../decisions.md)); M1-M5 are now the long-term [roadmap](../plan/roadmap.md). New December risks RK-34 to RK-37 are in [risks.md](../risks.md). New open items are OPEN-1 and OPEN-2 in [decisions.md](../decisions.md).

This section gives a short view of the biggest risks and lists the questions still left for the
owner. It owns no requirement IDs.

- The **full risk register** (IDs, likelihood, impact, owner, triggers, review dates) lives in
  [risks.md](../risks.md). It is written after the PRD and the plan. This section only summarises it.
- **Nothing here reopens D1 to D21.** D8-D21 are accepted, pending owner review. An item below
  asks the owner to *confirm* a choice, not to redo the research. To change a decision, write a
  new ADR first ([ADR-0001](../adr/0001-record-architecture-decisions.md)).

## 18.1 Top risks in short

Ranked by our own judgement of likelihood × impact (an estimate, not a measurement). Each row
links to where the risk comes from. The register in [risks.md](../risks.md) gives each one an ID.

| # | Risk | What happens if it hits | Main way we reduce it | Where checked first | Source |
|---|---|---|---|---|---|
| 1 | **Too much work for one developer.** Dozens of "build" components; phases 1-4 are about 30-50 person-weeks (estimate) | v1.0 slips by months | Strict Must/Should split. Each milestone ends in a usable demo. GGUF, MoE and worker mode are Should and can slip to v1.x; the SGLang comparison may slip to M5 (17.10) | Every milestone review (M1-M5) | [feasibility §6 risk 1, §7](../research/feasibility.md) |
| 2 | **Free T4 driver too old for CUDA 13** (needs driver ≥ 580; one dated sample shows 535) | Our CUDA 13 build, and vLLM/SGLang baselines, may not run on the free GPU | Run `nvidia-smi` in the first Kaggle session. Keep a CUDA 12.x build (NFR-SC34). Fall back to a cheap rented RTX 3090 | Phase 0b, before M1 | [feasibility §6 risk 2](../research/feasibility.md), [nfr.md §6](../nfr.md#toolchain-matrix) |
| 3 | **FlashInfer cannot be called from a C++-only build** (shipped as Python JIT/AOT, TVM-FFI) | No library fast path on NVIDIA; more weight on our own kernels | Spike S1 in Phase 0b. Our own paged decode attention is the default path anyway ([D10](../decisions.md)). Report the gap honestly | Phase 0b (S1) | [feasibility §6 risk 3](../research/feasibility.md), [ADR-0004](../adr/0004-kernel-strategy-split-hybrid.md) |
| 4 | **Silent wrong output** (RoPE layout, GGUF layout, prefix-cache ref counts, FP16 overflow on T4) | Fluent garbage that tests miss | HF logprob-closeness tests per model; prefix cache on/off A/B; kernel vs CPU-twin grids; ggml as GGUF oracle; FP16-safe model list for T4 | M1 (CPU), then every milestone | [feasibility §6 risk 4](../research/feasibility.md), [ADR-0021](../adr/0021-testing-and-benchmarking-approach.md) |
| 5 | **HIP portability rots** without regular AMD runs | The AMD milestone turns into a rewrite | One vendor header; compile-only ROCm CI job on every push from the first kernel; one MI300X validation run at M5. RDNA (wave32) stays untested | M2 (compile-only), M5 (MI300X) | [feasibility §6 risk 5](../research/feasibility.md), [ADR-0007](../adr/0007-gpu-backend-order-cuda-first-hip-portable.md) |
| 6 | **Security bugs in our own parsers** (llama.cpp's GGUF parser had several CVEs) | Crash or code execution from a model file | Fuzzing and sanitizers from the first parser; strict caps; pickle refused | M1 | [feasibility §6 risk 6](../research/feasibility.md), [ADR-0020](../adr/0020-security-model.md) |
| 7 | **ULIE looks slow next to vLLM and llama.cpp** | Weak portfolio numbers | Tell the story through concurrency, memory efficiency and honest roofline percentages; publish own-vs-library kernels; tune competitor flags fairly; publish misses with reasons (NFR-P01) | M2 onward | [feasibility §6 risk 7](../research/feasibility.md), [benchmarking.md](../design-history/benchmarking.md) |
| 8 | **Upstreams move fast** (vLLM releases every ~2 weeks; TensorRT-LLM 1.3 removed its C++ runtime; ROCm renumbered 7.x → 10.x) | Facts and comparisons go stale | Pin every version; record versions with each result; re-check before each milestone closes (NFR-SC35) | Every milestone | [feasibility §6 risk 8](../research/feasibility.md) |
| 9 | **Rust toolchain inside a C++ build** (tokenizer shim) | Windows and cross builds get harder | tokenizers-cpp as fallback; `llama_vocab` as GGUF fallback | M1 | [feasibility §6 risk 9](../research/feasibility.md), [ADR-0006](../adr/0006-tokenizer-hf-tokenizers-via-c-shim.md) |
| 10 | **Model licence traps** (Qwen2.5-3B and Mistral research licences; Llama gated) | Results cannot be published | Apache/MIT models only in CI and public benchmarks; licence recorded with each result | M1 | [feasibility §6 risk 10](../research/feasibility.md), [ADR-0022](../adr/0022-licence-and-dependency-licence-policy.md) |
| 11 | **GPU rental cost or supply** (MI300X only on RunPod Secure at $2.39/h) | Budget overrun or no AMD run | Develop on CPU and Kaggle first; rent only for what a T4 cannot show; stop pods when idle; commit results so runs are not repeated. Plan is ~$100-170 for phases 1-4 (estimate) | M3 (first paid runs) | [feasibility §5](../research/feasibility.md) |
| 12 | **The T4 goes away.** GCP ends T4 support on 2027-08-01; Kaggle may follow | Main free GPU lost mid-project | L4 (sm_89) is already in the rented test set | Re-check at each milestone | [nfr.md §6](../nfr.md#out-of-scope-for-v1), [deployment-and-environments](../research/domains/deployment-and-environments.md) F1 |
| 13 | **Unverified tool limits on Kaggle** (Nsight Compute counters may be blocked) | Kernel deep-dives need a rented VM with root | Use Nsight Systems on Kaggle; rent a VM for counter work | M2 | [nfr.md §4](../nfr.md#trade-offs-and-open-points), [observability](../research/domains/observability.md) F6 |

## 18.2 Phase 0b checks before M1

These close the gaps the research could not close from documents alone. The spike plan
(written after the PRD) gives each one a done-check and a time box: S0 (driver) to S3, in [spikes/README.md](../spikes/README.md).

| Check | Done when | Effect on the PRD | Source |
|---|---|---|---|
| Kaggle and Colab T4 `nvidia-smi` | Driver and CUDA versions written into the hardware note | Decides whether a CUDA 12.x package is needed (NFR-SC34) | [feasibility §7](../research/feasibility.md) |
| S1: FlashInfer from plain C++ on a T4 | Decode and prefill headers compile from CMake/nvcc and pass a numeric check on sm75, or the failure is documented | Decides whether the FlashInfer fast path stays in v1 ([D10](../decisions.md)) | [feasibility §6-§7](../research/feasibility.md), [recommended stack](../research/recommended-stack.md) |
| Baselines: vLLM and llama.cpp on T4 and the local CPU with Qwen3-0.6B / Qwen2.5-1.5B | Results JSON committed with pinned versions, per the protocol | Re-checks the estimated targets NFR-P10 and NFR-P27 | [feasibility §7](../research/feasibility.md), [nfr.md §1](../nfr.md#open-points-for-owner-review) |
| Owner review of D8-D21 and this PRD | Owner signs off, or writes new ADRs for changes | Status marks move from 🟢 to ✅ | [decisions.md](../decisions.md) |

## 18.3 Questions for the owner

### Choices that differ from the brief or were left to the owner

These have a working default today. The work goes ahead on that default until the owner says otherwise.

| # | Question | Default now | Why it is asked | What changes if the owner says no | Source |
|---|---|---|---|---|---|
| 1 | **OpenTelemetry.** Is deferring OpenTelemetry tracing to an optional build flag after v1.0 acceptable? | Deferred. v1 has Prometheus metrics and per-request finish-line timestamps (NFR-LG11). OTel is NFR-M22 (Later) | The brief asks for "Prometheus + OpenTelemetry". `opentelemetry-cpp` pulls in protobuf and gRPC or curl | NFR-M22 moves up to Should; the build gains those dependencies; ADR-0019 is amended | [D21](../decisions.md), [ADR-0019](../adr/0019-observability-metrics-and-profiling-markers.md), [nfr.md §4](../nfr.md#trade-offs-and-open-points), [observability](../research/domains/observability.md) F2-F3 |
| 2 | **Repo rename.** Rename the GitHub repo from `tinyserve` to `ulie` (or similar)? | Repo stays `tinyserve`; binary, images and docs say ULIE | Renaming is the owner's action ([D8](../decisions.md)). "TinyServe" collides with an existing LLM-serving paper | Nothing in the docs changes except repo links | [D8](../decisions.md), [ADR-0002](../adr/0002-project-name-ulie.md) |
| 3 | **Name check.** Should "ULIE" be checked for collisions before the repo goes public? | Not checked (unverified) | ADR-0002 notes no collision check was done | A new name means a new ADR that supersedes ADR-0002 | [ADR-0002](../adr/0002-project-name-ulie.md) |
| 4 | **ADRs with no D-number.** Should ADR-0015 (no database), ADR-0016 (paged KV + hash-chain prefix index) and ADR-0017 (token-budget scheduler) get entries in `decisions.md`? | Followed as accepted, pending owner review | They came from the recommended stack, not from R1-R13 | Owner adds D22+ or rejects an ADR | [ADR README](../adr/README.md#open-items-for-the-owners-review) |
| 5 | **Goodput SLO.** Is TTFT ≤ 2 s and TPOT ≤ 100 ms the right default for 0.5-3B models on a T4? | As stated | It is the testing note's proposal, not the owner's | Benchmark reports use the new values | [nfr.md §1](../nfr.md#open-points-for-owner-review), [testing-and-benchmarking](../research/domains/testing-and-benchmarking.md) |
| 6 | **CUDA Docker images.** Publish built CUDA images, or only Dockerfiles, until the NVIDIA Deep Learning Container License distribution clause is read in full? | Publish Dockerfiles always; built CUDA images only after that review | The terms could not be fully read (unverified) | If publishing is cleared, images ship at M3 with the CPU image | [ADR-0022](../adr/0022-licence-and-dependency-licence-policy.md), [licensing-and-maintainability](../research/domains/licensing-and-maintainability.md) |
| 7 | **"Review" licences.** MPL-2.0, LGPL (optional, dynamically loaded only) and RCCL's licence need a case-by-case call | Not used until the owner decides | ADR-0022 leaves them to the owner | Each approval is written in ADR-0022's follow-ups | [ADR-0022](../adr/0022-licence-and-dependency-licence-policy.md) |

### Scope and product questions

| # | Question | Default now | Source |
|---|---|---|---|
| 8 | Is multi-tenant serving a goal after v1? | No. Single tenant in v1, with the tenant ID designed in (NFR-S22, NFR-S23) | [section 13](security.md), [nfr.md §2](../nfr.md#tenancy-and-prompt-privacy) |
| 9 | Is "put a reverse proxy in front" enough for TLS in the portfolio demo? | Yes. Built-in TLS stays Could (NFR-S17) | [section 13](security.md), [nfr.md §2](../nfr.md#api-authentication-and-network-exposure) |
| 10 | What is the owner's C++ experience? This sets how much each change is explained during review | Unknown. Teach modern C++ as it comes up; small diffs | Our own planning assumption |

### Defaults to confirm with first measurements

No owner decision is needed. These are our own estimates or design choices. They are confirmed or
changed when the first numbers come in, and the change is recorded where the value is defined.

| # | Item | Current value | Confirm at | Source |
|---|---|---|---|---|
| 11 | Log volume limits, stderr as log output, trace caps | 2,000 characters, 1 line/s, 10,000 steps, 100 MB (own design, no research source) | M3 | [nfr.md §3](../nfr.md#step-trace-opt-in) |
| 12 | Health p99 target, extra histogram bucket edges, `ulie_device_oom_total` | Own proposals | M3 | [nfr.md §4](../nfr.md#trade-offs-and-open-points) |
| 13 | Watchdog hard limit | 300 s, borrowed from SGLang | After measured step times (M3) | [nfr.md §5](../nfr.md#risks-and-open-points), [reliability](../research/domains/reliability.md) F2 |
| 14 | Thresholds in NFR-R06, NFR-R11, NFR-R37 | 10 s, 10%, 1% (targets, not measurements) | After first runs | [nfr.md §5](../nfr.md#risks-and-open-points) |
| 15 | IPC transport for worker mode | libzmq or our own framing | M5 | [nfr.md §5](../nfr.md#risks-and-open-points), [ADR-0012](../adr/0012-staged-process-model.md) |
| 16 | HIP error stickiness; Windows signal handling; whether the `openai` SDK honours `Retry-After` | Designed as if sticky; NFR-R32 stays Should; unverified | M5 (AMD), M3 (API tests) | [nfr.md §5](../nfr.md#risks-and-open-points), [reliability](../research/domains/reliability.md) |
| 17 | Max request body size | 8 MiB (estimate) | M2 | [nfr.md §6](../nfr.md#capacity-sequences-context-and-request-size) NFR-SC14 |
| 18 | Linux compiler versions, macOS Apple Clang version, release-build base distro | Not set by research; oldest supported Ubuntu LTS proposed | M1 | [nfr.md §6](../nfr.md#toolchain-matrix) |
| 19 | ROCm compile without an AMD GPU; `cuda-compat` on Kaggle | Believed to work; unverified | M2 | [nfr.md §6](../nfr.md#toolchain-matrix) |
| 20 | OSV-Scanner coverage for FetchContent C/C++ projects; Hub API field for the LFS SHA-256 | Unverified; SBOM and image scans used instead | M1 | [nfr.md §2](../nfr.md#notes-for-the-owner) |
| 21 | Dev laptop memory bandwidth (~77 GB/s theoretical). Core count closed: 8C/16T Ryzen 7 7735HS (`lscpu`, 2026-11-26) | Bandwidth unverified | M1 (REF-C runs) | [nfr.md §1](../nfr.md#open-points-for-owner-review) |
| 22 | Revisit trigger for D21's FetchContent choice (settled, not reopened) | Switch to a vcpkg manifest only if keeping the hand-kept SBOM list costs too much | Each milestone close | [D21](../decisions.md), [ADR-0018](../adr/0018-build-and-dependencies.md) |

## 18.4 Assumptions

If one of these stops being true, the matching risk in [risks.md](../risks.md) is raised.

| Assumption | If it fails | Source |
|---|---|---|
| Public open-weight models used here (Qwen3, Qwen2.5, OLMoE) stay available on Hugging Face under their current licences | Swap to another Apache/MIT model of the same layout | [feasibility §6 risk 10](../research/feasibility.md) |
| Kaggle keeps a free T4 at about 30 h/week | More paid hours on rented RTX 3090s | [feasibility §5](../research/feasibility.md) |
| RunPod (or Vast.ai) keeps renting RTX 3090/4090, L4 and MI300X at roughly the prices checked on 2026-11-24 | Budget and AMD milestone re-planned | [feasibility §5](../research/feasibility.md) |
| vLLM and llama.cpp run on the same rented machines for fair comparison | Comparison limited to the platforms where both run, and said so | [benchmarking.md](../design-history/benchmarking.md) |
