# ADR-0022: Licence Apache-2.0 and dependency licence policy

| Field | Value |
|---|---|
| Status | Accepted, pending owner review |
| Date | 2026-11-24 |
| Decision record | D5 (Apache-2.0) and D21 (FetchContent, pinned by hash; SBOM from a hand-kept list + Syft) in [../decisions.md](../decisions.md) |
| Supersedes / Amends | Confirms D5 and adds the dependency policy |

## Context
- vLLM, SGLang, TensorRT-LLM, FlashInfer, oneDNN and OpenVINO are Apache-2.0; llama.cpp/ggml is MIT ([licensing](../research/domains/licensing-and-maintainability.md) sections 1-2).
- Every kernel library we might reuse is permissive: FlashAttention and CUTLASS (BSD-3), FlashInfer (Apache-2.0), CK and aiter (MIT), HIP and hipBLAS (MIT) ([licensing](../research/domains/licensing-and-maintainability.md) section 2).
- GPL code cannot go into an Apache-2.0 project. AGPL inside a public server would force release of the whole engine ([licensing](../research/domains/licensing-and-maintainability.md) section 3).
- The CUDA EULA forbids putting the SDK under a source-disclosure licence. cudart, cuBLAS and cuBLASLt are redistributable, unmodified, inside our app, for NVIDIA GPUs only ([licensing](../research/domains/licensing-and-maintainability.md) section 4).
- Model licences are the real trap: Qwen2.5-3B and some Mistral models are research-only; Llama is gated ([licensing](../research/domains/licensing-and-maintainability.md) section 5).
- An engine that downloads weights at run time does not redistribute them ([licensing](../research/domains/licensing-and-maintainability.md) section 5).

## Decision drivers
- Fit with the ecosystem and with companies' legal teams.
- Freedom to reuse any mature kernel or library.
- Patent grant.
- Low upkeep for one developer.

## Options considered
| Option | Pros | Cons |
|---|---|---|
| Apache-2.0 | Patent grant; same as vLLM, SGLang, FlashInfer | Needs a NOTICE file; not GPLv2-compatible |
| MIT | Shortest; same as llama.cpp | No explicit patent grant |
| BSD-3 | Same as CUTLASS, FlashAttention | No explicit patent grant |
| GPLv3 / AGPLv3 | Forces openness | Clashes with the CUDA EULA; puts off companies that might use it; rejected |

## Decision
1. **Our code is Apache-2.0** (confirms D5), with a `NOTICE` file and `SPDX-License-Identifier: Apache-2.0` in every source file. Code copied from another project keeps its notice (for example the vLLM scheduler port credits vLLM).
2. **Dependency policy:**

| Class | Licences | Rule |
|---|---|---|
| Allow | MIT, BSD-2/3, Apache-2.0, Boost, zlib, ISC, NCSA, Intel ISSL, NVIDIA EULA "redistributable" binaries | Use; keep notices |
| Review | MPL-2.0; LGPL (only as an optional, dynamically loaded part); RCCL custom licence | Owner decides case by case, written in this file's follow-ups |
| Block | GPL, AGPL, SSPL, Commons Clause, any non-commercial licence | Never linked or shipped. GPL build tools (GCC) are fine |

3. **Vendor SDKs:** ship only CUDA Attachment A files, unmodified; never nvcc; avoid cuDNN. Publish Dockerfiles always; publish built CUDA images only after the NVIDIA Deep Learning Container License distribution clause is read in full (open question).
4. **SBOM and notices:** a small hand-kept list next to each `FetchContent_Declare` (D21, [ADR-0018](0018-build-and-dependencies.md)) + Syft over each Docker image, merged into SPDX 2.3 JSON plus CycloneDX per release; `THIRD_PARTY_NOTICES` generated from the same list. vcpkg stays an option if upkeep hurts.
5. **Models:** CI and public benchmarks use only Apache-2.0 or MIT models (SmolLM2, GPT-2, Qwen2.5-0.5B/1.5B/7B, Qwen3, Mistral-7B-v0.3, Gemma 4). Avoid Qwen2.5-3B and Mistral research-licence models. Llama only for comparison runs, token as a CI secret. No weights in git or images. The engine reads and logs the model licence; it does not enforce it. Licence and revision are recorded with every result.

## Consequences
- **Good:** any permissive kernel library can be reused (R2 becomes an effort question, not a legal one); familiar licence for users and companies.
- **Bad:** the SBOM list is kept by hand with FetchContent; Syft will not see FetchContent deps.
- **Risks:** a transitive dependency brings in a blocked licence (mitigation: CI licence check). CUDA image redistribution terms unclear (mitigation: Dockerfiles first, images after review). Mixing up Qwen2.5-3B with its siblings (mitigation: model allow-list in CI).

## How we check it
| Check | Method | First milestone |
|---|---|---|
| Headers present | `reuse lint` (or ScanCode) in CPU CI | Phase 1 (basic runtime) |
| No blocked licence | CI job checks the dependency list and SBOM against the policy table | Phase 1 |
| SBOM per release | SPDX + CycloneDX attached to each release | Phase 3 (production serving) |
| Only allowed models | CI fails if a test or benchmark config names a model outside the allow-list | Phase 1 |
| Licence recorded | `environment.json` has model licence and revision | Phase 2 (performance engine) |

## Links
- [licensing-and-maintainability](../research/domains/licensing-and-maintainability.md): sections 1-6, options A and C, recommendation 1-5
- [security-and-supply-chain](../research/domains/security-and-supply-chain.md): F9 (SBOM, scanning), F11 (model licences)
- [recommended-stack](../research/recommended-stack.md) section 12
- [feasibility](../research/feasibility.md): risk 10 (model licence trap)
