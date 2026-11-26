# Architecture decision records

An ADR is a one-page record of one architecture decision: the context, the options, what we chose
and how we will check that it still holds. The short list of decisions stays in
[../decisions.md](../decisions.md); each ADR holds the full reasoning behind one entry there.

## How to add one
1. Copy the template from [ADR-0001](0001-record-architecture-decisions.md) (nine parts, in order).
2. Take the next free number. Name the file `NNNN-short-kebab-title.md`. Numbers are never reused.
3. Fill the header table: Status, Date, Decision record (Dxx), Supersedes / Amends.
4. Cite the research note behind every claim, with a relative link.
5. Give each check a method and a first milestone.
6. Add a Dxx entry to [../decisions.md](../decisions.md) that links back, and add a row below.
7. To change a decision, write a **new** ADR that supersedes the old one. In the old ADR, change
   only the status line. A small additive change approved by the owner may be a dated amendment
   section instead ([ADR-0001](0001-record-architecture-decisions.md)).

Keep it to 40-90 lines. Plain English, short sentences, tables.

**Milestone labels** follow [../research/feasibility.md](../research/feasibility.md): Phase 0b
(spikes), Phase 1 (basic runtime, includes v0.1), Phase 2 (performance engine), Phase 3
(production serving), Phase 4 (breadth, v1.0), Phase 5 (advanced, after v1). Mapping to M1-M5:
[PRD 4.7](../prd/scope-and-phases.md#adr-and-architecture-phase-labels).

## Index
All ADRs below are dated 2026-11-24; ADR-0016 and ADR-0017 were amended on 2026-11-26 (D22).

| ADR | Title | Status | Decision record |
|---|---|---|---|
| [0001](0001-record-architecture-decisions.md) | Record architecture decisions | Accepted, pending owner review | Process for D8-D21 |
| [0002](0002-project-name-ulie.md) | Project name ULIE | Accepted, pending owner review | D8 (R12) |
| [0003](0003-language-cpp-core-and-server.md) | Language: C++20 core and C++ HTTP server in one binary | Accepted, pending owner review | D9 (R1); amends D6 |
| [0004](0004-kernel-strategy-split-hybrid.md) | Kernel strategy: split hybrid behind one ops registry | Accepted, pending owner review | D10 (R2); amends D7 |
| [0005](0005-backend-abstraction.md) | Backend abstraction: two layers, capability-based selection, no silent fallback | Accepted, pending owner review | Supports D10, D12, D13 |
| [0006](0006-tokenizer-hf-tokenizers-via-c-shim.md) | Tokenizer: Hugging Face tokenizers via C shim | Accepted, pending owner review | D11 (R3) |
| [0007](0007-gpu-backend-order-cuda-first-hip-portable.md) | GPU backend order: CUDA first, HIP-portable from day one | Accepted, pending owner review | D12 (R4) |
| [0008](0008-platform-support-tiers.md) | Platform support tiers | Accepted, pending owner review | D13 (R5) |
| [0009](0009-model-architecture-registry-and-scope.md) | Model architecture registry and model scope | Accepted, pending owner review | D14 (R6) |
| [0010](0010-model-formats-safetensors-then-gguf.md) | Model formats: safetensors, then GGUF; strict fuzzed parsers; no pickle | Accepted, pending owner review | D15 (R7) |
| [0011](0011-openai-compatible-http-api.md) | OpenAI-compatible HTTP/1.1 + JSON + SSE API | Accepted, pending owner review | D16 (R8) |
| [0012](0012-staged-process-model.md) | Staged process model (single process, then front + engine worker) | Accepted, pending owner review | D17 (R9) |
| [0013](0013-configuration-flags-env-yaml.md) | Configuration with flags, environment variables and a YAML file | Accepted, pending owner review | D18 (R10) |
| [0014](0014-deployment-and-hosting.md) | Deployment artefacts and project hosting | Accepted, pending owner review | D19 (R11) |
| [0015](0015-no-database-in-v1.md) | No database in v1 | Accepted, pending owner review | None yet (new; owner to add) |
| [0016](0016-paged-kv-cache-and-prefix-index.md) | Own paged KV cache with a hash-chain prefix index (amended 2026-11-26: copy-on-write, radix index in M4) | Accepted, pending owner review | D22 (amendment); base from recommended stack, related D10, D14 |
| [0017](0017-token-budget-step-scheduler.md) | Token-budget step scheduler on one engine thread (amended 2026-11-26: sequence groups, overlap scheduling in M4) | Accepted, pending owner review | D22 (amendment); base from recommended stack, related D17 |
| [0018](0018-build-and-dependencies.md) | Build with CMake presets, FetchContent pinned by hash, Rust only for the tokenizer shim | Accepted, pending owner review | D21, D11 |
| [0019](0019-observability-metrics-and-profiling-markers.md) | Observability: own metrics registry, vLLM-compatible names, profiling markers | Accepted, pending owner review | D21 (OpenTelemetry row); differs from the brief |
| [0020](0020-security-model.md) | Security model: hostile inputs, strict parsers, keys, integrity, pinned supply chain | Accepted, pending owner review | D15, D18, D21 |
| [0021](0021-testing-and-benchmarking-approach.md) | Testing and benchmarking approach | Accepted, pending owner review | D20 (R13), D10 |
| [0022](0022-licence-and-dependency-licence-policy.md) | Licence Apache-2.0 and dependency licence policy | Accepted, pending owner review | D5, D21 |

## Open items for the owner's review
- ADR-0015 has no D-number in `decisions.md` yet; the base decisions of ADR-0016 and 0017 have none either (their 2026-11-26 amendments are D22).
- ADR-0019 defers OpenTelemetry, which differs from the brief's "Prometheus + OpenTelemetry".
- ADR-0002: "ULIE" has not been checked for name collisions; the GitHub repo is still `tinyserve`.
