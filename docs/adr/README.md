# Architecture decision records

**Owner:** Santhosh · **Status:** accepted · **Last updated:** 2026-11-30 · **Applies to:** v0.1.0 (December 2026)

An ADR is a one-page record of one architecture decision: the context, the options, what we chose
and how we will check that it still holds. The short list of decisions stays in
[../decisions.md](../decisions.md); each ADR holds the full reasoning behind one entry there.

## Where ADRs fit
A proposal that changes an interface, adds a dependency or changes a decision starts as an RFC
([../rfcs/README.md](../rfcs/README.md), D35). When Santhosh accepts it, the outcome is recorded
as a Dxx in [../decisions.md](../decisions.md) and, for architecture, as a new ADR or a dated
amendment here. The RFC holds the discussion; the ADR holds the result.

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

**Milestone labels:** from 2026-11-30, new checks name a release (v0.1.0, v0.2, ...) or a date;
the December schedule is D26 ([../plan/README.md](../plan/README.md)). Older ADRs use phase labels
that follow [../research/feasibility.md](../research/feasibility.md): Phase 0b
(spikes), Phase 1 (basic runtime, includes v0.1), Phase 2 (performance engine), Phase 3
(production serving), Phase 4 (breadth, v1.0), Phase 5 (advanced, after v1). Mapping to M1-M5:
[PRD 4.7](../prd/scope-and-phases.md#adr-and-architecture-phase-labels).

## Index
ADR-0001 to 0022 are dated 2026-11-24; ADR-0023 to 0025 are dated 2026-11-30.
Amendments: ADR-0016 and 0017 on 2026-11-26 (D22); ADR-0004, 0007, 0008, 0016, 0017 and 0021 on
2026-11-30 (D23, D27, D28, D30, D31, D33).

| ADR | Title | Status | Decision record |
|---|---|---|---|
| [0001](0001-record-architecture-decisions.md) | Record architecture decisions | Accepted, pending owner review | Process for D8 onward; with D35, RFCs come first |
| [0002](0002-project-name-ulie.md) | Project name ULIE | Accepted, pending owner review | D8 (R12) |
| [0003](0003-language-cpp-core-and-server.md) | Language: C++20 core and C++ HTTP server in one binary | Accepted, pending owner review | D9 (R1); amends D6 |
| [0004](0004-kernel-strategy-split-hybrid.md) | Kernel strategy: split hybrid behind one ops registry (amended 2026-11-30: fallback chain per op, capability checks) | Accepted, pending owner review | D10 (R2); amends D7; amendment D23 |
| [0005](0005-backend-abstraction.md) | Backend abstraction: two layers, capability-based selection, no silent fallback | Accepted, pending owner review; amended 2026-11-30 (D23) | Supports D10, D12, D13, D23 |
| [0006](0006-tokenizer-hf-tokenizers-via-c-shim.md) | Tokenizer: Hugging Face tokenizers via C shim | Accepted, pending owner review | D11 (R3) |
| [0007](0007-gpu-backend-order-cuda-first-hip-portable.md) | GPU backend order: CUDA first, HIP-portable from day one (amended 2026-11-30: compile-time warp size, 64-bit masks, CI targets) | Accepted, pending owner review | D12 (R4); amendment D23, D31 |
| [0008](0008-platform-support-tiers.md) | Platform support tiers (amended 2026-11-30: tiers become validation status) | Accepted, pending owner review | D13 (R5); amendment D23, D33 |
| [0009](0009-model-architecture-registry-and-scope.md) | Model architecture registry and model scope | Accepted, pending owner review | D14 (R6) |
| [0010](0010-model-formats-safetensors-then-gguf.md) | Model formats: safetensors, then GGUF; strict fuzzed parsers; no pickle | Accepted, pending owner review | D15 (R7) |
| [0011](0011-openai-compatible-http-api.md) | OpenAI-compatible HTTP/1.1 + JSON + SSE API | Accepted, pending owner review | D16 (R8) |
| [0012](0012-staged-process-model.md) | Staged process model (single process, then front + engine worker) | Accepted, pending owner review | D17 (R9) |
| [0013](0013-configuration-flags-env-yaml.md) | Configuration with flags, environment variables and a YAML file | Accepted, pending owner review | D18 (R10) |
| [0014](0014-deployment-and-hosting.md) | Deployment artefacts and project hosting | Accepted, pending owner review | D19 (R11) |
| [0015](0015-no-database-in-v1.md) | No database in v1 | Accepted, pending owner review | None yet (new; owner to add) |
| [0016](0016-paged-kv-cache-and-prefix-index.md) | Own paged KV cache with a hash-chain prefix index (amended 2026-11-26: copy-on-write, radix index; 2026-11-30: KV layout and block hash) | Accepted, pending owner review | D22, D30 (amendments); base from recommended stack, related D10, D14 |
| [0017](0017-token-budget-step-scheduler.md) | Token-budget step scheduler on one engine thread (amended 2026-11-26: sequence groups, overlap; 2026-11-30: engine loop shape) | Accepted, pending owner review | D22, D28 (amendments); base from recommended stack, related D17 |
| [0018](0018-build-and-dependencies.md) | Build with CMake presets, FetchContent pinned by hash, Rust only for the tokenizer shim | Accepted, pending owner review | D21, D11 |
| [0019](0019-observability-metrics-and-profiling-markers.md) | Observability: own metrics registry, vLLM-compatible names, profiling markers | Accepted, pending owner review | D21 (OpenTelemetry row); differs from the brief |
| [0020](0020-security-model.md) | Security model: hostile inputs, strict parsers, keys, integrity, pinned supply chain | Accepted, pending owner review | D15, D18, D21 |
| [0021](0021-testing-and-benchmarking-approach.md) | Testing and benchmarking approach (amended 2026-11-30: test oracles, test kit) | Accepted, pending owner review | D20 (R13), D10; amendment D27, D33 |
| [0022](0022-licence-and-dependency-licence-policy.md) | Licence Apache-2.0 and dependency licence policy | Accepted, pending owner review | D5, D21 |
| [0023](0023-generality-first.md) | Generality first: run-time capability detection, fallback chain, roofline-% targets | Accepted (owner direction) | D23 |
| [0024](0024-portable-test-kit-and-compatibility-matrix.md) | Portable test kit (doctor, selftest, bench) and compatibility matrix | Accepted (owner direction) | D33 |
| [0025](0025-multi-device-process-model.md) | Multi-device process model: seams now, built after December | Accepted (owner direction) | Supports D32; related D17 |

## Open items for the owner's review
- ADR-0015 has no D-number in `decisions.md` yet; the base decisions of ADR-0016 and 0017 have none either (their amendments are D22, D28 and D30). ADR-0025 has no D-number of its own (it supports D32).
- ADR-0019 defers OpenTelemetry, which differs from the brief's "Prometheus + OpenTelemetry".
- ADR-0002: D24 keeps the name ULIE and avoids "tinyserve" in public text. A full collision check of "ULIE" is still open; the repo was renamed to `ulie` on 2026-12-07.
- ADR-0005's "no silent fallback" rule is narrowed by the ADR-0004 amendment (fallback inside one device is allowed and logged). ADR-0005 carries a matching amendment dated 2026-11-30.
