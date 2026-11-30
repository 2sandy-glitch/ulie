# ULIE PRD v1.0

**Status:** 🟢 v1.0 draft, 2026-11-24, accepted pending owner review · **Built from:** [recommended stack](../research/recommended-stack.md), [feasibility](../research/feasibility.md), [owner's brief](../research/brief.md), [decisions D1-D21](../decisions.md), [ADR-0001 to ADR-0022](../adr/README.md), [architecture v1.0](../design-history/architecture.md), [NFRs](../nfr.md), [benchmark protocol](../design-history/benchmarking.md)

> **Amendment 2026-11-30 (Santhosh; D23-D35).** This PRD is now a detailed requirements reference under the doc freeze ([D25](../decisions.md)). Where it disagrees with the December plan, the plan wins: v0.1.0 scope and dates are in [plan/scope.md](../plan/scope.md) and [plan/timeline.md](../plan/timeline.md) ([D26](../decisions.md)); M1-M5 are now the long-term [roadmap](../plan/roadmap.md). Other changes: generality first ([D23](../decisions.md)); targets as % of each device's roofline with REF-* as examples; INT4 weight-only is a v1.0 Must and any model size that fits is in scope ([D32](../decisions.md)); support tiers become validation status ([D33](../decisions.md)); design changes go through [RFCs](../rfcs/README.md) ([D35](../decisions.md)).

This is the product requirements document (PRD) for **ULIE (Universal LLM Inference Engine)**.
The binary is `ulie`. The GitHub repo is still named `tinyserve`; renaming it is the owner's
action ([D8](../decisions.md)).

The PRD says **what** ULIE must do, **for whom**, and **how we check it is done**. It does not
say how each part is built. That lives in [architecture.md](../design-history/architecture.md) and the
[ADRs](../adr/README.md). How well ULIE does it (speed, security, logs, metrics, reliability,
limits) lives in [nfr.md](../nfr.md).

## Where this PRD comes from

| Input | Role in the PRD |
|---|---|
| [Owner's brief](../research/brief.md) | The six goals: hardware agnostic, model agnostic, environment agnostic, performance, production reliability, extensibility |
| [Recommended stack](../research/recommended-stack.md) | Main input: what we reuse, abstract or build for each component |
| [Feasibility](../research/feasibility.md) | What fits in v1, what comes later, what is out of scope, effort per phase |
| [Domain notes](../research/domains/) and [engine teardowns](../research/engines/) | Evidence for each requirement. Every claim cites one |
| [decisions.md](../decisions.md) D8-D21 | Settle research questions R1-R13. The PRD follows them exactly and does not reopen them |
| [ADRs](../adr/README.md) 0001-0022 | Full reasoning behind each decision |
| [architecture.md](../design-history/architecture.md) v1.0 | Layers, interfaces and request flow the requirements refer to |
| [nfr.md](../nfr.md) v1.0 | All NFR-* requirements. The PRD links to them and never redefines them. Summary sections (10-13, 16) index them with a one-line summary and copied priority and milestone; nfr.md wins on any difference |
| [benchmarking.md](../design-history/benchmarking.md) | How every performance number is measured |

**Not evidence.** The drafts written before the research ([requirements.md](../design-history/requirements.md),
[platform-support.md](../design-history/platform-support.md), [roadmap.md](../design-history/roadmap.md) and the PRD v0.1 text)
are superseded. They were used only for structure and ideas. No requirement here cites them.

## Sections

One file per section. Each file starts with `# N. Section` and a status line like the one above.

| # | Section | What it holds | IDs it owns | Main sources |
|---|---|---|---|---|
| 1 | [Overview](overview.md) | What ULIE is, who it is for, the one-page summary | None | [brief](../research/brief.md), [feasibility](../research/feasibility.md) |
| 2 | [Goals and non-goals](goals-and-non-goals.md) | The six goals as checkable outcomes; what ULIE will not do | G, NG | [brief](../research/brief.md), [feasibility §1-3](../research/feasibility.md) |
| 3 | [Users and use cases](users-and-use-cases.md) | Who runs ULIE and what they do with it | UC | [api-and-serving](../research/domains/api-and-serving.md), [deployment-and-environments](../research/domains/deployment-and-environments.md) |
| 4 | [Scope and phases](scope-and-phases.md) | What is in v1.0, what is later, what is out | None (uses G, NG) | [feasibility](../research/feasibility.md), [recommended stack](../research/recommended-stack.md) |
| 5 | [Architecture](architecture.md) | Architecture rules the code must keep (layers, interfaces, no silent fallback) | AR | [architecture.md](../design-history/architecture.md), ADR-0003, 0004, 0005, 0012, 0017 |
| 6 | [Backends and compatibility](backends-and-compatibility.md) | Backends, platform tiers, compatibility matrix | BC | [hardware-and-accelerators](../research/domains/hardware-and-accelerators.md), D12, D13, ADR-0007, 0008 |
| 7 | [Model support](model-support.md) | Architectures, formats, tokenizer, quantized weights | FR-M | [model-architectures](../research/domains/model-architectures.md), [model-formats-and-loading](../research/domains/model-formats-and-loading.md), D14, D15 |
| 8 | [Functional requirements](functional-requirements.md) | Decoding, scheduling, KV cache, kernels, execution | FR-D, FR-S, FR-K, FR-G, FR-E | [scheduling-and-batching](../research/domains/scheduling-and-batching.md), [memory-and-kv-cache](../research/domains/memory-and-kv-cache.md), [quantization-and-optimization](../research/domains/quantization-and-optimization.md) |
| 9 | [API](api.md) | OpenAI-compatible HTTP API, SSE streaming, CLI | FR-A | [api-and-serving](../research/domains/api-and-serving.md), D16, ADR-0011 |
| 10 | [Performance](performance.md) | Summary and links to the performance NFRs | None (links NFR-P) | [nfr.md §1](../nfr.md#1-performance) |
| 11 | [Reliability](reliability.md) | Summary and links to the reliability NFRs | None (links NFR-R) | [nfr.md §5](../nfr.md#5-error-handling-and-reliability) |
| 12 | [Observability](observability.md) | Summary and links to the logging and monitoring NFRs | None (links NFR-LG, NFR-M) | [nfr.md §3-4](../nfr.md#3-logging) |
| 13 | [Security](security.md) | Summary and links to the security NFRs | None (links NFR-S) | [nfr.md §2](../nfr.md#2-security-and-auth) |
| 14 | [Testing and benchmarking](testing-and-benchmarking.md) | How the requirements are checked: test layers, baselines, gates | TB | [testing-and-benchmarking](../research/domains/testing-and-benchmarking.md), [benchmarking.md](../design-history/benchmarking.md), ADR-0021 |
| 15 | [Deployment and packaging](deployment.md) | Binaries, Docker images, config, hosting, licence and release checks | DP | [deployment-and-environments](../research/domains/deployment-and-environments.md), D18, D19 |
| 16 | [Licensing and maintenance](licensing-and-maintenance.md) | Licence, dependency policy, upkeep | None (links NFR-S) | [licensing-and-maintainability](../research/domains/licensing-and-maintainability.md), ADR-0022 |
| 17 | [Milestones](milestones.md) | M1-M5 and which requirements each one checks | None | [feasibility §7](../research/feasibility.md) |
| 18 | [Risks and open questions](risks-and-open-questions.md) | Risks and points left for the owner | None | [feasibility §6](../research/feasibility.md), all sections |

## Conventions

### Writing
- Plain English, short sentences, tables.
- Every requirement can be checked. A requirement with no way to check it is not finished.
- Every factual claim cites the research note it comes from, with a relative link.
- Where a number is our own estimate, not a measurement or a source, the text says so.
- Each requirement is stated once. Other sections link to it by ID.

### Requirement tables
Every requirement sits in a table with these columns, in this order:

| Column | What goes in it |
|---|---|
| ID | Stable ID from the scheme below, for example `FR-K03` |
| Requirement | One testable statement. "Must", "Should" and so on go in the Priority column, not here |
| Priority | Must, Should, Could, Later or Won't (see below). A split priority names each part, for example "Must (works); Should (target)" |
| How verified | The check: unit test, integration test, fuzz target, benchmark run, CI check, demo or review. Name the test or tool where known. "Scope review" for Won't rows |
| First milestone | M1-M5 (see below), when the requirement is first checked. "M2 (M5)" means first checked at M2, full target checked at M5. Named parts use the same form: "M2 (disconnect), M3 (deadlines)". "after v1.0" for Later items; "n/a" for Won't and Removed rows |
| Source | Research note, decision (Dxx) or ADR the requirement comes from |

### Status lines
Each section file starts with:

```
# N. Section

**Status:** 🟢 v1.0 draft, 2026-11-24, accepted pending owner review · **Built from:** <research notes / ADRs>
```

| Mark | Meaning |
|---|---|
| 🟢 | Research-based v1.0 draft, accepted pending owner review |
| ✅ | Signed off by the owner |
| ⛔ | Superseded; kept for history only |

## ID scheme

IDs are stable. Tests, commits, benchmark reports and the backlog refer to them.

- Format: prefix, a hyphen, two digits, for example `UC-04` or `FR-S12`.
- Numbers run in order inside each prefix. Gaps are allowed.
- **IDs are never reused.** A dropped requirement stays in its table, marked **Removed**, with the reason.
- **Only the owning section defines an ID.** Other sections and documents link to it.
- NFR IDs live in [nfr.md](../nfr.md). The PRD references them and never redefines them.

### IDs the PRD owns

| Prefix | Area | Owning section |
|---|---|---|
| G | Goals | [2. Goals and non-goals](goals-and-non-goals.md) |
| NG | Non-goals | [2. Goals and non-goals](goals-and-non-goals.md) |
| UC | Users and use cases | [3. Users and use cases](users-and-use-cases.md) |
| AR | Architecture rules | [5. Architecture](architecture.md) |
| BC | Backends and compatibility | [6. Backends and compatibility](backends-and-compatibility.md) |
| FR-M | Models, formats, tokenizer, weight loading | [7. Model support](model-support.md) |
| FR-D | Decoding and sampling | [8. Functional requirements](functional-requirements.md) |
| FR-S | Scheduling and batching | [8. Functional requirements](functional-requirements.md) |
| FR-K | KV cache and memory | [8. Functional requirements](functional-requirements.md) |
| FR-G | GPU and CPU kernels, ops registry | [8. Functional requirements](functional-requirements.md) |
| FR-E | Execution: model runner, graphs, device memory | [8. Functional requirements](functional-requirements.md) |
| FR-A | HTTP API and CLI | [9. API](api.md) |
| TB | Test and benchmark infrastructure, correctness test rules, gates | [14. Testing and benchmarking](testing-and-benchmarking.md) |
| DP | Deployment, packaging, configuration, licence and release checks | [15. Deployment and packaging](deployment.md) |

### IDs owned elsewhere (referenced, never redefined)

| Prefix | Area | Owner |
|---|---|---|
| NFR-P | Performance | [nfr.md §1](../nfr.md#1-performance) |
| NFR-S | Security and auth | [nfr.md §2](../nfr.md#2-security-and-auth) |
| NFR-LG | Logging | [nfr.md §3](../nfr.md#3-logging) |
| NFR-M | Monitoring and observability | [nfr.md §4](../nfr.md#4-monitoring-and-observability) |
| NFR-R | Error handling and reliability | [nfr.md §5](../nfr.md#5-error-handling-and-reliability) |
| NFR-SC | Scalability limits and portability | [nfr.md §6](../nfr.md#6-scalability-limits-and-portability) |
| REF-x | Reference benchmark configurations (REF-C, REF-T, REF-L, REF-A ...) | [nfr.md §1](../nfr.md#reference-configurations) |
| F-n | Failure table rows | [nfr.md §5](../nfr.md#failure-table) |
| D1-D21 | Decisions | [decisions.md](../decisions.md) |
| ADR-nnnn | Architecture decision records | [adr/](../adr/README.md) |
| R1-R13 | Research questions (all settled by D8-D21) | [research/README.md](../research/README.md) |
| S1 ... | Phase 0b spikes, for example S1: FlashInfer from C++ on a T4 | [feasibility §7](../research/feasibility.md) |
| T1-T7 | Threat model rows | [nfr.md §2](../nfr.md#2-security-and-auth) |

### Retired IDs cited in research notes

The research notes were written against pre-research drafts and cite their IDs. Those IDs are
retired. Several now name a **different** v1.0 requirement (for example old `FR-A11` was SDK
compatibility; v1.0 FR-A11 is `/tokenize`; old `NFR-M1` to `NFR-M4` were maintenance rules, v1.0
NFR-M01 to NFR-M04 are metrics). Read a research note's ID through this table. Built from
`grep -rnoE '\b(FR|NFR|BC)-[A-Z]*-?[0-9]+' research/`.

| Old ID (cited in) | Old meaning | v1.0 ID |
|---|---|---|
| BC-1 (onnx-runtime) | Detect devices at start-up | BC-07, NFR-LG17 |
| BC-2 | Backend at build time, `--device` | BC-12, BC-13 |
| BC-3 | Start-up summary | NFR-LG17, NFR-LG18, NFR-SC09 |
| BC-4 | Clear error on unsupported setup | NFR-R13, BC-09 |
| BC-5 (onnx-runtime) | No silent fallback | BC-14, BC-15, AR-05, NFR-R14 |
| BC-6 | Dated matrix rows | BC-25 |
| BC-7 | CPU feature detection | BC-07, BC-18 |
| BC-8 (distributed-inference) | Pick one GPU with `--device cuda:N` | BC-13, NFR-SC01 |
| NFR-X1 to NFR-X5 | Platform rows | NFR-SC26 to NFR-SC30 |
| NFR-X6 (observability, repo rules) | Vendor headers only in `src/backends/`, `src/kernels/` | AR-01 |
| NFR-X7 | Backend at build, device at start | BC-12, BC-13 |
| FR-A5 (api-and-serving) | Disconnect cancels and frees KV | FR-A37, NFR-R09 |
| FR-A10 (api-and-serving) | Responses API | FR-A13 |
| FR-A11 (api-and-serving) | Official `openai` SDKs pass our tests | FR-A02, FR-A03 |
| FR-A15 (api-and-serving) | Per-key rate limit | NFR-S18 |
| FR-D7 (scheduling-and-batching) | Speculative decoding | FR-D16 (design hook FR-S09) |
| FR-E4 (distributed-inference) | Tensor parallelism over 2+ GPUs | FR-E09 |
| FR-G1 (sglang, memory, fundamentals) | Own paged decode attention | FR-G08, FR-G09 |
| FR-G2 (sglang, memory, scheduling, fundamentals) | Own prefill attention over paged KV | FR-G10, FR-G12 (FlashInfer path FR-G11) |
| FR-G4, FR-G5, FR-G6 (inference-fundamentals) | Vendor GEMM, own memory-bound kernels, own sampler | FR-G04, FR-G05, FR-G06 |
| FR-G7 (fundamentals, quantization) | Own GEMM as a learning step | FR-G23 |
| FR-K1 (memory) | Paged KV, block size 16 | FR-K02, FR-K03 |
| FR-K2 (memory) | Pool sized from free memory | FR-K04 |
| FR-K3 (sglang, memory) | Prefix cache | FR-K06, FR-K07 (radix tree FR-K20) |
| FR-K4 (memory) | int8 KV | FR-K11 (2-bit KIVI: FR-K15) |
| FR-K5 (memory) | FP8 KV | FR-K12 |
| FR-K6 (memory) | Prefix hit and eviction metrics | NFR-M03 (metric list) |
| FR-K7 (memory) | No allocation on the token path | FR-K01, AR-09 |
| FR-K8 (memory) | Memory estimate | NFR-R01 |
| FR-K9 (memory) | CPU offload | FR-K13 |
| FR-M3 (model-formats) | Own safetensors reader | FR-M31, NFR-S03 |
| FR-M4, FR-M9 (model-formats) | Read `config.json` | FR-M20, FR-M21 |
| FR-M10 (model-formats, model-architectures) | Refuse unknown maths-changing config keys | FR-M22 |
| FR-M5 (model-formats) | Tokenizer through HF `tokenizers` | FR-M50 |
| FR-M5a (model-formats) | Own byte-level BPE for GPT-2 | FR-M56 |
| FR-M6, FR-M7 (model-formats) | Built-in and Jinja chat templates | FR-M60 |
| FR-M13 (model-formats) | Refuse pickle | FR-M34, NFR-S01 |
| FR-M14 (model-formats) | Local directory or `repo@commit` | FR-M33, NFR-S09 |
| FR-M15 (model-formats) | GGUF reader | FR-M36, FR-M80 |
| FR-M17 (model-formats) | Streaming detokenizer holds back split UTF-8 | FR-M54 |
| FR-M18 (model-formats) | `WeightSource` abstraction | FR-M30 |
| FR-M18 (model-architectures) | Per-layer cache spec | FR-K10 |
| FR-M19 (model-formats) | Read `generation_config.json` | FR-M26 |
| FR-M19 (model-architectures) | RoPE scaling in the config normaliser | FR-M05, FR-M21 |
| FR-M20 (model-architectures) | Load the language model from `...ForConditionalGeneration` | Retired; multimodal checkpoints are FR-M14 (Later) |
| FR-O3, FR-O5, FR-O6 (observability) | Structured logs, finish line, prompts off by default | NFR-LG01, NFR-LG11, NFR-LG14 |
| FR-O4 (observability, scheduling) | NVTX / ROCTx ranges | NFR-M13, NFR-M14 |
| FR-O7 (observability) | Monitoring compose file | NFR-M20 |
| FR-O8 (observability) | OpenTelemetry traces | NFR-M22 |
| FR-S1, FR-S2 (scheduling) | Continuous batching, token-budget step | FR-S01, FR-S02 |
| FR-S3 (scheduling) | Chunked prefill | FR-S04 |
| FR-S4 (scheduling) | Preemption | FR-S05 (swap: FR-S17, Won't) |
| FR-S5 (scheduling) | Queue limits; full-queue response | NFR-R10, FR-S12 |
| FR-S6 (memory, scheduling) | Admission watermark | FR-S06 |
| FR-S7 (scheduling) | FCFS, no starvation | FR-S07 |
| FR-S8 (scheduling) | Priority with aging | FR-S14 |
| FR-S9 (scheduling) | Cancellation | FR-S10 |
| FR-S10 (scheduling) | `Policy` and KV-manager interfaces | FR-S08, FR-S11 |
| FR-S11 (scheduling) | Fake model runner and trace replay | FR-S13, TB-17 |
| FR-S12 (scheduling) | Per-client fair scheduling (VTC) | FR-S15 |
| NFR-C2 (sglang, testing) | Outputs identical with features on and off | FR-E07, TB-13 |
| NFR-C3 (memory) | Shared kernel correctness grid | AR-03, TB-08 |
| NFR-C5 (model-formats) | Tokenizer corpus test | FR-M51, TB-12 |
| NFR-D3 (deployment) | Docker images | DP-23 |
| NFR-D4, NFR-D5 (deployment) | Offline use, no admin rights | DP-19, DP-21, DP-18 |
| NFR-D7 (deployment) | Kubernetes manifest | DP-38 to DP-43 |
| NFR-D8 (deployment) | `ulie info` | BC-09, NFR-R13 |
| NFR-L2 (licensing) | SBOM | NFR-S28 |
| NFR-L3, NFR-L6 (licensing) | Dependency licence policy | DP-65, DP-66 |
| NFR-L4 (licensing) | Licence and revision recorded with every result | NFR-P02 |
| NFR-L5 (licensing) | SPDX header | DP-64 |
| NFR-L7 (licensing) | Allowed test and benchmark models | FR-M44 |
| NFR-M1 (licensing) | Backend `api_version` | BC-02 |
| NFR-M2 (licensing) | Version in every file format we own | DP-69, DP-50 |
| NFR-M3 (licensing) | Deprecation policy | DP-15 |
| NFR-M4 (licensing) | Dynamic backend loading | BC-26 |
| NFR-P2 (inference-fundamentals) | % of roofline | NFR-P04, NFR-P07, NFR-P08 |
| NFR-P3 (inference-fundamentals) | Continuous-batching gain | NFR-P17 |
| NFR-P4 (sglang) | Prefix-cache TTFT | NFR-P18 |
| NFR-P5 (memory) | KV waste < 5% | NFR-P22 |
| NFR-Q7 (scheduling) | Extensibility through interfaces | AR-14, AR-15, FR-S08 |
| NFR-R8 (reliability) | Liveness | NFR-M09 |
| NFR-R9 (reliability) | Drain timeout | NFR-R30 |
| NFR-R10 (reliability) | 503 for overload, 429 only for per-key limits | NFR-R10, NFR-R12 (same number, wording changed) |
| NFR-R14 (reliability) | Process model | NFR-R24, NFR-R25 (v1.0 NFR-R14 is "no silent fallback") |
| NFR-S1 (security) | No pickle, no remote code | NFR-S01, NFR-S02 |
| NFR-S2 (security, model-formats) | Strict safetensors and GGUF parsing | NFR-S03, NFR-S04, NFR-S05 |
| NFR-S4 (security) | Checksums | NFR-S10 |
| NFR-S5 (security) | Localhost and API key | NFR-S12, NFR-S13 |
| NFR-S6 (security) | Request limits | NFR-S19, NFR-S20 |
| NFR-S7, NFR-S8 (security) | No crash on bad input | NFR-S21 |
| NFR-S10 (security) | Pinned dependencies | NFR-S25, NFR-S26 |
| NFR-S11 (security) | Licence shown | NFR-LG19 |
| NFR-S13 (security) | Tenant ID | NFR-S23 |
| NFR-S14 (security) | Signature check | NFR-S11 |
| NFR-S15 (security) | Secrets only from env or files | NFR-S24 |
| NFR-S16 (security) | Validate model files in a child process | NFR-S06 |
| NFR-T3 (testing) | Flaky-test quarantine | TB-03 |
| NFR-T6 (testing) | One pinned client | NFR-P05, TB-22 |
| NFR-T7 (testing) | Fake-engine mode | NFR-P06 |
| NFR-T8 (testing) | Sampling by statistical test | TB-14 |

## Priorities

The same scale as [nfr.md](../nfr.md#priorities) (MoSCoW plus Later).

| Priority | Meaning |
|---|---|
| **Must** | v1.0 does not ship without it |
| **Should** | Planned for v1.0. It can slip to a v1.x only with a written reason |
| **Could** | Done if time allows. Most Could rows are in v1.0; a few say "after v1.0" in their milestone column (for example NFR-S18) |
| **Later** | Designed for now, built after v1.0. Listed so the design leaves room for it |
| **Won't** | Out of scope for v1.0. Listed so nobody expects it |

## Milestones

The same five milestones as [nfr.md](../nfr.md#milestones). Section 17 lists what each one checks.

| Milestone | Meaning | Rough match to research phases ([feasibility §7](../research/feasibility.md)) | Hardware |
|---|---|---|---|
| M1 | Foundations on CPU: loader, model, tokenizer, CLI, CI | Phase 1, CPU steps | Dev laptop (8-core/16-thread AVX2 (Ryzen 7 7735HS), ~14 GB RAM), free CI runners |
| M2 | GPU and API: CUDA backend on a T4, OpenAI-compatible server | Phase 1, CUDA steps; API part of Phase 3 | Kaggle T4 (free) |
| M3 | Serving core: paged KV, continuous batching, prefix cache, CPU and CUDA Docker images | Phase 2 core; Docker part of Phase 3 | Kaggle T4; rented L4 or RTX 3090/4090 |
| M4 | Models and optimisation: more architectures, GGUF, quantization, graphs and fusions | Phase 2 optimisation; Phase 4 models and formats | Kaggle T4; rented GPU at the milestone |
| M5 | Production and breadth (v1.0): worker mode, AMD MI300X run, release hardening | Rest of Phase 3 and Phase 4 | Rented L4 and MI300X ($2.39/h) for milestone runs |
| after v1.0 | Not in v1.0 | Phase 5 | Not planned |

The phase match is approximate. ADRs use phase labels; the PRD and NFRs use M1-M5.

## Constraints that shape every requirement

| Constraint | Effect on the PRD | Source |
|---|---|---|
| One developer, learning as they go | Reuse what is large and well tuned; build what is serving-specific and teaches the most. Scope is phased | [recommended stack](../research/recommended-stack.md), D10 |
| No local GPU; dev laptop is an 8-core/16-thread AVX2 (Ryzen 7 7735HS) CPU with ~14 GB RAM (`lscpu`; the brief said 6-core) | M1 is CPU-only. GPU work runs on a free Kaggle T4, then rented GPUs at milestones | [feasibility §5](../research/feasibility.md) |
| Small budget | Paid GPU time only for milestone runs. Every run follows the benchmark protocol so it need not be repeated | [feasibility §5](../research/feasibility.md), [benchmarking.md](../design-history/benchmarking.md) |
| Public models and data only | Test and benchmark models are public Hugging Face models pinned by commit (for example Qwen3-0.6B, Qwen2.5-1.5B-Instruct) | D14, [nfr.md](../nfr.md) NFR-S09 |
| Portfolio project | Results are published with misses and reasons, never tuned to fit | [nfr.md](../nfr.md) NFR-P01 |
| Optional Modal T4 credit | A scheduled GPU test job may use Modal (about $0.59/h, $30/month free credit, checked 2026-11-24). Optional, owner to confirm; Kaggle T4 is the fallback (TB-05) | [testing-and-benchmarking F7](../research/domains/testing-and-benchmarking.md) |

## Glossary

The full glossary is in [architecture.md §10](../design-history/architecture.md#10-glossary). These are the
terms used most in the PRD.

| Term | Meaning |
|---|---|
| ULIE | Universal LLM Inference Engine, this project. The binary is `ulie` |
| PRD | Product requirements document: what the product does and how we check it |
| NFR | Non-functional requirement: how well it does it (speed, safety, limits). In [nfr.md](../nfr.md) |
| ADR | Architecture decision record: one page per design decision. In [adr/](../adr/README.md) |
| Milestone (M1-M5) | A point where a set of requirements is checked. See the table above |
| Tier | How well a platform is supported and tested. Tier 1 is built and tested for every release (CPU on every push; NVIDIA at each milestone). Tier 2 is built and tested in CI, with no performance claims ([D13](../decisions.md), ADR-0008, [section 6.1](backends-and-compatibility.md)) |
| Backend | The code for one kind of hardware (CPU, CUDA, HIP) behind the `Device` interface |
| Ops registry | Table from operation, data type and device to an implementation, chosen once at model load |
| Architecture registry | Table from a model's architecture name to the code that builds it |
| Prefill | Processing the prompt before the first output token. Usually compute-bound |
| Decode | Producing one output token per step. Usually memory-bound |
| KV cache | Stored attention keys and values for tokens already processed |
| Paged KV cache | KV cache stored in fixed-size blocks, found through a per-request block table |
| Prefix cache | Reusing KV blocks when requests start with the same tokens |
| Continuous batching | Requests join and leave the running batch at every step |
| Chunked prefill | Splitting a long prompt over several steps so other requests keep moving |
| Token budget | The most tokens one engine step processes, across all requests |
| `EngineChannel` | The only door between the serving layer and the engine |
| Worker mode | Planned v1.0 layout (Should, M5): a front process plus an engine worker process with a supervisor ([D17](../decisions.md)) |
| TTFT | Time to first token |
| TPOT | Time per output token after the first |
| Roofline | The speed limit set by peak maths or peak memory bandwidth. We report % of the measured peak |
| Safetensors / GGUF | The two model file formats ULIE reads ([D15](../decisions.md)) |
| SSE | Server-Sent Events: how tokens stream to the client over HTTP |
| Spike | A short experiment that answers one question before building |
| Reference config (REF-x) | A fixed model + hardware + precision + workload used for benchmarks ([nfr.md §1](../nfr.md#reference-configurations)) |

### More terms

Grouped by area, one plain line each.

| Term | Meaning |
|---|---|
| **Metrics** | |
| ITL | Inter-token latency: time between two streamed tokens |
| E2E | End-to-end latency of one request |
| SLO | Service-level objective: a latency target, for example TTFT ≤ 2 s |
| Goodput | Requests per second that meet the SLO |
| MFU | Model FLOPs utilisation: achieved maths speed as % of the peak |
| p50 / p95 / p99 | The value that 50%, 95% or 99% of measurements are at or below |
| Histogram / bucket | A metric that counts values into ranges, so percentiles can be worked out later |
| Cardinality | How many label combinations a metric has; high cardinality makes Prometheus slow |
| PromQL | Prometheus query language |
| STREAM | A standard memory-bandwidth benchmark |
| RSS | Resident set size: host memory a process really uses |
| **Testing** | |
| Golden test / oracle / fixture | A test against stored reference output; the oracle makes that output (HF `transformers`); the fixture is the stored file |
| Tiny random checkpoint | A very small model with random weights, used to test code paths quickly |
| FP16-safe list | Models checked not to overflow when run in FP16 on a T4 |
| A/B test | Run with a feature on and off and compare outputs |
| Soak test | Run for a long time at steady load to find leaks |
| Fuzz target | A test that feeds random bytes to a parser to find crashes |
| Sanitizer / compute-sanitizer | Compiler tools that catch memory and undefined-behaviour bugs; compute-sanitizer does this for CUDA |
| Chi-square test | A statistical test that sampled tokens follow the expected probabilities |
| KL divergence | How far one probability distribution is from another; used to compare quantized and full outputs |
| Perplexity / WikiText-2 | How surprised a model is by text (lower is better); WikiText-2 is the standard text for it |
| lm-eval / MMLU | lm-evaluation-harness, a standard accuracy tool; MMLU is one of its tests |
| ShareGPT | A public set of real chat prompts used as a benchmark workload |
| **Models** | |
| MHA / GQA / MQA | Attention with one KV head per query head, shared KV heads per group, or one KV head for all |
| QK-norm / QKV bias | A norm on queries and keys (Qwen3); a bias added to the Q, K, V projections (Qwen2.5) |
| Tied embeddings | The input embedding matrix is reused as the output layer |
| RoPE / NoPE / partial rotary | Rotary position encoding; layers with no position encoding; RoPE on only part of each head |
| RoPE scaling (linear, llama3, yarn) | Ways to stretch RoPE to longer contexts |
| MLA | Multi-head latent attention (DeepSeek): KV stored as a small latent vector |
| Mamba / hybrid linear attention / Gated DeltaNet | Model layers that keep a fixed-size state instead of a KV cache |
| MoE / router / top-k experts | Mixture of experts: a router picks k expert MLPs per token |
| Grouped GEMM | Many small matrix multiplies run as one kernel (used for MoE) |
| EOS | End-of-sequence token |
| **Precision** | |
| W8A8 | 8-bit weights and 8-bit activations |
| E4M3 | The FP8 format with 4 exponent and 3 mantissa bits |
| FNUZ vs OCP | Two FP8 variants: AMD MI300X uses FNUZ, NVIDIA uses the OCP standard |
| MXFP4 / NVFP4 | 4-bit floating-point formats with shared scales |
| Q4_K_M, Q8_0, i-quants | GGUF quantization type names; i-quants are a newer GGUF family not in v1 |
| GPTQ / AWQ | Two ways to make INT4 weight-only checkpoints |
| SmoothQuant / KIVI | An INT8 W8A8 method; a 2-bit KV cache method |
| **Hardware** | |
| PTX / ISA | NVIDIA's portable GPU assembly; a processor's instruction set |
| NVML | NVIDIA's library for GPU telemetry (memory, power, temperature) |
| Ampere / Ada / Hopper / CDNA3 | GPU generations: A100 and RTX 30xx (sm80/86); L4 and RTX 40xx (sm89); H100 (sm90); MI300X |
| AVX2 / AVX-512 / AMX / NEON / SVE | CPU vector instruction sets (x86: AVX2, AVX-512, AMX; ARM: NEON, SVE) |
| **Software** | |
| RAII | C++ rule: an object owns a resource and frees it in its destructor |
| ABI | Binary interface: how compiled code calls other compiled code |
| MoSCoW | Must, Should, Could, Won't priorities |
| SemVer | Version numbers MAJOR.MINOR.PATCH, where MAJOR means breaking change |
| **Operations** | |
| SIGTERM / drain | The stop signal; finishing in-flight requests before exiting |
| Liveness vs readiness | Is the process alive (`/health`) vs can it take requests now (`/ready`) |
| Reverse proxy / TLS | A server in front of ULIE (nginx, Envoy) that handles HTTPS encryption |
| Air-gapped | A machine with no network access |
| Image digest | The `sha256:` hash that pins one exact container image |
| Multi-stage build | A Dockerfile that builds in one image and copies only the result into a slim one |
| RPATH | Where a Linux binary looks for its shared libraries |
| CDI | Container Device Interface: a standard way to pass GPUs into containers |
| kind / Helm / DRA | Kubernetes in Docker (local test cluster); Kubernetes package manager; dynamic resource allocation for GPUs |
| ghcr.io | GitHub Container Registry |
| **Security and release** | |
| CVE | A public ID for a known vulnerability |
| SSRF / DoS / slowloris | Server-side request forgery; denial of service; a DoS that holds connections open slowly |
| Constant-time compare | Comparing secrets in a way that does not leak timing |
| SBOM / SPDX / CycloneDX | Software bill of materials and its two standard formats |
| Attestation / SLSA | A signed statement of how an artefact was built; a framework of such levels |
| OSV-Scanner / Syft | Tools that find known vulnerabilities; and list what is inside an image |
| EULA Attachment A | The list of CUDA files NVIDIA allows apps to redistribute |
| **Services** | |
| Kaggle / Modal / RunPod / Vast.ai | Free notebook GPUs (T4); pay-per-second GPU jobs; rented GPU machines |
| **Deferred work** | |
| Speculative decoding (n-gram, EAGLE) | A cheap draft proposes tokens; the model checks several at once |
| Rejection sampling | The check that keeps speculative output identical in distribution |
| VTC | Virtual token counter: fair scheduling between clients |
| RDMA | Direct memory access over the network, used for multi-node KV transfer |
| vAttention / H2O / StreamingLLM | KV in virtual memory; two lossy KV eviction methods |

## Approval checklist

The PRD is agreed when every box is ticked.

- [ ] The owner has reviewed D8-D21 and ADR-0001 to ADR-0022, and their status is changed from "pending owner review".
- [ ] The open owner points are settled: OpenTelemetry deferred (D21, ADR-0019, differs from the brief); D-numbers for ADR-0015, 0016, 0017; name check for "ULIE" and the repo rename (ADR-0002).
- [ ] Every requirement has an ID, a priority, a verification method, a first milestone and a source.
- [ ] Every ID uses a prefix its section owns. No NFR is redefined or changed in the PRD; NFR index tables say nfr.md wins.
- [ ] Every Must requirement maps to a milestone in [section 17](milestones.md).
- [ ] Every claim cites a research note, decision or ADR. None cites the pre-research drafts.
- [ ] Every performance target names its model, hardware, precision and workload, through a REF-x config in [nfr.md](../nfr.md).
- [ ] Every link in the PRD resolves.
- [ ] The owner has read every section and signed it off below.

The older drafts ([requirements.md](../design-history/requirements.md),
[platform-support.md](../design-history/platform-support.md), [roadmap.md](../design-history/roadmap.md)) were replaced on
2026-11-24 by short pointers to this PRD, [nfr.md](../nfr.md) and the plan. Their old text is in
git history.

## Change log

| Version | Date | Change |
|---|---|---|
| v0.0 | 2026-11-23 | Skeleton: section list and "done when" rule |
| v0.1 | 2026-11-24 | Pre-research draft of all 18 sections from the brief and the older drafts. **Discarded**: written before the research, never committed, not used as evidence |
| v1.0 | 2026-11-24 | Rewritten from the phase 0 research, D8-D21, ADR-0001 to ADR-0022, architecture v1.0 and the NFRs. NFRs moved to [nfr.md](../nfr.md); PRD ID prefixes are G, NG, UC, AR, BC, FR-*, TB and DP. Review fixes: one owner per requirement (duplicates marked Removed or turned into links), aligned priorities and milestones, retired-ID table. Accepted pending owner review |
| v1.1 | 2026-11-26 | Parallel sampling with copy-on-write: FR-K19, FR-S19 new Must (M3); FR-D15, FR-A26 raised to Must. Beam search FR-S20, radix index FR-K20 (replaces FR-K16) and overlap scheduling FR-S21 (replaces FR-S16), all Should at M4. Matches the ADR-0016/0017 amendments and D22. Final review fixes on 2026-11-27 |

## Sign-off

| Role | Name | Date | Version |
|---|---|---|---|
| Owner | | | |
