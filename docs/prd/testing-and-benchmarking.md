# 14. Testing and benchmarking

**Status:** 🟢 v1.0 draft, 2026-11-24, accepted pending owner review · **Built from:** [testing-and-benchmarking](../research/domains/testing-and-benchmarking.md), [ADR-0021](../adr/0021-testing-and-benchmarking-approach.md), [D10, D20](../decisions.md), [benchmark protocol](../design-history/benchmarking.md), [recommended stack §13](../research/recommended-stack.md), [reliability](../research/domains/reliability.md), [scheduling-and-batching](../research/domains/scheduling-and-batching.md), [feasibility](../research/feasibility.md), [nfr.md](../nfr.md), [architecture v1.0](../design-history/architecture.md)

> **Amendment 2026-11-30 (Santhosh; D23-D35).** This PRD is now a detailed requirements reference under the doc freeze ([D25](../decisions.md)). Where it disagrees with the December plan, the plan wins: v0.1.0 scope and dates are in [plan/scope.md](../plan/scope.md) and [plan/timeline.md](../plan/timeline.md) ([D26](../decisions.md)); M1-M5 are now the long-term [roadmap](../plan/roadmap.md). Test oracles follow [D27](../decisions.md) (locked goldens, tests before code, exact CPU greedy, GPU 100% except recorded near-ties, invariance and mutation tests). The portable test kit is [ADR-0024](../adr/0024-portable-test-kit-and-compatibility-matrix.md). Current strategy: [developer-guide/testing.md](../developer-guide/testing.md).

This section says **how every requirement in the PRD and in [nfr.md](../nfr.md) is checked**:
which test layers exist, what each one compares against, where it runs, and what blocks a
milestone or a release.

The main risk it guards against is silent wrong output: a model that loads and produces
fluent text that is still wrong ([feasibility](../research/feasibility.md) risk 4). So
correctness is checked against a reference **before** any speed number counts
([ADR-0021](../adr/0021-testing-and-benchmarking-approach.md)).

**In short**
- Correctness is checked against Hugging Face before any speed number counts.
- Almost every test runs on CPU in free CI; GPU tests run on a T4 job and at milestone rentals.
- Standard tools measure speed (`vllm bench serve`, AIPerf); ULIE builds only its own engine tests.
- Every Must requirement names a test in one traceability table; a milestone closes only when they pass.
- Raw results, settings and misses are committed and published.

**IDs.** This section owns the **TB** prefix (test and benchmark infrastructure, correctness
test rules, gates). TB rows say *how* a behaviour is tested. The behaviour itself is owned by
the FR-, AR-, BC- or NFR- row named in each TB row. Everything else is referenced, never
restated:

| Topic | Owned by |
|---|---|
| Benchmark method, fairness, accuracy gate, client sanity check, performance targets, cold start, regression budget | NFR-P01 to NFR-P30 ([nfr.md §1](../nfr.md#1-performance)) |
| Fuzzing of parsers, pickle refusal, hash checks | NFR-S01 to NFR-S10 ([nfr.md §2](../nfr.md#2-security-and-auth)) |
| Sanitizers, soak, leak checks, fault-injection flags, failure-table coverage | NFR-R35 to NFR-R41 ([nfr.md §5](../nfr.md#5-error-handling-and-reliability)) |
| Platform tiers and toolchain pinning | NFR-SC26 to NFR-SC35 ([nfr.md §6](../nfr.md#6-scalability-limits-and-portability)) |
| "Every op has a CPU reference", trace-replay and fake-engine design rules | AR-03, AR-08, AR-11 ([section 5](architecture.md)) |
| What is compared, at which milestone | [Section 17](milestones.md) |

## 14.1 Principles

| # | Principle | Why | Source |
|---|---|---|---|
| 1 | **Correct first, fast second.** No speed number for a config that fails the correctness suite | MLPerf requires accuracy before performance; silent wrong output is the top technical risk | [testing F4, F6](../research/domains/testing-and-benchmarking.md), NFR-P03 |
| 2 | **Hugging Face is the oracle.** HF `transformers` and `tokenizers` make the reference outputs, in `tools/` only | It is the reference implementation; vLLM tests itself the same way | [testing F4](../research/domains/testing-and-benchmarking.md), [D9](../decisions.md) |
| 3 | **Exact on CPU FP32, close on GPU.** GPU float order changes with batch size, so GPU checks use log-probability closeness, not equal text | Industry pattern (vLLM `check_logprobs_close`, llama.cpp `test-backend-ops`) | [testing F4](../research/domains/testing-and-benchmarking.md) |
| 4 | **Most tests need no GPU.** The dev machine has none, and CPU CI is free on public repos | 8-core/16-thread AVX2 (Ryzen 7 7735HS) laptop; GPU CI is never free | [testing F7](../research/domains/testing-and-benchmarking.md) |
| 5 | **Reuse the measuring tools, build the engine-specific tests.** No own load generator | Reviewers trust standard clients; metric definitions differ between clients | [testing F2, F3, option A](../research/domains/testing-and-benchmarking.md) |
| 6 | **One client, one stopwatch.** Every engine in one comparison is measured by the same pinned client | Numbers from two clients are not comparable | [testing F3](../research/domains/testing-and-benchmarking.md), NFR-P05 |
| 7 | **Publish misses.** Raw files, settings and losing results are published | Honest numbers are the portfolio | [testing summary](../research/domains/testing-and-benchmarking.md), NFR-P01 |

## 14.2 Test layers

Each layer has one oracle (what "right" means) and one pass rule.

| Layer | What it checks | Oracle | Pass rule | Runs on | When | Requirements |
|---|---|---|---|---|---|---|
| Unit | Parsers, config normaliser, block manager, prefix index, sampler masks, error classifier | Hand-written expected values | All pass | CPU CI | Every push | TB-01, TB-04 |
| Kernel | Each GPU kernel vs its CPU twin over a shape grid | CPU reference op (AR-03) | Error within the per-op limit | CPU side in CI; GPU side on the GPU job | Every GPU-touching PR, every GPU milestone | TB-08 |
| Model | Logits and greedy tokens per registered architecture | HF fixtures | CPU FP32 max abs diff ≤ 1e-4; GPU top-k logprob overlap and ≥ 99% greedy match at batch 1 | CPU CI (tiny models); GPU job | Every push / GPU job | TB-09, TB-10, TB-11 |
| Tokenizer | Token ids, decode round trip, chat template | HF `tokenizers`, `apply_chat_template` | Identical ids and strings | CPU CI | Every push | TB-12 |
| Equivalence | Batching, paging, prefix cache, chunked prefill, graphs: on vs off | The same engine with the feature off | Exact on CPU FP32; logprob-close on GPU | CPU CI; GPU job | As each feature lands | TB-13 |
| Sampling | temperature 0, top-k/top-p/min-p, penalties, seeds | softmax(logits/T) after masks; HF `LogitsProcessor` | Masks exact; chi-square p > 0.01 on 10k samples; same seed gives same output | CPU CI | Every push | TB-14 |
| Streaming and stops | SSE deltas, UTF-8 splits, `usage` chunk, `[DONE]`, stop strings across tokens, `finish_reason` | Non-streamed output; OpenAI semantics | Byte-identical; stop string never leaked | CPU CI | Every push | TB-15 |
| API compatibility | Endpoints through the official `openai` SDK and plain HTTP | OpenAI API behaviour | SDK parses every response and error | CPU CI | Every push | TB-16 |
| Scheduler | Admission, preemption, budget, fairness | Fake model runner + recorded traces | Same decisions as the stored trace; invariants hold | CPU CI | Every push | TB-17 |
| Quality | Output-changing features (quantized weights, quantized KV) | FP16/BF16 run of the same model | Perplexity and KL within the stated limit | GPU job; CPU for small models | When the feature lands, every release | TB-18 |
| Fuzz | Model-file parsers, config, templates, request JSON | Sanitizers: no crash, no UB | Zero findings | CPU CI (short), scheduled (long) | Every PR | NFR-S04, NFR-S05 |
| Sanitizer | Full CPU suite under ASan/LSan/UBSan; GPU suite under `compute-sanitizer` | Sanitizers | Zero reports | CPU CI; Kaggle T4 | Every push; every GPU milestone | NFR-R35, NFR-R36 |
| Fault | Injected OOM, bad kernel, NaN, hang, slow client, worker kill | Failure table F-1 to F-13 | Expected error, no crash of the server, blocks freed | CPU CI; Kaggle T4 | Every push / GPU job | NFR-R38, NFR-R39, NFR-R40 |
| Stress | 1/10/50/100 users, long context, mixed, overload | Server metrics before and after | 0 errors below capacity; clean 503 above; KV blocks and RSS back to baseline | GPU job (small model); release runs | Each serving milestone, every release | TB-19 |
| Soak | 1 hour at moderate load | Memory and block counts | Growth < 1% after warm-up | Release runs | Every release | NFR-R37 |
| Compatibility | Each row of the compatibility matrix | Functional suite | Row passes | CPU CI (OS rows); GPU job and rentals (GPU rows) | Every release | TB-20 |
| Benchmark | Speed, latency, memory vs other engines | [Benchmark protocol](../design-history/benchmarking.md) | Targets in NFR-P | Laptop; Kaggle T4; rented GPUs | Each performance milestone | NFR-P01 to NFR-P30, TB-21 to TB-27 |

## 14.3 Requirements: test infrastructure

| ID | Requirement | Priority | How verified | First milestone | Source |
|---|---|---|---|---|---|
| TB-01 | The CPU test suite needs no GPU and no network at test time. Fixtures are stored in the repo or fetched once by a pinned download (`repo@commit` and SHA-256), so anyone can run `ctest` on a laptop | Must | CI job runs the CPU suite with networking off after the fixture fetch step | M1 | [testing F7](../research/domains/testing-and-benchmarking.md), [D9](../decisions.md) |
| TB-02 | Tests use GoogleTest/CTest for C++ and pytest for API, streaming and sampling suites. GPU tests carry CTest labels (`gpu`, `cuda`, `hip`) so the CPU job can skip them and the GPU job can select them | Must | CI config review; `ctest -L gpu -N` lists only GPU tests | M1 | [testing reuse table](../research/domains/testing-and-benchmarking.md), [ADR-0021](../adr/0021-testing-and-benchmarking-approach.md) |
| TB-03 | A failing test blocks the merge or the release. A flaky test is fixed or quarantined within one week, with an open issue that names it. A quarantined test still runs and its result is reported. No test is deleted to make CI green | Must | Branch protection requires the CPU job; quarantine list in the repo, each line linked to an issue | M1 | [testing risks](../research/domains/testing-and-benchmarking.md) (GPU nondeterminism) |
| TB-04 | The CPU suite runs on every push on GitHub standard runners for every Tier 1 and Tier 2 CPU platform: Linux x64, Linux arm64, Windows x64 and macOS arm64 (tiers are NFR-SC26 and NFR-SC28). A ROCm compile-only job runs on every push from the first shared kernel (NFR-SC30, AR-07) | Must | CI workflow file; green badge per platform | M1 | [testing F7, option C3](../research/domains/testing-and-benchmarking.md), [recommended stack §12](../research/recommended-stack.md) |
| TB-05 | A GPU test job runs the `gpu`-labelled suite on a Modal T4 on a schedule (at least weekly) and on any PR labelled `gpu`. A PR that touches `src/backends/cuda/kernels/`, `src/backends/` or the model runner cannot merge until that job passes. Kaggle T4 is the free fallback when Modal credit runs out | Must | CI config; PR history shows the GPU job on GPU-touching PRs | M2 | [testing option C3](../research/domains/testing-and-benchmarking.md), [ADR-0021](../adr/0021-testing-and-benchmarking-approach.md) |
| TB-06 | GPU and benchmark results from Kaggle, Modal and rented machines are committed under `results/<version>/` with `environment.json` (format owned by NFR-P02), so a GPU pass is visible in the repo even though the hardware is gone | Must | The results-check script (NFR-P02) runs in CPU CI on every commit that touches `results/` | M2 | [benchmark protocol](../design-history/benchmarking.md), [ADR-0021](../adr/0021-testing-and-benchmarking-approach.md) |
| TB-07 | **Traceability.** Every Must requirement in the PRD and in [nfr.md](../nfr.md) names at least one test, benchmark or review in a table in `tests/README.md` (ID → test name → layer → runs on). A milestone closes only when every Must requirement first checked at that milestone has a passing entry | Must | Script checks that every Must ID in the PRD and NFR files appears in the table; review at each milestone | M1 | [ADR-0021](../adr/0021-testing-and-benchmarking-approach.md), [README conventions](README.md), NFR-R39 (same idea for failure rows) |

## 14.4 Requirements: correctness

| ID | Requirement | Priority | How verified | First milestone | Source |
|---|---|---|---|---|---|
| TB-08 | **Kernel twin grid.** Every GPU kernel is run against its CPU twin with random inputs over a shape grid: batch, heads, KV heads, head dim, block size, sequence length, and edge cases (length 1, block boundaries, empty and full blocks). Each op has a written error limit per dtype. The harness follows llama.cpp `test-backend-ops` and prints one pass/fail line per op and shape. The behaviour is owned by AR-03; this row owns only the test | Must | Harness report in the GPU job; the CPU side of each case runs in CPU CI | M2 | [testing F4](../research/domains/testing-and-benchmarking.md), [ADR-0021](../adr/0021-testing-and-benchmarking-approach.md) §1, [D10](../decisions.md), AR-03 |
| TB-09 | **Reference fixtures.** `tools/make_reference.py` uses HF `transformers` to write reference logits, top-k logprobs and greedy tokens for a fixed prompt set, per model, at `repo@commit`. Fixtures record the `transformers` version and the model commit. Regenerating a fixture is a reviewed change | Must | Script run in a pinned Python environment; fixture diff reviewed in the PR | M1 | [ADR-0021](../adr/0021-testing-and-benchmarking-approach.md) §2, [recommended stack](../research/recommended-stack.md) (correctness oracle) |
| TB-10 | **CPU FP32 model check.** For every registered architecture, CPU FP32 logits are within 1e-4 max absolute difference of the HF fixtures. CPU CI uses tiny random-weight checkpoints for every architecture plus SmolLM2-135M; Qwen3-0.6B (REF-C) runs on the laptop and in a scheduled CPU job. The behaviour is owned by FR-M40; this row owns only the test | Must | Model test layer in CPU CI | M1 | [ADR-0021](../adr/0021-testing-and-benchmarking-approach.md) §2, [testing F4](../research/domains/testing-and-benchmarking.md) |
| TB-11 | **GPU model check.** On GPU (FP16 on T4, BF16 elsewhere), where generated tokens differ from HF, the HF token is in ULIE's top-k logprobs and vice versa (vLLM `check_logprobs_close` rule, k = 5 to start). Greedy output matches HF on ≥ 99% of prompts at batch 1. Models used on the T4 come from an **FP16-safe list**, kept in the repo, of models checked for FP16 overflow | Must | Model test layer in the GPU job; FP16-safe list reviewed when a model is added | M2 | [testing F4, F5](../research/domains/testing-and-benchmarking.md), [ADR-0021](../adr/0021-testing-and-benchmarking-approach.md) §2 |
| TB-12 | **Tokenizer and template.** Token ids are identical to HF `tokenizers` on a fixed corpus: English, Hindi, Tamil, code, emoji, special tokens and whitespace edge cases. Decode round-trips. The rendered chat template is byte-identical to HF `apply_chat_template` for each registered model. The behaviour is owned by FR-M51; this row owns only the test | Must | Corpus and template tests in CPU CI | M1 | [testing test plan](../research/domains/testing-and-benchmarking.md), [ADR-0006](../adr/0006-tokenizer-hf-tokenizers-via-c-shim.md), [ADR-0021](../adr/0021-testing-and-benchmarking-approach.md) §4 |
| TB-13 | **Equivalence A/B.** Each output-preserving feature (continuous batching, paged KV, prefix cache, chunked prefill, GPU graphs, fused kernels) has an A/B test on a fixed prompt set with the feature on and off. CPU FP32: tokens identical. GPU: the TB-11 rule. The test lands in the same PR as the feature. The behaviour is owned by FR-E07; this row owns only the test | Must | A/B suite in CPU CI and the GPU job; PR review checks the test exists | M3 | [ADR-0021](../adr/0021-testing-and-benchmarking-approach.md) §3, [ADR-0016](../adr/0016-paged-kv-cache-and-prefix-index.md), [recommended stack](../research/recommended-stack.md) (cache on/off A/B) |
| TB-14 | **Sampling by statistics.** temperature 0 equals greedy. top-k, top-p and min-p masks on fixed logits match hand-computed results exactly. A chi-square test on 10,000 seeded samples against softmax(logits/T) after masks gives p > 0.01. The same seed gives the same output. Repetition and presence penalties match HF `LogitsProcessor` on the same logits. The behaviour is owned by FR-D02; this row owns only the test | Must | Sampling suite in CPU CI | M1 | [testing option B4, test plan](../research/domains/testing-and-benchmarking.md) |
| TB-15 | **Streaming and stops.** Concatenated SSE deltas equal the non-streamed text byte for byte, including UTF-8 characters split across tokens. The stream ends with a `usage` chunk and `[DONE]`. EOS, `max_tokens`, single and multiple stop strings (including strings that span token boundaries) end generation with the right `finish_reason`, and the stop string never appears in the output. The behaviour is owned by FR-D07 and FR-M54; this row owns only the test | Must | Streaming and stop suites in CPU CI (pytest + `openai` SDK + httpx) | M2 | [testing test plan](../research/domains/testing-and-benchmarking.md), [ADR-0021](../adr/0021-testing-and-benchmarking-approach.md) §4 |
| TB-16 | **SDK compatibility.** The API suite runs through the official `openai` Python SDK, pinned in CI, plus raw HTTP for cases the SDK hides. Every endpoint in [section 9](api.md) and every error code has at least one test. The behaviour is owned by FR-A02; this row owns only the test | Must | API suite in CPU CI against a tiny model | M2 | [recommended stack](../research/recommended-stack.md) (Python SDK), [ADR-0011](../adr/0011-openai-compatible-http-api.md) |
| TB-17 | **Scheduler without a GPU.** The scheduler and KV manager run against a fake model runner (`FakeExecutor`) in CPU CI. Recorded request traces are replayed and the step decisions compared with stored results. Invariants checked every step: token budget never exceeded, no block owned twice, all blocks returned when requests end | Must | Trace-replay suite in CPU CI | M3 | [scheduling-and-batching](../research/domains/scheduling-and-batching.md), [ADR-0017](../adr/0017-token-budget-step-scheduler.md), [ADR-0021](../adr/0021-testing-and-benchmarking-approach.md) §4, AR-08 |
| TB-18 | **Quality for output-changing features.** Quantized weights and quantized KV report WikiText-2 perplexity, KL divergence against the FP16/BF16 run, and % identical greedy tokens, with the limit stated before the run. One small lm-eval-harness task runs through `/v1/completions` (`local-completions`) each release | Must (PPL/KL); Should (lm-eval) | Quality script output committed with the results | M4 | [testing F4, option B3](../research/domains/testing-and-benchmarking.md), NFR-P03 |

## 14.5 Requirements: load, stress and compatibility

| ID | Requirement | Priority | How verified | First milestone | Source |
|---|---|---|---|---|---|
| TB-19 | **Stress suite.** A thin runner drives the pinned client at 1, 10, 50 and 100 concurrent users (each at least 5 minutes), long-context inputs at 50% and ~95% of max context, a mixed set (ShareGPT-style sample plus 10% long prompts) and an overload run above capacity. Pass: zero errors below capacity; clean 503 with `Retry-After` above it (NFR-R10); KV blocks used and RSS back to baseline after each run, read from `/metrics`; p99 latency reported. The behaviour is owned by NFR-SC20; this row owns only the test | Must | Stress runner on the GPU job with a small model; full run at each serving milestone and release | M3 | [testing test plan, reuse table](../research/domains/testing-and-benchmarking.md), [api-and-serving](../research/domains/api-and-serving.md) (cpp-httplib needs load tests) |
| TB-20 | **Compatibility matrix.** Each row of the compatibility matrix in [section 6](backends-and-compatibility.md) (OS × backend × model × format × precision) passes the functional suite before a release claims it. CPU OS rows run in CPU CI; GPU rows run on the GPU job or a rented machine. A row with no passing run is listed as untested, not supported. The behaviour is owned by BC-25 and FR-M42; this row owns only the test | Must | Release checklist links one result per row | M3 (M5) | [testing test plan](../research/domains/testing-and-benchmarking.md), [D13](../decisions.md), [ADR-0008](../adr/0008-platform-support-tiers.md) |

## 14.6 Requirements: benchmark tooling

The benchmark **method and targets** are NFR-P01 to NFR-P30. These requirements cover the tools
that produce the numbers.

| ID | Requirement | Priority | How verified | First milestone | Source |
|---|---|---|---|---|---|
| TB-21 | **One command per benchmark.** `bench/run.py <config>` starts the engine (ULIE or a competitor), runs the warm-up, runs 3 measured repetitions, and writes raw CSV/JSON and `environment.json` into `results/<version>/` | Must | Run the command on the laptop (REF-C) and on Kaggle (REF-T); results-check script passes | M2 | [benchmark protocol](../design-history/benchmarking.md), [testing reuse table](../research/domains/testing-and-benchmarking.md) |
| TB-22 | **Pinned versions per round.** Each benchmark round has a lock file with the exact versions of the load client (`vllm bench serve`), AIPerf, and every competitor engine and its flags. The lock file is committed **before** the first measured run (supports NFR-P01) | Must | Git history shows the lock file before the results | M2 | [testing risks](../research/domains/testing-and-benchmarking.md) (fast-moving flags), NFR-P05 |
| TB-23 | **Micro-benchmark tests.** The `ulie bench` subcommand (owned by FR-A40 in [section 9](api.md)) is tested here: output schema, repetition count and JSON/CSV fields. It is the tool behind NFR-P07, NFR-P08, NFR-P20 and NFR-P30. `ulie bench` in [nfr.md](../nfr.md) and ADR-0021 means this subcommand | Must | Output format test in CPU CI; first REF-C run committed | M1 | [ADR-0021](../adr/0021-testing-and-benchmarking-approach.md) §6, [testing F2](../research/domains/testing-and-benchmarking.md) |
| TB-24 | **Roofline and memory probes.** A copy-bandwidth probe and a GEMM-peak probe run per device (used by NFR-P04). A memory sampler reads NVML (or `rocm-smi`) every 100 ms during runs and records peak device memory, KV used and KV waste. The behaviour is owned by NFR-P04; this row owns only the test | Must | Probe and sampler output in each results folder | M1 (CPU), M2 (GPU) | [testing protocol additions 10](../research/domains/testing-and-benchmarking.md), [inference-fundamentals](../research/domains/inference-fundamentals.md) |
| TB-25 | **Cold-start script** that records each stage of NFR-P27 (process start, weights loaded, KV allocated, warm-up done, `/ready`, first token) and the page-cache state. The behaviour is owned by NFR-P27; this row owns only the test | Must | Script output in each release's results | M2 | [testing protocol additions 11](../research/domains/testing-and-benchmarking.md) |
| TB-26 | **Charts from raw files only.** A chart script reads `results/<version>/` and makes every published chart, including the concurrency curve (1 to 128 plus 1/10/50/100), goodput, and the roofline chart. No hand-edited numbers | Must | Charts rebuild from a clean checkout; reviewer reruns the script | M2 | [benchmark protocol](../design-history/benchmarking.md) rule 6 |
| TB-27 | **Cross-check client.** Once per milestone, one headline config is also measured with AIPerf. A difference of more than 10% between the two clients on the same run is explained in the write-up before results are published (the 10% is our own threshold, to be reviewed after the first round) | Should | Both outputs in the results folder; write-up section | M3 | [testing option A4](../research/domains/testing-and-benchmarking.md), [ADR-0021](../adr/0021-testing-and-benchmarking-approach.md) §5 |

## 14.7 Requirements: gates

| ID | Requirement | Priority | How verified | First milestone | Source |
|---|---|---|---|---|---|
| TB-28 | **Milestone gate.** A milestone is done only when: (1) every requirement first checked at it passes its check (TB-07); (2) all earlier tests still pass; (3) its numbers are measured with the protocol and committed; (4) its write-up is written (what was built, tests, numbers, misses and why, trade-offs); (5) the owner has reviewed it | Must | Milestone checklist in [section 17](milestones.md), signed by the owner | M1 | [feasibility §7](../research/feasibility.md), [benchmark protocol](../design-history/benchmarking.md) |
| TB-29 | **Release gate.** A release needs: CPU suite green on all CI platforms; GPU suite green on a T4 and on the release's headline GPU; sanitizer and fuzz jobs clean; stress and soak passed; regression check (NFR-P29) passed or the regression published with its reason | Must | Release checklist with links to each job and result | M2 | [ADR-0021](../adr/0021-testing-and-benchmarking-approach.md) §9, NFR-P29 |
| TB-30 | **Accuracy before speed in the tool.** `bench/run.py` refuses to write a result unless the model and equivalence tests (TB-10, TB-11, TB-13) passed for the same commit and config. This is how NFR-P03 is enforced. The behaviour is owned by NFR-P03; this row owns only the test | Must | Test: run the bench with a failing correctness record; it exits with an error | M2 | NFR-P03, [testing F6](../research/domains/testing-and-benchmarking.md) |

## 14.8 Won't

| ID | Requirement | Priority | How verified | First milestone | Source |
|---|---|---|---|---|---|
| TB-31 | Own HTTP load generator. Reason: high effort; reviewers ask why a standard client was not used; metric definitions would be ours alone | Won't | Scope review | n/a | [testing option A1](../research/domains/testing-and-benchmarking.md) |
| TB-32 | GenAI-Perf as a client. Reason: its README says it is being phased out in favour of AIPerf | Won't | Scope review | n/a | [testing F2](../research/domains/testing-and-benchmarking.md) |
| TB-33 | GitHub GPU runners on every push. Reason: about $3.12/h and never free, even on public repos | Won't | Scope review | n/a | [testing F7, option C2](../research/domains/testing-and-benchmarking.md) |
| TB-34 | Nightly multi-engine benchmark harness. Reason: inferenceX already does this at scale; out of budget | Won't | Scope review | n/a | [testing reuse table](../research/domains/testing-and-benchmarking.md) |
| TB-35 | Text-only golden outputs as the GPU correctness check. Reason: brittle on GPU; misses near-ties | Won't | Scope review | n/a | [testing option B1](../research/domains/testing-and-benchmarking.md) |

## 14.9 Benchmarking at a glance

The rules are in the [benchmark protocol](../design-history/benchmarking.md) and NFR-P01 to NFR-P06. This table
is a map, not new requirements.

| Item | Choice | Where it is required |
|---|---|---|
| Engines compared | vLLM and llama.cpp (`llama-server`): Must. SGLang: Should, from the prefix-cache milestone. TensorRT-LLM: Could, one-off "NVIDIA ceiling" on a rented L4, labelled as such | [D20](../decisions.md), NFR-P05, NFR-P14, NFR-P15, NFR-P16 |
| Load client | Pinned `vllm bench serve` for every engine; AIPerf cross-check once per milestone | NFR-P05, TB-22, TB-27 |
| Client sanity | `--fake-model` streams at a fixed rate; client must measure it within 5% at 100 streams | NFR-P06 |
| Reference configs | REF-C (laptop CPU), REF-T0 and REF-T (Kaggle T4, FP16), REF-L (L4, headline), REF-D (RTX 3090/4090), REF-A (MI300X) | [nfr.md reference configurations](../nfr.md#reference-configurations) |
| Workloads | Fixed 128/512/2,048 in and 128/512 out; shared prefix; mixed ShareGPT-style | [benchmark protocol](../design-history/benchmarking.md) |
| Concurrency | 1, 2, 4, 8, 16, 32, 64, 128 plus 1/10/50/100; headline runs 600 s | [testing protocol additions 7](../research/domains/testing-and-benchmarking.md) |
| Fairness | Same GPU, model, precision, prompts, output length, template; equal KV budget; defaults and tuned for every engine; caches flushed; FP16 on T4 | NFR-P05 |
| Headline metrics | Output tokens/s, TTFT, TPOT, ITL (p50/p95/p99), goodput under the SLO (TTFT ≤ 2 s, TPOT ≤ 100 ms, owner to confirm), % of roofline | NFR-P07 to NFR-P18 |

## 14.10 Where tests run and what it costs

| Place | What runs there | Cost (checked 2026-11-24, estimates marked) | Source |
|---|---|---|---|
| Dev laptop (8-core/16-thread AVX2 (Ryzen 7 7735HS), ~14 GB RAM, no GPU) | Full CPU suite, REF-C benchmarks, per-change CPU benchmark (NFR-P30) | Free | [README constraints](README.md) |
| GitHub standard runners | CPU suite on Linux x64/arm64, Windows, macOS; sanitizers; short fuzzing; ROCm compile-only | Free and unlimited on public repos; limited free minutes while private | [testing F7](../research/domains/testing-and-benchmarking.md), [recommended stack §12](../research/recommended-stack.md) |
| Modal T4 | Scheduled and `gpu`-labelled GPU job | ≈ $0.59/h; $30/month free credit. Two 15-minute jobs a week ≈ $1.30/month (estimate) | [testing F7](../research/domains/testing-and-benchmarking.md) |
| Kaggle T4 | REF-T benchmarks, `compute-sanitizer`, fault injection on real hardware; GPU fallback | Free; quota not published (≈ 30 h/week, unverified) | [testing F7](../research/domains/testing-and-benchmarking.md) |
| RunPod L4 / RTX 3090/4090 | Headline comparisons (REF-L, REF-D), stress and soak at milestones | L4 $0.44/h; a 3-hour session ≈ $1.30-2.10 (estimate) | [testing F7](../research/domains/testing-and-benchmarking.md), [nfr.md REF-L, REF-D](../nfr.md#reference-configurations) |
| RunPod MI300X | REF-A run and HIP fault check at M5 | $2.39/h | [recommended stack](../research/recommended-stack.md), NFR-P21, NFR-R41 |
| RunPod L4, one-off | TensorRT-LLM ceiling run | ≈ $2-3 for about 4 hours (estimate) | [testing F7](../research/domains/testing-and-benchmarking.md) |

## 14.11 Test plan by milestone

What each milestone adds. [Section 17](milestones.md) owns the full list of requirements per milestone.

| Milestone | Test layers that come online | Benchmarks |
|---|---|---|
| M1 | CPU CI on all platforms; unit, tokenizer, model (CPU FP32), sampling; sanitizers; fuzz targets; traceability table | `ulie bench` and bandwidth probe on REF-C; per-change CPU check |
| M2 | GPU job (Modal + Kaggle); kernel twin grid; GPU model check; streaming, stops, SDK suite; first fault-injection flags; `compute-sanitizer` | REF-T0/REF-T vs vLLM and llama.cpp at batch 1; fake-engine check; cold start |
| M3 | Equivalence A/B; scheduler trace replay; stress suite; soak; full fault set; Docker images under fault injection | REF-T and REF-L concurrency curves, goodput, prefix cache, memory at equal KV budget; SGLang added; AIPerf cross-check |
| M4 | Quality (PPL/KL) for quantized weights and KV; GGUF parser fuzzing; graph equivalence | Graphs on/off; quantized comparisons within one format family |
| M5 | Worker-mode fault tests; Windows shutdown; MI300X suite; full compatibility matrix | REF-A results; TensorRT-LLM ceiling (Could); release regression check |

## 14.12 Open points for owner review

| Point | Proposal | Source |
|---|---|---|
| Make the repo public before heavy CI? | Yes: CPU runners become free and unlimited | [testing open questions](../research/domains/testing-and-benchmarking.md) |
| Monthly GPU budget for testing | ≤ $10/month outside milestone runs | [testing open questions](../research/domains/testing-and-benchmarking.md) |
| Goodput SLO | TTFT ≤ 2 s, TPOT ≤ 100 ms on 0.5-3B models | [testing protocol additions 8](../research/domains/testing-and-benchmarking.md) |
| FP16-safe model list for T4 | Start with Qwen2.5 and Qwen3 small models; check each for overflow | [testing F5](../research/domains/testing-and-benchmarking.md) |
| Can `vllm bench serve` be installed without the full vLLM stack? | Unverified. Fallback: AIPerf as the primary client for that round | [ADR-0021](../adr/0021-testing-and-benchmarking-approach.md) risks |
| Modal T4 for the scheduled GPU job (TB-05) | Optional, owner to confirm. Modal is not in the owner's constraint list; Kaggle T4 alone is the fallback | [testing F7](../research/domains/testing-and-benchmarking.md) |
| SGLang on Kaggle T4 drivers (needs CUDA 13) | Unverified. Fallback: run SGLang on a rented L4 only | [testing F5](../research/domains/testing-and-benchmarking.md) |
