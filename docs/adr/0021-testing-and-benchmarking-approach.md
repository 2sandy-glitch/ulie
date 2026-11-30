# ADR-0021: Testing and benchmarking approach

| Field | Value |
|---|---|
| Status | Accepted, pending owner review (amended 2026-11-30, D27, D33) |
| Date | 2026-11-24 |
| Decision record | D20 (engines to benchmark against) in [../decisions.md](../decisions.md); D10 (every op has a CPU reference) |
| Supersedes / Amends | Adds rules to the benchmarking protocol, now [../developer-guide/benchmarking.md](../developer-guide/benchmarking.md) (protocol kept) |

## Context
- Exact text equality is too strict on GPUs: float order changes with batch size. The industry pattern is logprob closeness on GPU and exact match only on CPU FP32 ([testing](../research/domains/testing-and-benchmarking.md) F4).
- vLLM compares against HF `transformers` with `check_logprobs_close`. llama.cpp's `test-backend-ops` runs each op on a backend and on the CPU and compares ([testing](../research/domains/testing-and-benchmarking.md) F4).
- Metric definitions differ between benchmark clients, so numbers from two clients are not comparable ([testing](../research/domains/testing-and-benchmarking.md) F3).
- Every serving client speaks the OpenAI HTTP API, so one client can drive all engines ([testing](../research/domains/testing-and-benchmarking.md) F2).
- No local GPU. CPU CI is free on public repos; GPU CI is not ([testing](../research/domains/testing-and-benchmarking.md) F7).
- T4 has no BF16, so all T4 comparisons are FP16 ([testing](../research/domains/testing-and-benchmarking.md) F5).

## Decision drivers
- Catch silent wrong output (feasibility risk 4) before any speed claim.
- Most tests run on the 8-core/16-thread CPU laptop and free CI.
- Numbers must survive scrutiny from vLLM, SGLang and llama.cpp users.
- Small budget: GPU runs are short and planned.

## Options considered
| Option | Pros | Cons |
|---|---|---|
| Text-only golden outputs | Easy | Brittle on GPU; misses near-ties |
| HF logits (CPU FP32) + top-k logprob closeness (GPU) | Proven by vLLM; strong | Needs HF fixtures and a Python tool |
| Own load generator | Full control | High effort; reviewers ask "why not a standard tool" |
| `vllm bench serve` as the one client | Most used; goodput, per-request JSON; community-comparable | Installing vLLM is heavy; pin a version |
| AIPerf / GuideLLM | Vendor-neutral; sweeps | A second set of definitions |
| GitHub GPU runners on every push | Full automation | ~$3/h; never free |
| CPU CI + scheduled Modal GPU job + manual rented runs | ~$0-5/month | GPU tests not on every push |

## Decision
1. **Kernel tests:** every GPU kernel is checked against its CPU twin over a shape grid, with error limits (llama.cpp `test-backend-ops` style). Runs on the CPU side in CI; the GPU side on the GPU job.
2. **Model correctness:** HF `transformers` (in `tools/` only) makes reference fixtures. CPU FP32 logits within about 1e-4 max abs diff. GPU: vLLM-style top-k logprob overlap, and greedy match on at least 99 % of prompts at batch 1. Tiny random-weight checkpoints and SmolLM2-135M in CPU CI.
3. **Equivalence:** batching, paging, prefix cache and graphs on vs off. Exact on CPU FP32, logprob-close on GPU.
4. **Engine tests:** tokenizer ids identical to HF; statistical sampler tests (chi-square); stop strings across token boundaries; streaming deltas equal non-streamed text; fault injection; soak and leak checks; scheduler trace replay with a fake model runner.
5. **Load client:** pinned `vllm bench serve` is the single client for every engine in a comparison. AIPerf cross-checks once per milestone. GenAI-Perf is not used. A `--fake-model` mode checks the client is not the bottleneck.
6. **Micro-benchmark:** own `ulie-bench` modelled on `llama-bench` (prefill and decode tokens/s, repetitions, JSON/CSV).
7. **Engines compared (D20):** vLLM and llama.cpp Must; SGLang Should, from the prefix-cache milestone; TensorRT-LLM Could, one-off "NVIDIA ceiling" on a rented L4.
8. **Fairness rules** added to the protocol: accuracy gate before speed; defaults and tuned for every engine; concurrency curve 1-128 plus 1/10/50/100 stress points; 600 s headline runs; equal KV budget for memory; FP16 on T4; caches flushed between runs.
9. **CI:** CPU tests on Linux x64/arm64, Windows, macOS on every push; scheduled GPU job on Modal; release runs on RunPod/Kaggle with results committed.

## Consequences
- **Good:** most correctness work runs on the laptop; one client gives one set of metric definitions; results look like community numbers.
- **Bad:** GPU regressions can land between scheduled jobs; HF fixtures need a Python environment in `tools/`.
- **Risks:** a lightweight install of only the vLLM bench client is unverified (fallback: AIPerf as primary). SGLang on free T4 drivers is unverified (fallback: run it on a rented L4). Some models overflow in FP16 (mitigation: an FP16-safe model list for T4).

## How we check it
| Check | Method | First milestone |
|---|---|---|
| Kernel twin grid passes | Harness report per kernel in GPU job | Phase 1 (basic runtime) |
| HF closeness | Fixture tests in CPU CI and GPU job | Phase 1 |
| Tokenizer identical | Corpus test vs HF `tokenizers` | Phase 1 |
| Equivalence on/off | A/B tests for each feature as it lands | Phase 2 (performance engine) |
| One client, pinned | `environment.json` records client name and version; reviewed per result | Phase 2 |
| D20 set run | vLLM + llama.cpp results in `results/<version>/` at each perf milestone | Phase 2 |

## Amendment 2026-11-30 (D36): when CI runs
CI no longer runs on every push. Every commit passes the local checks (format, build, tests). CI
runs at checkpoints, on pull requests labelled `run-ci`, on release tags, or when Santhosh starts it.
Windows and macOS CPU builds run only at checkpoints and releases. Details:
[workflow.md](../developer-guide/workflow.md).

## Amendment 2026-11-30 (D27, D33): test oracles and the portable test kit
**Status:** Accepted (owner direction), Santhosh, 2026-11-30. Evidence:
[improvements §3 item 4](../research/improvements.md). Context: AI coding agents write most of
the code (D26), so the tests are the contract and must not be editable by the code's author.

| Change | What it means |
|---|---|
| Locked goldens | `tests/golden/` fixtures and the tolerance tables are changed only by Santhosh. CODEOWNERS names him; a local hook blocks other edits. An agent may propose a change in its PR text, never make it |
| Tests before code | For each feature, the tests land in a separate commit before the code |
| CPU gate | FP32 greedy output exactly equal to HF on the fixed corpus, plus per-layer activation diffs within the tolerance table (HF activation dumps from `tools/`). Replaces "logits within about 1e-4" as the only CPU check |
| GPU gate | 100% greedy match at every step except near-ties: steps where HF's top-2 logit gap is below the recorded threshold. Near-tie steps are listed in the fixture. Replaces "at least 99% of prompts at batch 1" |
| Invariance tests | Same tokens when batch size, request order, chunk size, prefix cache on/off and forced preemption change. Exact on CPU; GPU at non-near-tie steps |
| Kernel test hardening | Output and scratch buffers are filled with NaN before each kernel (poison), guard words sit around buffers (canaries), and KV pages are shuffled |
| Mutation self-test | A small set of known bugs (off-by-one in RoPE position, wrong mask, skipped residual, stale block id) is injected behind a test-only switch. The suite must fail on each one; if it passes, the suite is broken |
| Portable test kit | `ulie doctor`, `selftest` and `bench` write a results JSON; selftest runs the kernel twin grid and the golden check on any machine ([ADR-0024](0024-portable-test-kit-and-compatibility-matrix.md)) |
| Performance targets | Reported as % of each device's measured roofline next to raw numbers (D23). Comparisons against vLLM and llama.cpp (D20) keep the protocol above |
| CI vs owner machines | CI: CPU tests on Linux, Windows, macOS (x64 and arm64), CUDA and HIP compile-only. GPU runs: Santhosh's machines, recorded in the [compatibility matrix](../testing/compatibility-matrix.md). The scheduled paid GPU job is not planned for December |

Extra checks:
| Check | Method | First milestone |
|---|---|---|
| Edits to `tests/golden/` by anyone but Santhosh are blocked | Hook test and CODEOWNERS review rule | v0.1.0 |
| Every injected mutant is caught | `ulie selftest --mutants` in CPU CI | v0.1.0 |
| Qwen3-0.6B CPU greedy exactly equals HF | Golden test in CPU CI | v0.1.0 |

## Links
- [testing-and-benchmarking](../research/domains/testing-and-benchmarking.md): F1-F7, options A-D, test plan, protocol additions
- [scheduling-and-batching](../research/domains/scheduling-and-batching.md): fake runner and trace replay
- [reliability](../research/domains/reliability.md): fault injection
- [feasibility](../research/feasibility.md): risk 4 (silent wrong output)
- [vllm](../research/engines/vllm.md), [llama-cpp](../research/engines/llama-cpp.md), [sglang](../research/engines/sglang.md), [tensorrt-llm](../research/engines/tensorrt-llm.md)
