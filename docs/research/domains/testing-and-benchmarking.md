# Domain 14: Testing and benchmarking

**Priority:** Critical · **Status:** ⬜ not started · **Feeds PRD sections:** Testing and benchmarking; Non-functional

Scope as given: [brief.md, domain 14](../brief.md). This note holds the analysis.

## Questions to answer
- Functional test plan: loading, tokenization, generation, streaming, sampling, stops
- Compatibility test plan against the matrix; what CI can cover without GPUs
- Stress tests: 1/10/50/100 users, long context, mixed
- Benchmark method against vLLM, SGLang, TensorRT-LLM, llama.cpp: same model, hardware, precision, context, workload
- Which existing benchmark tools to reuse (vLLM bench, SGLang bench, GenAI-Perf)

## Sources to start from
- vLLM benchmarks; SGLang bench_serving; NVIDIA GenAI-Perf
- MLPerf Inference LLM rules

## Findings
_(to write: facts with links, versions and dates; mark anything not verified)_

## Options
_(to write: each option with its trade-offs: effort, performance, portability, learning value)_

## Recommendation
_(to write: the choice, and why)_

## Impact on the PRD
_(to write: requirements to add, change or drop; risks; open questions)_
