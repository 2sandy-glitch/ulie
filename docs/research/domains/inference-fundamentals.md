# Domain 4: LLM inference fundamentals

**Priority:** Critical · **Status:** ⬜ not started · **Feeds PRD sections:** Architecture; Non-functional (performance)

Scope as given: [brief.md, domain 4](../brief.md). This note holds the analysis.

## Questions to answer
- Prefill vs decode: work done, bottlenecks, how each scales with batch and length
- Compute-bound vs memory-bound; arithmetic intensity; roofline for our target GPUs
- Definitions we will use for TTFT, TPOT, ITL, end-to-end latency (align with vLLM/SGLang benchmark tools)
- Sampling methods and stopping conditions
- Multi-token decoding options (speculative, multi-token prediction) and where they fit

## Sources to start from
- Orca (OSDI 2022); vLLM (SOSP 2023)
- Roofline model papers and GPU spec sheets
- vLLM / SGLang benchmark scripts for metric definitions

## Findings
_(to write: facts with links, versions and dates; mark anything not verified)_

## Options
_(to write: each option with its trade-offs: effort, performance, portability, learning value)_

## Recommendation
_(to write: the choice, and why)_

## Impact on the PRD
_(to write: requirements to add, change or drop; risks; open questions)_
