# Domain 5: Memory management and KV cache

**Priority:** Critical · **Status:** ⬜ not started · **Feeds PRD sections:** Functional (KV cache); Architecture; Non-functional

Scope as given: [brief.md, domain 5](../brief.md). This note holds the analysis.

## Questions to answer
- KV size formula applied to our target models (table: model × context × batch × dtype)
- PagedAttention block design; block size trade-offs
- Prefix caching designs: hash blocks (vLLM) vs radix tree (SGLang)
- Eviction policies; KV quantization (int8, FP8, KIVI); CPU offloading
- Fragmentation and memory pooling; admission control based on memory estimates
- Results already measured in llm-serving-on-cpu that carry over

## Sources to start from
- vLLM paper and docs (automatic prefix caching)
- SGLang RadixAttention paper
- KIVI, H2O papers; LMCache

## Findings
_(to write: facts with links, versions and dates; mark anything not verified)_

## Options
_(to write: each option with its trade-offs: effort, performance, portability, learning value)_

## Recommendation
_(to write: the choice, and why)_

## Impact on the PRD
_(to write: requirements to add, change or drop; risks; open questions)_
