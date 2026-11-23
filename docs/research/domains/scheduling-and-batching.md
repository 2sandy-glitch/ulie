# Domain 6: Scheduling and batching

**Priority:** Critical · **Status:** ⬜ not started · **Feeds PRD sections:** Functional (scheduling); Architecture; Reliability

Scope as given: [brief.md, domain 6](../brief.md). This note holds the analysis.

## Questions to answer
- Static vs dynamic vs continuous batching; why continuous wins
- Chunked prefill and token budgets (Sarathi-Serve)
- Priority, fairness, starvation prevention, backpressure
- Preemption under memory pressure: recompute vs swap
- Cancellation and batch formation timeouts
- Disaggregated prefill/decode and speculative decoding: v1 or later?

## Sources to start from
- Orca; Sarathi-Serve; DistServe / Splitwise
- vLLM v1 scheduler design docs; SGLang scheduler

## Findings
_(to write: facts with links, versions and dates; mark anything not verified)_

## Options
_(to write: each option with its trade-offs: effort, performance, portability, learning value)_

## Recommendation
_(to write: the choice, and why)_

## Impact on the PRD
_(to write: requirements to add, change or drop; risks; open questions)_
