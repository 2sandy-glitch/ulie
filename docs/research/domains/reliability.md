# Domain 11: Reliability and fault tolerance

**Priority:** Critical · **Status:** ⬜ not started · **Feeds PRD sections:** Reliability; Non-functional; Architecture

Scope as given: [brief.md, domain 11](../brief.md). This note holds the analysis.

## Questions to answer
- For each failure in the brief's table: detection, behaviour, cleanup, and how to test it
- Process model: in-process vs worker processes; what isolation buys
- Health and readiness checks; watchdogs; graceful shutdown
- Resource leak detection; idempotency; circuit breakers
- Rule: fallback never silently changes precision or behaviour; how to enforce and report it

## Sources to start from
- vLLM / SGLang / Triton Inference Server failure handling
- Kubernetes liveness and readiness probe practice

## Findings
_(to write: facts with links, versions and dates; mark anything not verified)_

## Options
_(to write: each option with its trade-offs: effort, performance, portability, learning value)_

## Recommendation
_(to write: the choice, and why)_

## Impact on the PRD
_(to write: requirements to add, change or drop; risks; open questions)_
