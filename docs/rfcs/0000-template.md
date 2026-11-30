# RFC-0000: Template

**Owner:** Santhosh · **Status:** accepted · **Last updated:** 2026-11-30 · **Applies to:** v0.1.0 (December 2026)

Copy this file to `NNNN-short-kebab-title.md` and replace everything in angle brackets. Delete
this paragraph and any section marked "(optional)" that does not apply. Keep it short and plain;
link evidence instead of copying it. Process: [README.md](README.md).

---

# RFC-NNNN: <short title>

| Field | Value |
|---|---|
| State | Draft (Draft / Review / Accepted / Rejected / Postponed / Withdrawn / Implemented / Superseded by RFC-NNNN) |
| Author | <name> |
| Created | <YYYY-MM-DD> |
| Last updated | <YYYY-MM-DD> |
| Target release | <v0.x.y> |
| Affects | <modules, e.g. kv, sched, backends/cuda> |
| Changes decisions | <Dxx / ADR-NNNN, or "none"> |
| Pull request / tracking issue | <link> |

## Summary
<One paragraph. What changes, in words a new contributor understands.>

## Motivation
<Why now. What problem, which users or which test shows it. Link evidence.>

### Goals
- <what this RFC must achieve>

### Non-goals
- <what it deliberately leaves out>

## Proposal
<How it looks from outside: new flags, API fields, config keys, CLI output, behaviour changes.
A short example request or command helps.>

## Design details
<How it works inside: interfaces (signatures), data layout, threading (the one engine thread,
D28), memory and allocation, error handling and messages.>

### Portability (D23, D31)
| Question | Answer |
|---|---|
| Which backends and devices does it support? | <CPU / CUDA / HIP; capability needed> |
| What is the fallback on a device without that capability? | <next implementation in the chain; log line> |
| Any vendor calls? Only in `src/backends/` or `src/kernels/`? | <yes / no> |
| Any warp-size or lane-mask assumptions? | <none / how handled> |
| Windows, macOS, arm64 concerns? | <...> |

### Dependencies (optional)
<New library or tool: name, pinned version, licence, size, why no existing option works.
Must follow the licence policy (ADR-0022).>

## Test plan
<Tests are written before the code (D27). Name each test and its level.>

| Test | Level (unit / kernel / golden / integration / fuzz) | Oracle | Runs in |
|---|---|---|---|
| <name> | <level> | <HF golden / CPU twin / invariance / spec> | <CPU CI / owner machine> |

- Golden fixtures or tolerance changes needed? <no / yes: Santhosh changes them, not the author>
- How `ulie selftest` and `ulie bench` cover it on owner machines: <...>

## Performance (optional)
<Expected effect as a % of the device's measured roofline, and how it will be measured.
No numbers that were not measured; say "unknown, to measure" instead.>

## Rollout and compatibility
<Default on or off; flag or config key; what happens to existing configs, API clients, results
JSON files or saved KV hashes; how to turn it off or revert; changelog entry; SemVer impact.>

## Drawbacks and risks
| Risk | Effect | Mitigation |
|---|---|---|
| <risk> | <what goes wrong> | <how we limit it> |

## Alternatives considered
| Option | Pros | Cons |
|---|---|---|
| <do nothing> | | |
| <option A> | | |
| **<proposal>** | | |

## Prior art
<How vLLM, SGLang, llama.cpp, TensorRT-LLM or others solve it, with links. What we copy and
what we do differently.>

## Unresolved questions
- <what must be answered before acceptance, and what can wait for implementation>

## Future possibilities (optional)
<Natural next steps that are out of scope here.>

## Decision
<Filled in by Santhosh only.>

| Field | Value |
|---|---|
| Outcome | <Accepted / Rejected / Postponed until vX.Y> |
| Date | <YYYY-MM-DD> |
| Reason | <one or two sentences> |
| Recorded as | <Dxx in decisions.md; ADR-NNNN or amendment> |

## History
| Date | Change |
|---|---|
| <YYYY-MM-DD> | Draft opened |
