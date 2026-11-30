# Security Policy

**Owner:** Santhosh · **Status:** accepted · **Last updated:** 2026-11-30 · **Applies to:** v0.1.0 (December 2026)

ULIE reads model files from disk and serves an HTTP API. Both handle untrusted input, so this policy
says what counts as a vulnerability and how to report one.

## Supported versions

| Version | Supported |
|---|---|
| `main` branch | Yes, until v0.1.0 is released |
| v0.1.x (planned, December 2026) | Yes, latest patch only |
| Older pre-1.0 releases | No. Before 1.0 only the latest minor release gets fixes |

## Reporting a vulnerability

**Do not open a public issue.**

- **Now (repository private):** contact the maintainer, Santhosh, directly.
  > **Contact:** _to be added before the repository is made public_ (see [MAINTAINERS.md](MAINTAINERS.md)).
- **Once the repository is public:** use GitHub private vulnerability reporting
  (the "Report a vulnerability" button on the Security tab).

Include:

- the ULIE version or commit, OS, backend and `ulie doctor` output;
- a working proof of concept (script or input files) that shows the problem;
- the impact you expect.

Reports must reflect your own analysis. A report generated entirely by an AI tool, with no working proof
of concept, may be closed.

## Scope

| In scope | Examples |
|---|---|
| Model file parsers | safetensors header and offsets, sharded index, `config.json`; GGUF when added |
| API server | HTTP parsing, SSE streaming, request limits, a request that bypasses the scheduler queue, `/metrics` label growth |
| Tokenizer and chat templates | `tokenizer.json` parsing, template rendering, the Rust C shim |
| Memory safety anywhere in `src/` | Out-of-bounds read or write, use after free, double free |

| Out of scope | Why |
|---|---|
| Prompt injection, jailbreaks, harmful model output | Model behaviour, not an engine bug |
| Running a model file you do not trust without isolation | Run untrusted files in a sandbox; parser bugs are still in scope |
| Exposing the server to an untrusted network without a gateway | ULIE has no authentication or quotas in v0.1; put a gateway in front |
| Denial of service by sending very large but valid requests | Treated as a normal bug unless it crashes or corrupts state |
| Bugs in third-party code | Report them to that project; tell us if ULIE needs to update |

## Response targets

Best effort by one maintainer. These are targets, not guarantees.

| Step | Target |
|---|---|
| Acknowledge the report | 3 working days |
| First assessment and severity | 10 working days |
| Fix for critical or high severity | 30 days |
| Fix for moderate or low severity | Next planned release |
| Public disclosure | After the fix is released, or 90 days after the report, whichever is first |

Severity uses CVSS-style tiers: critical (remote code execution with no conditions), high (code
execution or data loss under limited conditions), moderate (crash or partial disruption), low (minor
information leaks, local-only weaknesses). Critical and high fixes are prepared privately. Moderate and
low fixes may be made in public PRs.

Credit goes to the first reporter of each issue, unless they ask not to be named. Inputs from fixed
parser bugs are added to the fuzz corpus in `tests/fuzz/`.
