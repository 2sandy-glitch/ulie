# ADR-0015: No database in v1

| Field | Value |
|---|---|
| Status | Accepted, pending owner review |
| Date | 2026-11-24 |
| Decision record | No D-number yet; new decision made in this ADR. Builds on D17, D18 and D19 in [../decisions.md](../decisions.md). The owner should add it to decisions.md at review |
| Supersedes / Amends | None |

## Context
- ULIE is an inference server. Its live state (requests, KV blocks, prefix cache, metrics) lives in memory and dies with the process. That is normal for vLLM, SGLang and llama-server.
- D17 makes failure handling "fail fast, external restart". A restart must start clean, so no live state should need saving.
- Models are files on disk, pinned by Hugging Face commit hash ([model-formats-and-loading](../research/domains/model-formats-and-loading.md)).
- Benchmark results go to `results/<version>/` as CSV/JSON in git ([benchmarking](../design-history/benchmarking.md)).
- API keys come from a key file; secrets only from env or files (D18; [api-and-serving](../research/domains/api-and-serving.md), [security-and-supply-chain](../research/domains/security-and-supply-chain.md)).
- The OpenAI Responses API can store state, but `store=false` needs none, and `previous_response_id` is optional ([api-and-serving](../research/domains/api-and-serving.md)).
- No research note found a v1 feature that needs a database. The brief lists "API key management" ([brief](../research/brief.md)), which a key file covers for one tenant.

## Decision drivers
- One developer: every extra service is code, tests and ops.
- Environment agnostic: one binary, no extra service to install (D9, D19).
- Clean restart after a sticky GPU error (D17).
- Results must be easy to audit (honest benchmarking).

## Options considered
| Option | Pros | Cons |
|---|---|---|
| **A. No database: memory + files + git** | Nothing to install; stateless pods (D19); restart is clean; results reviewable in PRs | No usage history; key changes need a reload; no multi-tenant accounting |
| B. SQLite file | One file, no server; good for keys and usage counters | Schema, migrations and locking for features v1 does not need |
| C. PostgreSQL / Redis | Scales across replicas; shared state | Extra service on every deploy; breaks "one binary"; far beyond v1 scope |

## Decision
- **No database in v1.**
- Live state: in memory, owned by the engine thread (see [ADR-0017](0017-token-budget-step-scheduler.md)).
- Models: files on disk (safetensors, GGUF), pinned by commit hash.
- Config and API keys: YAML file, env vars and key files (D18).
- Benchmark and test results: CSV/JSON files committed to git.
- Logs and metrics: stdout logs and the Prometheus endpoint. The scraper stores them, not ULIE.

**Triggers to revisit.** Add a store only when one of these becomes a real requirement:

| Trigger | First choice |
|---|---|
| Many API keys that change at run time, or per-key usage and quotas | SQLite (one file, embedded) |
| Stored Responses API state (`store=true`) | SQLite |
| Shared state across several replicas | Revisit then (Postgres or Redis); not before SQLite is outgrown |

## Consequences
- **Good:** nothing to install or migrate; restart is always clean; containers stay stateless; results are versioned with the code.
- **Bad:** no per-key usage history; changing keys needs a reload or restart; `store=true` is unsupported.
- **Risks:** a later feature may grow ad-hoc file formats. Mitigation: any new persisted state needs its own ADR, and SQLite is the default answer.

## How we check it
| Check | Method | First milestone |
|---|---|---|
| Binary links no database library | Inspection of the CMake dependency list and SBOM | Phase 1 |
| Restart loses no needed state | Test: kill and restart the server, then repeat the same requests | Phase 3 |
| Results reproducible from git | Inspection: charts are built only from files in `results/` | Phase 0b |

## Links
- [api-and-serving](../research/domains/api-and-serving.md), [security-and-supply-chain](../research/domains/security-and-supply-chain.md)
- [reliability](../research/domains/reliability.md), [deployment-and-environments](../research/domains/deployment-and-environments.md)
- [model-formats-and-loading](../research/domains/model-formats-and-loading.md), [benchmarking](../design-history/benchmarking.md)
