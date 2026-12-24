# ADR-0013: Configuration with flags, environment variables and a YAML file

| Field | Value |
|---|---|
| Status | Accepted (owner review done 2026-12-15, D40: TOML file in v0.1.0, YAML may follow) |
| Date | 2026-11-24 |
| Decision record | D18 in [../decisions.md](../decisions.md) (settles R10) |
| Supersedes / Amends | None |

## Context
ULIE runs as a hand-started binary, in Docker (env vars) and in Kubernetes (args or a ConfigMap).
All three need the same settings. vLLM uses long flags plus `--config file.yaml` whose keys are
the flag names; llama.cpp gives every flag an `LLAMA_ARG_*` env var
([deployment-and-environments](../research/domains/deployment-and-environments.md), config table).
The research found no evidence for TOML over YAML; it was left to the owner. The brief asks for
YAML ([brief](../research/brief.md)).

## Decision drivers
- One schema, three inputs: no setting that only works one way.
- Fits Docker and Kubernetes without a wrapper script.
- Fail loudly on typos (production reliability).
- Secrets must not end up in files that get committed or in process listings.
- Few dependencies, permissive licences.

## Options considered
| Option | Pros | Cons |
|---|---|---|
| Flags only | Simplest | Long command lines; no file for K8s ConfigMaps |
| YAML file as the main interface | Familiar to ops; nested lists | Two ways to set things unless designed with care; YAML pitfalls |
| **Flags = source of truth, each also an env var, optional file with the same keys** | One schema; same idea as vLLM `--config` | File format still to pick |
| File format TOML (CLI11 reads it natively) | No extra dependency; fewer surprises | Less familiar to ops; not the brief's choice |
| **File format YAML (yaml-cpp 0.9.0, MIT)** | Language of K8s, Helm and vLLM; the brief's choice | One more dependency; indentation and implicit-type pitfalls |

## Decision
- Flags parsed with **CLI11**. Every long flag has an env var (for example `--max-num-seqs` and
  `ULIE_MAX_NUM_SEQS`) and a file key with the same name.
- Optional config file in **YAML**, read with **yaml-cpp**. Precedence: **CLI > env > file > defaults**.
- Unknown keys are errors, in every source. No silent ignore.
- The file carries a `version:` key from the first release, so the schema can change safely.
- Secrets (API keys) only from env vars or from files named by a flag. Never from flags or the
  YAML file itself. Secrets are never printed.
- `ulie --print-config` (name to settle in the PRD) shows the final values and where each came from.

## Consequences
**Good**
- Docker uses env vars, K8s uses args or a mounted file, laptops use flags: same keys everywhere.
- Typos fail at start-up with the bad key named.

**Bad**
- yaml-cpp is an extra dependency to pin and list in the SBOM.
- YAML's implicit types (for example `no` read as false) need strict typed parsing per key.

**Risks**
- Flag, env and file names drift apart. Mitigation: generate all three from one table in code.
- Owner prefers TOML at review. Mitigation: the design is the same; only the reader changes.

## How we check it
| Check | Method | First milestone |
|---|---|---|
| Same key set via flag, env and file gives the same final config | Unit test over the key table | Phase 1 |
| Precedence CLI > env > file > defaults | Unit test | Phase 1 |
| Unknown key or wrong `version:` fails start-up with a clear message | Negative test | Phase 1 |
| A secret passed as a plain flag or YAML value is refused; secrets never appear in logs | Negative test + log scan | Phase 3 |

## Amendment 2026-12-01 (pending Santhosh's review)
Made while building task T04, under the standing rule "pick the industry-standard option and
proceed".

| Item | v0.1.0 |
|---|---|
| File format | **TOML**, read with CLI11's built-in reader (`CLI::ConfigTOML`). No new dependency |
| YAML | May follow after v0.1.0 with yaml-cpp ([third_party/README.md](../../third_party/README.md)); same keys, only the reader changes |
| Keys | Same key table as flags and env vars; file keys are the flag names (`max-num-seqs = 16`) |
| Precedence | Unchanged: CLI > env > file > defaults |
| File rules | Top-level `key = value` only; tables, arrays and repeated keys are errors; optional `version = 1` |
| File location | `--config FILE`, or `ULIE_CONFIG` when no flag is given |

Why: CLI11 is already pinned, so TOML costs nothing; the "Risks" row above already expected a
TOML switch to change only the reader.

## Links
- [deployment-and-environments](../research/domains/deployment-and-environments.md): config mechanisms, libraries, R10 options
- [licensing-and-maintainability](../research/domains/licensing-and-maintainability.md): dependency licences
- [security-and-supply-chain](../research/domains/security-and-supply-chain.md): handling of API keys
- [recommended-stack](../research/recommended-stack.md): section 12, "Config" and "Config file format"
