# 13. Security

**Status:** 🟢 v1.0 draft, 2026-11-24, accepted pending owner review · **Built from:** [nfr.md §2](../nfr.md#2-security-and-auth), [ADR-0020](../adr/0020-security-model.md), [security-and-supply-chain](../research/domains/security-and-supply-chain.md), [recommended-stack §11](../research/recommended-stack.md#11-security), decisions [D15, D18, D21](../decisions.md)

> **Amendment 2026-11-30 (Santhosh; D23-D35).** This PRD is now a detailed requirements reference under the doc freeze ([D25](../decisions.md)). Where it disagrees with the December plan, the plan wins: v0.1.0 scope and dates are in [plan/scope.md](../plan/scope.md) and [plan/timeline.md](../plan/timeline.md) ([D26](../decisions.md)); M1-M5 are now the long-term [roadmap](../plan/roadmap.md). Vulnerability reporting: [SECURITY.md](../../SECURITY.md).

## 13.1 What this section is for

This section is the PRD's view of security. It says what ULIE protects, from whom, and which requirement covers each risk.

The security requirements themselves live in [nfr.md §2](../nfr.md#2-security-and-auth) as **NFR-S01 to NFR-S31**. That file is the source of truth. The tables below only point to them, with a one-line summary, so a reader can see the whole picture in one place. If a summary here and the NFR text ever differ, the NFR text wins.

This section owns no requirement IDs of its own.

## 13.2 Security in one paragraph

ULIE treats **every model file and every request body as hostile input**. Most real bugs in inference engines are in file parsers and missing limits, not in crypto ([security F1](../research/domains/security-and-supply-chain.md#f1-threat-model-who-attacks-an-inference-engine-and-how)). So ULIE builds a few small, strict, fuzzed parsers and limit checks. It reuses standard free tools for everything else: TLS at a reverse proxy, OSV-Scanner, Syft, GitHub attestations ([ADR-0020](../adr/0020-security-model.md), [recommended-stack §11](../research/recommended-stack.md#11-security)). We write no crypto.

## 13.3 Threat model (summary)

The full table, with real CVEs for each row, is in [nfr.md §2, Threat model](../nfr.md#threat-model).
The T1-T7 row IDs are owned there.

| # | Attacker | Entry point | Worst outcome | Covered by |
|---|---|---|---|---|
| T1 | Malicious model publisher | Weight files (safetensors, GGUF, pickle) | Code runs on the host, or the engine crashes | NFR-S01 to NFR-S06 |
| T2 | Malicious model publisher | Chat template | Code runs, or a render never ends | NFR-S07, NFR-S08 |
| T3 | Download-path attacker, or a silently changed repo | Model download | Swapped or corrupt weights | NFR-S09 to NFR-S11 |
| T4 | Network client, with or without a key | HTTP API | One request crashes or stalls the server; admin routes reached | NFR-S12 to NFR-S21; NFR-R10 |
| T5 | Co-tenant | Shared prefix cache (timing) | Guesses another user's prompt | NFR-S22, NFR-S23 |
| T6 | Insider or ops mistake | Flags, logs, error bodies | Prompts, API keys or HF token leak | NFR-S24; NFR-LG14, NFR-LG16, NFR-LG20 |
| T7 | Upstream dependency or CI attacker | C++ libraries, GitHub Actions, base images | Their code ends up in our release | NFR-S25 to NFR-S31 |

## 13.4 Requirements by area

These tables are an index of [nfr.md §2](../nfr.md#2-security-and-auth) rows, copied with a
one-line summary. They define nothing; if anything here differs, nfr.md wins. "How verified" is
shortened; the full method is in nfr.md.

### Model files: strict parsers, fuzzing, no pickle

| ID | Requirement (summary) | Priority | How verified | First milestone | Source |
|---|---|---|---|---|---|
| [NFR-S01](../nfr.md#model-files-strict-parsers-fuzzing-no-pickle) | Pickle checkpoints (`.bin`, `.pt`, `.pth`, `.ckpt`) are refused with a clear message pointing to safetensors or the offline converter | Must | Unit test per extension, plus a renamed pickle | M1 | [D15](../decisions.md), [security F2](../research/domains/security-and-supply-chain.md#f2-model-file-safety) |
| [NFR-S02](../nfr.md#model-files-strict-parsers-fuzzing-no-pickle) | No code from a model repo ever runs; no `trust_remote_code` equivalent | Must | Design review; unknown-field test | M1 | [security F2](../research/domains/security-and-supply-chain.md#f2-model-file-safety) |
| [NFR-S03](../nfr.md#model-files-strict-parsers-fuzzing-no-pickle) | Strict safetensors reader: 100 MB header cap, checked arithmetic, no overlaps or holes, dtype allow-list, tensor-count cap; errors name file and tensor | Must | Valid/invalid corpus built with Python `safetensors` | M1 | [security F2](../research/domains/security-and-supply-chain.md#f2-model-file-safety), [model-formats-and-loading](../research/domains/model-formats-and-loading.md) |
| [NFR-S04](../nfr.md#model-files-strict-parsers-fuzzing-no-pickle) | libFuzzer + ASan/UBSan targets for model files, configs, tokenizer shim boundary, templates and request JSON; ClusterFuzzLite in CI | Must | CI job green; crashes go into the regression corpus | M1 (files, config); M2 (request JSON, templates) | [security F10](../research/domains/security-and-supply-chain.md#f10-fuzzing-parsers) |
| [NFR-S05](../nfr.md#model-files-strict-parsers-fuzzing-no-pickle) | Strict GGUF v3 reader with explicit caps and its own fuzz target before GGUF ships | Should | Tests that rebuild known llama.cpp CVE patterns | M4 | [D15](../decisions.md), [llama-cpp](../research/engines/llama-cpp.md) |
| [NFR-S06](../nfr.md#model-files-strict-parsers-fuzzing-no-pickle) | Optional: validate model files in a short-lived child process first | Could | Crashing validator leaves the server up | M5 | [security option E3](../research/domains/security-and-supply-chain.md#e-parser-hardening-and-crash-containment) |

### Chat templates

| ID | Requirement (summary) | Priority | How verified | First milestone | Source |
|---|---|---|---|---|---|
| [NFR-S07](../nfr.md#chat-templates) | Templates run in a reused C++ Jinja subset with no exec, imports, file or network access, and limits on steps, output size and time | Must | Infinite-loop, huge-output and deep-recursion templates each get 4xx in time | M2 | [recommended-stack](../research/recommended-stack.md), [security F2](../research/domains/security-and-supply-chain.md#f2-model-file-safety) |
| [NFR-S08](../nfr.md#chat-templates) | Templates come from the model only; a request-supplied template is refused unless the operator turns it on | Must | API test: 400 by default | M2 | [security recommendation 4](../research/domains/security-and-supply-chain.md#recommendation) |

### Integrity of model files

| ID | Requirement (summary) | Priority | How verified | First milestone | Source |
|---|---|---|---|---|---|
| [NFR-S09](../nfr.md#integrity-of-model-files) | Models are named `repo@commit`; a branch name gets a warning and the resolved commit is logged | Must | Same `repo@commit` resolves to the same files on two machines | M1 | [security F3](../research/domains/security-and-supply-chain.md#f3-integrity-and-signing) |
| [NFR-S10](../nfr.md#integrity-of-model-files) | Each weight file's SHA-256 is checked against the Hub LFS hash before first use; a mismatch blocks loading | Must | Flip one byte, expect refusal naming file and both hashes | M1 | [security option B2](../research/domains/security-and-supply-chain.md#b-integrity-verification) |
| [NFR-S11](../nfr.md#integrity-of-model-files) | Opt-in `--verify-signature` that calls the official `model_signing` tool | Later | Valid signature passes, tampered file fails | after v1.0 | [security option B3](../research/domains/security-and-supply-chain.md#b-integrity-verification) |

### API authentication and network exposure

| ID | Requirement (summary) | Priority | How verified | First milestone | Source |
|---|---|---|---|---|---|
| [NFR-S12](../nfr.md#api-authentication-and-network-exposure) | Bind to `127.0.0.1` by default; warn when binding wider with no API key | Must | Network-namespace test; warning check | M2 | [security option C1](../research/domains/security-and-supply-chain.md#c-api-auth-and-tls) |
| [NFR-S13](../nfr.md#api-authentication-and-network-exposure) | Bearer API keys, constant-time compare, on **every route except `/health` and `/ready`**, including `/metrics` | Must | Route-table test fails CI for any unclassified route | M2 | [security F5](../research/domains/security-and-supply-chain.md#f5-api-security), [api-and-serving F8](../research/domains/api-and-serving.md) |
| [NFR-S14](../nfr.md#api-authentication-and-network-exposure) | A separate admin key for control routes; with no admin key set, they return 403 | Must | API test: 401 / 403 / 2xx / 403 cases | M2 (M3 at the latest) | [api-and-serving F8](../research/domains/api-and-serving.md) |
| [NFR-S15](../nfr.md#api-authentication-and-network-exposure) | Auth failures return 401 or 403 with no echoed key or content; counted in a metric with no key label | Must | API test on bodies and labels | M2 | [security F5](../research/domains/security-and-supply-chain.md#f5-api-security) |
| [NFR-S16](../nfr.md#api-authentication-and-network-exposure) | TLS at a reverse proxy; a tested nginx example with gzip off for streams | Must (docs and example) | Example runs in CI; HTTPS `curl` gets a stream | M3 | [security F8](../research/domains/security-and-supply-chain.md#f8-tls-and-secrets) |
| [NFR-S17](../nfr.md#api-authentication-and-network-exposure) | Built-in TLS (cpp-httplib + OpenSSL) as an opt-in build flag | Could | Self-signed certificate test | M5 | [security option C2](../research/domains/security-and-supply-chain.md#c-api-auth-and-tls) |
| [NFR-S18](../nfr.md#api-authentication-and-network-exposure) | Per-key quotas with 429 and rate-limit headers (never used for overload) | Could | Load test: one key over budget, others unaffected | after v1.0 | [api-and-serving F8](../research/domains/api-and-serving.md) |

### Input limits

All limits are config keys with safe defaults ([D18](../decisions.md)). Invalid input returns a 4xx. It never crashes the server.

| ID | Requirement (summary) | Priority | How verified | First milestone | Source |
|---|---|---|---|---|---|
| [NFR-S19](../nfr.md#input-limits) | Limits on body size, prompt tokens, `max_tokens`, `n`, `top_logprobs`, stop strings, messages; every token ID `< vocab_size` | Must | One API test per limit, just under and just over | M2 | [security F6](../research/domains/security-and-supply-chain.md#f6-resource-exhaustion-attacks) |
| [NFR-S20](../nfr.md#input-limits) | Connection limits and timeouts (header, body, idle, slow client, per-request wall time) against slowloris | Must | Slow-client load test; `/health` still answers | M2 | [security F6](../research/domains/security-and-supply-chain.md#f6-resource-exhaustion-attacks) |
| [NFR-S21](../nfr.md#input-limits) | No `assert`, abort or unchecked index on input-derived values; crashes on input are security bugs | Must | Request-JSON fuzz target with sanitizers; review checklist | M2 | [security, impact on PRD](../research/domains/security-and-supply-chain.md#impact-on-the-prd) |

### Tenancy and prompt privacy

| ID | Requirement (summary) | Priority | How verified | First milestone | Source |
|---|---|---|---|---|---|
| [NFR-S22](../nfr.md#tenancy-and-prompt-privacy) | v1 is documented as **single-tenant**; docs state the prefix-cache timing leak | Must | Doc review | M3 | [security F7](../research/domains/security-and-supply-chain.md#f7-tenant-isolation-and-prompt-privacy) |
| [NFR-S23](../nfr.md#tenancy-and-prompt-privacy) | A tenant ID is mixed into the prefix-cache hash; different tenants never share blocks | Must | Unit test: two tenants, zero shared blocks | M3 | [security option D2](../research/domains/security-and-supply-chain.md#d-tenant-isolation), [memory-and-kv-cache](../research/domains/memory-and-kv-cache.md) |

### Secrets

| ID | Requirement (summary) | Priority | How verified | First milestone | Source |
|---|---|---|---|---|---|
| [NFR-S24](../nfr.md#secrets) | API keys, admin key and HF token come only from env vars or files; never flags or plain YAML; never logged | Must | Config test rejects a flag secret; log scan; `ps` check in Docker | M1 (HF token); M2 (API keys) | [D18](../decisions.md), [security F8](../research/domains/security-and-supply-chain.md#f8-tls-and-secrets) |

### Supply chain

| ID | Requirement (summary) | Priority | How verified | First milestone | Source |
|---|---|---|---|---|---|
| [NFR-S25](../nfr.md#supply-chain) | C++ deps pinned by hash (FetchContent `URL_HASH`), Rust by `Cargo.lock`, base images by digest | Must | CI check fails on any unpinned item | M1 | [D21](../decisions.md), [security F9](../research/domains/security-and-supply-chain.md#f9-dependency-scanning-sbom-and-build-provenance) |
| [NFR-S26](../nfr.md#supply-chain) | Every GitHub Action pinned by full commit SHA | Must | CI lint on `uses:` lines | M1 | [security F9](../research/domains/security-and-supply-chain.md#f9-dependency-scanning-sbom-and-build-provenance) |
| [NFR-S27](../nfr.md#supply-chain) | OSV-Scanner on SBOM, lockfiles and images; high or critical findings block a release unless waived in writing | Must | CI output kept per release | M1 (source); M3 (images) | [security F9](../research/domains/security-and-supply-chain.md#f9-dependency-scanning-sbom-and-build-provenance) |
| [NFR-S28](../nfr.md#supply-chain) | SBOM (SPDX 2.3 + CycloneDX) per release; `THIRD_PARTY_NOTICES` from the same data | Must | Script checks every pinned dep is in the SBOM | M1 (source); M3 (images) | [D21](../decisions.md), [licensing-and-maintainability](../research/domains/licensing-and-maintainability.md) |
| [NFR-S29](../nfr.md#supply-chain) | GitHub artifact attestations (SLSA Build L2) on release artifacts | Should | `gh attestation verify` passes | M5 | [security F9](../research/domains/security-and-supply-chain.md#f9-dependency-scanning-sbom-and-build-provenance) |
| [NFR-S30](../nfr.md#supply-chain) | Docker images run as non-root and ship no model weights | Must | `id -u` ≠ 0; no weight files in image layers | M3 | [ADR-0014](../adr/0014-deployment-and-hosting.md), [deployment-and-environments](../research/domains/deployment-and-environments.md) |
| [NFR-S31](../nfr.md#supply-chain) | `SECURITY.md` with a private reporting route, plus a threat-model page kept in sync | Should | Doc review each milestone | M3 | [licensing-and-maintainability](../research/domains/licensing-and-maintainability.md) |

## 13.5 Related requirements owned elsewhere

These touch security but belong to other sections. Each is stated once, where it lives.

| ID | What it covers | Owner |
|---|---|---|
| NFR-LG14, NFR-LG15 | No prompt or output text in logs by default; opt-in `--log-prompts` with a size cap | [nfr.md §3](../nfr.md#3-logging) |
| NFR-LG16 | Secrets never logged; `Authorization` header always stripped | [nfr.md §3](../nfr.md#3-logging) |
| NFR-LG19 | Model licence logged at load when found; informational only | [nfr.md §3](../nfr.md#3-logging) |
| NFR-LG20 | Effective-config line shows secrets as `"***"` | [nfr.md §3](../nfr.md#3-logging) |
| NFR-M05 | Metric labels carry no user content, keys or paths | [nfr.md §4](../nfr.md#4-monitoring-and-observability) |
| NFR-R10 | Bounded wait queue; overload gets 503, not a crash | [nfr.md §5](../nfr.md#5-error-handling-and-reliability) |
| NFR-SC13, NFR-SC14 | Requests that can never fit are rejected early; body-size cap well below cpp-httplib's 100 MB | [nfr.md §6](../nfr.md#6-scalability-limits-and-portability) |
| NFR-SC17 to NFR-SC19 | Connection and thread caps; health routes stay answerable at the cap | [nfr.md §6](../nfr.md#6-scalability-limits-and-portability) |
| AR-06 | Backends never parse model files; only `WeightSource` does | [section 5](architecture.md) |
| AR-12 | Invalid input gives 4xx; no `assert` on input-derived values | [section 5](architecture.md) |

## 13.6 What we reuse, what we build

From the research reuse/build table ([security, Reuse / abstract / build](../research/domains/security-and-supply-chain.md#reuse--abstract--build)).

| Part | Approach | Choice |
|---|---|---|
| Safetensors reader | Build | Own strict C++ parser, fuzzed |
| GGUF reader | Build later (M4) | Strict, capped, fuzzed ([D15](../decisions.md)) |
| Test corpus for parsers | Reuse | Python `safetensors` in `tools/` |
| Chat-template renderer | Reuse | llama.cpp `common/jinja` or minja, behind our interface, with limits |
| Checksums | Build (small) | SHA-256 vs Hub LFS hash, local manifest |
| Signature check | Reuse, later | OpenSSF `model_signing verify` |
| API keys and admin key | Build (small) | Key file or env, constant-time compare |
| TLS | Reuse | Reverse proxy; built-in TLS is a Could |
| Fuzzing | Reuse | libFuzzer + ASan/UBSan, ClusterFuzzLite |
| Dependency scan, SBOM, provenance | Reuse | OSV-Scanner, Dependabot, Syft, `cargo-cyclonedx`, GitHub attestations |
| Secrets | Reuse | Env vars and mounted files (Docker, Kubernetes secrets) |

## 13.7 Security by milestone

| Milestone | What security work lands |
|---|---|
| M1 | No pickle, strict safetensors reader, first fuzz targets, `repo@commit` + SHA-256 check, HF token from env or file, all pins, OSV-Scanner and SBOM for source deps |
| M2 | Localhost bind, API keys on all routes, admin key, all input and connection limits, template sandbox and limits, request-JSON and template fuzz targets |
| M3 | Single-tenant docs and tenant ID in the prefix-cache hash, nginx TLS example, non-root images with no weights, image scans and SBOMs, `SECURITY.md` |
| M4 | Strict, fuzzed GGUF reader |
| M5 | Release attestations; optional child-process validation and built-in TLS (Could) |
| after v1.0 | Signature verification, per-key quotas |

Server-side limits and auth land in M2 because the API first appears there. If the API slips, they slip with it, never behind it ([nfr.md §2, Notes for the owner](../nfr.md#notes-for-the-owner)).

## 13.8 Not in v1

| Item | Why | Source |
|---|---|---|
| Loading pickle checkpoints in any form | No safe way to do it; allow-list unpicklers have been bypassed | [ADR-0020](../adr/0020-security-model.md) |
| Multimodal inputs and URL fetching | Largest new DoS and SSRF surface; most new vLLM advisories are multimodal | [security F6](../research/domains/security-and-supply-chain.md#f6-resource-exhaustion-attacks) |
| Strong isolation between tenants | Only separate instances give it; v1 is single-tenant | [security F7](../research/domains/security-and-supply-chain.md#f7-tenant-isolation-and-prompt-privacy) |
| Zeroing freed KV blocks | Not needed for a single-tenant v1 | [nfr.md §2](../nfr.md#threat-model) |
| Our own C++ Sigstore client or any crypto we write | None exists; crypto is not our learning goal | [security option B3](../research/domains/security-and-supply-chain.md#b-integrity-verification) |
| Enforcing model licences | ULIE reads and logs the licence only; distribution duties arise only when we ship weights, which we do not | [security F11](../research/domains/security-and-supply-chain.md#f11-model-licence-compliance) |

## 13.9 Risks

| Risk | Mitigation |
|---|---|
| Our C++ parsers repeat llama.cpp's integer-overflow bugs | Fuzzing and sanitizers from the first commit (NFR-S04); child-process validation later (NFR-S06) |
| cpp-httplib has its own CVE history and one thread per connection | Pin and update it (NFR-S25, NFR-S27); connection limits and timeouts (NFR-S20); proxy for untrusted clients |
| Limits reject legitimate large requests until tuned | Every limit is a config key with a named error |
| OSV-Scanner may not see FetchContent C/C++ deps well (unverified) | Scan the SBOM and the images as well as the source |
| The exact Hub API field for the LFS SHA-256 is unverified | Confirm in M1 when NFR-S10 is built |
| OMS signatures are rare on public models | NFR-S11 stays Later and opt-in |

The project-wide risk register is in [section 18](risks-and-open-questions.md).

## 13.10 Open questions for the owner

These come from the research and do not reopen D1 to D21.

| Question | Current default |
|---|---|
| Is multi-tenant serving a goal after v1? | No. Single-tenant v1, with the tenant ID designed in (NFR-S22, NFR-S23) |
| Is "use a reverse proxy" enough for TLS in the portfolio demo? | Yes. Built-in TLS stays Could (NFR-S17) |
