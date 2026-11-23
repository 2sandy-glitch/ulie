# ADR-0020: Security model: hostile inputs, strict parsers, keys, integrity, pinned supply chain

| Field | Value |
|---|---|
| Status | Accepted, pending owner review |
| Date | 2026-11-24 |
| Decision record | D15 (strict, fuzzed parsers; no pickle), D18 (secrets from env or files), D21 (FetchContent pinned by hash) in [../decisions.md](../decisions.md) |
| Supersedes / Amends | None |

## Context
- The biggest real risk is the model file. Pickle runs code on load, and even PyTorch's "safe" mode broke in 2025 (CVE-2025-32434) ([security](../research/domains/security-and-supply-chain.md) summary).
- Hand-written safetensors and GGUF readers keep shipping memory bugs; llama.cpp's GGUF parser had several CVEs in 2025-2026 ([security](../research/domains/security-and-supply-chain.md) F2, [llama-cpp](../research/engines/llama-cpp.md)).
- Single-request denial of service is the most common vLLM advisory class: huge `n`, unbounded templates, out-of-vocab token ids, reachable asserts ([security](../research/domains/security-and-supply-chain.md) F6).
- vLLM's API key guards only some routes; `/metrics` and admin routes stay open ([security](../research/domains/security-and-supply-chain.md) F5).
- The March 2026 Trivy action compromise rewrote version tags; only commit-SHA pins were safe ([security](../research/domains/security-and-supply-chain.md) F9).
- Fuzzing is pure CPU work, so it fits a machine with no GPU ([security](../research/domains/security-and-supply-chain.md) F10).

## Decision drivers
- Treat model files and request bodies as hostile.
- Invalid input returns 4xx; it never crashes or asserts (goal 5, production reliable).
- Use free, standard tools; build only the small parts core to the engine.
- No crypto written by us.

## Options considered
| Option | Pros | Cons |
|---|---|---|
| Restricted pickle unpickler in C++ | Loads old checkpoints | Allow-lists have been bypassed; high effort |
| Own strict parsers + libFuzzer/ASan/UBSan + ClusterFuzzLite | CPU-only; finds the exact bug classes seen in llama.cpp | We write and maintain the fuzz targets |
| Validate files in a child process first | Contains a parser crash | More moving parts; optional later |
| SHA-256 vs Hub LFS hash + pinned revision | Cheap; catches corruption and silent repo changes | Does not prove who made the file |
| Native C++ Sigstore / model-signing verifier | Proves origin | No C++ client; large crypto surface |
| Built-in TLS (OpenSSL) | Single-binary demo without a proxy | OpenSSL build and patching, worst on Windows |
| TLS at a reverse proxy | Standard practice (vLLM, SGLang) | Needs a proxy in deployment |

## Decision
1. **Model files:** safetensors and GGUF only, through our own strict readers (100 MB header cap, checked arithmetic, no holes or overlaps, dtype allow-list, tensor-count cap; GGUF caps on alignment, string length, dims). Pickle (`.bin`, `.pt`, `.pth`) is refused with a clear message. No `trust_remote_code`.
2. **Fuzzing:** libFuzzer + ASan/UBSan targets for safetensors, `config.json`, `tokenizer.json`, GGUF, the chat-template path and request JSON. ClusterFuzzLite in GitHub Actions on PRs and on a schedule.
3. **Chat templates:** a reused C++ Jinja subset with step, output and time limits. Templates come from the model; request-supplied templates are off.
4. **Input limits** from the first server release, all configurable with safe defaults: body size, prompt tokens, `max_tokens`, `n`, `top_logprobs` (max 20), stop-string count and length, token-id `< vocab_size`, connections, queue length, wall time, header and slow-client timeouts. No `assert` on input-derived values.
5. **Auth:** static bearer keys from env or file, constant-time compare, on every route except `/health` and `/ready`, including `/metrics`. A separate admin key. Default bind is localhost. `Authorization` is stripped from logs.
6. **Secrets:** env vars or files only (`--api-key-file`), never flags, never logged (D18).
7. **Integrity:** SHA-256 of each file checked against the Hub LFS hash, at a pinned revision. OpenSSF model signing later, as opt-in, by calling the official `model_signing` tool.
8. **Tenants:** v1 is documented as single-tenant; a tenant id is mixed into the prefix-cache hash from the start. No prompt logging by default.
9. **TLS:** at a reverse proxy. Built-in TLS is a Could.
10. **Supply chain:** C++ deps pinned by hash (FetchContent `URL_HASH`, D21, [ADR-0018](0018-build-and-dependencies.md)); GitHub Actions pinned by commit SHA; OSV-Scanner; SBOM from a hand-kept list + Syft over images; GitHub artifact attestations on releases.

## Consequences
- **Good:** the most common real attacks (hostile files, single-request DoS, open admin routes, tag rewrites) are covered with free tools. Fuzzing is a visible portfolio signal.
- **Bad:** no old pickle checkpoints; limits can reject legitimate large requests until tuned; a Rust and C++ dependency list to keep current.
- **Risks:** a parser bug escapes fuzzing (mitigation: sanitizer builds in CI, child-process validation as a later option). cpp-httplib has its own CVE history and is blocking thread-per-connection (mitigation: pin and update it; slow-client timeouts; proxy for untrusted clients).

## How we check it
| Check | Method | First milestone |
|---|---|---|
| Malformed model files rejected | Corpus of invalid files + fuzz runs; no crash, clear error | Phase 1 (basic runtime) |
| Fuzzers run in CI | ClusterFuzzLite job green on every PR | Phase 1 |
| Each limit enforced | One API test per limit, expects 4xx | Phase 3 (production serving) |
| Every route needs a key | Route table test: all routes except health/ready return 401 without a key | Phase 3 |
| No secret in `ps` or logs | Test greps process args and log output for the key | Phase 3 |
| Integrity | Tampered file fails SHA-256 check | Phase 1 |
| Actions pinned | CI lint fails on any `uses:` without a 40-char SHA | Phase 1 |

## Links
- [security-and-supply-chain](../research/domains/security-and-supply-chain.md): F1-F11, options A-F, reuse/build table
- [model-formats-and-loading](../research/domains/model-formats-and-loading.md): safetensors and template details
- [api-and-serving](../research/domains/api-and-serving.md): auth coverage
- [recommended-stack](../research/recommended-stack.md) section 11
