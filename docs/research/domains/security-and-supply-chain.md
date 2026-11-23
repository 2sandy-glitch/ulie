# Domain 13: Security and model supply chain

**Priority:** High · **Status:** ✅ researched 2026-11-24 (draft, awaiting owner review) · **Feeds PRD sections:** Security; Model support

Scope as given: [brief.md, domain 13](../brief.md). This note holds the analysis.

## Plain-English summary
- **The biggest real risk is the model file, not the network.** Old PyTorch files (pickle) can run any code when loaded. Even PyTorch's "safe" mode was broken in 2025 (CVE-2025-32434). The fix is simple: never load pickle, and never run code from a model repo.
- **Safetensors is safe by design, but your own parser is not automatically safe.** The format has no code in it. But hand-written C/C++ readers of safetensors and GGUF keep shipping memory bugs (llama.cpp's GGUF parser had several CVEs in 2025-2026). If we write our own reader, we must bounds-check everything and fuzz it.
- **Chat templates are hidden code.** Models ship Jinja templates. Rendering them with a full template engine gave remote code execution in llama-cpp-python (CVE-2024-34359). We need a sandboxed, limited renderer with time and size limits.
- **Denial of service is the most common bug class in real engines.** vLLM has about 167 GitHub security advisories; a large share are "one request can crash or stall the server" (huge `n`, unbounded templates, out-of-range token IDs, multimodal inputs). Limits on every input are a must-have, from v0.1 of the server.
- **Checksums are cheap; signatures are optional.** The Hugging Face Hub already gives a SHA-256 for every large file. Checking it costs almost nothing. Model signing (OpenSSF OMS / sigstore) is real and free, but has no C++ library and Hugging Face does not show signatures natively. So: verify SHA-256 always; verify OMS signatures later, by calling the existing tool.
- **Shared caches can leak prompts between users.** Prefix caching makes repeated prompts faster, and an attacker can time that. If we ever serve more than one tenant, the cache must be split per tenant (like vLLM's `cache_salt`).
- **Supply-chain hygiene is mostly free tooling.** Pin dependencies by hash (and GitHub Actions by commit SHA: the March 2026 Trivy action compromise shows why), make an SBOM with Syft, scan with OSV-Scanner, attest releases with GitHub's free attestations.
- **Model licences travel with the model.** The engine itself is Apache-2.0, but Llama-family models carry extra duties ("Built with Llama", notice file). The engine should read and show the licence, not enforce it.

## Questions to answer
- Safe loading: no pickle, no remote code; malformed safetensors/GGUF handling
- Checksums, signed artifacts, Hub authentication
- API auth, TLS, tenant isolation, prompt privacy, secrets
- Resource-exhaustion attacks and limits
- Dependency scanning; model licence compliance
- Added during research: chat-template rendering (Jinja) as a code-execution and DoS vector; fuzzing strategy for our parsers; build provenance for our own releases.

## Sources
Primary sources first. All checked 2026-11-24.

| # | Source | Used for |
|---|---|---|
| S1 | [Hugging Face: Pickle scanning](https://huggingface.co/docs/hub/security-pickle) | Why pickle runs code; Hub scanner limits |
| S2 | [NVD CVE-2025-32434](https://nvd.nist.gov/vuln/detail/CVE-2025-32434), [GHSA-53q9-r3pm-6pq6](https://github.com/pytorch/pytorch/security/advisories/GHSA-53q9-r3pm-6pq6) | `torch.load(weights_only=True)` RCE, fixed in 2.6.0 |
| S3 | [ReversingLabs: nullifAI](https://www.reversinglabs.com/blog/rl-identifies-malware-ml-model-hosted-on-hugging-face) | Malicious pickles that evaded Picklescan (Feb 2025) |
| S4 | [safetensors README](https://github.com/huggingface/safetensors), [docs](https://huggingface.co/docs/safetensors/index) | Format rules; 100 MB header cap; no holes; no overlaps |
| S5 | [Trail of Bits safetensors review, May 2023 (PDF)](https://www.trailofbits.com/documents/2023-03-eleutherai-huggingface-safetensors-securityreview%20(2).pdf), [HF blog](https://huggingface.co/blog/safetensors-security-audit) | Audit result; polyglot finding TOB-SFTN-1 |
| S6 | [NVD CVE-2025-53630](https://nvd.nist.gov/vuln/detail/CVE-2025-53630), [NVD CVE-2026-27940](https://nvd.nist.gov/vuln/detail/CVE-2026-27940), [GHSA-3p4r-fq3f-q74v](https://github.com/ggml-org/llama.cpp/security/advisories/GHSA-3p4r-fq3f-q74v), [oss-security 2026-05-15](https://www.openwall.com/lists/oss-security/2026/05/15/19) | GGUF parser memory bugs in llama.cpp |
| S7 | [NVD CVE-2024-34359](https://nvd.nist.gov/vuln/detail/CVE-2024-34359) | Jinja chat template RCE in llama-cpp-python |
| S8 | [sigstore/model-transparency](https://github.com/sigstore/model-transparency), [PyPI model-signing](https://pypi.org/project/model-signing/), [OMS spec](https://github.com/ossf/model-signing-spec), [OpenSSF blog June 2025](https://openssf.org/blog/2025/06/25/) | Model signing tool and format |
| S9 | [Sigstore language clients](https://docs.sigstore.dev/language_clients/language_client_overview/) | No official C++ client |
| S10 | [HF user access tokens](https://huggingface.co/docs/hub/security-tokens) | Token types, expiry, revocation |
| S11 | [OWASP API Security Top 10 2023](https://api-security.owasp.org/editions/2023/en/0x11-t10) | API risks checklist |
| S12 | [OWASP LLM10:2025 Unbounded Consumption](https://genai.owasp.org/llmrisk/llm102025-unbounded-consumption/) | LLM-specific DoS and cost attacks |
| S13 | [vLLM security guide](https://docs.vllm.ai/en/latest/usage/security.html), [GitHub advisories for vLLM](https://github.com/advisories?query=vllm) | What a mature engine got wrong and fixed |
| S14 | [SafeKV, arXiv 2508.08438](https://arxiv.org/abs/2508.08438), [CacheSolidarity/PrefixWall, arXiv 2603.10726](https://arxiv.org/abs/2603.10726), [Governing the KV Cache, arXiv 2608.09225](https://arxiv.org/pdf/2608.09225) | Prefix-cache timing side channels |
| S15 | [cpp-httplib README](https://github.com/yhirose/cpp-httplib), advisories e.g. [CVE-2026-22776](https://nvd.nist.gov/vuln/detail/CVE-2026-22776), [CVE-2026-34441](https://www.tenable.com/cve/CVE-2026-34441) | TLS options, limits, its own CVE history |
| S16 | [OSV-Scanner releases](https://github.com/google/osv-scanner/releases), [Syft releases](https://github.com/anchore/syft/releases), [Dependabot ecosystems](https://docs.github.com/en/enterprise-cloud@latest/code-security/dependabot/ecosystems-supported-by-dependabot/supported-ecosystems-and-repositories) | Scanning and SBOM tooling |
| S17 | [Trivy advisory GHSA-69fq-xp46-6x23](https://github.com/aquasecurity/trivy/security/advisories/GHSA-69fq-xp46-6x23), [Aqua blog](https://www.aquasec.com/blog/trivy-supply-chain-attack-what-you-need-to-know/) | Tag-rewrite attack on a security tool, March 2026 |
| S18 | [GitHub artifact attestations](https://docs.github.com/actions/security-guides/using-artifact-attestations-to-establish-provenance-for-builds) | Free SLSA Build L2 provenance for public repos |
| S19 | [OSS-Fuzz ideal integration](https://google.github.io/oss-fuzz/advanced-topics/ideal-integration), [ClusterFuzzLite](https://google.github.io/clusterfuzzlite/build-integration/) | Fuzzing in CI |
| S20 | [HF licences list](https://huggingface.co/docs/hub/repositories-licenses), [Llama 3.1 licence](https://dev.meta.ai/llama/llama3_1/license), [GGUF spec](https://github.com/ggml-org/ggml/blob/master/docs/gguf.md) | Licence metadata and obligations |
| S21 | [Transformers: loading models](https://huggingface.co/docs/transformers/main/en/models) | `trust_remote_code` warning; pin revisions |

## Findings

### F1. Threat model: who attacks an inference engine, and how
| Attacker | Entry point | What they want | Real example |
|---|---|---|---|
| Malicious model publisher | Weights, config, tokenizer, chat template | Code execution on the host; crash | nullifAI pickles (S3); GGUF heap overflows (S6); Jinja RCE (S7) |
| Network client (unauthenticated or paying) | HTTP API | Crash, stall, run up cost, read others' data | vLLM DoS advisories (S13) |
| Co-tenant | Shared KV/prefix cache, timing | Infer other users' prompts | Prefix-cache timing papers (S14) |
| Upstream dependency or CI attacker | Libraries, GitHub Actions, base images | Code in our build or release | Trivy action tags rewritten, March 2026 (S17) |
| Insider / ops mistake | Logs, flags, env | Leak prompts or tokens | Generic; vLLM leaves `/metrics`, `/tokenize` etc. open even with `--api-key` (S13) |

Key point: for a self-hosted engine, the **model files and the request inputs are both untrusted input**. Most real-world bugs sit in parsers and in missing limits, not in crypto.

### F2. Model file safety
**Pickle.** A pickle is a small program. The `GLOBAL`/`STACK_GLOBAL` and `REDUCE` opcodes let a file import and call any Python function, e.g. `exec` (S1). Hugging Face scans uploads for suspicious imports, but says the scan "is not 100% foolproof" (S1). Real bypasses exist:
- nullifAI (Feb 2025): broken/7z-compressed pickles put the payload at the start of the stream, so it ran before the file failed to parse; Picklescan did not flag them (S3).
- CVE-2025-32434: `torch.load(weights_only=True)`, PyTorch's "safe" mode, still allowed RCE up to 2.5.1; fixed in 2.6.0 (S2, checked 2026-11-24).

Conclusion: an allow-list unpickler is not a safe boundary. Refusing pickle is the only robust choice. For a C++ engine this is free: we would have to write a pickle VM to load `.bin` files at all.

**Safetensors.** The format is 8 bytes (u64 little-endian header length N), then N bytes of JSON, then a raw byte buffer (S4). The reference library enforces (S4, checked 2026-11-24):
- header capped at 100 MB, must start with `{`;
- no duplicate keys; only `dtype`, `shape`, `data_offsets` per tensor plus optional string-to-string `__metadata__`;
- offsets relative to the buffer; tensors must not overlap; the buffer must be fully covered with **no holes** (this blocks polyglot files);
- little-endian, row-major, no strides.

The Trail of Bits review (March 2023, report dated 3 May 2023) found no code-execution flaw; its notable finding TOB-SFTN-1 was weak metadata validation that allowed a file to be read as two different models (S5). Since then no official GHSA/CVE for `huggingface/safetensors` itself turned up in my search (unverified absence), but **third-party C/C++ readers did have bugs**: an out-of-bounds read in stable-diffusion.cpp's loader ([CVE-2026-70660](https://access.redhat.com/security/cve/CVE-2026-70660)) and reported integer-overflow PoCs against safetensors-cpp (community PoC, unverified). The pattern: the format is safe; a sloppy parser is not. Typical traps are `dtype_size × product(shape)` overflow, `end < begin`, offsets past EOF, and huge tensor counts.

**GGUF.** llama.cpp's C++ GGUF parser (`gguf.cpp`) has a steady CVE history (S6, checked 2026-11-24):

| ID | What | Status |
|---|---|---|
| CVE-2025-53630 | Integer overflow in `gguf_init_from_file_impl` → heap OOB read/write | Fixed (commit 26a48ad) |
| CVE-2026-27940 | Integer overflow → undersized heap buffer, 528+ bytes written past end | Fixed in b8146 |
| GHSA-3p4r-fq3f-q74v | Follow-on heap overflow near the 53630 fix; hits `no_alloc=false` paths (quantize, imatrix), not the main model loader | Fix version not confirmed (unverified) |
| oss-security 2026-05-15 | Six issues: no upper bound on `general.alignment`, 1 GB string/array limits enable OOM, unchecked tensor type enum, divide-by-zero | Third-party report; upstream status unverified |

GGUF is a richer format (typed key-value metadata, arrays, strings, alignment, many quant types) so it has more parser surface than safetensors. It also embeds the chat template (`tokenizer.chat_template`), which leads to the next point.

**Chat templates are code.** Hugging Face models ship a Jinja2 chat template in `tokenizer_config.json`; GGUF files embed it. llama-cpp-python rendered it with an unsandboxed Jinja2 environment → server-side template injection → RCE from a crafted GGUF (CVE-2024-34359, CVSS ~9.6, fixed in 0.2.72) (S7). vLLM later had a DoS where an unbounded template render exhausted its renderer thread pool (CVE-2026-115911) and a bypass of its `trust_request_chat_template` guard (CVE-2026-115918) (S13). llama.cpp now uses its own small C++ Jinja engine (`common/jinja`, PR #18462) rather than a full Jinja implementation ([README](https://sources.debian.org/src/llama.cpp/7965%2Bdfsg-1/common/jinja/README.md), checked 2026-11-24). A C++ subset renderer has no `exec`/import, which removes the RCE class, but it still needs loop/output/time limits.

**Remote code.** Transformers' `trust_remote_code=True` runs `modeling_*.py` from the repo; Hugging Face itself advises pinning a commit hash when doing so (S21). vLLM had an RCE where a request field (`mm_processor_kwargs.code_revision`) steered which remote code ran (CVE-2026-114053) (S13). A C++ engine with no Python at run time has no equivalent switch at all.

### F3. Integrity and signing
**Checksums from the Hub.** For files stored in Git LFS (all weight files), the Hub ETag is the file's SHA-256; `huggingface_hub` reads `X-Linked-Etag` (on the redirect response) first ([file_download.py](https://github.com/huggingface/huggingface_hub/blob/main/src/huggingface_hub/file_download.py), [huggingface.js issue #1023](https://github.com/huggingface/huggingface.js/issues/1023), checked 2026-11-24). The exact field name in the `paths-info` API (`lfs.sha256`) is unverified from official docs. Pinning a **commit hash** (not `main`) makes a download reproducible: the same revision always maps to the same file hashes.

**Model signing (OMS).** State as of 2026-11-24:
- `model-signing` (Python, Apache-2.0) latest 1.1.1, released 10 Oct 2025 ([PyPI](https://pypi.org/project/model-signing/), checked 2026-11-24). CLI `model_signing sign|verify|digest`. Signs a whole model directory as a manifest of (path, digest) pairs (S8).
- Output is a Sigstore bundle: a DSSE envelope with an in-toto statement. Keyless (Sigstore OIDC + transparency log), bare keys, certificates, PKCS#11 (S8).
- OMS spec formalised June 2025; SHA-256 default, BLAKE2b optional; a conformance suite of 79 tests runs as a GitHub Action (S8).
- Adoption: NVIDIA signs NGC models; Google prototyped it on Kaggle ([OpenSSF blog](https://openssf.org/blog/2025/06/25/), [NVIDIA blog](https://developer.nvidia.com/blog/bringing-verifiable-trust-to-ai-models-model-signing-in-ngc), checked 2026-11-24). I found **no evidence of native OMS verification on Hugging Face** (unverified absence).
- **No official C++ Sigstore client.** Official clients: Go, Java, JS, Python, Ruby, Rust (S9, checked 2026-11-24).
- Limits: a signature proves the bytes match what a key signed; it does not prove the model is benign or the signer trustworthy ([HackerNoon: integrity is not provenance](https://hackernoon.com/model-integrity-is-not-model-provenance-understanding-the-limits-of-oms), secondary source).

Practical reading: for public Hub models today, almost none carry OMS signatures, so signature verification protects little in practice. SHA-256 + pinned revision covers tampering in transit and silent repo changes.

### F4. Hub authentication
From S10 (checked 2026-11-24):
- Token roles: `read`, `write`, `fine-grained`. HF recommends fine-grained tokens for production and one token per app.
- Gated models (Llama, Gemma) need an account that accepted the terms; access requests need a fine-grained token with "request access to gated repos".
- Tokens unused for a year expire automatically. A leaked token can be revoked by anyone via `POST /api/credentials/revoke`.
- CI can avoid stored tokens via "Trusted Publishers" (OIDC → short-lived Hub token).
- HF's own tip: pass tokens via env vars or files, not command lines (they end up in shell history and `ps`).

For our engine: the Hub token is only needed by the downloader. Read it from `HF_TOKEN` or the standard token file; never log it; never put it in a flag.

### F5. API security
OWASP API Top 10 2023 (S11) mapped to an inference server:

| OWASP item | Relevance to us |
|---|---|
| API2 Broken Authentication | API key check must cover **every** route. vLLM's `--api-key` only guards `/v1`, `/v2`, `/inference`, `/cohere`; `/invocations`, `/pause`, `/abort_requests`, `/update_weights`, `/metrics`, `/tokenize` stay open (S13) |
| API4 Unrestricted Resource Consumption | The big one; see F6 |
| API5 Broken Function Level Authorization | Admin routes (reload, abort, metrics) need a separate key or a separate port bound to localhost |
| API7 SSRF | Only if we fetch URLs (images, audio). vLLM added `--allowed-media-domains` (S13) |
| API8 Security Misconfiguration | Default bind address, CORS, debug endpoints. vLLM shipped permissive default CORS (CVE-2026-115917) (S13) |
| API1/3 Object-level auth | Only matters if we add stored objects (files, batches, Responses API state) |

Other details: compare API keys in constant time; never echo request content in error bodies; strip the `Authorization` header before logging.

### F6. Resource-exhaustion attacks
OWASP LLM10:2025 lists: oversized inputs, request floods, resource-heavy queries, denial of wallet, model extraction (S12). Mitigations: input size limits, rate limits/quotas, timeouts, per-user resource caps, limiting logprob exposure, graceful degradation.

vLLM's advisory list is the best evidence of what actually goes wrong. The GitHub advisory database shows **167 advisories matching "vllm"** (S13, checked 2026-11-24; many recent ones still "unreviewed"). Examples from Oct-Nov 2026:

| Vector | vLLM advisory | Our mitigation |
|---|---|---|
| Out-of-vocab token ID in prompt → CUDA assert → engine crash | CVE-2026-115916 | Validate every token ID `< vocab_size` before the forward pass |
| Unbounded chat-template render | CVE-2026-115911 | Template render step and output limits |
| Huge `n` / many sequences | `VLLM_MAX_N_SEQUENCES` default 16384 (S13) | Small `n` cap (e.g. 8), configurable |
| Logprobs allocation DoS | CVE-2026-116180 | Cap `top_logprobs` (OpenAI caps at 20) |
| Reachable assertion in model runner | CVE-2026-126398 | No `assert` on input-derived values; return 400 |
| Multimodal budgets (images/audio), Ghostscript RCE via EPS | CVE-2026-130686, -115913, -115915 | Out of scope until multimodal; then strict per-request media budget, no exotic decoders |
| Socket exhaustion in P2P | CVE-2026-94624 | Not applicable (no distributed mode in v1) |

HTTP-level vectors from our likely server library (S15): cpp-httplib defaults to a 100 MB body limit, blocking I/O with a thread pool, and warns that "idle or slow connections can exhaust worker threads" (slowloris); it recommends a reverse proxy for untrusted clients. Its own advisories include a zip-bomb DoS (CVE-2026-22776), request smuggling (CVE-2026-34441), CRLF injection (CVE-2026-21428), header shadowing (CVE-2025-66570), and unbounded allocation from negative chunk sizes (CVE-2026-45352) (S15, checked 2026-11-24; fixed versions per Fedora notes up to 0.48.0, latest upstream version unverified). So the HTTP library must be pinned and updated like any other dependency.

### F7. Tenant isolation and prompt privacy
- **Timing side channel.** A prefix-cache hit skips prefill, so TTFT drops measurably. An attacker who shares the cache can guess another user's prompt prefix token by token. Shown on vLLM-like systems in SafeKV (2025), CacheSolidarity/PrefixWall (2026), and others (S14, checked 2026-11-24).
- **vLLM's answer:** `cache_salt`, mixed into the first KV-block hash so only requests with the same salt share a prefix. vLLM's docs say to use ~256-bit random salts, scope per user or group, and that `cache_salt` "is not an isolation boundary on its own"; strongly separated tenants need separate instances (S13).
- **Logs are the most common leak.** Prompts and outputs in logs, traces, error messages, crash dumps, or metrics labels.
- **GPU memory reuse.** Freed KV blocks keep old data. This is only a risk if raw cache contents can ever be returned (e.g. a bug reading uninitialised blocks). Zeroing on free costs bandwidth; I found no engine that does it by default (unverified).

For a single-user or single-tenant engine (our v1), the honest scope is: no prompt logging by default, and a per-tenant cache namespace designed into the KV hash from the start so multi-tenant mode does not need a rewrite.

### F8. TLS and secrets
- cpp-httplib supports TLS via OpenSSL 3.0+, Mbed TLS 2.x-4.x, or wolfSSL 5.x, including mutual TLS (S15, checked 2026-11-24). Turning it on adds OpenSSL to the build and to the patching burden (especially on Windows).
- vLLM, SGLang and most engines document TLS termination at a reverse proxy (nginx, Envoy, Kubernetes ingress/Gateway) (S13). For Kubernetes, a service mesh or ingress does TLS anyway.
- cpp-httplib warns that compressing HTTPS responses that mix secrets and attacker text enables BREACH (S15): do not gzip streamed completions over TLS.
- Secrets (API keys, HF token): flags appear in `/proc/<pid>/cmdline` and `ps`; prefer env vars or a file path (`--api-key-file`), which also fits Docker/Kubernetes secrets mounted as files.

### F9. Dependency scanning, SBOM and build provenance
| Tool | Version (checked 2026-11-24) | Use | C++ fit |
|---|---|---|---|
| [OSV-Scanner](https://github.com/google/osv-scanner/releases) | v2.7.1 (9 Nov 2026) | Scan lockfiles/SBOMs/images against OSV.dev | C/C++ coverage for CMake FetchContent not confirmed (unverified); works on a CycloneDX/SPDX SBOM and on container images |
| [Syft](https://github.com/anchore/syft/releases) | v1.57.2 (16 Nov 2026) | Generate SPDX/CycloneDX SBOM from a dir or image | Finds OS packages and Python deps well; vendored C++ libs need a hand-maintained manifest (unverified detail) |
| Dependabot | n/a | Alerts/PRs | `gitsubmodule` ecosystem listed but security updates "not applicable"; GitHub Actions supported for version updates (S16) |
| GitHub artifact attestations | `actions/attest` (attest-build-provenance v4 is now a wrapper) | Signed build provenance, SLSA v1.0 Build L2 | Free for public repos; private repos need Enterprise Cloud (S18) |

**Lesson from March 2026:** attackers rewrote 75-76 of 76-77 version tags of `aquasecurity/trivy-action`, plus malicious Trivy binaries and Docker images; workflows pinned to tags ran attacker code; pinning to a full commit SHA was the protection (S17, checked 2026-11-24). A security scanner was the attack vector. So: pin every Action by SHA, and pin C++ deps by `URL_HASH` (as NFR-S10 already says).

For a C++ engine the dependency list is short (HTTP lib, JSON lib, maybe tokenizer lib, CUDA/HIP toolkits, OpenSSL if TLS). A small hand-written `deps.yaml`/CycloneDX file plus Syft over the Docker image is enough, and is easy to audit.

### F10. Fuzzing parsers
- libFuzzer targets are a single C function `LLVMFuzzerTestOneInput(data, size)`; OSS-Fuzz needs libFuzzer and also runs AFL++ and Honggfuzz via `$LIB_FUZZING_ENGINE` (S19, checked 2026-11-24).
- OSS-Fuzz admission is for significant open-source projects; a new portfolio repo is unlikely to qualify early (acceptance criteria not verified). **ClusterFuzzLite** runs the same fuzz targets inside GitHub Actions on PRs and on a schedule, with no admission step (S19).
- All the parser bugs in F2 (integer overflow, OOB read, alignment, divide-by-zero) are exactly what libFuzzer + ASan/UBSan finds in minutes on a CPU. This fits the "no local GPU" constraint: fuzzing is pure CPU work.
- Targets worth fuzzing: safetensors header + offsets; `config.json`; `tokenizer.json`; GGUF (if added); chat-template renderer; HTTP request JSON → internal request (sampling params).

### F11. Model licence compliance
- Hub model cards declare `license:` in YAML; identifiers include `apache-2.0`, `mit`, `llama3.1`, `llama3.2`, `gemma`, `other` (+ `license_name`, `license_link`) (S20, checked 2026-11-24).
- GGUF has `general.license`, `general.license.name`, `general.license.link` keys (from gguf-py constants; exact spec wording unverified) (S20).
- Llama 3.1 licence: users above 700M monthly active users need a separate licence; distributing requires a copy of the agreement, a "Notice" text file, and "Built with Llama" displayed; derived models must start their name with "Llama"; the Acceptable Use Policy applies (S20, checked 2026-11-24).
- An inference engine that only *runs* weights the user downloaded is not distributing them. Duties arise when *we* ship weights (e.g. a Docker image with a model baked in, or benchmark artifacts). Qwen2.5 (most sizes) and GPT-2 are Apache-2.0/MIT-style, which keeps the project's own demos simple (model-specific terms: see domain 15).

## Options

### A. Which model files to accept
| Option | Effort | Security | Model coverage | Learning value |
|---|---|---|---|---|
| A1. Safetensors only (current D-era plan) | Low | Best: tiny format, strict rules | Most HF models; not GGUF-only quants | Medium |
| A2. Safetensors + GGUF | Medium-high | Larger parser surface; llama.cpp's own parser kept having CVEs | Adds the CPU-quant ecosystem | High (but parser work, not inference) |
| A3. Also pickle `.bin` via a restricted unpickler | High (write a pickle VM in C++) | Poor: allow-lists have been bypassed (S1, S2, S3) | Old checkpoints only | Low |
| A4. Convert pickle → safetensors offline in a sandboxed Python tool | Low | Moves risk to an opt-in, sandboxed tool | Old checkpoints via user action | Low |

### B. Integrity verification
| Option | Effort | Protects against |
|---|---|---|
| B1. None | 0 | Nothing |
| B2. SHA-256 vs Hub LFS hash, revision pinned, cached in a manifest | Low (SHA-256 of a 15 GB file is seconds-to-minutes on CPU) | Corrupt/truncated downloads, mirror tampering, silent repo changes |
| B3. B2 + verify OMS signature when a `model.sig` exists, by shelling out to `model_signing verify` (Python tool) | Low-medium | Tampering by anyone without the signer's key |
| B4. Native C++ OMS/Sigstore verifier | High (no C++ client; X.509, DSSE, Rekor proofs) | Same as B3 | 

### C. API auth and TLS
| Option | Effort | Notes |
|---|---|---|
| C1. Localhost bind + optional single API key, all routes; TLS at reverse proxy | Low | What vLLM/SGLang/llama.cpp server effectively do; matches Docker/K8s practice |
| C2. C1 + built-in TLS (OpenSSL) as opt-in | Medium (OpenSSL build on Windows, patching) | Useful for a single-binary demo with no proxy |
| C3. Multi-key with per-key quotas and roles (user vs admin) | Medium | Needed for real multi-tenant serving; also good portfolio material |
| C4. OAuth/OIDC/JWT built in | High | Belongs in a gateway, not the engine |

### D. Tenant isolation
| Option | Effort | Notes |
|---|---|---|
| D1. Single tenant; document it | 0 | Honest for v1 |
| D2. Tenant ID (from API key) mixed into prefix-cache hash; per-tenant queue limits | Low if designed in now | Same idea as `cache_salt`; costs cache hit rate across tenants |
| D3. Process/instance per tenant | Ops-level | The only strong boundary per vLLM docs (S13) |

### E. Parser hardening and crash containment
| Option | Effort | Notes |
|---|---|---|
| E1. Careful code + unit tests | Low | Not enough on its own: llama.cpp shows bugs recur next to fixes |
| E2. E1 + libFuzzer/ASan/UBSan targets + ClusterFuzzLite in CI | Low-medium | CPU-only; high value; strong portfolio signal |
| E3. Validate files in a separate short-lived process before the engine maps them | Medium | Contains a parser crash or exploit; links to R9 |
| E4. Write parsers in a memory-safe language (e.g. use the Rust safetensors / tokenizers crates via C ABI) | Medium | Removes memory-corruption class; adds Rust toolchain |

### F. Supply-chain tooling
| Option | Effort | Notes |
|---|---|---|
| F1. Pin deps by hash, Actions by SHA, OSV-Scanner + Syft in CI, GitHub attestations at release | Low; all free | Covers brief's SBOM + scanning asks |
| F2. Full SLSA L3 (reusable workflows), reproducible builds | Medium-high | Nice-to-have later |

## Recommendation

**Overall:** treat model files and request bodies as hostile input; reuse the standards and tools; build only the small parsers and limit checks that are core to the engine. Confidence: **high** for the direction, **medium** for exact defaults.

1. **No pickle, no remote code, ever (A1 now; A4 as an optional tool).** Refuse `.bin`/`.pt`/`.pth` with a clear message pointing to safetensors or an offline converter. Confidence: high.
2. **Safetensors parser: own C++ code, strict, fuzzed (E1+E2), matching the reference rules** (100 MB header cap, no overlaps, no holes, checked arithmetic for `dtype × shape`, offsets within file, dtype allow-list, tensor-count cap). Writing it is in line with D6 and is a good learning task, but only together with fuzzing. Confidence: high.
3. **GGUF: defer behind a fuzzed parser milestone.** If R7 settles on GGUF support, budget for a hardened parser with explicit caps (alignment ≤ 1 MiB, string ≤ 64 MB, dims ≤ 4, enum validation) and fuzzing before release. Security alone does not rule GGUF out, but it raises its cost. Confidence: medium.
4. **Chat templates: sandboxed Jinja subset (reuse llama.cpp's MIT `common/jinja` or minja after review), with step/output/time limits; template comes from the model, never from the request unless an operator flag allows it.** Confidence: medium (which library: check licence/fit in domain 3/9).
5. **Integrity: B2 by default (SHA-256 vs Hub hash, pinned revision, local manifest); B3 later as an opt-in `--verify-signature` that calls the official `model_signing` tool.** Do not build a C++ Sigstore verifier. Confidence: high.
6. **API: C1 in v0.x (localhost default, API key on every route including metrics and admin, constant-time compare, admin routes off or on a separate localhost port), TLS via reverse proxy; C3 (per-key quotas) before calling anything "production".** Built-in TLS (C2) is optional, low priority. Confidence: high.
7. **Limits from the first server release**, all configurable with safe defaults: body size, prompt tokens, `max_tokens`, `n`, `top_logprobs`, stop strings count/length, concurrent connections, queue length, per-request wall time, header/slow-client timeouts, token-ID range check. Map each to a test. Confidence: high.
8. **Tenant-aware cache key now (D2), single-tenant scope documented (D1).** No prompt logging by default; secrets from env/file only. Confidence: high.
9. **Supply chain F1 from day one.** It is cheap and avoids the Trivy-style failure. Confidence: high.
10. **Licence: read and log the model's licence (card YAML or GGUF key); do not enforce.** Never bake gated weights into published images. Confidence: high.

### Reuse / abstract / build
| Component | Approach | Choice | Why |
|---|---|---|---|
| Safetensors reader | **Build** | Own C++ parser following the HF spec, fuzzed | Small, core to engine, good learning; safety comes from strict checks + fuzzing |
| Safetensors reference for tests | **Reuse** | Python `safetensors` in `tools/` to generate valid/invalid corpus | Ground truth for differential tests |
| GGUF reader | **Defer** (then build or reuse ggml's `gguf.cpp` pinned) | Decided by R7 | Big surface, recurrent CVEs |
| Pickle loading | **Skip** | Refuse; optional offline converter in `tools/` | No safe way to do it |
| Chat-template renderer | **Reuse** | llama.cpp `common/jinja` (MIT) or minja, behind our own interface, with limits | Writing a Jinja engine is off-topic; full Jinja2 is unsafe |
| Hub download + auth | **Abstract** | `ModelSource` interface; first impl = HTTP + `HF_TOKEN`, or shell to `hf download` | Keeps the engine independent of HF; token handled in one place |
| Checksum verification | **Build** | SHA-256 (from a vetted small lib or OpenSSL/mbedTLS if already linked) vs Hub hash | Few lines; large benefit |
| Model signature verification | **Reuse** (later) | `model_signing verify` (OpenSSF), opt-in | No C++ client; crypto is not our learning goal |
| API auth (API keys) | **Build** | Key file, constant-time compare, per-key limits | Small; part of the serving layer |
| TLS | **Reuse** | Reverse proxy (nginx/Envoy/ingress); optional cpp-httplib + OpenSSL | Standard practice; avoids owning crypto |
| Rate limiting / quotas | **Build** (engine-aware), reuse proxy for IP-level | Token-budget limits need engine knowledge | Proxy cannot count tokens |
| Tenant isolation | **Abstract** | Tenant ID in request context and KV hash | Cheap now, expensive later |
| Fuzzing | **Reuse** | libFuzzer + ASan/UBSan, ClusterFuzzLite in GitHub Actions | Free, CPU-only |
| Dependency scan | **Reuse** | OSV-Scanner (+ Dependabot for Actions) | Free |
| SBOM | **Reuse** | Syft over image + hand-kept CycloneDX for vendored C++ deps | Free; meets brief |
| Release provenance | **Reuse** | GitHub artifact attestations (`actions/attest`) | Free SLSA L2 for public repos |
| Secrets | **Reuse** | Env vars / mounted files (Docker, K8s secrets) | No custom vault |
| Licence info | **Build** (tiny) | Read card/GGUF licence, print at start-up | Informational only |

## Impact on the PRD
Changes to [../../prd/security.md](../../prd/security.md) (draft 0.1):

**Keep, with edits**
- NFR-S1 (no pickle, no remote code): keep. Add "chat templates rendered by a sandboxed subset engine; request-supplied templates off by default".
- NFR-S2 (safetensors validation): keep; add explicit rules: 100 MB header cap, no holes, checked integer arithmetic, dtype allow-list, tensor-count cap, reject duplicate keys. Add "fuzz target in CI from v0.1".
- NFR-S4 (checksums): raise from **Should/v0.8 to Must, when downloading** (cheap). Use the Hub's LFS SHA-256 and a pinned revision; store a local manifest.
- NFR-S5 (localhost + API key): extend: "the key guards **all** routes, including metrics and admin; admin routes disabled or on a separate localhost port". Learned directly from vLLM's gaps.
- NFR-S6 (limits): add `n`, `top_logprobs`, stop-string count/length, token-ID range check, slow-client/header timeouts, template render limits. Move to the first server milestone.
- NFR-S7/S8: keep. Add "no `assert` on input-derived values; invalid input → 4xx, never a crash".
- NFR-S10: add "GitHub Actions pinned by commit SHA"; name OSV-Scanner, Syft; add GitHub artifact attestations at release.
- NFR-S11 (licence shown): keep as Should; add "never ship gated/restricted weights in published images".

**Add**
- NFR-S13 (Should, before multi-tenant): tenant ID in request context and in prefix-cache hash; doc states v1 is single-tenant.
- NFR-S14 (Should, later): `--verify-signature` using the OpenSSF `model_signing` tool when an OMS signature is present.
- NFR-S15 (Must): secrets (API keys, HF token) only from env vars or files, never flags, never logs.
- NFR-S16 (Could): validate model files in a short-lived child process before loading (ties to R9).
- Threat model table: add rows for chat templates and prefix-cache timing.

**Drop or reword**
- "TLS termination: use a reverse proxy" stays out of scope for v1, but add an optional built-in TLS as a Could.

**Risks**
- Our own C++ parsers repeat llama.cpp's integer-overflow bugs. Mitigation: fuzzing + sanitizers from day one.
- The HTTP library (cpp-httplib) has had ~10 CVEs in a year (S15); it must be tracked and updated. If a different HTTP stack is chosen in domain 9, the same applies.
- OMS signatures are rare on public models, so signature support may be unused for a long time.
- Adding multimodal later (R6) opens a large DoS/SSRF surface (most new vLLM advisories are multimodal).

**Open questions for the owner**
- Is multi-tenant serving a v1 goal or a later one? (Drives D2 vs D3 and per-key quotas.)
- Should the single binary carry OpenSSL for built-in TLS, or is "use a proxy" acceptable for the portfolio demo?
- Is a small Rust dependency acceptable for memory-safe parsing (tokenizers/safetensors crates), or must it stay pure C++? (Bears on R1/R3.)
- Should the engine download models itself, or only load local directories and leave downloading to `hf download`? (Smaller surface if the latter.)

**R-items this note bears on** (security view only; other domains weigh the rest)
- **R1 (core language):** an all-C++ runtime removes whole classes (pickle, `trust_remote_code`, and the large Python dependency tree; note vLLM's ~167 advisories are mostly its own code, not only Python deps) but adds memory-safety risk in parsers. Neutral overall; mitigated by fuzzing.
- **R3 (tokenizer):** own BPE means owning a `tokenizer.json` parser (fuzz it). Reusing HF `tokenizers` (Rust) gives memory safety but adds a toolchain. Slight security lean to reuse.
- **R6 (model scope):** multimodal adds the largest new attack surface; defer it on security grounds too.
- **R7 (formats):** GGUF is acceptable only with a hardened, fuzzed parser; it raises cost. Lean: safetensors first, GGUF later.
- **R8 (transports):** each extra transport (gRPC) doubles auth/limit/TLS work. Lean: HTTP first.
- **R9 (process model):** worker isolation contains parser crashes and request-triggered crashes (vLLM's CUDA-assert DoS). Security supports some isolation.
- **R10 (configuration):** secrets must not live in flags; a config file or env/file references are needed whatever the main format.
- **R11 (deployment):** Docker images should run non-root, with pinned base images and an SBOM per image.
