# Domain 13: Security and model supply chain

**Priority:** High · **Status:** ⬜ not started · **Feeds PRD sections:** Security; Model support

Scope as given: [brief.md, domain 13](../brief.md). This note holds the analysis.

## Questions to answer
- Safe loading: no pickle, no remote code; malformed safetensors/GGUF handling
- Checksums, signed artifacts, Hub authentication
- API auth, TLS, tenant isolation, prompt privacy, secrets
- Resource-exhaustion attacks and limits
- Dependency scanning; model licence compliance

## Sources to start from
- safetensors security audit; Hugging Face trust_remote_code risks
- OWASP API Security Top 10
- Sigstore / model signing

## Findings
_(to write: facts with links, versions and dates; mark anything not verified)_

## Options
_(to write: each option with its trade-offs: effort, performance, portability, learning value)_

## Recommendation
_(to write: the choice, and why)_

## Impact on the PRD
_(to write: requirements to add, change or drop; risks; open questions)_
