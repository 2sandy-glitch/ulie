# Domain 10: Deployment and environment compatibility

**Priority:** High · **Status:** ⬜ not started · **Feeds PRD sections:** Backends and compatibility matrix; Deployment

Scope as given: [brief.md, domain 10](../brief.md). This note holds the analysis.

## Questions to answer
- CUDA and ROCm version matrices; driver compatibility rules
- Ubuntu/Debian, Windows (native + WSL2), macOS specifics
- Docker with GPU passthrough (NVIDIA Container Toolkit, ROCm containers); Kubernetes device plugins
- CPU instruction sets (AVX2, AVX-512, AMX, NEON) and runtime dispatch
- Cross-compilation; ARM64; installation without admin rights; offline and air-gapped installs
- How unsupported combinations fail with clear diagnostics

## Sources to start from
- CUDA and ROCm release notes and compatibility docs
- NVIDIA Container Toolkit; Kubernetes device plugins
- llama.cpp build matrix

## Findings
_(to write: facts with links, versions and dates; mark anything not verified)_

## Options
_(to write: each option with its trade-offs: effort, performance, portability, learning value)_

## Recommendation
_(to write: the choice, and why)_

## Impact on the PRD
_(to write: requirements to add, change or drop; risks; open questions)_
