# ADR-0018: Build with CMake presets, FetchContent pinned by hash, Rust only for the tokenizer shim

| Field | Value |
|---|---|
| Status | Accepted, pending owner review |
| Date | 2026-11-24 |
| Decision record | D21 (dependency manager) and D11 (tokenizer, Rust toolchain) in [../decisions.md](../decisions.md) |
| Supersedes / Amends | None |

## Context
- C++20 core and server in one binary (D9); kernels in CUDA C++ compiled for AMD with HIP (D12).
- CMake 4.x presets are the standard; llama.cpp shows the pattern: presets, a CUDA 12 + CUDA 13 pair, CPU variants ([deployment-and-environments](../research/domains/deployment-and-environments.md)).
- The research left the dependency manager open: FetchContent (simple, current repo rule) or a vcpkg manifest (automatic SPDX SBOM, strong on Windows) ([licensing-and-maintainability](../research/domains/licensing-and-maintainability.md), option C).
- Syft does not reliably see FetchContent libraries, so the SBOM needs a hand-kept list ([licensing-and-maintainability](../research/domains/licensing-and-maintainability.md)).
- Pinning by hash matters: the March 2026 Trivy action compromise rewrote version tags ([security-and-supply-chain](../research/domains/security-and-supply-chain.md), F9).
- HF `tokenizers` is Rust with no official C/C++ API, so D11 needs a small Rust `extern "C"` shim ([model-formats-and-loading](../research/domains/model-formats-and-loading.md)).

## Decision drivers
- One developer: few tools, short dependency list.
- Builds on Linux, Windows and macOS (D13), also offline.
- Supply-chain safety: every input pinned and listed.
- Honest SBOM and licence checks (Apache-2.0, no GPL/AGPL deps).

## Options considered
| Option | Pros | Cons |
|---|---|---|
| **FetchContent pinned by `URL_HASH`** | No extra tool; offline via `FETCHCONTENT_FULLY_DISCONNECTED`; current repo rule | SBOM and notices list kept by hand |
| vcpkg manifest + baseline | Automatic SPDX per package; excellent Windows support | Another tool and cache to learn and pin |
| Conan | SBOM extensions | Python tool; less natural here |
| Vendor sources into git | Fully offline | Hard to update; hides versions |
| tokenizers-cpp instead of own shim | Ready-made C++ API | No tagged releases; still needs Rust |

## Decision
- **Build system:** CMake 4.x with `CMakePresets.json`. Presets for CPU, CUDA, a ROCm compile-only check, debug and sanitizer builds.
- **C++ dependencies:** FetchContent, each pinned by `URL_HASH` (SHA-256) of a release archive, not a moving tag. Plumbing libraries: cpp-httplib, nlohmann/json, CLI11, spdlog, GoogleTest.
- **SBOM:** a hand-kept dependency list next to the `FetchContent_Declare` calls (name, version, URL, hash, licence), plus Syft over Docker images, merged by a small script in `tools/`.
- **Rust:** only for the tokenizer shim (and llguidance if ever used). Cargo dependencies locked with `Cargo.lock`; SBOM via cargo-cyclonedx. Rust is in the CI matrix.
- **Fallback:** if the Rust shim breaks a platform, use tokenizers-cpp.
- **Revisit:** switch to vcpkg if the hand-kept SBOM list becomes a burden (D21).

## Consequences
- **Good:** one tool to learn; builds are reproducible and offline-capable; every dependency is visible in one file.
- **Bad:** SBOM upkeep is manual; a Rust toolchain is needed in every build and CI job.
- **Risks:** the hand-kept list drifts from CMake (mitigation: CI check that every `FetchContent_Declare` has a list entry); Rust makes Windows and cross builds harder ([feasibility](../research/feasibility.md), risk 9; mitigation: fallback above).

## How we check it
| Check | Method | First milestone |
|---|---|---|
| Every dependency pinned by hash | Test: CI script fails on a `FetchContent_Declare` without `URL_HASH` | Phase 1 |
| SBOM list matches CMake | Test: CI compares the list with declared dependencies | Phase 1 |
| Offline build works | Test: CI build with `FETCHCONTENT_FULLY_DISCONNECTED=ON` from a pre-fetched cache | Phase 1 |
| Licence policy holds | Test: CI fails on GPL/AGPL in the SBOM | Phase 1 |
| Tokenizer shim builds on Linux, Windows, macOS | Test: CI matrix on three OSes | Phase 1 |

## Links
- [deployment-and-environments](../research/domains/deployment-and-environments.md), [licensing-and-maintainability](../research/domains/licensing-and-maintainability.md)
- [security-and-supply-chain](../research/domains/security-and-supply-chain.md), [model-formats-and-loading](../research/domains/model-formats-and-loading.md)
- [recommended-stack](../research/recommended-stack.md), [feasibility](../research/feasibility.md)
