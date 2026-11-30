# Releasing

**Owner:** Santhosh · **Status:** accepted · **Last updated:** 2026-11-30 · **Applies to:** v0.1.0 (December 2026)

Santhosh is the only person who creates tags and releases. Agents and contributors prepare the
changelog and the checklist; they never tag.

## 1. Versioning (SemVer, pre-1.0)

ULIE follows [Semantic Versioning 2.0.0](https://semver.org/).

| Version part | Before 1.0.0 | From 1.0.0 |
|---|---|---|
| `0.MINOR.0` | New features; may break the CLI, config keys, API fields or results JSON. Breaks are listed under "Changed" / "Removed" in the changelog | MAJOR for breaking changes |
| `0.MINOR.PATCH` | Bug fixes only, no breaks | Same |
| Pre-release `-rc.N` | Release candidates for testing | Same |

Stable from v0.1.0 even before 1.0: the exit codes, the `/v1/*` request and response shapes for
supported fields, and the results JSON `schema_version` rule (a new version number for any
breaking change).

## 2. Changelog

[CHANGELOG.md](../../CHANGELOG.md) follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).
Every user-visible PR adds a line under "Unreleased" (Added, Changed, Deprecated, Removed, Fixed,
Security). At release, "Unreleased" becomes the version heading with the date.

## 3. Artefacts (v0.1.0 plan)

| Artefact | OS | Backend | Required for v0.1.0 |
|---|---|---|---|
| `ulie-<ver>-linux-x64-cpu.tar.gz` | Linux | CPU | Yes |
| `ulie-<ver>-linux-arm64-cpu.tar.gz` | Linux | CPU | Yes |
| `ulie-<ver>-windows-x64-cpu.zip` | Windows | CPU | Yes |
| `ulie-<ver>-macos-arm64-cpu.tar.gz` | macOS | CPU | Yes |
| `ulie-<ver>-linux-x64-cuda12.tar.gz` / `-cuda13` | Linux | CUDA | Yes, if GPU tests pass |
| `ulie-<ver>-windows-x64-cuda12.zip` | Windows | CUDA | If tested |
| `ulie-<ver>-linux-x64-rocm.tar.gz` | Linux | HIP | If tested on at least one AMD GPU |
| Docker images CPU / CUDA / ROCm | Linux | all | v0.2 |
| Source archive | all | all | Yes (GitHub creates it) |

Each archive has a `.sha256` file. Each archive includes `LICENSE`, `NOTICE`, the third-party
licence list and a short README. An artefact for an untested combination is not published, or is
labelled "untested" in the release notes.

## 4. Release checklist

| # | Step | Who |
|---|---|---|
| 1 | All CI jobs green on `main` (CPU tests on all OS, CUDA/HIP compile) | CI |
| 2 | Testing window done; [compatibility matrix](../testing/compatibility-matrix.md) updated with results files | Santhosh |
| 3 | No open issue labelled `release-blocker` | Santhosh |
| 4 | Changelog "Unreleased" moved to the version heading with the date | Agent prepares, Santhosh reviews |
| 5 | Version number set in CMake and checked by `ulie --version` | Agent prepares |
| 6 | Release notes: highlights, supported models and hardware (from the matrix), known issues, untested combinations | Agent prepares, Santhosh reviews |
| 7 | Tag `v0.1.0` created from `main` on the repository website | **Santhosh** |
| 8 | Release workflow builds artefacts and checksums from the tag | CI |
| 9 | Download each artefact on one machine and run `ulie doctor` and `ulie selftest` | Santhosh |
| 10 | Publish the release | **Santhosh** |

## 5. Go/no-go criteria per version, v0.1.0 to v0.6.0 (decided on 2026-12-24)

| Gate | Go if |
|---|---|
| Correctness | CPU FP32 Qwen3-0.6B greedy exactly matches Hugging Face on every OS in CI. GPU greedy 100% except recorded near-ties on every GPU tested |
| Test kit | `ulie doctor`, `selftest` and `bench` run and write valid results JSON on every machine tested |
| Fallback | No crash for a missing fast kernel on any tested device |
| Server | `/v1/chat/completions` and `/v1/completions` with SSE pass the integration tests; `/health`, `/ready`, `/metrics` work |
| Batching | Continuous batching output equals single-request output (invariance tests) |
| Stability | No open `release-blocker`; sanitizer runs clean |
| Honesty | Every number in the release notes comes from a committed results file |

If a gate fails: cut the failing feature from the release (following the slip rule in
[plan/scope.md](../plan/scope.md)) or move the release date. Never weaken a correctness gate to
ship.

## 6. Patch releases

Fix on `main` with a test, update the changelog, and Santhosh tags `v0.1.1` the same way.
