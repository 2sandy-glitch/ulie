# Changelog

All notable changes to ULIE are recorded in this file.

The format follows [Keep a Changelog 1.1.0](https://keepachangelog.com/en/1.1.0/), and ULIE uses
[Semantic Versioning 2.0.0](https://semver.org/spec/v2.0.0.html). Before 1.0, a minor version may
break interfaces; see [docs/developer-guide/releasing.md](docs/developer-guide/releasing.md).

## [Unreleased]

### Added

- Project base structure (2026-11-30): governance, contribution, security and support files; GitHub
  issue forms, PR template, CODEOWNERS, labels and Dependabot config; documentation split by audience
  (getting started, user guide, developer guide, design, RFCs, plan, testing); planned source tree.
- Build system and CI skeleton, task T01 (2026-11-30): CMake presets (`cpu`, `cpu-debug`, `cpu-asan`,
  `cpu-tsan`, `cuda`, `hip`), Makefile, developer build image (`docker/Dockerfile.build`), CI workflow
  that runs only on demand, on labels or on tags (D36), `ulie --version` stub, CUDA/HIP compile stub.
- Pinned third-party libraries, task T02 (2026-11-30): GoogleTest 1.18.0, CLI11 2.7.2,
  nlohmann/json 3.12.0 and cpp-httplib 0.69.0 through FetchContent, each pinned by release archive
  SHA-256; unit tests moved to GoogleTest; a third-party smoke test.
- Core types, task T03 (2026-12-01): `Status`, `Result<T>` and error codes; `DType` with FP16/BF16
  conversions; non-owning `TensorView` with checked sizes and slice, select, transpose, reshape.
- Logger, CLI and config, task T04 (2026-12-01): JSON Lines logger with levels, request id and
  secret redaction; `ULIE_CHECK`; one config key table for flags, `ULIE_*` env vars and a TOML
  config file (precedence default < file < env < flag, unknown keys are errors); `ulie --help`,
  `--print-config`, `--config` and placeholder sub-commands `serve`, `generate`, `doctor`,
  `selftest`, `bench` (exit code 3 until built).
- Guard checks, task T05 (2026-12-01): `scripts/check_vendor_isolation.sh` (no CUDA/HIP/vendor
  include outside `src/backends/`, D31), `scripts/check_golden_lock.sh` (no change under
  `tests/golden/` without Santhosh's approval, D27), a CI `guards` job and `golden-approved` label,
  a pre-commit hook (`make hooks`), `make guards`, `ctest -L guards` tests; sanitizer runs stop
  at the first report (`halt_on_error=1`, `-fno-sanitize-recover=all`).
- Golden-file tools, task T06 (2026-12-01): `tools/golden/make_goldens.py` writes Hugging Face
  reference files (token ids, greedy ids, top-20 and full logits, per-layer activations, near-tie
  steps) for Qwen3-0.6B and tiny random Qwen3, Qwen2.5 and Llama 3.2 models at pinned revisions;
  `check_goldens.py` re-verifies the manifest hashes; pinned requirements; `make goldens`,
  `make goldens-check`. The golden files themselves are committed by Santhosh after review (D27).
- Tokenizer and chat template, task T09 (2026-12-01): Rust C shim over Hugging Face
  `tokenizers` 0.23.2 (`src/tokenizer/shim/`, built by cargo from CMake, `Cargo.lock` committed);
  `ulie::tokenizer::Tokenizer`, a `StreamingDecoder` that never splits a UTF-8 character, and
  `ChatTemplate` with step, output and time limits (ADR-0020). The template engine (minijinja) is
  proposed in RFC-0001 and pending Santhosh's decision. CI and the developer image install a pinned
  Rust toolchain (1.100.1).
- Phase 0 research, PRD, NFRs, decisions D1-D37 and ADR-0001 to ADR-0025 (2026-11-23 to 2026-11-30).

<!--
Planned first release: [0.1.0] - target 2026-12-24 (go/no-go). See docs/plan/scope.md.
Sections to use per release: Added, Changed, Deprecated, Removed, Fixed, Security.
-->
