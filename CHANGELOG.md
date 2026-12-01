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
- CPU kernels and SIMD dispatch, task T10 (2026-12-01): scalar reference kernels for embedding,
  RMSNorm, RoPE (with Llama 3 frequency scaling), SiLU-mul, residual add, softmax, dot/axpy,
  argmax and BF16/FP16 conversion; AVX2, AVX-512 and NEON variants chosen at run time from CPUID
  and logged per op, with `ULIE_CPU_SIMD` (`cpu-simd`) to force a level; GEMM through OpenBLAS or
  Accelerate (`ULIE_USE_BLAS`) with a blocked C++ fallback; dense causal grouped-query attention.
- Phase 0 research, PRD, NFRs, decisions D1-D37 and ADR-0001 to ADR-0025 (2026-11-23 to 2026-11-30).

<!--
Planned first release: [0.1.0] - target 2026-12-24 (go/no-go). See docs/plan/scope.md.
Sections to use per release: Added, Changed, Deprecated, Removed, Fixed, Security.
-->
