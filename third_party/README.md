# third_party/

**Owner:** Santhosh · **Status:** accepted · **Last updated:** 2026-11-30 · **Applies to:** v0.1.0 (December 2026)

Dependency policy. No vendored source lives here: CMake fetches and pins every dependency.

## Rules

- **Pinned:** each dependency is a `FetchContent_Declare` with a release URL **and** `URL_HASH SHA256=...` (in `cmake/`). No floating branches or tags.
- **Licences:** allow MIT, BSD-2/3, Apache-2.0, Boost, zlib, ISC. **No GPL, AGPL, SSPL or non-commercial** code is linked or shipped ([ADR-0022](../docs/adr/0022-licence-and-dependency-licence-policy.md)).
- **New dependency = RFC** ([D35](../docs/decisions.md), [rfcs/](../docs/rfcs/README.md)). Each one gets a line in the notices list and `NOTICE`.

## Pinned dependencies (T02)

Fetched by [cmake/UlieDependencies.cmake](../cmake/UlieDependencies.cmake), which holds the full
release URL and SHA-256 of each archive. Latest stable release on 2026-11-30.

| Dependency | Version | Use | Licence | Release |
|---|---|---|---|---|
| GoogleTest | 1.18.0 | Tests (only when `ULIE_BUILD_TESTS=ON`) | BSD-3-Clause | [v1.18.0](https://github.com/google/googletest/releases/tag/v1.18.0) |
| CLI11 | 2.7.2 | Command line (from T04) | BSD-3-Clause | [v2.7.2](https://github.com/CLIUtils/CLI11/releases/tag/v2.7.2) |
| nlohmann/json | 3.12.0 | JSON | MIT | [v3.12.0](https://github.com/nlohmann/json/releases/tag/v3.12.0) |
| cpp-httplib | 0.69.0 | HTTP server and SSE (from T17); header-only, no TLS or compression | MIT | [v0.69.0](https://github.com/yhirose/cpp-httplib/releases/tag/v0.69.0) |

Notes:

- GoogleTest, CLI11 and nlohmann/json use the archive attached to the GitHub release.
  cpp-httplib attaches none, so its pin is the tag source archive (`archive/refs/tags/v0.69.0.tar.gz`).
- Every dependency is declared `SYSTEM` and `EXCLUDE_FROM_ALL`: no ULIE warning flags or
  `-Werror`, and only what a ULIE target links is built.
- Offline and cached builds: [building.md](../docs/developer-guide/building.md#9-dependencies-and-offline-builds).

## Planned dependencies

| Dependency | Use | Licence |
|---|---|---|
| spdlog | Logging (T04 decides) | MIT |
| yaml-cpp | Config file (`--config`), planned after v0.1.0 (ADR-0013); not fetched in v0.1.0 | MIT |
| HF tokenizers (Rust, via a small C shim) | Tokenizer | Apache-2.0 |

System libraries, not fetched: BLAS (OpenBLAS or vendor BLAS), CUDA toolkit + cuBLAS, ROCm + hipBLAS.
