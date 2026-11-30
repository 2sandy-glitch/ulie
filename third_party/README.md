# third_party/

**Owner:** Santhosh · **Status:** planned · **Last updated:** 2026-11-30 · **Applies to:** v0.1.0 (December 2026)

Dependency policy. No vendored source lives here: CMake fetches and pins every dependency.

## Rules

- **Pinned:** each dependency is a `FetchContent_Declare` with a release URL **and** `URL_HASH SHA256=...` (in `cmake/`). No floating branches or tags.
- **Licences:** allow MIT, BSD-2/3, Apache-2.0, Boost, zlib, ISC. **No GPL, AGPL, SSPL or non-commercial** code is linked or shipped ([ADR-0022](../docs/adr/0022-licence-and-dependency-licence-policy.md)).
- **New dependency = RFC** ([D35](../docs/decisions.md), [rfcs/](../docs/rfcs/README.md)). Each one gets a line in the notices list and `NOTICE`.

## Planned dependencies (v0.1.0)

| Dependency | Use | Licence |
|---|---|---|
| cpp-httplib | HTTP server and SSE | MIT |
| nlohmann/json | JSON | MIT |
| GoogleTest | Tests | BSD-3-Clause |
| CLI11 | Command line | BSD-3-Clause |
| spdlog | Logging | MIT |
| yaml-cpp | Config file (`--config`), planned after v0.1.0 (ADR-0013); not fetched in v0.1.0 | MIT |
| HF tokenizers (Rust, via a small C shim) | Tokenizer | Apache-2.0 |

System libraries, not fetched: BLAS (OpenBLAS or vendor BLAS), CUDA toolkit + cuBLAS, ROCm + hipBLAS. Versions are pinned on Day 1 (T02).
