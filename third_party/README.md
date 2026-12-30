# third_party/

**Owner:** Santhosh · **Status:** accepted · **Last updated:** 2026-12-29 · **Applies to:** v0.1.0 (December 2026)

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

## Rust crates (T09)

The tokenizer shim `src/tokenizer/shim/` is a Rust crate. Cargo pins every crate, direct and
indirect, in the committed `Cargo.lock` (with checksums); CMake builds it with
`cargo build --release --locked`. Build details: [building.md](../docs/developer-guide/building.md#9a-rust-toolchain-tokenizer-shim-t09).

| Crate | Version | Use | Licence | State |
|---|---|---|---|---|
| tokenizers (Hugging Face) | =0.23.2 | Encode and decode (ADR-0006, D11). No default features; pure-Rust fancy-regex via `unstable_wasm`; no onig, esaxx C++, progress bar or http | Apache-2.0 | Accepted (D11) |
| minijinja | =3.1.0 | Chat templates, with fuel limits | Apache-2.0 | **Proposed, pending [RFC-0001](../docs/rfcs/0001-chat-template-engine.md)** |
| minijinja-contrib | =3.1.0 | Python string and dict methods for templates (`pycompat` only) | Apache-2.0 | **Proposed, pending RFC-0001** |
| serde_json | 1.x (lock: 1.0.154) | Render context JSON; already used by tokenizers | MIT OR Apache-2.0 | With tokenizers |

The crate graph has 78 crates (build-time proc-macros included; checked 2026-12-01). Every one
offers MIT or Apache-2.0 (some also Zlib, BSL-1.0, BSD-2-Clause or Unlicense as alternatives);
unicode-ident adds Unicode-3.0. None is GPL. `cargo tree --manifest-path
src/tokenizer/shim/Cargo.toml` lists them.

Development only, never linked into ULIE or shipped: the `cargo fuzz` target of the GGUF parser
(`src/loader/gguf/rust/fuzz/`, [RFC-0004](../docs/rfcs/0004-gguf-reader-in-safe-rust.md)) uses
`libfuzzer-sys` =0.4.13, which is (MIT OR Apache-2.0) AND NCSA: NCSA, a permissive licence, covers its
copy of LLVM's libFuzzer. Its own committed `Cargo.lock` pins it and the 9 crates below it, all of which
offer MIT or Apache-2.0 (checked 2026-12-29).

## Planned dependencies

| Dependency | Use | Licence |
|---|---|---|
| spdlog | Logging (T04 decides) | MIT |
| yaml-cpp | Config file (`--config`), planned after v0.1.0 (ADR-0013); not fetched in v0.1.0 | MIT |

System libraries, not fetched: BLAS (OpenBLAS or vendor BLAS), CUDA toolkit + cuBLAS, ROCm + hipBLAS.
