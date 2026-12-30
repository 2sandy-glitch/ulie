# RFC-0004: GGUF reader in safe Rust

| Field | Value |
|---|---|
| State | Accepted |
| Author | Santhosh (drafted with an AI coding agent) |
| Created | 2026-12-15 |
| Last updated | 2026-12-29 |
| Target release | v0.3.0 (GGUF, T41-T44) |
| Affects | loader (`src/loader/gguf/`), the Rust shim (`src/tokenizer/shim/`), build (`cmake/UlieTokShim.cmake`), fuzz targets |
| Changes decisions | ADR-0020 (security model): adds "hostile-file parsers move to safe Rust where a C++-free seam exists". ADR-0006 (Rust only for the tokenizer) is widened to "one Rust static library for the tokenizer and file parsers" |
| Pull request / tracking issue | Issue #92 |

## Summary
Replace the C++ GGUF header parser (`parse_gguf` in `src/loader/gguf/gguf_parser.cpp`) with a
parser written in safe Rust, called through the C ABI of ULIE's existing Rust static library.
Only the parse of the header, metadata and tensor index moves. Memory-mapping the file,
`GgufFile`, dequantisation, kernels and model building stay in C++. The goal is memory safety
on hostile model files; load speed is unchanged.

## Motivation
A GGUF file is hostile input: anyone can publish one. The header is a chain of counts and
lengths (key count, string lengths, array counts, rank, dims, offsets) read from the file. In a
C or C++ reader, one unchecked multiplication or length is a buffer overflow; this exact pattern
produced a series of CVEs in a widely used C/C++ GGUF reader (CVE-2024-21836, CVE-2024-23496,
CVE-2024-25664 to 25668, CVE-2025-53630 and a later bypass of its fix).

ULIE's C++ reader (T41) is careful: a bounds-checked cursor, every size checked for overflow,
explicit caps, fuzzed. But its safety rests on every future change being careful too. In safe
Rust with checked arithmetic, the same mistakes become a returned error instead of memory
corruption, and the compiler, not review, enforces it.

### Goals
- The GGUF header parse runs in safe Rust: `#![forbid(unsafe_code)]` in the parser crate.
- Same behaviour as the C++ parser: same accept/reject decision, same error class
  (`kParseError`, `kOutOfRange`, `kUnsupported`), same caps, same tensor and metadata tables.
- No change to `ulie/gguf.h` (the public `GgufFile` API) or to any caller.
- No new third-party dependency (the parser uses the Rust standard library only).

### Non-goals
- Dequantisation (T42/T43), kernels and model building (T44): stay C++/CUDA.
- Memory-mapping and file I/O: stay C++ (`MappedFile`), the parser receives a byte span.
- safetensors: stays C++ (already strict and fuzzed; its header is JSON parsed by a SAX handler
  with ULIE's own dtype allow-list and caps).

## Proposal
Nothing changes for users. A CMake option picks the parser while both exist:

```
cmake --preset cpu -DULIE_GGUF_RUST=ON    # Rust parser (default OFF at first, ON later)
```

`ulie doctor` and the loader's debug log name the parser in use (`gguf parser: rust` or `cpp`).

## Design details

### Where the code lives
Two static Rust libraries in one binary clash at link time (each carries its own copy of the
Rust standard library and runtime symbols). ULIE therefore keeps **one** Rust static library:

```
src/loader/gguf/rust/           crate `ulie_gguf` (rlib): the parser, safe Rust only, no deps
  Cargo.toml
  src/lib.rs                    #![forbid(unsafe_code)], #![deny(clippy::arithmetic_side_effects,
                                clippy::indexing_slicing, clippy::unwrap_used)]
src/tokenizer/shim/             crate `ulie_tok_shim` (staticlib): gains a path dependency on
  src/gguf_ffi.rs               ulie_gguf and the extern "C" functions below
  ulie_gguf.h                   the C header for those functions
```

The parser crate holds no FFI and no `unsafe`; only `gguf_ffi.rs` in the shim touches raw
pointers, under the shim's existing border rules (status codes, thread-local last error,
`catch_unwind` on every exported function, `panic = "unwind"`).

### Parser (Rust)
```rust
pub struct Header {
    pub version: u32,
    pub alignment: u64,
    pub data_offset: u64,
    pub metadata: Vec<Kv>,          // file order
    pub tensors: Vec<TensorInfo>,   // file order, absolute offsets, row-major shapes
}
pub fn parse(file: &[u8]) -> Result<Header, ParseError>;
pub struct ParseError { pub kind: ErrorKind /* Parse, OutOfRange, Unsupported */, pub message: String }
```
- A cursor over `&[u8]` with `get(pos..end)` (never panicking indexing), every `u64` sum or
  product through `checked_add` / `checked_mul`, every narrowing through `try_from`.
- Caps identical to the C++ ones (header <= 100 MB, <= 2^20 tensors and keys, keys <= 65535
  bytes, strings <= 16 MiB, arrays <= 2^24 items, no nested arrays, names < 64 bytes, rank 1..4,
  dims >= 1, alignment a power of two, tensors aligned, inside the data section, not overlapping).
  The caps live in one Rust `const` block; a C++ unit test reads them back through
  `ulie_gguf_caps()` and compares them with the C++ constants while both parsers exist.
- Messages name the key or tensor, as today; the C++ caller adds the file name.

### C ABI
```c
typedef struct UlieGgufTensor {
    const char* name; size_t name_len;
    uint32_t ggml_type; uint32_t n_dims;
    int64_t dims[4];               /* row-major, outermost first */
    uint64_t offset;               /* absolute */
    uint64_t nbytes;
} UlieGgufTensor;

typedef struct UlieGgufValue {     /* one metadata value */
    uint32_t kind;                 /* ULIE_GGUF_UINT, _INT, _FLOAT, _BOOL, _STRING, _ARRAY_* */
    uint64_t u; int64_t i; double f; uint8_t b;
    const char* str; size_t str_len;           /* _STRING */
    const void* items; size_t n_items;          /* _ARRAY_*: uint64_t / int64_t / double /
                                                   uint8_t / UlieGgufString */
} UlieGgufValue;

typedef struct UlieGgufKv { const char* key; size_t key_len; UlieGgufValue value; } UlieGgufKv;

typedef struct UlieGgufHeader {
    uint32_t version; uint64_t alignment; uint64_t data_offset;
    const UlieGgufKv* kvs; size_t n_kvs;
    const UlieGgufTensor* tensors; size_t n_tensors;
} UlieGgufHeader;

ulie_tok_status ulie_gguf_parse(const uint8_t* data, size_t len, UlieGgufHeader** out);
void ulie_gguf_header_free(UlieGgufHeader* header);
```
- `data` is borrowed for the call only; the header owns copies of every name and string and is
  freed by `ulie_gguf_header_free` (the shim's existing caller-frees pattern).
- New status codes `ULIE_TOK_ERR_OUT_OF_RANGE` and `ULIE_TOK_ERR_UNSUPPORTED`; parse errors use
  the existing `ULIE_TOK_ERR_PARSE`. The message comes from `ulie_tok_last_error()`.

### C++ side
- `gguf_parser.cpp` (C++) and a new `gguf_parser_rust.cpp` both implement
  `detail::parse_gguf(std::span<const std::byte>)`; `ULIE_GGUF_RUST` selects which one the
  loader uses. The adapter converts the C structs into `GgufHeader` (`std::string`,
  `std::vector`, `GgufValue`) and maps status codes to `kParseError` / `kOutOfRange` /
  `kUnsupported`.
- Both parsers are always compiled into the test and fuzz binaries, so the differential test
  can run them side by side.

### Portability (D23, D31)
| Question | Answer |
|---|---|
| Which backends and devices does it support? | All: host-side code, runs before any device work |
| What is the fallback on a device without that capability? | Not device-dependent; `ULIE_GGUF_RUST=OFF` keeps the C++ parser during the transition |
| Any vendor calls? Only in `src/backends/`? | No vendor calls |
| Any warp-size or lane-mask assumptions? | None |
| Windows, macOS, arm64 concerns? | The shim already builds and links on Linux, Windows (MSVC, #41 fixed) and macOS; the parser is portable std-only Rust; little-endian reads are explicit (`u64::from_le_bytes`) |

### Dependencies
None new. The parser crate uses `std` only. The Rust toolchain is already required (ADR-0006,
pinned in CI).

## Test plan
| Test | Level | Oracle | Runs in |
|---|---|---|---|
| `cargo test` in `ulie_gguf`: every case of `gguf_reader_test.cpp` ported (truncation at each field, each cap, overflow in counts and dims, bad alignment, overlap, unknown types, version 1 and 4, duplicates) | unit | spec + C++ test expectations | CPU CI (all OS) |
| `GgufReader.*` and `GgufRealFile.*` C++ tests with `ULIE_GGUF_RUST=ON` | unit, integration | existing expectations unchanged | CPU CI |
| `GgufCaps.RustMatchesCpp` | unit | the C++ constants | CPU CI |
| `gguf_diff_fuzz`: each input to both parsers; same accept/reject, same error class, same tables | fuzz | the C++ parser | CI fuzz job (60 s) + a 1-hour run before switching the default |
| `cargo fuzz` target on `ulie_gguf::parse` alone (libFuzzer cannot see Rust coverage from the C++ target) | fuzz | no panic, no hang, bounded memory | owner machine (needs a nightly toolchain) |
| Regression seeds for the CVE patterns: huge counts, length overflow, rank > 4, offsets past the end, misaligned and overlapping tensors | fuzz corpus | reject with the right class | both fuzz targets |
| GGUF dequant and model goldens (T42-T44) with the Rust parser | golden | Hugging Face / llama.cpp references | CPU CI + A4000 |

- Golden fixtures or tolerance changes needed? No.
- `ulie selftest` covers it through the GGUF golden checks once T44 is merged.

## Performance
The parse runs once per load over a header that is kilobytes to a few megabytes, so it is I/O
and page-fault bound. Expected: no measurable change. Measured by timing `GgufFile::open` on the
Qwen3-0.6B Q4_K_M and Q8_0 files with each parser (median of 10); the switch to ON requires the
Rust parser within noise of the C++ one.

## Rollout and compatibility
1. Land the Rust parser with `ULIE_GGUF_RUST=OFF` (default), plus the differential fuzz target.
2. Switch the default to ON after: 0 mismatches over a 1-hour differential run, all GGUF tests
   green with ON on every CI OS, load time within noise.
3. One release later, remove the C++ parser and the option (the cursor helpers go with it).

No API, config or file-format change; nothing to migrate. Changelog: "GGUF headers are parsed in
safe Rust". SemVer: patch-level behaviour (same accept/reject), minor-level build change.

## Drawbacks and risks
| Risk | Effect | Mitigation |
|---|---|---|
| Error messages drift | C++ tests that match message text fail | Keep message text identical; the differential target compares error classes, unit tests the text |
| Two parsers for a while | Double maintenance | Keep the window to one release; differential fuzz keeps them equal |
| Rust panics at the border | Undefined behaviour if one escaped | `catch_unwind` in every exported function (shim rule); clippy denies `unwrap`, indexing and unchecked arithmetic in the parser |
| Fuzzing blind spot inside Rust | Bugs only the Rust code has | Separate `cargo fuzz` target |
| The shim crate grows beyond tokenizing | A misleading name | Unresolved question below (rename later) |

## Alternatives considered
| Option | Pros | Cons |
|---|---|---|
| Keep the C++ parser, harden it (#93: compiler hardening, bounds-checked library modes) | No new code | Safety still depends on every future change; #93 is wanted anyway, not a replacement |
| Use a GGUF crate from crates.io | Less code to write | New third-party dependency (D35, licence and supply-chain review); does not apply ULIE's caps, error classes or rank rules |
| Parser plus mmap and the whole `GgufFile` in Rust | Smaller C++ side | Larger FFI surface (lifetimes of the mapping across the border, `unsafe` for mmap); no safety gain, the parse is the hostile part |
| **Parser only in safe Rust, behind the existing shim** | Smallest unsafe surface, no new deps, same public API | Two parsers for one release |

## Prior art
- Rust ML frameworks that read GGUF parse the header in Rust; ULIE's version keeps its own caps,
  error classes and row-major shapes, and borrows nothing from them.
- The CVE list above comes from a C/C++ GGUF reader; each fix was an added check, which this RFC
  makes structural instead.

## Unresolved questions
- Rename `src/tokenizer/shim` (crate `ulie_tok_shim`) to a general Rust shim (for example
  `src/rust/`, crate `ulie_rs`) now, or when a third Rust module arrives? Proposed: later, in a
  separate change, to keep this one small.
- `cargo fuzz` needs a nightly toolchain: owner machine only, or a CI job with nightly pinned by
  date? Proposed: owner machine first.

## Decision
| Field | Value |
|---|---|
| Outcome | Accepted |
| Date | 2026-12-15 |
| Reason | Memory safety on hostile GGUF files with no new dependency and no API change; the switch and the differential fuzz keep the move reversible until the default flips |
| Recorded as | D41 in [decisions.md](../decisions.md) |

## History
| Date | Change |
|---|---|
| 2026-12-15 | Draft opened (issue #92) |
| 2026-12-15 | Accepted by Santhosh (D41) |
| 2026-12-29 | The checks before the switch that need no CI are done (issue #151, results in [loader.md](../design/modules/loader.md#as-built-gguf-reader-t41)). Fixed on the way: both parsers read a header over the 100 MB cap to its end before refusing it, names that share one hash value made the C++ side crawl, and the Rust parser opened a file 1.45 times slower than the C++ one. The differential test now also compares the error messages, and floats bit for bit (a NaN equals itself) |
