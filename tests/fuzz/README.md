# tests/fuzz/

**Owner:** Santhosh · **Status:** built (T32) · **Last updated:** 2026-12-29 · **Applies to:** v0.1.0 (December 2026)

Fuzz targets for everything that parses untrusted input.

| Item | Plan |
|---|---|
| Goes here | Fuzz targets for safetensors headers, model config, request JSON, chat templates; a small seed corpus |
| Never here | Large corpora or crash files from real users (no private data) |
| Runs | Short runs in CI; long runs on demand |
| Planned build day | Target builds Day 3, 2026-12-02 (T07); full suite Day 16, 2026-12-15 (T32) |

Strategy: [testing.md](../../docs/developer-guide/testing.md) · Layout: [repository-layout.md](../../docs/developer-guide/repository-layout.md)

## Targets (T32, T41)

| Target | Input | Checks beyond "no crash, no leak, no UB" | Seeds | Dictionary |
|---|---|---|---|---|
| `safetensors_fuzz` | a whole safetensors file | every tensor range lies inside the file | `corpus/safetensors/` | none |
| `kv_ops_fuzz` | a stream of KV cache operations | the block pool and table invariants of `kv_property_test` | none | none |
| `model_config_fuzz` | `config.json` / `generation_config.json` text | an accepted config has kv heads that divide the heads | `corpus/model_config/` | `model_config.dict` |
| `gguf_model_fuzz` (RFC-0009) | changes to a small valid GGUF model file: each byte says how one key, token list or tensor differs | the whole load on the CPU, then one step: messages hold printable ASCII only, an accepted token list equals `tokenizer.json`, stop ids are in the vocabulary, the memory check counted all weights | none | none |
| `request_json_fuzz` | a chat or completions request body | an accepted completion holds only token ids below the vocabulary | `corpus/request_json/` | `request_json.dict` |
| `chat_template_fuzz` | first byte even: messages JSON with a fixed template; odd: a template source | output never passes the byte limit; loops stop at the step limit | `corpus/chat_template/` | `chat_template.dict` |
| `gguf_fuzz` (T41) | a whole GGUF file | every tensor lies inside the file, after the header, on the alignment, in whole blocks of a known type; no shape keeps an outer dim of 1 | `corpus/gguf/` | `gguf.dict` |
| `gguf_diff_fuzz` (#92) | a whole GGUF file | the C++ and the safe-Rust header parsers agree: same error code and message, or the same header | `corpus/gguf/` | `gguf.dict` |
| `parse` (#151, `cargo fuzz`) | a whole GGUF file | the safe-Rust parser alone, with coverage inside it: memory in use stays below 32 bytes per byte of the file; an accepted header keeps every promise of the format and the caps | `corpus/gguf/` | `gguf.dict` |

Run all C++ targets: `make fuzz` (Clang), or `scripts/run_fuzzers.sh BUILD_DIR SECONDS`. CI runs 60 s
per target. The `cargo fuzz` target lives with its crate (`src/loader/gguf/rust/fuzz/`), needs a
nightly toolchain and runs on demand: `make fuzz-rust`
([building.md, section 9b](../../docs/developer-guide/building.md)).

Seeds should be inputs the parser *accepts*: a rejected seed (for example a request with an
unsupported field) stops every mutation of it early. The chat template engine is Rust (minijinja)
behind the C shim, so libFuzzer sees no coverage inside it; ASan still checks the whole process.

The GGUF corpus also holds rejected files (`bad_*`): the patterns of 13 published vulnerabilities in
other GGUF readers, and the other rules of the format, one by one. `make_gguf_seeds.py` writes the
corpus and names the CVEs; the unit test `GgufSeedCorpus` checks the error class of every seed in both
parsers. To add a seed, add it to the script and to the table in that test.
