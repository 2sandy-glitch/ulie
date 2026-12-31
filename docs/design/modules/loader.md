# Module: loader

**Owner:** Santhosh · **Status:** in progress (T07 built, T41 built) · **Last updated:** 2026-12-30 · **Applies to:** v0.1.0 (December 2026)

Folder: `src/loader/`. Part of [architecture v2](../README.md).

## Purpose

Read model weight files safely and hand out named tensors. Backends never parse files; they get
tensors from the loader only.

## Responsibilities

| Area | What it does |
|---|---|
| Safetensors reader | Parse the header, map the file with mmap, return views per tensor |
| Sharding | Read `model.safetensors.index.json` and open every shard |
| Strict checks | header size cap (100 MB), checked offsets, no gaps or overlaps, dtype allow-list, shape x dtype = byte length |
| Placement map | A tensor-to-device map, so later multi-device work fits (ADR-0025). All ones in December |
| Upload | Copy each tensor to its device buffer once, converting dtype if `--dtype` asks |
| Integrity (optional) | SHA-256 of each file against a pinned value when given |
| Refusals | Pickle checkpoints are refused with a clear message |

## Interface sketch

```cpp
struct TensorInfo { std::string name; DType dtype; Shape shape; uint64_t offset, bytes; };

class WeightSource {
 public:
  static Result<std::unique_ptr<WeightSource>> open_safetensors(const fs::path& dir);
  virtual std::span<const TensorInfo> tensors() const = 0;
  virtual std::span<const std::byte> bytes(const TensorInfo&) const = 0;  // mmap view
  virtual ~WeightSource() = default;
};

struct Placement { std::unordered_map<std::string, int> device_of; };  // world size 1 now
```

## As built (T07, 2026-12-01)

Branch `feat/T07-safetensors-reader`. Public header: [include/ulie/loader.h](../../../include/ulie/loader.h).

### Public API (`ulie::loader`)

| Item | What it does |
|---|---|
| `WeightSource::open_safetensors(path, OpenOptions)` | Opens a folder (`model.safetensors.index.json`, else `model.safetensors`, else its only `*.safetensors`), a `*.safetensors` file, or an index file. Returns `Result<std::unique_ptr<WeightSource>>` |
| `tensors()`, `find(name)`, `bytes(info)`, `view(name)`, `files()` | Name-sorted `TensorInfo` (name, dtype, shape, absolute offset, nbytes, file index); lookup by binary search; bytes and a host `TensorView` (device -1) pointing into the mapping, no copy |
| `OpenOptions{MapMode}` | `kMapOrRead` (default: mmap, fall back to reading the file and log `warn`) or `kRead` |
| `sha256_file`, `verify_file(path, hex)` | Own SHA-256 (FIPS 180-4, NIST vectors in the tests); mismatch names the file and both digests |
| `ModelManifest`, `parse_model_manifest`, `read_model_manifest`, `verify_model_files(dir, m)` | Pinned-revision manifest `{repo, revision, files:[{path, sha256, size}]}`; sizes first, then hashes |

The design sketch's `bytes(const TensorInfo&)` and `tensors()` are kept; `find`, `view` and
`files` were added. Placement and upload are later tasks (not in T07).

### Files (`src/loader/`, one job per file, grouped in `common/`, `integrity/` and `safetensors/` since #49)

| File | Job |
|---|---|
| `common/mapped_file.{h,cpp}` | `MappedFile`: read-only mmap (POSIX) / `CreateFileMappingW` + `MapViewOfFile` (Windows), read fallback |
| `common/header_handler.{h,cpp}` | `HeaderHandler`: nlohmann SAX handler that checks the header schema as it streams (no DOM) |
| `safetensors/safetensors_parser.{h,cpp}` | `parse_safetensors(bytes)`: length prefix, caps, NUL refusal, SAX parse, layout checks. I/O-free; the fuzz target calls it |
| `integrity/pickle_guard.{h,cpp}` | Pickle refusal by extension and magic bytes |
| `common/strict_json.{h,cpp}` | Size-, depth- and duplicate-key-checked JSON parse for the index and manifests |
| `safetensors/shard_index.{h,cpp}` | Strict `model.safetensors.index.json` parse |
| `safetensors/safetensors_weights.{h,cpp}` | `SafetensorsWeights`, the `WeightSource` implementation: path resolution, shards, index cross-checks |
| `common/weight_source.cpp` | `WeightSource::open_safetensors` factory |
| `integrity/sha256.{h,cpp}`, `integrity/file_integrity.cpp`, `integrity/model_manifest.cpp` | Integrity |

`checked_math.h` (private to `src/core`) is reached through a private include path, like the core
unit tests do. The OS wrapper lives in `src/loader/` rather than `core/` (coding standards section 5)
because only the loader maps files today; move it if a second user appears.

### Strict rules (NFR-S03, ADR-0020)

| Rule | Error |
|---|---|
| File shorter than 8 bytes; header length 0 | `kParseError` |
| Header length over 100 MB, or past the end of the file | `kOutOfRange` |
| Header must start with `{`; no NUL bytes; valid UTF-8 JSON; only trailing spaces after it | `kParseError` (nlohmann treats NUL as end of input, so NUL is refused before parsing) |
| Keys: tensor names plus optional `__metadata__` (object of strings); no duplicate names, metadata keys or fields; at most 2^20 tensors | `kParseError` / `kOutOfRange` |
| Each tensor has exactly `dtype`, `shape`, `data_offsets`; unknown fields refused | `kParseError` |
| dtype allow-list `F32 F16 BF16 I32 I8` (exact case); other real safetensors dtypes (`F64`, `U8`, `BOOL`, `F8_*`, ...) named as unsupported; anything else unknown | `kUnsupported` / `kParseError` |
| Shape: rank <= 8, integer dims 0..INT64_MAX; numel and byte size overflow-checked; bytes == end - begin | `kOutOfRange` / `kParseError` |
| `data_offsets`: two non-negative integers, begin <= end <= data size | `kParseError` / `kOutOfRange` |
| Tensors tile the data section exactly: no overlap, no hole, no trailing bytes | `kParseError` |
| Big-endian host | `kUnsupported` (safetensors is little-endian; ULIE does not byte-swap) |
| Sharded: index is an object with optional `metadata` and a non-empty `weight_map` of plain `*.safetensors` file names (no `/`, `\`, `:`, leading `.`); missing shard; a tensor in two shards; an index entry absent from its shard; a shard tensor absent from the index | `kParseError` / `kNotFound` |
| Pickle: `.bin .pt .pth .ckpt .pkl`, or magic `0x80 0x02..0x05` or zip `PK\x03\x04` (torch.save format) with no `{` at byte 8 | `kUnsupported`, with "convert it to safetensors" |

Every error message starts with the file path and names the tensor. Views may be unaligned for
their element type (the format does not promise alignment); consumers that need it must check.

### Integrity data

[src/models/manifests/qwen3-0.6b.json](../../../src/models/manifests/qwen3-0.6b.json):
`Qwen/Qwen3-0.6B` at `c1899de289a04d12100db370d81485cdf75e47ca` (the `main` head on 2026-12-01).
LFS files (`model.safetensors`, `tokenizer.json`) carry the Hub API's LFS `sha256`
(`/api/models/Qwen/Qwen3-0.6B/tree/<rev>`). Small non-LFS files have only a git blob SHA-1 in the
API, so their SHA-256 was computed from a download at that revision after checking that each git
blob id matched the API.

### Tests

| Test | Label | What |
|---|---|---|
| `tests/unit/loader/safetensors_parser_test.cpp` | unit | Valid files; a 45-case malformed corpus, each with its code and message; every prefix and many byte flips of a valid file |
| `tests/unit/loader/weight_source_test.cpp` | unit | mmap and read paths; folders; pickle by name and magic; a valid file whose length starts `0x80 0x02`; sharded success and every failure mode |
| `tests/unit/loader/integrity_test.cpp` | unit | SHA-256 NIST vectors (empty, "abc", 448-bit, 896-bit, one million `a`), streaming, `verify_file`, manifest parse and verify |
| `tests/integration/loader/qwen3_load_test.cpp` | integration | Real Qwen3-0.6B from the HF cache (or `ULIE_TEST_MODEL_DIR`): 311 BF16 tensors, known shapes, SHA-256 of all manifest files. Skipped with download instructions when absent |
| `tests/fuzz/safetensors_fuzz.cpp` | fuzz | libFuzzer + ASan + UBSan on `parse_safetensors`; seed corpus in `tests/fuzz/corpus/safetensors/` (no file extensions, so `.gitignore` weight rules do not hide them) |

Measured on the laptop (2026-12-01, GCC 15 Release, warm page cache): opening Qwen3-0.6B takes
0.44 ms (header parse plus mmap; no tensor bytes read); SHA-256 of its 8 manifest files
(1.52 GB) takes 6.0 s.

## Depends on

[core](core.md). Used by [models](models.md).

## Build days

| Day | Date | Work |
|---|---|---|
| 2 | 2026-12-01 | Header parser, strict checks, single file |
| 3 | 2026-12-02 | Sharded index, mmap on Linux/macOS and Windows (`CreateFileMapping`) |
| 4-5 | 2026-12-03 to 2026-12-04 | Upload to device, dtype conversion, fuzz target |

## Tests

- Hand-made files: valid, truncated, overlapping, huge header, bad dtype. Each bad case returns an
  error, never a crash.
- Real file: Qwen3-0.6B tensors match the names, shapes and first bytes from `tools/`.
- Fuzz target in `tests/fuzz/` (libFuzzer, ASan, UBSan).

## As built: GGUF reader (T41)

`ulie::loader::GgufFile` (`include/ulie/gguf.h`) opens a GGUF v2 or v3 file made by llama.cpp:
header, metadata and tensor index, checked in full before anything is handed out. Files:
`gguf/gguf_cursor.h` (bounds-checked reads), `gguf/gguf_metadata.cpp` (key-value section),
`gguf/gguf_parser.cpp` (tensor index and data section), `gguf/gguf_types.cpp` (ggml block layouts),
`gguf/gguf_file.cpp` (mapping and lookups).

**Header parser in safe Rust (RFC-0004, D41).** `parse_gguf` has two implementations that give the
same tables, error classes and messages: `parse_gguf_cpp` (the files above) and `parse_gguf_rust`
(`gguf/gguf_parser_rust.cpp`, calling the crate `gguf/rust/` through the Rust shim's C ABI,
`src/tokenizer/shim/ulie_gguf.h`). The crate is `#![forbid(unsafe_code)]`, uses the standard
library only, and checks every size with checked arithmetic. The build option `ULIE_GGUF_RUST`
(default OFF) picks the one `GgufFile` uses; the unit tests run every case against both, and
`gguf_diff_fuzz` compares them on fuzzed input. The checks before the default flips to ON are in
issue #151; the C++ parser goes one release later.

| Check (#151) | Result (2026-12-29, CPU-only dev server) |
|---|---|
| Differential fuzzing, both parsers | No difference and no crash in two runs of 3,701 s: 35,568,304 executions with libFuzzer coverage inside the Rust parser (4,726 inputs in the corpus), 39,028,530 as `make fuzz` builds it, with inputs up to 16 KB (4,451 inputs) |
| `cargo fuzz`, the Rust parser alone | 3,701 s, 39,486,310 executions, 2,727 inputs: no panic, no hang, memory within 32 bytes per byte of the file |
| Load time of `GgufFile::open`, median of 25 | Qwen3-0.6B Q4_K_M: 72.7 ms (C++) and 54.6 ms (Rust), CPU time 65.9 and 46.6 ms; Q8_0: 76.5 and 56.1 ms, CPU time 64.5 and 46.8 ms. Files in the page cache, other jobs running |
| Tests with `ULIE_GGUF_RUST=ON` | Linux x86-64: 893 tests outside the golden group, 0 failed, 21 skipped, the same as with OFF. Open: the CI run on every system |

The fuzzers do not reach the 100 MB header cap; unit tests check it in both parsers.

| Rule | Value |
|---|---|
| Versions | 2 and 3; version 1 (32-bit counts) and anything else is `kUnsupported` |
| Caps | header 100 MB, 2^20 tensors, 2^20 keys, key 65535 bytes, string 16 MiB, array 2^24 items, tensor name 63 bytes, rank 1-4. A header over its cap is refused while it is read, at the cap: a value can take 8 times its size in memory, so reading all of it first would let a large file fill the memory |
| Values | 13 GGUF value types; nested arrays and unknown types `kUnsupported`; bool must be 0 or 1; keys printable ASCII and unique |
| Alignment | `general.alignment` must be a u32 power of two up to 1 MiB; default 32 |
| Tensors | known ggml type id (F32, F16, BF16, Q4_0/1, Q5_0/1, Q8_0/1, Q2_K-Q8_K, I8-I64, F64); innermost dim a multiple of the block; size arithmetic checked |
| Data section | every tensor aligned, inside the file, packed in order: only alignment padding between tensors and after the last one |
| Names | looked up in sorted containers, not `std::unordered_map`: libstdc++'s string hash has a fixed seed, so a file can hold 2^20 names with one hash value, and every lookup would walk all of them |
| Shapes | returned row-major (outermost first), the reverse of GGUF's stored order, like safetensors, and without outer dims of 1 (below) |

**Outer dims of 1 (2026-12-30).** In ggml every tensor has four dims, and a GGUF file does not say how many
of them matter. Until December 2026 llama.cpp's own programs left out the outer dims of 1. Since
[pull request 31845](https://github.com/ggml-org/llama.cpp/pull/31845) they write all four, so the
embedding of Qwen3-0.6B is `[1024, 151936, 1, 1]` in file order. The `gguf` Python package writes as many
as its array has. ULIE has one rule for all of them:

- Both parsers leave out outer dims of 1, down to one dim: `[1024, 151936, 1, 1]` and `[1024, 151936]` are
  both `[151936, 1024]`, and no user of a shape needs a special case. Every stored dim is checked first, so
  a 0 (`[64, 0, 1, 1]`) and a fifth dim are still refused.
- A weight whose outer dim really is 1 loses it too. `WeightStore::load_gguf` therefore leaves outer dims of
  1 out of the expected shape as well: `[1, 64]` matches a file with `[64]`, `[64, 1]` or `[64, 1, 1, 1]`.
  llama.cpp's loader does the same: it counts a missing dim as 1. A column `[64, 1]` is not a row `[1, 64]`.

Real files with four dims, `qwen3`, uploaded after 2026-12-20. ULIE refused all four before:

| File | Revision | Checked on the CPU |
|---|---|---|
| `ggufvault/Qwen3-0.6B-GGUF`, Q4_K_M | `778dde9f` | Loads and runs. All shapes equal those of the pinned files with two dims; 3 of the 8 golden prompts give the 16 ids of the BF16 model |
| `mradermacher/merry-christmas-carols-0.6b-GGUF`, Q4_K_M | `026259d8` | Header only: config and every shape |
| `Beer-Gut-Boomer/Qwen3-1.7B-Pascal-sm61-GGUF`, Q4_K_M | `5b026677` | Header only: config and every shape |
| `wjixiang/harrier-oss-v1-0.6b-gguf`, Q8_0 (an embedding model) | `fc8db57e` | Header only: config and every shape |

Tests: all 256 shapes with dims 1, 2, 3 and 5 in every form, in both parsers; `GgufDims` loads one model in
each form, with and without weights of one row. The fuzz targets check the promise on every accepted file.

Opening a file does not mean ULIE can run it: dequantisation (T42, T43) and the model mapping (T44)
decide which types load. Verified on Qwen's Qwen3-0.6B Q8_0 and a Qwen3-0.6B Q4_K_M, both pinned by
revision and SHA-256 in `src/models/manifests/`.

## As built (ST9, 2026-12-24)

`WeightSource::release(info)` ([RFC-0006](../../rfcs/0006-release-read-tensors.md), in review) says that a
tensor was read and is not needed in memory now. `SafetensorsWeights` drops its mapped pages
(`madvise(MADV_DONTNEED)` on the read-only mapping); the bytes stay readable, and the call does
nothing for files read into memory and on Windows. The GPU model uses it while it uploads 16-bit
weights straight from the file ([models](models.md#as-built-st9-2026-12-24)), so neither an FP32 copy
nor the checkpoint itself stays in resident memory. The CPU model still widens to FP32.

## As built: GGUF dequantisation on the CPU (T42)

`ulie::cpu::dequantize(type, bytes, out)` (`src/backends/cpu/quant/gguf_dequant.h`) turns ggml blocks
into float32. T42 types: F32, F16, BF16 and Q8_0 (an f16 scale and 32 int8 values; each value is
`q * d` in float32, which is exact). Sources may be unaligned, as tensors in a mapped GGUF file
are. Other types are `kUnsupported`; wrong sizes are `kInvalidArgument`.

The oracle is the reference dequantiser of the llama.cpp repository (the `gguf` Python package,
pinned in `tools/gguf/`). `make gguf-refs` writes raw blocks and its values into
`tests/golden/gguf-dequant/`: the first and last 64 blocks of real Qwen3-0.6B tensors, plus
synthetic edge blocks. `ulie_gguf_dequant_golden_tests` demands bit equality.

## As built: GGUF K-quants on the CPU (T43)

T43 adds the 256-value super-blocks used by `Q4_K_M` files:

| Type | Bytes | Layout | Value |
|---|---|---|---|
| Q4_K | 144 | f16 `d`, f16 `dmin`, 12 bytes of packed 6-bit scales and mins, 128 bytes of 4-bit q | `d*sc * q - dmin*m` |
| Q5_K | 176 | as Q4_K plus 32 bytes of high bits | same, with a 5-bit q |
| Q6_K | 210 | 128 bytes low 4 bits, 64 bytes high 2 bits, 16 int8 scales, f16 `d` | `d*sc * (q - 32)` |

The multiply and the subtract are separate float32 steps (no fused multiply-add), the same order
as the reference, so results are bit-equal. The golden test covers real Qwen3-0.6B Q4_K and Q6_K
blocks (from the pinned Q4_K_M file) and synthetic blocks; Q5_K has synthetic blocks only, as
neither pinned file has a Q5_K tensor. A second test dequantises every tensor of both pinned
Qwen3-0.6B files (about 596 million weights each) and checks all values are finite; it skips when
the files are not in the Hugging Face cache. Planted mutants (scale bits shifted by 3, a Q5_K mask
stepping by 1, a Q6_K offset of 31) each fail the golden test.

## As built: GGUF models on the CPU (T44, in progress)

`LlamaCpuModel::load_gguf(path, logger, kernels)` runs a llama.cpp GGUF file on the CPU:

| Step | How |
|---|---|
| Config | `gguf_model_config` (`src/models/gguf_model.h`) writes the GGUF metadata as the `config.json` of the same Hugging Face model and parses it with `parse_model_config`, so GGUF models get the same checks and caps. `vocab_size` is the first dim of `token_embd.weight`; no `output.weight` means tied embeddings. |
| Architectures | `qwen3` only. `llama` GGUF files store q and k permuted for llama.cpp's RoPE; they are `kUnsupported` until that is undone and tested. |
| Weights | `WeightStore::load_gguf` finds each tensor of `expected_weights` under its GGUF name (`gguf_tensor_name`, e.g. `blk.3.attn_q.weight`) and dequantises it to FP32 once. Missing, misshapen, unexpected and unsupported-type tensors are all listed before any memory is used. |
| Tokenizer | Not read from the GGUF: the matching Hugging Face `tokenizer.json`. The commands compare the two vocabularies id for id at every start (RFC-0009). |

FP32 weights cost 4 bytes a weight (Qwen3-0.6B: about 2.4 GB); running quantised weights
directly is later work.

The `ulie` commands take such a file in `--model` since RFC-0009: [models](models.md#as-built-rfc-0009-gguf-files-in-the-ulie-commands-2026-12-30).

Tests: 9 unit tests on a tiny GGUF built in memory (config, names, tied and untied head, Q8_0
weights, each refusal). On the real Qwen3-0.6B Q8_0 and Q4_K_M files: config equal to the
safetensors config, vocabulary equal to `tokenizer.json`, every checked tensor nearer its own
Hugging Face tensor than a same-shaped neighbour (a swapped gate/up or q/k norm mapping fails), and
greedy ids on the 8 golden prompts. Measured on the laptop against the BF16 Hugging Face ids:
Q8_0 gives exactly the same 16 ids on 5 of 8 prompts, and the 3 others diverge where the BF16 top-2
gap is 0.02-0.13 (median gap 1.3); Q4_K_M gives 2 of 8. The done-check compares with llama.cpp's
ids on the same file, `tests/golden/<manifest>/llama_cpp_greedy.json`
(`{"prompts": [{"id", "generated_ids"}]}`, input ids from the qwen3-0.6b golden manifest, the
golden's number of steps, EOS ignored). That file is not locked yet
(#42), so the test skips the comparison.

## Not in v0.1.0

GGUF reader, threaded or O_DIRECT reads, on-GPU slicing for tensor parallelism, INT4 layouts.

## Decisions

[ADR-0010](../../adr/0010-model-formats-safetensors-then-gguf.md),
[ADR-0020](../../adr/0020-security-model.md), ADR-0025.
