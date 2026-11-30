# Module: loader

**Owner:** Santhosh · **Status:** planned · **Last updated:** 2026-11-30 · **Applies to:** v0.1.0 (December 2026)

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

## Not in v0.1.0

GGUF reader, threaded or O_DIRECT reads, on-GPU slicing for tensor parallelism, INT4 layouts.

## Decisions

[ADR-0010](../../adr/0010-model-formats-safetensors-then-gguf.md),
[ADR-0020](../../adr/0020-security-model.md), ADR-0025.
