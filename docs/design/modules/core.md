# Module: core

**Owner:** Santhosh · **Status:** planned · **Last updated:** 2026-11-30 · **Applies to:** v0.1.0 (December 2026)

Folder: `src/core/`, public headers in `include/ulie/`. Part of [architecture v2](../README.md).

## Purpose

The small shared base every other module uses: number types, a tensor view, errors, logging,
and the command line and config.

## Responsibilities

| Area | What it provides |
|---|---|
| dtypes | `DType` enum (F32, F16, BF16, I32, I8, later FP8/INT4), sizes, FP16/BF16 conversions on the host |
| Tensor view | `TensorView`: pointer, dtype, shape, strides, device id. A view, never an owner |
| Errors | `Status` and `Result<T>` with an error code and message. No exceptions across module or C ABI borders |
| Logging | JSON lines (one object per line), levels, a request id field. No prompt text by default |
| CLI | `ulie serve`, `generate`, `doctor`, `selftest`, `bench` sub-commands (CLI11) |
| Config | one key table; precedence flags > environment (`ULIE_*`) > defaults; unknown keys are errors |
| Small utilities | checked integer arithmetic, aligned allocation, monotonic clock, thread-owner assert |

## Interface sketch

```cpp
enum class DType : uint8_t { F32, F16, BF16, I32, I8 };
size_t dtype_size(DType);

struct TensorView {
  void* data; DType dtype; int device;      // device -1 = host
  SmallVec<int64_t, 4> shape, strides;
  int64_t numel() const;
};

class Status { public: bool ok() const; ErrorCode code() const; std::string_view message() const; };
template <class T> class Result;            // holds T or Status

struct Config { /* typed fields from the key table */ };
Result<Config> load_config(int argc, char** argv, const Env&);
```

## Depends on

Nothing inside ULIE. Third party: CLI11, nlohmann::json, spdlog (pinned via FetchContent,
[third_party policy](../../../third_party/README.md)).

## Used by

Every module.

## Build days

| Day | Date | Work |
|---|---|---|
| 1 | 2026-11-30 | CMake presets and CI (task T01); dtypes, `Status`/`Result`, tensor view |
| 2 | 2026-12-01 | JSON logs, CLI skeleton, config key table |

## Tests

- FP16/BF16 conversions: every 16-bit pattern round-trips against a reference table.
- `Result<T>` and checked arithmetic: overflow cases return errors.
- Config: precedence order, unknown key rejected, `ULIE_*` env parsed.
- Logs: each line parses as JSON.

## Not in v0.1.0

YAML config file (ADR-0013 keeps it for later), FP8/INT4 dtypes, a stable C ABI version promise.

## Decisions

D9, D31, [ADR-0003](../../adr/0003-language-cpp-core-and-server.md),
[ADR-0013](../../adr/0013-configuration-flags-env-yaml.md),
[ADR-0018](../../adr/0018-build-and-dependencies.md).
