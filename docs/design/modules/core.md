# Module: core

**Owner:** Santhosh · **Status:** in progress (dtypes, Status/Result, TensorView built in T03) · **Last updated:** 2026-12-01 · **Applies to:** v0.1.0 (December 2026)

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

## As built (T03, branch feat/T03-core-types)

| Part | Files | Notes |
|---|---|---|
| Errors | `include/ulie/status.h`, `src/core/status.cpp` | `ErrorCode` (12 values, stable numbers), `Status` with named constructors (`Status::invalid_argument(msg)` ...), `error_code_name()`, `Result<T>` (holds `T` or a non-OK `Status`, move-only `T` works), `ULIE_RETURN_IF_ERROR`, `ULIE_ASSIGN_OR_RETURN` |
| dtypes | `include/ulie/dtype.h`, `src/core/dtype.cpp` | `DType` F32, F16, BF16, I32, I8; `dtype_size`, `is_valid_dtype`, `dtype_name`, `parse_dtype`; constexpr FP16/BF16 <-> F32 by bit manipulation (round to nearest even, no `_Float16` or F16C needed) |
| Tensor view | `include/ulie/tensor_view.h`, `src/core/tensor_view.cpp` | `make_contiguous`, `make_strided`, `numel`, `nbytes`, `is_contiguous`, `slice`, `select`, `transpose`, `reshape` |
| Checked maths | `src/core/checked_math.h` (module-private) | `checked_add` / `checked_mul` for any integer type; GCC/Clang builtins, portable code elsewhere (MSVC) |
| Tests | `tests/unit/core/{status,dtype,tensor_view,checked_math}_test.cpp` | All 65536 FP16 and BF16 bit patterns round-trip |

Deviations from the sketch above:

- Enum values use the repo naming rule (`.clang-tidy`: `k` prefix): `DType::kF32`, `ErrorCode::kOk`.
- `TensorView` is a class, not a struct: shape and strides are fixed arrays of `kMaxRank` = 8
  (not `SmallVec<int64_t, 4>`), so a view never allocates. Strides are in elements and >= 0.
- Size checks run once, in the factories: numel, byte size and the largest offset must fit in
  `int64_t`, or the factory returns `kOutOfRange`. Every view keeps that invariant, so `numel()`
  and `nbytes()` return plain numbers instead of a `Result`.
- `Result<T>::value()` on an error aborts with the message in every build type (not only a
  debug `assert`), following the `ULIE_CHECK` rule for programmer errors.
- No exceptions: these types never throw (only `std::bad_alloc` from a message string is
  possible). The C ABI planned after v0.1.0 maps `ErrorCode` to an integer and catches
  everything at its border.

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
