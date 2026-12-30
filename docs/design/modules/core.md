# Module: core

**Owner:** Santhosh · **Status:** in progress (T03 types and T04 logger, config, CLI built) · **Last updated:** 2026-12-01 · **Applies to:** v0.1.0 (December 2026)

Folder: `src/core/`, public headers in `include/ulie/`. Part of [architecture v2](../README.md).

## Purpose

The small shared base every other module uses: number types, a tensor view, errors, logging,
and the command line and config.

## Responsibilities

| Area | What it provides |
|---|---|
| dtypes | `DType` enum (F32, F16, BF16, I32, I8, I4 for packed weights only, later FP8), sizes, FP16/BF16 conversions on the host |
| Tensor view | `TensorView`: pointer, dtype, shape, strides, device id. A view, never an owner |
| Errors | `Status` and `Result<T>` with an error code and message. No exceptions across module or C ABI borders |
| Logging | JSON lines (one object per line), levels, a request id field. No prompt text by default |
| CLI | `ulie serve`, `generate`, `doctor`, `selftest`, `bench` sub-commands (CLI11) |
| Config | one key table; precedence flags > environment (`ULIE_*`) > TOML file > defaults; unknown keys are errors |
| Small utilities | checked integer arithmetic, aligned allocation, monotonic clock, thread-owner assert |

## Interface sketch

```cpp
enum class DType : uint8_t { F32, F16, BF16, I32, I8, I4 };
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

## As built (T04, branch feat/T04-logger-cli-config)

| Part | Files | Notes |
|---|---|---|
| Logger | `include/ulie/log.h`, `src/core/{log_level,log_line,logger}.cpp`, `src/core/log_line.h` | `Logger` writes JSON Lines (nlohmann `ordered_json`): `ts` (RFC 3339 UTC, ms), `level`, `module`, `msg`, then extra `LogField`s (string, int64, double, bool) such as `request_id`. Text format for people. Level check is an atomic load; format + sink write run under one mutex. Sink injectable (default stderr). Keys in `secret_keys` (default `api_key`, `authorization`, `token`, ...; any case) are written as `<redacted>`. Invalid UTF-8 is replaced, never thrown on. `global_logger()` for the program |
| ULIE_CHECK | `include/ulie/check.h`, `src/core/check.cpp` | Logs one error line (`cond`, `file`, `line`) through `global_logger()` and aborts, in every build |
| Environment | `include/ulie/env.h`, `src/core/env.cpp` | `EnvVars` (name/value pairs) and `process_env()`; config code never calls `getenv`, so tests inject their own |
| Key table | `include/ulie/config_keys.h`, `src/core/config_keys.cpp` | One `ConfigKeySpec` row per key: name, env name, type (string, path, int with range, enum), default, help, secret flag, `apply` and `render` functions. Drives flags, env vars, file keys, `--help` and `--print-config`. Nearest-key hints by edit distance |
| Config | `include/ulie/config.h`, `src/core/config.cpp`, `src/core/config_file.{h,cpp}` | `load_config(ConfigInputs)` → `Result<Config>`; default < TOML file (`--config` or `ULIE_CONFIG`, read by `CLI::ConfigTOML`) < `ULIE_*` env < flags. Every layer is validated (a bad value fails even if overridden). Source tracked per key; `config_to_json()` for `--print-config` |
| CLI | `apps/ulie/{main,cli,commands}.cpp` | CLI11 app: `-V/--version`, `--help`, `--config`, `--print-config`, one option per key, sub-commands `serve`, `generate`, `doctor`, `selftest`, `bench` as placeholders (exit 3). CLI11 exceptions are caught at the parse boundary. Exit codes 0 ok, 1 runtime, 2 usage, 3 not implemented |
| Tests | `tests/unit/core/{config,log}_test.cpp`, smoke tests in `tests/CMakeLists.txt` + `tests/smoke/run_ulie.cmake` | Precedence for every key, unknown keys per source, type errors, TOML shapes; every log line parses as JSON, 8-thread logging; the program's `--help`, `--print-config` (stdout parsed with CMake `string(JSON)`), exit codes |

Deviations from the sketch above:

- `load_config` takes `ConfigInputs` (config file path, `EnvVars`, flags already split by CLI11)
  instead of `argc/argv`, so the CLI library stays in `apps/ulie/` and tests need no argv.
- The file format is TOML, not YAML (ADR-0013 amendment, 2026-12-01).
- spdlog is not used: one small JSON Lines logger on nlohmann/json was enough.
- `Result<T>::value()` still prints with raw stdio and aborts (status.cpp), not through the
  logger, so the error types keep no dependency on logging.

## Depends on

Nothing inside ULIE. Third party: CLI11 (TOML reader), nlohmann::json (pinned via FetchContent,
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

YAML config file (ADR-0013 keeps it for later; TOML works now), an FP8 dtype, a stable C ABI version promise.

## Decisions

D9, D31, [ADR-0003](../../adr/0003-language-cpp-core-and-server.md),
[ADR-0013](../../adr/0013-configuration-flags-env-yaml.md),
[ADR-0018](../../adr/0018-build-and-dependencies.md).
