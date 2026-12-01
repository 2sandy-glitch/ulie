# Module: ops registry

**Owner:** Santhosh · **Status:** in progress (T10 first part) · **Last updated:** 2026-12-01 · **Applies to:** v0.1.0 (December 2026)

Folder: `src/ops/`. Part of [architecture v2](../README.md), section 4.3.

## Purpose

For every maths op, pick the best implementation the device supports, once at model load, and
fall back step by step when a faster one does not fit. This is how ULIE stays general (D23).

## Responsibilities

| Area | What it does |
|---|---|
| Op descriptors | `OpKind` plus an `OpDesc` (dtype, shapes, head dim, block size) |
| Registration | Each backend and kernel file adds `OpImpl` entries at start-up |
| Selection | Walk entries for this device kind by rank; first whose `supports(caps, desc)` is true wins |
| Logging | One line per skipped entry: op, wanted, chosen, reason. A `/metrics` counter per fallback |
| Report | `report()` lists the chosen impl per op for `ulie doctor` |
| Override | `ULIE_FORCE_IMPL=op:name` for tests and A/B runs |

## Fallback chain

| Rank | Kind | Example |
|---|---|---|
| 1 | Fast path | cuBLAS / hipBLAS GEMM; FlashInfer later |
| 2 | Own tuned | tensor-core or wide-SIMD variant |
| 3 | Own generic | plain kernel, runs on every target of the backend |
| ref | CPU twin | scalar reference; used by tests; the floor on CPU |

A supported dtype never fails for lack of a fast kernel: rank 3 exists for every GPU op in
v0.1.0. Selection fails only when no entry exists for the op on that device kind at all, which
is a bug caught by a CI test that checks every op on every backend.

## Interface sketch

```cpp
enum class OpKind { Embedding, RmsNorm, Rope, SiluMul, Add, Gemm,
                    KvWrite, PagedDecodeAttn, PagedPrefillAttn, Sample };

struct OpImpl {
  OpKind op; DeviceKind device; std::string_view name; int rank;
  bool (*supports)(const DeviceCaps&, const OpDesc&);
  void (*launch)(const OpArgs&, Stream&);
};

class OpsRegistry {
 public:
  void add(const OpImpl&);
  Result<const OpImpl*> select(OpKind, const DeviceCaps&, const OpDesc&) const;
  std::vector<Selection> report() const;
};
```

The hot path calls the stored `launch` pointer. It never re-checks caps.

## As built (T10 first part, branch feat/T10-cpu-kernels)

T10 builds the selection walk and its logging; the `OpsRegistry` class with `DeviceCaps`,
`OpDesc` and per-dtype entries comes with T19.

| Part | Files (`src/ops/`) | Notes |
|---|---|---|
| Op names | `op_kind.{h,cpp}` | `OpKind`: `kEmbedding`, `kRmsNorm`, `kRope`, `kSiluMul`, `kAdd`, `kSoftmax`, `kGemm`, `kDot`, `kAxpy`, `kArgmax`; `kAllOpKinds`; `op_kind_name()` |
| SIMD levels | `simd_level.{h,cpp}` | `SimdLevel` (`kScalar`, `kAvx2`, `kAvx512`, `kNeon`), names, `parse_simd_request()` (`""`/`auto` = none), `SimdSet` (scalar always in it) |
| Walk | `impl_select.{h,cpp}` | `select_impl(op, chain, ctx)`: chain best first, last entry must need only scalar (`ULIE_CHECK`). Skips entries the CPU cannot run; with a forced level, also skips other wide levels, so the op runs that level or its scalar twin. A forced level the CPU lacks is ignored (`fell_back`) |
| Logging | same | Debug line per skipped entry (`kernel skipped`: op, variant, reason); one line per choice (`kernel selected`: op, variant, wanted, reason, cpu_features) at info, or warn after a fallback |
| Tests | `tests/unit/ops/` | Fake CPUs: best variant wins, skip reasons, forced levels, unsupported forced level warns, library entry stays first, missing scalar floor aborts |

Example line (laptop, AVX2 CPU, `ULIE_CPU_SIMD=avx512`):

```json
{"ts":"...","level":"warn","module":"ops","msg":"kernel selected","op":"rms_norm","variant":"avx2","wanted":"avx512","reason":"requested avx512 is not supported by this CPU; fell back to the best supported variant","cpu_features":"avx,avx2,fma,f16c"}
```

## Depends on

[core](core.md), the `DeviceCaps` type from the device layer. No vendor headers.
Used by [models](models.md), [kernels](kernels.md), [backend-cpu](backend-cpu.md),
[backend-cuda-hip](backend-cuda-hip.md).

## Build days

| Day | Date | Work |
|---|---|---|
| 2-3 | 2026-12-01 to 2026-12-02 | Registry, selection, logging, CPU entries |
| 10-14 | 2026-12-09 to 2026-12-13 | GPU entries added with the CUDA/HIP backend |

## Tests

- Fake devices with limited caps (no BF16, warp 64, small shared memory): the expected entry wins
  and each skip is logged.
- Every `OpKind` has an entry for every built backend (CI check).
- `ULIE_FORCE_IMPL` forces an entry; forcing an unsupported one is an error.

## Decisions

D10, D23, [ADR-0004](../../adr/0004-kernel-strategy-split-hybrid.md),
[ADR-0005](../../adr/0005-backend-abstraction.md), [ADR-0023](../../adr/0023-generality-first.md).
