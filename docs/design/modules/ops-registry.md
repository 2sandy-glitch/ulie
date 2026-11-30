# Module: ops registry

**Owner:** Santhosh · **Status:** planned · **Last updated:** 2026-11-30 · **Applies to:** v0.1.0 (December 2026)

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
