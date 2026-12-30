# Testing

**Owner:** Santhosh · **Status:** accepted · **Last updated:** 2026-12-01 · **Applies to:** v0.1.0 (December 2026)

Most of ULIE's code is written by AI coding agents. Tests are how a human keeps control: they are
written first, they are locked, and the code must pass them unchanged (D27). This page replaces the
test strategy parts of [ADR-0021](../adr/0021-testing-and-benchmarking-approach.md) where they differ.

## 1. Test oracles (D27)

| Rule | What it means |
|---|---|
| Tests before code | A change adds or updates tests in a separate commit before the commit that makes them pass |
| Locked goldens | Files in `tests/golden/` (reference outputs, tolerance tables) change only with Santhosh's approval. CODEOWNERS, the pre-commit hook and the CI guards job enforce it (section 6) |
| CPU FP32 is exact | Greedy tokens on CPU FP32 match Hugging Face `transformers` exactly on the fixed prompt set, plus per-layer activation differences within the locked tolerance |
| GPU greedy is 100% except near-ties | GPU greedy tokens match at every step, except steps recorded as near-ties (top-2 logit gap below the locked threshold) in the golden file |
| Invariance | Output does not change with batch size, request order, chunk size, prefix-cache on/off, block placement (exact on CPU FP32; within GPU rules above) |
| Mutation self-test | The test suite must catch deliberately broken kernels (`ulie selftest --mutants`). A suite that passes a mutant is a bug |
| Never cut | Under schedule pressure, features are cut. Correctness tests are never cut or weakened |

## 2. Levels

| Level | Folder | Example | Speed |
|---|---|---|---|
| Unit | `tests/unit/` | block pool alloc/free, config parsing, hash stability | Seconds |
| Kernel | `tests/kernels/` | RMSNorm GPU vs CPU twin over a shape grid, with NaN poison and canary bytes around buffers | Seconds to minutes |
| Golden | `tests/golden/` | Qwen3-0.6B greedy tokens and per-layer diffs vs HF | Minutes |
| Integration | `tests/integration/` | Scheduler with a fake model replays the S3 spike traces step by step; HTTP + SSE round trips | Minutes |
| Fuzz | `tests/fuzz/` | safetensors header, KV operations, model config, JSON requests, chat templates (T32), GGUF files (T41) | 60 s per target in CI (`fuzz` job), longer on demand: `make fuzz FUZZ_SECONDS=600`; the safe-Rust GGUF parser alone, on demand only: `make fuzz-rust` |

### Kernel test rules

- Every GPU kernel has a CPU twin (reference implementation) in plain C++.
- Compare with a per-op error limit (normalised mean square error) plus a NaN/Inf check.
- Fill output buffers with NaN before the run; put canary bytes around them and check after.
- Shuffle physical KV block order in paged kernels.
- Run each fallback implementation through the same grid, not only the fast one.

### Golden files

- Made by `tools/golden/make_goldens.py` with Hugging Face `transformers` (Python, development
  only; details in [tools/golden/README.md](../../tools/golden/README.md)).
- Models (T06): Qwen3-0.6B, plus tiny random-weight Qwen3, Qwen2.5 and Llama 3.2 checkpoints, each
  pinned to a Hugging Face commit sha in `tools/golden/models.json`.
- Prompts: `tools/golden/corpus.json` (ASCII, chat template, CJK, Tamil, emoji, whitespace, code,
  a long paragraph).
- Settings: CPU, FP32, eager attention, 1 thread, deterministic algorithms, greedy argmax with the
  KV cache, EOS ignored. Two runs give byte-identical files.
- Each model folder `tests/golden/<model>/` has one safetensors file per prompt (token ids, greedy
  ids, top-20 logits per step, full logits for the first 2 steps on some prompts, per-layer
  activations) and `manifest.json`: repo and revision, dtype, prompts, chat template text,
  tokens, near-tie steps, tool versions, date, sha256 of every file.
- `tests/golden/tolerances.json` holds the CPU FP32 tolerance table.
- Regenerating goldens is a separate PR, reviewed by Santhosh.

How goldens are made, reviewed and locked:

| Step | Who | Command |
|---|---|---|
| 1. Make | Anyone (agent or contributor) | `make goldens` (creates `tools/golden/.venv` with uv, downloads the pinned models into the Hugging Face cache, writes `tests/golden/`, runs the hash check) |
| 2. Check | Anyone | `make goldens-check`; run `make goldens` twice and confirm the files do not change |
| 3. Review | Santhosh | Read each `manifest.json`: revisions, chat template text, generated text, near-ties; look at sizes |
| 4. Lock | Santhosh only | `git add tests/golden && ULIE_GOLDEN_OK=1 git commit ...` (the pre-commit hook blocks it without the variable; CI needs the `golden-approved` label) |

Agents leave generated golden files uncommitted for step 3. They never commit them.

## 3. Where tests run

| Runs | CI (every push and PR) | Santhosh's machines |
|---|---|---|
| Unit, integration | Linux, Windows, macOS; x64 and arm64 | On demand |
| Fuzz (60 s per target, `scripts/run_fuzzers.sh`) | Linux x64, Clang | `make fuzz` |
| Invariance suite (`make invariance`) | Linux, with the unit tests | `make invariance` |
| CPU golden tests | Linux x64 at least; others when time allows | Yes |
| Sanitizer builds (ASan/UBSan, TSan) | Linux | On demand |
| CUDA and HIP compile + register/spill report | Yes, compile only (no GPU) | n/a |
| GPU kernel tests and GPU golden tests | No (no GPU runners) | Yes: `ulie selftest` on each GPU |
| Benchmarks | No | Yes: `ulie bench` |

GPU checks during development run on a low-cost cloud T4. The full matrix runs on Santhosh's own
hardware in the testing window ([test plan](../testing/test-plan-dec-20-24.md)).

## 4. Running tests (planned)

```sh
ctest --preset cpu                    # all CPU tests
ctest --preset cpu -L golden          # one label
ulie selftest --suite full            # on a GPU machine
ulie selftest --mutants               # mutation self-test
```

Fuzz targets are libFuzzer executables, not ctest entries: `scripts/run_fuzzers.sh` runs each one
from a copy of its seed corpus with its dictionary (`tests/fuzz/<name>.dict`) and value profiling.
Without the dictionary and value profiling, a planted off-by-one in the token-id check was not
found in 120 s; with them it was found in under a minute (T32). The invariance suite is a named
set of tests (`INVARIANCE_LIST` in the Makefile), not a label, because the tests live inside the
engine and forward test binaries.

Labels: `unit`, `kernel`, `golden`, `integration`, `fuzz`, `slow`; also `smoke` (runs the `ulie`
program), `third_party` (pinned libraries build with ULIE's flags) and `guards` (the guard scripts,
section 6).

Unit tests use GoogleTest (pinned in T02). Each test binary is registered with
`gtest_discover_tests(... DISCOVERY_MODE PRE_TEST)`, so every `TEST()` is its own `ctest` entry
and test binaries are never run at build time (safe for cross and sanitizer builds).

## 5. When a test fails

1. Do not edit the test or the golden to make it pass.
2. Find whether the code or the test is wrong. If the golden is wrong, open a PR that changes only
   the golden, with the reason, for Santhosh to approve.
3. A wrong-output bug gets a failing test first, then the fix.

## 6. Guard checks (T05)

Three guards keep the rules above from depending on memory. Each fails loudly; none is skipped to
get green.

| Guard | Rule | Script or setting | Where it runs |
|---|---|---|---|
| Sanitizers | No memory error, leak, undefined behaviour or data race | `cpu-asan` (ASan + UBSan) and `cpu-tsan` presets; `-fno-sanitize-recover=all`; `ASAN_OPTIONS`, `UBSAN_OPTIONS`, `TSAN_OPTIONS` with `halt_on_error=1` (UBSan also `print_stacktrace=1`) | `make asan`, `make tsan`; CI `sanitizers` job |
| Vendor isolation (D31) | No `#include` of CUDA, HIP or vendor library headers (`cuda*`, `cublas*`, `curand*`, `nvtx*`, `nccl*`, `hip/*`, `hipblas*`, `rocblas*`, `rccl*`, `roctx*`, ...) outside `src/backends/`; `spikes/` and `third_party/` are left out | `scripts/check_vendor_isolation.sh` (all files, `--staged`, or `--root DIR`) | Pre-commit hook, `make guards`, CI `guards` job |
| Golden lock (D27) | No change under `tests/golden/` (README included) without Santhosh's approval | `scripts/check_golden_lock.sh` (`[BASE]`, `--staged`, or `--files P...`); approval is `GOLDEN_APPROVED=1` | Pre-commit hook (`ULIE_GOLDEN_OK=1`), `make guards`, CI `guards` job (`golden-approved` label), CODEOWNERS |

The scripts are bash (Linux, macOS, Git Bash on Windows) and need only git, grep and sed: no Python
at check time. Each prints what it checked and exits 0 (clean), 1 (rule broken) or 2 (usage or
environment error).

`ctest -L guards` runs seven cases from `tests/guards/guard_case.sh`: a planted `cuda_runtime.h` or
`hip/hip_runtime.h` include outside `src/backends/` fails, the same includes inside
`src/backends/`, `spikes/` or `third_party/` pass, and the golden lock fails without approval and
passes with it or with no golden change. Each case works in its own temporary folder, never in the
repo. Without bash (Windows) the cases are reported as skipped, not passed.


## 7. Mutation self-test and failure paths (T33)

A test suite is only useful if it fails on real bugs. `ulie_mutation_self_tests`
(`tests/integration/models/mutation_self_test.cpp`) plants one bug in each of five ops and runs the
golden check (exact greedy ids, golden top-20 logits, every prefill layer, within
`tests/golden/tolerances.json`). The correct kernels must pass; every mutant must fail. The model
reads its kernel table through a pointer, so one loaded model runs all six tables.

| Op | Planted bug | First tensor that fails (laptop, all four golden models) |
|---|---|---|
| `rms_norm` | Mean of squares over n - 1 instead of n | `hidden.layers.00` |
| `rope` | Neighbour pairs rotated (GPT-J layout) instead of the half split | `hidden.layers.00` |
| `silu_mul` | Gate and up swapped | `hidden.layers.00` |
| `softmax` | Last visible key dropped (causal row one too short) | `hidden.layers.00` |
| `gemm` | Last term of the inner dimension dropped | `hidden.layers.00` |

A first rope mutant, "every position + 1", was not caught, and that is correct: attention sees
only the distance between query and key positions, so shifting all of them changes nothing. Such
an equivalent mutant is not a bug, so it was replaced. Like the golden tests, this test needs the
golden files and the pinned weights (label `golden`); a model without weights is skipped.

Out of memory gives a typed `kResourceExhausted` error, never a crash:

| Where | What the caller gets | Test |
|---|---|---|
| Model load (FP32 weights) | `model load: out of memory: the FP32 weights of DIR need about N bytes` | `OutOfMemory.ModelLoadIsResourceExhausted` |
| Paged KV cache | `paged KV: out of memory for N bytes; use fewer KV blocks` | `OutOfMemory.PagedKvCacheIsResourceExhausted` |
| Engine step | That step's requests finish with `kError` / `kResourceExhausted`; the engine keeps serving | `TinyEngine.OutOfMemoryInAStepFailsItsRequestsAndTheEngineGoesOn` |
| Serial engine (`ulie serve` T17 path) | The request fails with `kResourceExhausted` instead of `kInternal` | - |

The first two tests lower `RLIMIT_AS` in a forked child just above what it already uses, and
check that the same call with enough room succeeds. They run on Linux without ASan or TSan (both
reserve terabytes of address space) and skip elsewhere. The engine test makes `gemm` throw
`std::bad_alloc`, so it runs on every build. Client disconnect cancels the request; T17 tests
that (`http_api_test.cpp`, `StreamClientDisconnectCancelsTheRequest` and
`PlainClientDisconnectCancelsTheRequest`).
