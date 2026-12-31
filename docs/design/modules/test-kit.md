# Module: test kit

**Owner:** Santhosh · **Status:** in progress (T28, T29 built) · **Last updated:** 2026-12-30 · **Applies to:** v0.1.0 (December 2026)

Folder: `src/testkit/`. Part of [architecture v2](../README.md). Full spec and results JSON
schema: [developer-guide/test-kit.md](../../developer-guide/test-kit.md).

## Purpose

Let Santhosh prove ULIE works on any machine he has, with one binary and no Python: detect the
hardware, check correctness, measure speed against that machine's own limits, and write one
results file per machine for the [compatibility matrix](../../testing/compatibility-matrix.md)
(D33, ADR-0024).

## Commands

| Command | What it does | Needs a model |
|---|---|---|
| `ulie doctor` | Prints detected caps per device, driver and runtime versions, compiled targets, and the chosen implementation per op (with fallbacks) | No |
| `ulie selftest` | Runs every kernel against its CPU twin on a shape grid, the KV and scheduler invariants, and a tiny built-in golden model; `--mutants` also checks that broken kernels fail | No (tiny model built in) |
| `ulie selftest --golden DIR` | Adds the golden test for a real model when reference outputs are present; `--model PATH` names its folder or GGUF file | Yes |
| `ulie bench` | Measures memory bandwidth and GEMM peak (the roofline), each kernel as % of it, and end-to-end tokens per second at 1, 8 and 32 users | Optional |

Each command writes one results JSON to the path given by `--output`, tagged with the machine
label from `--label` (no host name by default).

## Results JSON (outline)

```json
{
  "schema_version": 1,
  "machine_label": "example-machine",
  "ulie": { "version": "0.1.0", "git_commit": "...", "build": { "backends": ["cuda"] } },
  "os": { "name": "..." }, "cpu": { "simd_chosen": "avx2" },
  "devices": [ { "id": "cuda:0", "arch": "sm_75", "verdict": "usable",
                 "kernels": [ { "op": "rms_norm", "chosen": "generic", "fallbacks": [] } ] } ],
  "selftest": { "suite": "quick", "passed": 0, "failed": 0, "skipped": 0, "checks": [] },
  "bench": { "device_limits": { "measured_bandwidth_gbps": null, "measured_tflops": null } }
}
```

Numbers are measured on the machine; nothing is filled from spec sheets.

## Interface sketch

```cpp
int run_doctor(const DoctorOptions&, ResultsWriter&);
int run_selftest(const SelftestOptions&, ResultsWriter&);   // non-zero exit on any failure
int run_bench(const BenchOptions&, ResultsWriter&);
```

## Depends on

[core](core.md), [ops-registry](ops-registry.md), both backends, [kernels](kernels.md),
[kv-cache](kv-cache.md), [scheduler](scheduler.md), [observability](observability.md).

## Build days

| Day | Date | Work |
|---|---|---|
| 13 | 2026-12-12 | `doctor` and the results JSON writer |
| 14 | 2026-12-13 | `selftest` with the kernel grid and built-in tiny model |
| 15 | 2026-12-14 | `bench`: roofline probes, kernel %, end-to-end runs |

## Tests

- Results JSON validates against the schema in CI on Linux, Windows and macOS.
- `selftest --mutants` fails on every planted mutant.
- `doctor` runs on a machine with no GPU and says so.

## Use in testing week

From 2026-12-20 to 2026-12-24 Santhosh runs the kit on each of his machines; each results file
fills one row of the matrix ([test plan](../../testing/test-plan-dec-20-24.md)).

## As built: T28 (2026-12-11)

`src/testkit/` (library `ulie::testkit`) and the `ulie doctor --output` and `ulie selftest`
commands.

| Part | File | What it does |
|---|---|---|
| Results file | `results.{h,cpp}`, `results.schema.json` | New file or merge into an existing one (other sections are kept; a file that is not a results file is refused); atomic write (temp file, then rename) |
| Schema check | `schema_check.{h,cpp}` | A small JSON Schema subset checker, so tests validate the written file without Python |
| Machine facts | `machine_info.{h,cpp}` | ULIE version, git commit, build type, GPU targets, OS, CPU and RAM |
| Kernel checks | `checks.{h,cpp}`, `cpu_checks.{h,cpp}`, `gpu_checks.{h,cpp}` | Every kernel the device would pick against its reference on a shape grid (small for `quick`, full for `full`); GPU checks only in GPU builds |
| Golden checks | `golden_check.{h,cpp}` | Greedy ids of the golden prompts on each device, judged by `tests/golden/tolerances.json` (exact on the CPU, exact except at near-ties on a GPU); `max_error` is the logit error at the golden top-k ids, for information |
| Runner | `selftest.{h,cpp}` | Runs all checks on every device and builds the `selftest` section |

Not built yet: `--mutants` (the file writes `"mutants": null`), attention in the kernel checks
(attention is covered through the golden prompts; issue #47), and `bench` (T29). A CPU op whose
only kernel is the scalar reference reports `skipped`.

Checked on the RTX A4000 (sm_86, CUDA 13.5): see the T28 commit messages and
`docs/plan/status.md`. HIP builds of the test kit have not been compiled yet.

## As built: T29 (2026-12-11)

`ulie bench` (`src/testkit/bench.{h,cpp}`, GPU parts in `bench_gpu.{h,cpp}`, byte and FLOP counts
in `roofline.{h,cpp}`) runs on one device: device limits, `kernel.add`, `kernel.silu_mul`,
`kernel.rms_norm`, then `decode-b1`, `prefill-512` and `serve-8` through the engine, each behind a
correctness gate (golden prompts for the model, twin checks for a kernel). The GPU backend gained
`copy_device` (a vendor device-to-device copy) for the bandwidth probe. Details:
[developer-guide/test-kit.md](../../developer-guide/test-kit.md#3-ulie-bench).

First run on the RTX A4000 (sm_86, CUDA 13.5, FP32 weights, medians of 5 runs; device limits
311 GB/s and 10.1 TFLOP/s measured):

| Scenario | Qwen3-0.6B | Qwen2.5-3B-Instruct |
|---|---|---|
| decode-b1 | 80.5 tokens/s, 62.8% of roofline | 22.9 tokens/s, 91.3% |
| prefill-512 | 3,774 tokens/s, 35.1% | 954 tokens/s, 55.0% |
| serve-8 | 430 tokens/s; ITL p50 17.0 ms, p99 24.1 ms | 119 tokens/s; ITL p50 58.8 ms, p99 66.4 ms |
| kernels add / silu_mul / rms_norm | 100% / 100% / 70% | 99% / 99% / 68% |

Qwen2.5-3B is gated by its one-time reference outputs (not a locked golden). About 2 GB of GPU
memory was held outside ULIE during the runs (`other_load: true`). Not built yet: `serve-32`,
`prefill-4096`, `prefix-hit`, GPU clock, temperature and power capture.

## As built (ST8, branch feat/ST8-bf16-weights)

`ulie bench` reads `gpu-weight-dtype` (#59), resolves it per device and passes it to the GPU
model. The results JSON records the weight type in `dtype` (was always `f32`), and the decode
roofline uses the real bytes per weight, so a 16-bit run is judged against its own limit. The
prefill roofline is still measured with an FP32 GEMM, so a BF16 prefill shows over 100% (136% and
155% in the first run); that percentage is not meaningful for 16-bit runs until the bench measures
a 16-bit limit. First FP32 vs BF16 run:
[results](../../../results/models/2026-12-22-pc-1-bf16-weights/README.md).

## As built (T47, branch feat/T47-int4-direct)

T47 added the scenario `kernel.gemm_q4` and the JSON field `weight_bytes_per_param`. The decode roofline now
counts the 16-bit embedding and LM head apart from the projections, which also corrects the percentage of
INT8 runs. Fields: [test kit guide](../../developer-guide/test-kit.md).

## As built (T48, branch feat/T48-int4-prefill)

`kernel.gemm_q4` also times `q4_tensor_core` and `q4_widen_bf16` where the GPU can use them. `crossing_rows` then
compares `q4_tensor_core` with `q4_direct`, and `widen_bf16_crossing_rows` compares the two new ones. `ulie selftest`
checks both; other GPUs report them as `skipped`, with the reason.

## As built: T50, the tool (branch feat/T50-quality-report)

`ulie-quality` in [tools/quality/](../../../tools/quality/README.md) compares a model with quantised
weights to its original: KL divergence of the full next-token distributions (mean, median, p99, max),
top-1 agreement with the near-ties counted apart, and both perplexities, on WikiText-2. It is a
development tool on top of `ulie::testkit` and the model code; `ulie` does not link it.

| Part | File | What it does |
|---|---|---|
| Divergence | `divergence.{h,cpp}` | Log-softmax, the kept part of a row, KL with terms that are never negative |
| Reference file | `reference_file.{h,cpp}` | The original's pass on disk, so the two models never share a card; safetensors layout, digest, strict checks |
| Models | `device_model.{h,cpp}`, `rounded_weights.{h,cpp}` | One model on the CPU or a GPU: safetensors in any GPU weight type, GPTQ and AWQ checkpoints, and GGUF files (CPU only). On the CPU, 16-bit and INT8 weights are rounded and widened back to FP32. A weight type that the model does not have is refused |
| Passes and report | `quality.{h,cpp}`, `report.{h,cpp}`, `main.cpp` | Cutting the text, the two passes, the table and the JSON |

First subject, the INT8 weights of T39 against BF16 on Qwen3-0.6B (CPU, 8,192 positions): mean KL
0.00091 ± 0.00003 nats, p99 0.0060, the same best token at 98.35%, perplexity 19.19 and 19.17.
[Results](../../../results/models/2026-12-29-int8-weights-quality/README.md), with a short run on the
RTX 3050. The reference file takes about 13 KB per scored position and lowers the mean KL by 1.7%.

Second subjects, on the CPU with 2,048 positions: the INT4 checkpoints of Qwen2.5-0.5B-Instruct (GPTQ: mean
KL 0.17 nats, the same best token at 80%; AWQ: 0.19, 77%) and the GGUF files of Qwen3-0.6B (Q8_0: 0.0023,
98%; Q4_K_M: 0.069, 87%). [Results](../../../results/models/2026-12-30-int4-gguf-quality/README.md); a
second computation without ULIE's code gives the same KL for both INT4 checkpoints.

Still open for T50: the INT4 models on a GPU (T49), a home for the numbers in the results JSON (schema 1
has no section for them), and the pass bar, which Santhosh sets (#58).

## As built: T50, the task scores (branch feat/T50-task-scores)

[tools/quality/tasks/](../../../tools/quality/tasks/README.md) compares a quantised model with its
original on 40 GSM8K and 164 HumanEval problems (#58). `generate` saves the greedy answers of a running
server, `score` judges them without a model: it reads the number, or runs the code in a container
that a probe has checked, and gives the exact McNemar test. It is a Python development tool; `ulie`
does not use it, and the results JSON has no section for its scores.

## As built: goldens of GGUF files (RFC-0009, 2026-12-30)

| Part | What |
|---|---|
| `load_golden` (`golden_check.h`) | Reads a golden folder or one manifest file. `file` and `sha256` in the manifest say that it is for a GGUF file |
| `golden_model_files` (`golden_model.h`) | The model of a golden: `--model`, or the pinned files in the Hugging Face cache. The golden of one format is refused for a model of the other, because other weights give other tokens |
| `load_golden_model` (`golden_model.h`) | Checks the SHA-256 of a GGUF file, then that the model fits in memory, then loads it. Used by `selftest`, and by `bench` for the CPU |
| Results file | `weights` in both sections: format, file, SHA-256 and how many tensors of each type |

The rule for the ids is the one of the CPU: exact. On a GPU the checks of a GGUF golden are `skipped`. Which
ids of a real file may differ from llama.cpp is not decided yet (T44), and no such golden is locked, so
the tests make their own: ids of the tiny model's safetensors twin (`SelftestGguf.*`, `BenchGguf.*`). One
changed weight in the file must give exit code 7.

## Decisions

D27, D33, ADR-0024, [ADR-0021](../../adr/0021-testing-and-benchmarking-approach.md) (amended).
