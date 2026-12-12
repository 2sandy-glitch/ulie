# Portable test kit: `ulie doctor`, `selftest`, `bench`

**Owner:** Santhosh · **Status:** accepted · **Last updated:** 2026-12-11 · **Applies to:** v0.1.0 (December 2026)

Decision: D33 and [ADR-0024](../adr/0024-portable-test-kit-and-compatibility-matrix.md) ([decisions](../decisions.md)). Module
design: [design/modules/test-kit.md](../design/modules/test-kit.md).

The test kit lets anyone validate ULIE on any machine with three commands and one output file. The
results file fills one row of the [compatibility matrix](../testing/compatibility-matrix.md).

```sh
ulie doctor   --output results.json
ulie selftest --output results.json --suite full --golden tests/golden/qwen3-0.6b
ulie bench    --model ./models/qwen3-0.6b --output results.json
```

Each command adds its own section to the same JSON file (created if missing).

## 1. `ulie doctor`

Reports what ULIE sees. Loads no model. Fast (target: a few seconds).

| Section | Fields |
|---|---|
| ULIE | version, git commit, build type, compiler, backends compiled in, GPU targets compiled in |
| OS | name, version, kernel, WSL2 yes/no |
| CPU | vendor, model, cores, threads, SIMD level detected (SSE4.2, AVX2, AVX-512 subsets, NEON), SIMD level chosen |
| Memory | RAM total and free |
| GPUs (each) | index, vendor, name, architecture (sm_XY / gfxNNNN), memory total and free, warp size, SM/CU count, shared memory per block, FP16/BF16/FP8/INT8 support, tensor/matrix cores, driver version, runtime version (CUDA/ROCm), PCI bus id |
| Verdict per device | `usable`, `usable-with-fallbacks`, or `unusable` with the reason |
| Kernels per device | for each operation: chosen implementation, and the fallbacks taken with reasons |

Exit codes: 0 if at least one device is usable; 3 if none is.

## 2. `ulie selftest`

Runs correctness checks against locked golden data shipped with the test kit.

| Suite | What runs | Needs |
|---|---|---|
| `quick` (default) | Every kernel the device picks against its reference on small shapes; the first 2 prompts of each `--golden` | Nothing to download |
| `full` | Full kernel shape grid; every prompt of each `--golden` | The golden models in the Hugging Face cache |
| `--mutants` | Planned: runs the suite against deliberately broken kernels; every mutant must be caught. Not built yet (the results file writes `"mutants": null`) | Same as chosen suite |

Options: `--golden DIR` (a golden folder with `manifest.json`; repeatable), `--output FILE`,
`--label TEXT` (machine label; no host name by default), `--json` (print the results section).
The global `--cpu-simd` and `--force-impl` settings apply.

Kernel checks run on the CPU and on every GPU found. A CPU op whose only kernel is the scalar
reference reports `skipped` (nothing to compare it with). Attention is checked only through the
golden prompts for now.

Golden checks run greedy decoding on each device with the model weights at the golden's pinned
revision, found in the Hugging Face cache (`HF_HUB_CACHE`, `HF_HOME/hub`, or `~/.cache`). The
ids decide the result by the locked rules of `tests/golden/tolerances.json`: exact on the CPU,
exact except at near-ties on a GPU. The check's `max_error` is the largest difference between
ULIE's and Hugging Face's logits at the golden top-k ids over the compared steps; it is
information only.

Each check reports `pass`, `fail` or `skipped` (with reason, for example "device has no BF16").

Exit codes: 0 all checks pass or are validly skipped; 7 one or more checks failed; 3 no usable
device; 4 a golden's manifest or model files are missing or invalid; 2 usage error (for example
an unknown `--suite`, or an `--output` file that is not a results file).

## 3. `ulie bench`

Standard scenarios, same on every machine. Method and honesty rules: [benchmarking](benchmarking.md).

| Scenario id | What it measures |
|---|---|
| `decode-b1` | Batch-1 decode: tokens/s and time per token, after a 128-token prompt |
| `serve-8` | 8 concurrent users: throughput, TTFT, inter-token latency (p50/p95/p99) |
| `serve-32` | 32 concurrent users: same metrics |
| `prefill-512` | Prefill of a 512-token prompt: tokens/s, TTFT |
| `prefill-4096` | Prefill of a 4,096-token prompt: tokens/s, TTFT (skipped if it does not fit) |
| `prefix-hit` | Repeated long shared prefix: TTFT with cache hit vs miss, hit rate |

For each scenario, `bench` also reports the **roofline %**: measured speed divided by the
device's measured limit (memory bandwidth for decode, compute for prefill), using byte and FLOP
counts from the model shape. The device limits come from a short copy and GEMM probe run by
`bench` itself, not from spec sheets.

Exit codes: 0 all scenarios ran; 7 a scenario failed its correctness gate (speed is not reported
for it); 4 model problem; 5 does not fit.

## 4. Results JSON schema (version 1)

One file per machine and run. Field types: `string`, `int`, `number` (float), `bool`, arrays and
objects as shown. Unknown fields must be ignored by readers. A machine-checkable JSON Schema file
lands with the code at `src/testkit/results.schema.json`.

| Field | Type | Meaning |
|---|---|---|
| `schema_version` | int | `1` |
| `run_id` | string | UUID for this file |
| `created_at` | string | ISO 8601 UTC time |
| `machine_label` | string | Free text from `--label`, for example "santhosh-desktop" |
| `ulie.version` | string | SemVer |
| `ulie.git_commit` | string | Full hash |
| `ulie.build` | object | `type` (string), `compiler` (string), `backends` (array of string), `gpu_targets` (array of string) |
| `os` | object | `name`, `version`, `kernel` (string), `wsl2` (bool) |
| `cpu` | object | `model` (string), `cores` (int), `threads` (int), `simd_detected` (array of string), `simd_chosen` (string) |
| `memory` | object | `ram_total_bytes`, `ram_free_bytes` (int) |
| `devices` | array | One object per device (below) |
| `selftest` | object or null | Below |
| `bench` | object or null | Below |

`devices[]`:

| Field | Type |
|---|---|
| `id` | string, for example `cuda:0`, `hip:0`, `cpu` |
| `vendor`, `name`, `arch` | string |
| `memory_total_bytes`, `memory_free_bytes` | int |
| `warp_size`, `compute_units`, `shared_mem_per_block_bytes` | int |
| `features` | object of bool: `fp16`, `bf16`, `fp8`, `int8`, `tensor_cores` |
| `driver_version`, `runtime_version` | string |
| `verdict` | string: `usable`, `usable-with-fallbacks`, `unusable` |
| `verdict_reason` | string |
| `kernels` | array of `{ "op": string, "chosen": string, "fallbacks": [ { "wanted": string, "reason": string } ] }` |

`selftest`:

| Field | Type |
|---|---|
| `suite` | string |
| `model` | string or null (model id and revision) |
| `passed`, `failed`, `skipped` | int |
| `checks` | array of `{ "name": string, "device": string, "status": "pass"\|"fail"\|"skipped", "detail": string, "max_error": number or null }` |
| `mutants` | object or null: `total` (int), `caught` (int) |

`bench`:

| Field | Type |
|---|---|
| `model` | string (id and revision) |
| `dtype` | string |
| `environment` | object: `gpu_clocks_mhz` (int or null), `temperature_c` (number or null), `throttle_reasons` (array of string), `power_limit_w` (number or null), `other_load` (bool) |
| `device_limits` | object: `measured_bandwidth_gbps` (number), `measured_tflops` (number), `method` (string) |
| `scenarios` | array of `{ "id": string, "device": string, "repetitions": int, "metrics": { "<name>": { "median": number, "min": number, "max": number, "unit": string } }, "roofline_pct": number or null, "correctness_gate": "pass"\|"fail" }` |

Example (shortened):

```json
{
  "schema_version": 1,
  "machine_label": "example-laptop",
  "ulie": { "version": "0.1.0", "git_commit": "<hash>" },
  "devices": [ { "id": "cpu", "arch": "x86-64", "verdict": "usable", "kernels": [] } ],
  "selftest": { "suite": "quick", "passed": 0, "failed": 0, "skipped": 0, "checks": [] },
  "bench": null
}
```

Values above are placeholders, not results.

## 5. Privacy

The results file holds hardware and software facts only. No user name, host name (unless given as
`--label`), IP address, prompts or outputs. Santhosh reviews each file before it is added to the
repo.
