# Portable test kit: `ulie doctor`, `selftest`, `bench`

**Owner:** Santhosh · **Status:** accepted · **Last updated:** 2026-12-30 · **Applies to:** v0.1.0 (December 2026)

Decision: D33 and [ADR-0024](../adr/0024-portable-test-kit-and-compatibility-matrix.md) ([decisions](../decisions.md)). Module
design: [design/modules/test-kit.md](../design/modules/test-kit.md).

The test kit lets anyone validate ULIE on any machine with three commands and one output file. The
results file fills one row of the [compatibility matrix](../testing/compatibility-matrix.md).

```sh
ulie doctor   --output results.json
ulie selftest --output results.json --suite full --golden tests/golden/qwen3-0.6b
ulie bench    --golden tests/golden/qwen3-0.6b --output results.json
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

Options: `--golden DIR` (a golden folder with `manifest.json`, or the manifest file itself;
repeatable), `--model PATH` (the model of the one `--golden`: a folder or a GGUF file; default its
pinned files), `--output FILE`, `--label TEXT` (machine label; no host name by default), `--json`
(print the results section). The global `--cpu-simd` and `--force-impl` settings apply.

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

Exit codes: 0 all checks pass or are validly skipped; 7 one or more checks failed; 5 a golden's
model does not fit in the free memory; 3 no usable device; 4 a golden's manifest or model files are
missing or invalid; 2 usage error (for example an unknown `--suite`, or an `--output` file that is
not a results file).

### The golden of a GGUF file (RFC-0009)

A GGUF file has other weights than the safetensors model, so it needs a golden of its own: the greedy
ids that llama.cpp gives with the same file. Its manifest has the fields of every golden plus two:

| Field | Meaning |
|---|---|
| `repo`, `revision`, `settings`, `prompts` | As for a safetensors model. A prompt has `id`, `input_ids`, `generated_ids` and, when known, `top2_gaps` |
| `file` | The name of the GGUF file in the repo |
| `sha256` | Its SHA-256, checked before the model loads; another file stops the run with exit code 4 |

```sh
ulie selftest --suite full --golden GOLDEN_DIR                       # the file from the Hugging Face cache
ulie selftest --suite full --golden GOLDEN_DIR --model FILE.gguf
ulie bench    --golden GOLDEN_DIR --model FILE.gguf --output results.json
```

- The CPU rule holds: every id must be equal. Checks on a GPU show as `skipped`, because GGUF models run
  on the CPU for now.
- No tokenizer is needed: the prompts are token ids.
- The golden of one format is refused for a model of the other (exit code 4).
- The repository has no locked golden of a GGUF model yet ([status](../plan/status.md), T44).

## 3. `ulie bench`

Standard scenarios, same on every machine, on one device (the `device` setting: `auto` takes
the first GPU, else the CPU). Method and honesty rules: [benchmarking](benchmarking.md).

```sh
ulie --device cuda:0 bench --golden tests/golden/qwen3-0.6b --output results.json
```

Options: `--golden DIR` (required: the model's correctness gate and its id), `--model PATH`
(a folder or a GGUF file; default the golden's pinned files in the Hugging Face cache), `--repetitions N`
(measured runs per scenario after one warm-up run, default 5), `--decode-tokens N` (default 128),
`--output FILE`, `--label TEXT`, `--json`.

| Scenario id | What it measures | Roofline % against |
|---|---|---|
| `kernel.add`, `kernel.silu_mul`, `kernel.rms_norm` | The op's bandwidth on 64 Mi FP32 elements | Measured bandwidth |
| `kernel.gemm_q4` (GPU) | The INT4 kernels that the GPU can run, for 1 to 512 rows each, and `crossing_rows`: from where the kernel for many rows is faster than `q4_direct`. With BF16 tensor cores also `widen_bf16_crossing_rows`: from where `q4_widen_bf16` is faster than `q4_tensor_core` | Packed weight bytes of one row / bandwidth |
| `decode-b1` | One request: 128-token prompt, then 128 new tokens: tokens/s, time per token, TTFT | Bandwidth / bytes per token |
| `prefill-512` | One request with a 512-token prompt: tokens/s, TTFT | FP32 GEMM peak |
| `serve-8` | 8 requests submitted together (128-token prompts, 128 new tokens): throughput, TTFT and inter-token latency p50/p95/p99 | Not computed (mixed prefill and decode) |
| `serve-32`, `prefill-4096`, `prefix-hit` | Planned after v0.1.0 | |

The model scenarios run through the engine (the `ulie serve` path), greedy, with EOS ignored so
every request makes exactly the asked number of tokens. Prompts are random token ids from a fixed
seed, new for every run, so no run reuses another's KV cache.

**Device limits** are measured by `bench` itself, best of 3: bandwidth is the best of a
device-to-device copy (on the CPU, `memcpy`) and STREAM Add with ULIE's own `add` kernel (a
kernel can stream faster than the copy engine); compute is an FP32 GEMM (4096^3 on a GPU with the
vendor BLAS, 2048^3 on the CPU with the GEMM the model uses). CPU probes run on one thread, as
the CPU forward does.

**Byte and FLOP counts** come from the model shape (`src/testkit/roofline.h`): decode reads every
linear weight and the LM head once per token, plus the KV cache at the mean context; prefill
counts 2 FLOPs per multiply-add of every linear layer, causal attention and one LM head row.
Sliding windows are not taken into account.

**Correctness gates**, in the same run: the model scenarios need the first 2 golden prompts to
pass on the device (the `selftest` rules); a kernel scenario needs that op's twin checks to pass.
A scenario whose gate fails reports no metrics and no roofline %.

Not measured yet: GPU clocks, temperature, power limit and throttle reasons (written as null; a
GPU `other_load` is true when more than 512 MiB of device memory is used outside ULIE).

Exit codes: 0 every scenario ran; 7 a scenario failed its correctness gate (speed is not reported
for it); 5 the model does not fit in the free memory; 4 the golden or the model cannot be loaded; 3 the
device is not present, or it is a GPU and the model a GGUF file; 2 bad flags.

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
| `weights` | array, one entry for each golden model that was loaded: `model` (string) and the fields of `bench.weights` below |
| `passed`, `failed`, `skipped` | int |
| `checks` | array of `{ "name": string, "device": string, "status": "pass"\|"fail"\|"skipped", "detail": string, "max_error": number or null }` |
| `mutants` | object or null: `total` (int), `caught` (int) |

`bench`:

| Field | Type |
|---|---|
| `model` | string (id and revision) |
| `weights` | object: `format` (`safetensors` or `gguf`), `file` and `sha256` (string; null for a folder), `tensor_types` (object: how many tensors of each type the files hold) |
| `dtype` | string |
| `weight_bytes_per_param` | number: bytes per projection weight, 0.523 for INT4 in groups of 128 with zero points |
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
