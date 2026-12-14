# v0.1.0 gate results (T34)

Release commit: `f29a402` on `dev/dec-2026` (0.1.0). One machine, label `pc-1`:

| Item | Value |
|---|---|
| OS | Ubuntu 24.04 on WSL2 |
| CPU | AMD Ryzen 9 7900X, 12 cores / 24 threads, AVX-512 chosen |
| RAM | 23.5 GiB visible to WSL2 |
| GPU | NVIDIA RTX A4000 16 GB, Ampere sm_86, driver and runtime 13.5 |
| Build | Release, gcc 13.3, `-DULIE_WERROR=ON`, backends cpu + cuda |

Files in [pc-1/](pc-1/): `results.json` (written by `ulie doctor`, `ulie selftest --suite full`
and `ulie bench` with `--label pc-1`) and the text output of each command.

## Gate checks

The test suites ran on the same tree (`000b1e6` plus the #124 fix, identical to `f29a402`):

| Check | Result |
|---|---|
| `ctest -LE golden`, CUDA build | 804/804 passed |
| `ctest -LE golden`, CPU build | 750/750 passed |
| `ctest -L golden` (CPU, Hugging Face references) | 71/71 passed |
| `ctest -L sdk` | 3/3 passed |
| `ulie_gpu_golden_tests` | 40/40 passed |
| Invariance tests (batched, chunked prefill, prefix cache, preemption) | 8/8 passed |
| GPU invariance through `ulie serve` (5 settings x 10 prompts) | identical output, 480 streamed pieces each; 688 prefix-cache hits |
| `ulie doctor` | cpu usable (10 ops), cuda:0 usable (6 ops, gemm cublas) |
| `ulie selftest --suite full` | 46 passed, 0 failed, 3 skipped |
| `ulie bench` | 6/6 scenarios, every correctness gate passed |
| GitHub CI on `000b1e6` | all jobs green (Linux gcc and clang, Windows x64, ASan, TSan, fuzz, CUDA and HIP compile, lint, guards); macOS and arm64 runners not enabled |

## Bench, Qwen3-0.6B FP32 on cuda:0

Device limits measured by the bench: 296.6 GB/s, 9.17 TFLOP/s.

| Scenario | Result | Roofline |
|---|---|---|
| kernel.add | 283.8 GB/s | 95.7% |
| kernel.silu_mul | 300.6 GB/s | 101.4% |
| kernel.rms_norm | 211.0 GB/s | 71.1% |
| decode, batch 1 | 77.6 tokens/s, 12.9 ms per token, TTFT 27.1 ms | 63.6% |
| prefill, 512 tokens | 3,770 tokens/s, TTFT 135.8 ms | 38.6% |
| serve, 8 users | 409.6 tokens/s; ITL p50 17.8 ms, p95 21.7 ms, p99 24.8 ms; TTFT p50 91.1 ms | n/a |

Other services were running on the GPU during the run (`other_load: true` in the results file).
