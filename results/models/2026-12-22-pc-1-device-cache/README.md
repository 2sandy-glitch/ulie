# Selecting the device only when it changes (2026-12-22)

**Owner:** Santhosh · **Machine:** `pc-1` · **Task:** [#130](https://github.com/2sandy-glitch/ulie/issues/130), ST1 ([#60](https://github.com/2sandy-glitch/ulie/issues/60)) · **Numbers:** [results.json](results.json)

Every GPU op used to call `cudaSetDevice` before launching. A temporary host-timer profile of
`ulie serve` (Qwen3-0.6B FP32, one user) showed the host spending 11.3 of 22.2 ms per decode step
just queuing kernels; skipping the repeated call gave 3.3 ms of queuing and 15.0 ms per step. The
fix, `use_device()`, keeps each thread's current device and calls the runtime only when it changes.

## Setup

| Item | Value |
|---|---|
| GPU | NVIDIA RTX A4000 16 GB, Ampere sm_86, Ubuntu 24.04 on WSL2, CUDA 13.5 |
| Before | `dev/dec-2026` at `b570b27` |
| After | `feat/ST1-decode-graphs` at `e2cb9eb` (the fix only) |
| Command | `ulie bench --golden <golden dir> --gpu-weight-dtype <f32 or bf16> --label pc-1 --output <file>` |
| Order | per model, before then after in round 1, after then before in round 2 |
| GPU sharing | round 1 up to the Qwen2.5-3B "before" run: a voice model held about 4.5 GB and was mostly idle; then it was stopped. The card ran at 82-96 C throughout |

## Results (round 1 / round 2); every correctness gate passed

| Model | Weights | decode-b1 tok/s before | after | serve-8 tok/s before | after |
|---|---|---|---|---|---|
| Qwen3-0.6B | BF16 | 46.4 / 35.1 | **81.1 / 79.5** | 311.5 / 229.4 | **450.1 / 447.1** |
| Qwen3-0.6B | FP32 | 42.9 / 46.1 | **61.1 / 60.9** | 154.4 / 162.5 | **320.2 / 323.4** |
| Qwen2.5-3B | BF16 | 17.8 / 19.9 | **29.7 / 26.9** | 111.1 / 109.5 | **193.3 / 177.5** |

## What this shows

- **Decode was launch-bound, and one host call per op was most of it.** One-user decode gains
  1.4x (0.6B FP32) to about 2x (0.6B BF16); eight users gain 1.4-2x. The smaller and the 16-bit
  models gain most, because their GPU time per step is shortest, so host time was the largest share.
- **The "before" numbers here are lower than in the
  [BF16 run](../2026-12-22-pc-1-bf16-weights/README.md)** (Qwen2.5-3B BF16 decode 28.7 there, 17.8-19.9
  here): this session's GPU was shared and hotter. Compare before and after only within this table.
- prefill-512 moves within noise (one prompt, compute-bound).
- What is left of the host cost (about 3.3 ms of queuing per Qwen3-0.6B step) is what decode
  graphs (ST1) remove next.

## Correctness

`ulie_backend_gpu_tests` 48/48 (incl. a new test of the device cache), `ulie_gpu_golden_tests` 64
passed, 2 skipped (the optional extra model), every bench correctness gate passed.
