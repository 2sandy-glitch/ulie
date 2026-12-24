# 16-bit weights on the RTX A4000: FP32 vs BF16 (2026-12-22)

**Owner:** Santhosh · **Machine:** `pc-1` · **Task:** ST8 ([#59](https://github.com/2sandy-glitch/ulie/issues/59)) · **Numbers:** [results.json](results.json)

`ulie bench` before and after storing the large weights in BF16 (`gpu-weight-dtype`), on
Qwen3-0.6B and Qwen2.5-3B-Instruct. Same binary, same settings; only the weight type changes.
Every scenario of every run passed its correctness gate.

## Setup

| Item | Value |
|---|---|
| GPU | NVIDIA RTX A4000 16 GB, Ampere sm_86, Ubuntu 24.04 on WSL2, CUDA 13.5 |
| Build | `feat/ST8-bf16-weights`, cuda preset, Release, `-DCMAKE_CUDA_ARCHITECTURES=86-real` |
| GEMM | cuBLAS for both: `Sgemm` for FP32, `GemmEx` (BF16 in, FP32 out, FP32 accumulation) for BF16 |
| Weights on the GPU | Qwen2.5-3B: 12.34 GB in FP32, 6.17 GB in BF16 (from the "model on gpu" log line) |
| Command | `ulie bench --golden <golden dir> --gpu-weight-dtype <f32 or bf16> --label pc-1 --output <file>` |
| Order | two rounds, the second reversed: r1 = 0.6B f32, 0.6B bf16, 3B f32, 3B bf16; r2 = 3B bf16, 3B f32, 0.6B bf16, 0.6B f32 |
| GPU sharing | other GPU work on the machine was stopped; 489 MiB in use before the runs |

## Results (round 1 / round 2)

| Model | Weights | decode-b1 tok/s | decode % of roofline | decode TTFT ms | prefill-512 tok/s | serve-8 tok/s | serve-8 ITL p50 ms |
|---|---|---|---|---|---|---|---|
| Qwen3-0.6B | FP32 | 57.7 / 50.5 | 44.5 / 38.4 | 27.5 / 34.6 | 3,502 / 2,871 | 330.6 / 289.2 | 19.6 / 22.5 |
| Qwen3-0.6B | BF16 | 58.6 / 65.0 | 23.3 / 24.8 | 23.8 / 24.2 | 4,314 / 4,655 | 389.3 / 379.4 | 19.4 / 19.8 |
| Qwen2.5-3B | FP32 | 19.5 / 19.4 | 77.5 / 75.6 | 137.5 / 139.9 | 824 / 788 | 107.1 / 104.3 | 66.0 / 67.1 |
| Qwen2.5-3B | BF16 | 28.9 / 28.5 | 58.0 / 56.6 | 50.7 / 52.7 | 2,174 / 2,406 | 180.8 / 181.2 | 39.0 / 38.9 |

## What this shows

- **Qwen2.5-3B, the model this is for:** decode 19.5 → 28.7 tok/s (1.47x), prefill 806 → 2,290
  tok/s (2.8x, tensor cores), first token 139 → 52 ms, serve-8 106 → 181 tok/s (1.7x). The two
  rounds agree within 2% for this model, so the gain is not heat drift.
- **Decode does not reach 2x.** The bytes per token halve, but the BF16 run reaches 57% of its own
  (halved) roofline against 76% for FP32. Per-step costs that do not shrink with the weights now
  weigh more: one activation-rounding kernel before every GEMM, the GEMM library's choice for a
  single row, attention, norms and host work between steps. Follow-ups: an own batch-1 GEMV that
  reads BF16 weights and FP32 activations directly ([#62](https://github.com/2sandy-glitch/ulie/issues/62)),
  decode graphs (ST1, [#60](https://github.com/2sandy-glitch/ulie/issues/60)) and GPU-side step
  work ([#43](https://github.com/2sandy-glitch/ulie/issues/43), [#61](https://github.com/2sandy-glitch/ulie/issues/61)).
- **Qwen3-0.6B is overhead-bound.** Its weights are small, so decode moves only 54 → 62 tok/s
  (round averages) and sits at about 24% of the BF16 roofline. Prefill gains 1.4x, serve-8 1.2x.
  For this size the step overhead, not the weight bytes, is the limit (the same follow-ups apply).
- **The FP32 Qwen3-0.6B numbers drift** between rounds (57.7 → 50.5 tok/s) and sit below the v0.1.0
  release run (77.6 tok/s, [v0.1.0](../../v0.1.0/README.md)): the card ran at 90-94 C for the whole
  session (conditions below), and the small model is the most sensitive to clock changes. The FP32
  code path is unchanged by this task; compare FP32 and BF16 only within this table.
- **prefill-512 "% of roofline" is over 100% for BF16** (136% and 155% in results.json): the
  prefill roofline is measured with an FP32 GEMM, and BF16 tensor cores are faster than that. The
  percentage is not meaningful for 16-bit runs until the bench measures a 16-bit limit too.

## Correctness

- `ulie_gpu_golden_tests` on the same build: Qwen3-0.6B in BF16 and in FP16 gives the Hugging Face
  greedy ids on 8/8 prompts, 128/128 steps; FP32 is unchanged (12/12 tests). The 16-bit top-k logit
  error is up to 460x (BF16) and 39x (FP16) the FP32 limit, as expected from 8- and 11-bit
  mantissas; tolerances.json has no 16-bit rule yet (D27).
- Every `ulie bench` correctness gate passed in all 8 runs.

## Conditions

GPU temperature, load, memory and SM clock before each run (`nvidia-smi`):

| Run | Before the run |
|---|---|
| r1-qwen3-0.6b-f32 | 66.5 C, 31%, 489 MiB, 210 MHz (idle clock) |
| r1-qwen3-0.6b-bf16 | 90.4 C, 12%, 489 MiB, 1,860 MHz |
| r1-qwen2.5-3b-f32 | 94.0 C, 6%, 489 MiB, 1,815 MHz |
| r1-qwen2.5-3b-bf16 | 92.5 C, 5%, 491 MiB, 1,665 MHz |
| r2-qwen2.5-3b-bf16 | 92.9 C, 5%, 491 MiB, 1,665 MHz |
| r2-qwen2.5-3b-f32 | 92.8 C, 6%, 491 MiB, 1,695 MHz |
| r2-qwen3-0.6b-bf16 | 92.7 C, 6%, 491 MiB, 1,665 MHz |
| r2-qwen3-0.6b-f32 | 92.8 C, 5%, 491 MiB, 1,680 MHz |

## Reproduce

```bash
# on the GPU server, toolchain environment loaded (cuBLAS must be found; see #165)
ulie bench --golden tests/golden/qwen3-0.6b --gpu-weight-dtype f32  --label pc-1 --output f32.json
ulie bench --golden tests/golden/qwen3-0.6b --gpu-weight-dtype bf16 --label pc-1 --output bf16.json
# Qwen2.5-3B: --golden <its reference folder>, same flags
```
