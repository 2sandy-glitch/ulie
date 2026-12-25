# Decode steps replayed from CUDA graphs (2026-12-25)

**Owner:** Santhosh · **Machine:** `pc-1` · **Task:** ST1 ([#60](https://github.com/2sandy-glitch/ulie/issues/60)) · **Numbers:** [results.json](results.json)

`ulie bench` with `decode-graphs` off and on, same binary. With graphs, a decode step is one launch
instead of about 500 (700 with BF16 weights).

## Results

Medians over the runs; the range is in brackets. Every correctness gate passed.

| Model | Weights | Runs off / on | decode-b1 tok/s off | on | serve-8 tok/s off | on |
|---|---|---|---|---|---|---|
| Qwen3-0.6B | BF16 | 3 / 3 | 88.1 (70.1-89.2) | **103.4** (102.3-105.1) | 468 (452-484) | **564** (550-598) |
| Qwen2.5-3B | BF16 | 4 / 3 | 29.6 (24.4-34.2) | 31.8 (27.2-35.3) | 201 (171-214) | 213 (182-218) |
| Qwen3-0.6B | FP32 | 6 / 6 | 67.5 (63.4-76.1) | 72.7 (68.6-74.0) | 349 (324-399) | 358 (328-382) |

## What this shows

- **Qwen3-0.6B BF16 gains clearly:** +17% for one user, +21% for eight. The ranges do not overlap. Its
  GPU time per step is the shortest, so launching was the largest share.
- **Qwen2.5-3B BF16 gains a little:** graphs were faster in each of the three complete pairs, by 3% to
  11% for one user. The spread between rounds is larger than the gain.
- **Qwen3-0.6B FP32: no clear gain.** The medians are higher (+8% and +3%), but the ranges overlap.
- **Prefill does not use graphs.** In the first FP32 set, prefill-512 was lower with graphs on in all
  three pairs (median 2,732 -> 2,131 tok/s). The second set, six pairs with pauses to cool down, gives
  3,172 -> 3,032 with overlapping ranges (2,774-3,490 and 2,957-3,249). A small cost is not ruled out.

## Setup and limits

| Item | Value |
|---|---|
| GPU | NVIDIA RTX A4000 16 GB, Ampere sm_86, Ubuntu 24.04 on WSL2, CUDA 13.5 |
| Commit | `feat/ST1-decode-graphs` at `f58f60d` |
| Command | `ulie --device cuda:0 --gpu-weight-dtype <f32 or bf16> --decode-graphs <off or on> bench --golden <golden dir> --label pc-1 --output <file>` |
| Order | off and on back to back, order swapped between rounds |
| GPU sharing | Other programs used 3-4 GB of the card and a changing part of its time during all runs |
| Temperature | 93-95 C before most runs of the first set, 69-84 C before the runs of the second FP32 set |
| FP32 row | The second set only. The first one is in `results.json` |

- **One run failed and is not in the table:** Qwen2.5-3B, graphs on, round 3. `cudaStreamCreate`
  returned `cudaErrorUnknown` during the weight upload, before any graph code ran. A repeat of the
  pair passed. The cause is not known.
- Compare off and on only inside this table: the shared, hot card gives other absolute numbers than
  earlier results.
