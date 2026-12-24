# Split-KV decode attention on the RTX A4000 (2026-12-22)

**Owner:** Santhosh · **Machine:** `pc-1` · **Task:** ST7 ([#65](https://github.com/2sandy-glitch/ulie/issues/65), D48) · **Numbers:** [results.json](results.json)

`ulie serve` with split-KV on (`--split-kv-chunk 256`) and off (`--split-kv-chunk 0`), one user,
Qwen3-0.6B in FP32, measured with [serve_matrix.py](../../../tools/serve-bench/serve_matrix.py):
every request has its own prompt, prefix cache off, 256 output tokens, 5 repeats per cell.

## Setup

| Item | Value |
|---|---|
| GPU | NVIDIA RTX A4000 16 GB, Ampere sm_86, Ubuntu 24.04 on WSL2, CUDA 13.5 |
| Build | `feat/ST7-split-kv`, cuda preset, Release |
| Model | Qwen/Qwen3-0.6B, FP32 weights (16 query heads, 8 KV heads, 28 layers) |
| Server | `ulie serve --model <dir> --kv-cache-mib 1200 --max-model-len 4096 --prefix-caching off --split-kv-chunk <256 or 0> --port 8190` |
| Client | `serve_matrix.py --sizes 40,1000,3700 --users 1 --repeats 5` (~77, ~947 and ~3,410 prompt tokens with the chat template) |
| Split-KV logged | on: `split_kv_chunk` 256, `split_kv_max_splits` 17; off: 0 |
| Order | r1 on, r1 off, r2 off, r2 on |
| GPU sharing | **shared**: a voice model held about 10.7 GB of GPU memory during these runs (idle most of the time); the card ran at 82-95 C |

## Results: decode tokens/s one user sees, median (95% interval)

| Prompt | Split off, r1 | Split off, r2 | Split on, r1 | Split on, r2 |
|---|---|---|---|---|
| ~77 tokens | 43.9 (39.2-47.5) | 40.3 (30.5-44.3) | 50.8 (49.8-54.7) | 40.0 (39.3-45.9) |
| ~947 tokens | 25.4 (24.7-28.7) | 23.4 (22.1-23.6) | **37.0** (35.4-42.3) | **40.8** (33.4-41.8) |
| ~3,410 tokens | 14.6 (14.0-14.8) | 16.5 (16.3-16.6) | **33.0** (32.1-37.2) | **34.5** (26.5-38.3) |

First token (prefill) does not change: split-KV is a decode-only path. At ~3,410 tokens the first
token took 4.1-5.2 s in every run.

## What this shows

- **Long contexts: 2.2x faster decode.** At ~3,410 tokens one user gets 33.0-34.5 tok/s with
  split-KV against 14.6-16.5 without; at ~947 tokens 37.0-40.8 against 23.4-25.4 (1.6x). Both
  rounds agree, and the intervals of on and off do not overlap at either length.
- **Decode now degrades much less with context.** Without split-KV, speed fell to about a third of
  the short-prompt speed at ~3,410 tokens; with it, it keeps about 75%.
- **Short prompts: no change, as designed.** A context that fits one 256-key chunk runs the old
  kernel; the 40-51 tok/s spread there is noise from the shared, hot GPU.
- **Why it works:** without split-KV one user's decode step has only 16 blocks per layer (one per
  query head) on a 48-SM GPU, each walking the whole context alone. With 256-key ranges a
  3,410-token context gives 14 ranges, 224 blocks, merged exactly by a small second kernel.

## Correctness

- `ulie_backend_gpu_tests` 41/41: split-KV against the double-precision CPU oracle with the
  derived FP32 bound, contexts up to 8,191 keys, uneven and capped ranges, a mixed batch, bad
  tokens.
- `ulie_gpu_golden_tests` 56 passed, 2 skipped (the optional extra model): with every golden
  decode step split into 4-key ranges, and with split-KV off, Qwen3-0.6B and the tiny models give
  the Hugging Face greedy ids, alone and through the engine.
- HIP compile (ROCm 7.2.4, gfx90a and gfx1100, `-Werror`) OK.

## Limits

- One model (Qwen3-0.6B, FP32) and one user. Qwen2.5-3B and 8-user runs need the GPU free; the
  2026-12-21 comparison (Qwen2.5-3B: 20.0 -> 9.7 tok/s from short to ~3,421-token prompts) is the
  baseline to re-run after ST7 and ST8 are both merged.
- The GPU was shared and hot; compare on and off only within this table.
