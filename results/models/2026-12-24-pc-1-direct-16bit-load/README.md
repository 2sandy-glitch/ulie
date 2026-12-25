# Loading 16-bit GPU weights without an FP32 host copy (2026-12-24)

**Owner:** Santhosh · **Machine:** `pc-1` · **Task:** ST9 ([#169](https://github.com/2sandy-glitch/ulie/issues/169)) · **Numbers:** [results.json](results.json)

Peak host memory of `ulie serve` until it answers `/health`, before (the branch ST9 is
based on, with the FP32 host copy) and after (`feat/ST9-direct-16bit-load`). Peak is `VmHWM` of the process.

| Model | Weights | Before, peak MiB | After, peak MiB | Before, ready in s | After, ready in s |
|---|---|---|---|---|---|
| Qwen2.5-3B | BF16 | 12,356 / 16,653 / 17,767 | **595 / 594** | 84 / 25 / 32 | 6.3 / 2.5 |
| Qwen2.5-3B | FP16 | 15,697 / 17,766 | **596 / 595** | 61 / 38 | 6.2 / 6.3 |
| tiny random Qwen2.5 | BF16 | 601 / 602 / 599 | 601 / 601 | 2.2 / 0.7 / 0.6 | 2.2 / 0.7 |

One number per run, in order.

The process baseline is the row of the tiny random Qwen2.5 (CUDA context, tokenizer, libraries).
Target in #169: under 1.5 GB above it. Measured: nothing above it.

## What to keep in mind

- `VmHWM` counts mapped file pages, so the "before" runs include a changing part of the checkpoint
  file. The private memory of the process peaked at about 12,100 MiB in each of them.
- The load times are not a clean comparison: other builds and tests ran on the machine, and the
  file cache was warmer for later runs. The peak memory does not depend on that.
- `ulie bench` still needs the FP32 host copy for its FP32 golden gate and frees it after that.

## Conditions

RTX A4000 16 GB, 23 GB of RAM, Ubuntu 24.04 on WSL2, CUDA 13.5, cuda preset, Release. KV cache 512 MiB.
Order in each round: before (tiny, BF16, FP16), then after. The second round stopped after two
"before" runs; a full round was added on 2026-12-25. Resident memory was polled every 50 ms;
the peak is the kernel's own counter.
