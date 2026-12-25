# int8 KV cache: quality, memory and speed (2026-12-25)

**Owner:** Santhosh · **Machine:** `pc-1` · **Task:** ST2 ([#70](https://github.com/2sandy-glitch/ulie/issues/70)) · **Numbers:** [results.json](results.json)

`gpu-kv-dtype int8` stores values in int8, with one scale per token and KV head, and keys in FP16.
There is no quality bar yet: Santhosh sets it from these numbers (D27), and `f32` stays the default.

## Quality against FP32 KV

128 greedy steps for each of the 8 golden prompts, on the RTX A4000. The int8 run gets the tokens of
the FP32-KV run, so each step compares the same context.

| Model | Weights | Same token | KL mean / p99 / max (nats) | Largest top-1/top-2 gap at a changed token |
|---|---|---|---|---|
| Qwen3-0.6B | FP32 | **1,024 of 1,024** | 6.4e-5 / 6.6e-4 / 5.4e-3 | none changed |
| Qwen3-0.6B | BF16 | 1,020 of 1,024 | 1.2e-4 / 7.9e-4 / 3.1e-2 | 0.032 |
| Qwen2.5-3B | BF16 | 1,018 of 1,024 | 1.7e-4 / 2.6e-3 / 2.5e-2 | 0.037 |

With FP32 weights, Qwen3-0.6B running freely gives the Hugging Face ids on all 128 golden steps.

## Why the keys are FP16

Layouts simulated in Hugging Face Transformers on the CPU: Qwen3-0.6B, FP32, 5,034 positions (the
golden prompts and three longer files of this repository). `results.json` has all ten layouts.

| Keys | Values | Same token | KL mean | Smaller than FP32 KV |
|---|---|---|---|---|
| int8, one scale per row | int8, one scale per row | 92.4% | 3.6e-2 | 3.9x |
| int8, scale and offset per row | the same | 94.7% | 1.8e-2 | 3.8x |
| int8, scale and offset per 32 channels | int8, one scale per row | 97.3% | 4.6e-3 | 3.5x |
| int8, per channel over 32 tokens | int8, scale and offset per row | 99.5% | 9.4e-5 | 3.5x, plus FP32 space for unfinished groups |
| BF16 | int8, one scale per row | 99.4% | 1.3e-4 | 2.6x |
| **FP16 (chosen)** | **int8, one scale per row** | **99.5%** | **8.5e-5** | **2.6x** |
| FP32 | int8, one scale per row | 99.4% | 8.6e-5 | 1.6x |

The loss comes from the keys: a few key channels are much larger than the rest in every token.
Per-channel int8 keys are as good as FP16 and smaller, but a group of 32 tokens has to stay in FP32
until it is full, which every feature that moves, shares or drops KV blocks would have to know about.

## Memory and speed

The KV pool of the quality run shrinks from 896 to 340 MiB (2.64x). Speed with `ulie bench`,
Qwen3-0.6B, BF16 weights, four runs each, medians and ranges:

| Scenario | FP32 KV | int8 KV | Change |
|---|---|---|---|
| decode-b1, tok/s | 76.4 (75-79) | 71.1 (65-73) | -7% |
| serve-8, tok/s | 409 (398-418) | 380 (375-429) | -7% |
| prefill-512, tok/s | 3,223 (2,810-3,356) | 2,790 (2,384-3,214) | -13% |

The bench contexts are short, so they show the cost of the conversion and not a gain from reading
less memory. Long contexts were not measured.

## Conditions

RTX A4000 16 GB (sm_86), Ubuntu 24.04 on WSL2, CUDA 13.5. Other programs used about 4 GB of the card and
part of its time; 85-91 C before the runs. Order: f32, int8, int8, f32, f32, int8, int8, f32.
