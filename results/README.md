# results/

**Owner:** Santhosh · **Last updated:** 2026-12-30

Every measured result kept in the repo. Machine labels only, never host names.

| Folder | What | Date |
|---|---|---|
| [v0.1.0/](v0.1.0/README.md) | v0.1.0 gate: doctor, selftest, `ulie bench` (Qwen3-0.6B, RTX A4000, `pc-1`) | 2026-12-13 |
| [models/2026-12-11-pc-1-qwen2.5-3b/](models/2026-12-11-pc-1-qwen2.5-3b/README.md) | `ulie bench` on Qwen2.5-3B (largest FP32 model on 16 GB): decode 22.9 tok/s, 91.3% of roofline | 2026-12-11 |
| [comparisons/2026-12-14-pc-1-vllm/](comparisons/2026-12-14-pc-1-vllm/README.md) | Superseded by 2026-12-21 (one fixed prompt, 3 runs). ULIE 0.1.0 vs vLLM 0.35 (FP32 and BF16), Qwen2.5-3B, RTX A4000, 1 and 8 users | 2026-12-14 |
| [comparisons/2026-12-21-pc-1-vllm-v2/](comparisons/2026-12-21-pc-1-vllm-v2/README.md) | ULIE `a3e8c0b` vs vLLM 0.35 (FP32 and BF16), Qwen2.5-3B, RTX A4000: own prompt per request, ~103/~979/~3,421 tokens x 1 and 8 users, prefix cache off and on, 6 repeats with 95% intervals | 2026-12-21 |
| [models/2026-12-22-pc-1-bf16-weights/](models/2026-12-22-pc-1-bf16-weights/README.md) | ST8 (#59): `ulie bench` FP32 vs BF16 weights, Qwen3-0.6B and Qwen2.5-3B, RTX A4000. Qwen2.5-3B decode 19.5 -> 28.7 tok/s, prefill 2.8x, first token 139 -> 52 ms | 2026-12-22 |
| [models/2026-12-22-pc-1-split-kv/](models/2026-12-22-pc-1-split-kv/README.md) | ST7 (#65): split-KV decode attention on vs off, Qwen3-0.6B FP32, one user, ~77/~947/~3,410-token prompts. Decode at ~3,410 tokens 14.6-16.5 -> 33.0-34.5 tok/s | 2026-12-22 |
| [models/2026-12-24-pc-1-direct-16bit-load/](models/2026-12-24-pc-1-direct-16bit-load/README.md) | ST9 (#169): peak host memory of `ulie serve` with 16-bit GPU weights, with and without the FP32 host copy, Qwen2.5-3B: 12,356-17,767 -> 595 MiB | 2026-12-25 |
| [models/2026-12-22-pc-1-device-cache/](models/2026-12-22-pc-1-device-cache/README.md) | #130: select the GPU only when it changes. `ulie bench` before/after: Qwen3-0.6B BF16 decode 35-46 -> 80-81 tok/s, Qwen2.5-3B BF16 18-20 -> 27-30 tok/s, serve-8 up to 2x | 2026-12-22 |
| [models/2026-12-25-pc-1-decode-graphs/](models/2026-12-25-pc-1-decode-graphs/README.md) | ST1 (#60): decode graphs off vs on, `ulie bench`, RTX A4000. Qwen3-0.6B BF16 decode 88 -> 103 tok/s, serve-8 468 -> 564; Qwen2.5-3B BF16 29.6 -> 31.8; FP32 no clear gain | 2026-12-25 |
| [models/2026-12-25-pc-1-int8-kv/](models/2026-12-25-pc-1-int8-kv/README.md) | ST2 (#70): int8 KV vs FP32 KV, RTX A4000: quality, ten layouts, memory, speed. Qwen3-0.6B: same token at 1,024 of 1,024 steps, 2.64x smaller, decode 7% slower | 2026-12-25 |
| [models/2026-12-29-pc-2-batch-effect/](models/2026-12-29-pc-2-batch-effect/README.md) | T69 (#70): the same prompt alone and in a batch, Qwen3-0.6B, RTX 3050. Top-20 log-probabilities change by up to 6e-5 (FP32 weights and KV) and 0.05-0.3 nats (int8 KV or BF16 weights); the vendor GEMM's last bits depend on the number of rows | 2026-12-29 |
| [models/2026-12-29-int8-weights-quality/](models/2026-12-29-int8-weights-quality/README.md) | T50 (#58): INT8 weights (T39) against BF16, Qwen3-0.6B, WikiText-2: mean KL 0.0009 nats, same best token at 98.4% of 8,192 positions (CPU); short run on the RTX 3050 | 2026-12-29 |
| [models/2026-12-30-int4-gguf-quality/](models/2026-12-30-int4-gguf-quality/README.md) | T50 (#58): GPTQ and AWQ INT4 (Qwen2.5-0.5B) and GGUF Q8_0 and Q4_K_M (Qwen3-0.6B) against BF16, CPU, 2,048 positions: same best token at 80%, 77%, 98% and 87% | 2026-12-30 |

Add a row for every new results folder.
