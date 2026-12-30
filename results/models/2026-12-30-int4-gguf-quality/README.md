# INT4 checkpoints and GGUF files: distance from the original (2026-12-30)

**Owner:** Santhosh · **Task:** T50 ([#58](https://github.com/2sandy-glitch/ulie/issues/58)), subjects T44 and T46 ·
**Tool:** [ulie-quality](../../../tools/quality/README.md)

Five quantised models against the `bf16` checkpoint of the same model, on the CPU. WikiText-2 raw,
test split, 8 chunks of 512 tokens, the last 256 of each scored. This is a short run. There is no
pass bar yet: Santhosh sets it (D27).

**Qwen2.5-0.5B-Instruct**

| | INT8, made by ULIE (T39) | GPTQ INT4 | AWQ INT4 |
|---|---|---|---|
| Positions scored | 2,048 | 2,048 | 2,048 |
| KL mean (nats) | **0.00065** ± 0.00002 | **0.174** ± 0.007 | **0.193** ± 0.008 |
| KL median / p99 / max | 0.00045 / 0.0043 / 0.026 | 0.10 / 1.3 / 8.5 | 0.13 / 1.3 / 3.4 |
| Same best token | 98.49% | 79.74% | 76.90% |
| Different best token | 31, no near-ties | 415, no near-ties | 473, no near-ties |
| Original's lead there (logits) | median 0.033, max 0.14 | median 0.32, max 5.3 | median 0.32, max 5.3 |
| Perplexity, BF16 / quantised | 16.41 / 16.42 | 16.41 / 19.41 | 16.41 / 20.05 |
| Change in nats per token | +0.0006 ± 0.0011 | +0.168 ± 0.024 | +0.200 ± 0.021 |

**Qwen3-0.6B**

| | GGUF Q8_0 | GGUF Q4_K_M |
|---|---|---|
| Positions scored | 2,048 | 2,048 |
| KL mean (nats) | **0.00229** ± 0.00009 | **0.069** ± 0.004 |
| KL median / p99 / max | 0.0014 / 0.016 / 0.044 | 0.042 / 0.47 / 6.7 |
| Same best token | 97.90% | 87.06% |
| Different best token | 43, no near-ties | 265, no near-ties |
| Original's lead there (logits) | median 0.074, max 0.30 | median 0.23, max 2.7 |
| Perplexity, BF16 / quantised | 25.10 / 25.13 | 25.10 / 25.79 |
| Change in nats per token | +0.0011 ± 0.0012 | +0.027 ± 0.015 |

± is one standard error. Both models read the same tokens.

- INT4 costs these small models a lot: GPTQ changes the best token at 20% of the positions and AWQ
  at 23%, also where the original was sure (its lead was up to 5.3 logits). Q4_K_M changes 13%.
- ULIE's INT8 weights stay close on a second model too.
- Q8_0 is further away than ULIE's INT8 weights of the same model on the same chunks (mean KL
  0.00094, same best token 98.29%), although both round in groups of 32 with an FP16 scale. Two
  differences are known. Q8_0 also stores the embedding, which is the LM head here, in 8 bits. And
  its projections are not simply the BF16 checkpoint rounded: in 21 of them (layers 0, 14 and 27) the
  relative error against that checkpoint is 0.9-1.0%, where the rounding rule alone gives 0.5-0.6%.
  How much each adds was not measured.

## Checked without ULIE

The same KL was computed from the Hugging Face model code (transformers 5.27.1, torch 2.16.0, FP32,
CPU) with the INT4 weights unpacked by `tools/int4/dequant_reference.py`, on the first three chunks.
Mean KL in nats, with the unlikely tokens in one lump as in ULIE's reference file:

| Chunk | GPTQ, independent | GPTQ, report | AWQ, independent | AWQ, report |
|---|---|---|---|---|
| 1 | 0.174604 | 0.174605 | 0.158285 | 0.158285 |
| 2 | 0.156491 | 0.156491 | 0.182962 | 0.182962 |
| 3 | 0.181929 | 0.181929 | 0.199842 | 0.199841 |

So the damage is in the checkpoints, not in ULIE. Without the lump the means are 1.6% higher.

## Limits

- CPU only, where the weights are widened to FP32. No GPU has run these INT4 checkpoints yet.
- 2,048 positions of English encyclopedia text and two small models. Larger models are not measured.
- No speed numbers.

## Repeat it

[tools/quality/README.md](../../../tools/quality/README.md#run-it) has the text and the commands: one
`reference` pass per original with `--weights bf16 --chunks 8`, then `compare` with `--weights int8`,
`int4` or `gguf`. The files are pinned in `src/models/manifests/`. Every setting is in the reports:
[qwen2.5-0.5b-int8.json](qwen2.5-0.5b-int8.json),
[qwen2.5-0.5b-gptq-int4.json](qwen2.5-0.5b-gptq-int4.json),
[qwen2.5-0.5b-awq.json](qwen2.5-0.5b-awq.json),
[qwen3-0.6b-q8_0.json](qwen3-0.6b-q8_0.json),
[qwen3-0.6b-q4_k_m.json](qwen3-0.6b-q4_k_m.json).
