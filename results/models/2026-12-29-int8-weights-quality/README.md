# INT8 weights: distance from BF16 (2026-12-29)

**Owner:** Santhosh · **Task:** T50 ([#58](https://github.com/2sandy-glitch/ulie/issues/58)), first subject T39 ·
**Tool:** [ulie-quality](../../../tools/quality/README.md)

Qwen3-0.6B with `int8` weights against its `bf16` original (the checkpoint's own type), on
WikiText-2 raw, test split. Chunks of 512 tokens, the last 256 of each scored. There is no pass bar
yet: Santhosh sets it (D27).

| | CPU, 32 chunks | `pc-2` (RTX 3050), 8 chunks |
|---|---|---|
| Positions scored | 8,192 | 2,048 |
| KL mean (nats) | **0.00091** ± 0.00003 | **0.00102** ± 0.00005 |
| KL median / p99 / max | 0.00056 / 0.0060 / 0.075 | 0.00067 / 0.0058 / 0.033 |
| Same best token | 98.35% | 98.29% |
| Different best token | 135, 6 of them near-ties | 35, 1 of them a near-tie |
| Original's lead there (logits) | median 0.033, max 0.32 | median 0.052, max 0.20 |
| Perplexity, BF16 / INT8 | 19.191 / 19.169 | 25.099 / 25.048 |
| Change in nats per token | -0.0012 ± 0.0006 | -0.0021 ± 0.0014 |
| BF16 against itself | 0, 100% (512 positions) | 0, 100% |

± is one standard error. The columns read different chunks. On the same 8 chunks the CPU gives a
mean KL of 0.00094 and the same 98.29%.

- INT8 changes the best token at 1 position in 60, and only where the original was undecided: its
  best token never led by more than 0.32 logits there.
- Perplexity does not show the damage; INT8 even scores slightly better. The KL divergence does.
- For scale: crude round-to-nearest 4-bit weights give a mean KL of about 0.2 in the same test.

## Limits

- The `pc-2` run is short and was made with a build from before the commits (the JSON says
  `unknown`). The full run of 128 chunks on that card is still to be done.
- English encyclopedia text only, one small model, no speed numbers.

## Repeat it

[tools/quality/README.md](../../../tools/quality/README.md#run-it) has the text and both commands. Add
`--chunks 32` with `--device cpu` for the first column, `--chunks 8` with `--device cuda:0` for the
second. Every setting is in [cpu-32-chunks.json](cpu-32-chunks.json) and
[pc-2-8-chunks.json](pc-2-8-chunks.json).
