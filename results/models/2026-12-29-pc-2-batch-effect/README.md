# The same prompt alone and in a batch: int8 KV and BF16 weights (2026-12-29)

**Owner:** Santhosh · **Machine:** `pc-2` · **Task:** T69, ST2 ([#70](https://github.com/2sandy-glitch/ulie/issues/70)) · **Numbers:** [results.json](results.json)

In the v0.2 feature check, "The capital of France is" got one text alone and another beside other
prompts, only with `gpu-kv-dtype int8`. These measurements look for the reason. Qwen3-0.6B, greedy,
24 tokens, the v0.2 program, log-probabilities from the API.

## How large the difference is

Alone against together, over the steps with the same context. "Change" is the largest change of a
log-probability of the 20 best tokens. "Gap" is log p(" France") - log p(" Italy") at the sixth token,
where the text of prompt 0 can turn; France wins when it is positive. The Hugging Face FP32 reference
has -0.0242 there.

| Weights | KV | Gap alone | Gaps seen in batches | Change, prompt 0 | Change, prompts 1-6 |
|---|---|---|---|---|---|
| FP32 | FP32 | -0.0242 | -0.0242 | 3.4e-5 | 5.5e-5 |
| FP32 | int8 | +0.0051 | -0.0441 to +0.0175 | 6.8e-2 | 1.1e-1 |
| BF16 | FP32 | -0.0262 | -0.0373 to **+0.0012** | 1.1e-1 | 2.5e-1 |
| BF16 | int8 | +0.0153 | -0.0338 to +0.0182 | 9.3e-2 | 3.1e-1 |

- BF16 weights with FP32 KV move as much as int8 KV, and turn the text of prompt 0 beside prompt 3 or 4.
  The feature check did not happen to run that batch.
- Prompts 1 to 6 never changed their text. Prompt 0 alone, repeated, always gives the same numbers.

## Where it comes from

One row of layer 0 (`v_proj` input of the last token of prompt 0) through the cuBLAS GEMM, in batches of 1 to 64
rows, the other rows random:

| GEMM | Different results of the same row | The result changes between | Largest difference |
|---|---|---|---|
| FP32 weights | 5 | 1 and 2, 16 and 17, 32 and 33, 56 and 57 rows | 3.0e-7 of the row's maximum |
| BF16 weights | 2 | 16 and 17, 35 and 36 rows | 1.1e-6 |

With the row count fixed, new random neighbours never changed the row (0 of 192 for each GEMM), and the first and the last
row gave the same result. So the last bits depend on how many rows a step has, not on what is in them.

NVIDIA documents this: by default, "matmul results may depend on the problem shape", because the library may select other
kernels or reduction schemes for other shapes ([cuBLAS documentation](https://docs.nvidia.com/cuda/cublas/index.html),
section 3.1.5, read on 2026-12-30). Its experimental batch-invariance mode removes the dependence, but only on GPUs with
compute capability 10.x, so not on this card (8.6).

| Check | Result |
|---|---|
| First difference in the forward (FP32 weights and KV, 7 prompts together) | The inputs of the layer 0 projections are equal; 4,807 of 5,120 numbers after `v_proj` differ, by up to 3.5e-7 of the maximum |
| `force-impl gemm:generic`, FP32 weights, FP32 and int8 KV, requests that start in one step | Alone and together give exactly the same log-probabilities, all 7 prompts, all pairs and copies |
| Neighbour with 12 different texts of one length, int8 KV, both requests starting in one step | 24 of 24 runs per weight type (12 with the same text) give the same numbers |
| The same prompt twice alone, the second time from the prefix cache | Changes by up to 1.1e-1 (BF16 weights, FP32 KV) and 1.5e-1 (BF16, int8 KV): no neighbour is needed |

## Not measured or not explained yet

- Not measured: the first difference with int8 KV layer by layer, how many KV codes change, whether undoing only those
  changes removes the difference, and a check of every written KV row against the CPU twin inside a batch. The tests
  `GpuBatchGolden` and the stricter `GpuEngineKv` compile but have not run on a GPU yet.
- With `gemm:generic` and requests that arrive in different steps, a difference remains: 5.2e-5 with FP32 KV, 6.9e-2 with
  int8 KV. The likely reason is that a step with a prefill in it sends decode tokens through the prefill attention
  kernel, which sums in another order. This was not isolated.
- Without control over the start step, the runs with ten neighbour texts did not all agree with int8 KV. The
  controlled runs above did.

## Conditions

RTX 3050 laptop, 6 GB (sm_86), driver 617.71, WSL2, CUDA 13.5, `kv-cache-mib 512`. The GEMM and first-difference numbers
come from a one-off program linked with the v0.2 libraries; its forward gave the bits of `forward_paged` in all four
configurations (12 steps each).
