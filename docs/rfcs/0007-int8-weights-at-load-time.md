# RFC-0007: INT8 weights made at load time

| Field | Value |
|---|---|
| State | Review |
| Author | Santhosh (drafted with an AI coding agent) |
| Created | 2026-12-24 |
| Last updated | 2026-12-24 |
| Target release | v0.2.0 |
| Affects | config key `gpu-weight-dtype`, models/gpu, backends/cuda, ops registry (one entry) |
| Changes decisions | none; it is the fallback D47 names |
| Pull request / tracking issue | #50 (task T39) |

## Summary
`gpu-weight-dtype int8` quantises the layer projections of a BF16, FP16 or FP32 checkpoint to INT8
while it is uploaded. The embedding and the LM head stay in 16 bits. By size, Mistral-7B then needs
about 8 GB of GPU memory for its weights instead of about 14.5 GB.

## Motivation
Mistral-7B in 16 bits leaves almost no room for a KV cache on the 16 GB development card, and the
desktop side of that machine holds part of the memory. D47 names INT8 weight-only as the fallback.

### Goals
- Run a 7B checkpoint on a 16 GB card without a separate conversion step.
- Keep activations, sums and the KV cache in FP32, so only the weights change.

### Non-goals
- INT4 (T45-T49), reading Q8_0 GGUF files on the GPU, quantised activations, speed tuning.

## Proposal
`gpu-weight-dtype` accepts `int8`. `auto` never picks it, because it is lossy.

## Design details
| Item | Choice |
|---|---|
| Format | Groups of 32 values along a weight row, one FP16 scale per group: 34 bytes for 32 weights. The rounding rule of GGUF's Q8_0 (`scale = max abs / 127`) |
| Layout | Values and scales in two arrays, rows padded to whole groups, so the GPU reads each array with aligned loads |
| Where | `models/quantize_q8.{h,cpp}` on the host, some rows at a time, on the ST9 upload path |
| Small steps | `gemm_q8` multiplies straight from the packed weights and sums in FP32 |
| Over 32 tokens | `dequant_q8` widens rows into a 32 MB scratch buffer and the FP32 GEMM runs |
| Not quantised | Embedding, LM head, norms, biases |

### Portability (D23, D31)
| Question | Answer |
|---|---|
| Which backends and devices does it support? | CUDA and HIP, any device; no INT8 instructions are needed |
| What is the fallback on a device without that capability? | Not needed; the CPU backend ignores the key |
| Any vendor calls? Only in `src/backends/`? | Yes, only there |
| Any warp-size or lane-mask assumptions? | None; block sums use `gpu_compat.h` |
| Windows, macOS, arm64 concerns? | None |

## Test plan
| Test | Level | Oracle | Runs in |
|---|---|---|---|
| `QuantizeQ8.*` | unit | half a step per value | CPU CI |
| `GpuQ8.*` | kernel | CPU twin (bit for bit) and double-precision product | owner machine |
| `GpuLlamaModel.Int8WeightsEqualTheCpuOnDequantisedWeights` | unit | CPU model on the dequantised weights | owner machine |
| `GpuW16Golden` with INT8 | golden, report only | Hugging Face ids | owner machine |

- Golden fixtures or tolerance changes needed? No. A pass rule for lossy weights is Santhosh's to set.

## Rollout and compatibility
Off by default. An additive value for an existing key.

## Drawbacks and risks
| Risk | Effect | Mitigation |
|---|---|---|
| Quantised logits differ from FP16 | Some greedy tokens may change | Reported against Hugging Face; never the default |
| Quantising takes time at start-up | Slower load than BF16 | To measure in T39 |

## Alternatives considered
| Option | Pros | Cons |
|---|---|---|
| One scale per row | Smaller, simpler | Larger error when a row holds outliers |
| Q8_0 GGUF blocks (scale next to its values) | Same bytes as the file | 34-byte blocks are not aligned for GPU loads; needs a GGUF file |
| LM head in INT8 too | A little less memory | More rounding in the layer that decides the token |
| **Groups of 32, split arrays** | Q8_0's rounding, aligned reads | Two pointers per matrix |

## Prior art
GGUF Q8_0 in llama.cpp (block size and rounding rule).

## Unresolved questions
- The pass rule for INT8 models (greedy agreement, KL divergence or perplexity).

## Decision
<Filled in by Santhosh only.>

| Field | Value |
|---|---|
| Outcome | |
| Date | |
| Reason | |
| Recorded as | |

## History
| Date | Change |
|---|---|
| 2026-12-24 | Opened for review with the INT8 weights pull request |
