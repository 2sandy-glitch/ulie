# Qwen2.5-3B on the RTX A4000 (2026-12-11)

**Owner:** Santhosh · **Machine:** `pc-1` · **Numbers:** [bench.json](bench.json)

`ulie bench` on Qwen2.5-3B-Instruct (FP32, 12.4 GB of weights: the largest model that fits on a
16 GB card in FP32). Measured during T29 on the `feat/T29-bench` branch, before v0.1.0; every
scenario passed its correctness gate against the Hugging Face reference for this model. Another
service shared the GPU (`other_load: true`).

| Scenario | Result | % of roofline |
|---|---|---|
| Device limits | 310.1 GB/s, 9.75 TFLOP/s FP32 | |
| kernel.add / silu_mul / rms_norm | 306.3 / 308.0 / 210.3 GB/s | 98.8 / 99.3 / 67.8 |
| decode-b1 | **22.9 tok/s**, 43.6 ms per token, TTFT 134 ms | **91.3** |
| prefill-512 | 954 tok/s, TTFT 537 ms | 55.0 |
| serve-8 | 119.2 tok/s, ITL p50 58.8 / p95 60.8 / p99 66.4 ms | |

The larger model uses the bandwidth better than Qwen3-0.6B (91.3% against 63.6% for decode-b1 in
[v0.1.0](../../v0.1.0/README.md)): bigger GEMMs, less per-step overhead per byte of weights.

A re-run on 2026-12-14 with the card at 94-96 C gave decode-b1 19.7 tok/s (76.5%); see
[the vLLM comparison](../../comparisons/2026-12-14-pc-1-vllm/README.md).
