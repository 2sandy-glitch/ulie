# Domain 4: LLM inference fundamentals

**Priority:** Critical · **Status:** ✅ researched 2026-11-24 (draft, awaiting owner review) · **Feeds PRD sections:** Architecture; Non-functional (performance); Functional (sampling, stop conditions); Testing and benchmarking

Scope as given: [brief.md, domain 4](../brief.md). This note holds the analysis.

## Plain-English summary
- An LLM answers in two phases. **Prefill** reads the whole prompt at once. It is a big matrix
  multiply, so it is limited by the GPU's **compute** (FLOPs). **Decode** makes one token at a
  time. Each step re-reads all the weights to produce one token per sequence, so it is limited by
  **memory bandwidth** (GB/s).
- **Arithmetic intensity** = FLOPs done per byte read. A GPU has a "ridge point" (its peak FLOPs ÷
  its bandwidth), about 130 to 400 FLOPs/byte on our candidate GPUs. Single-user decode sits near
  1 FLOP/byte, far below the ridge. That is why batching many users together is the main way to
  speed up decode.
- A quick ceiling for decode: **tokens/s ≤ bandwidth ÷ bytes read per step**. For Qwen2.5-1.5B in
  fp16 (about 3.1 GB of weights), that is about 97 tokens/s on an L4, 104 on a T4 and 660 on an A100.
- The latency metrics (TTFT, TPOT, ITL, end-to-end latency, goodput) are defined **in code** by the
  vLLM and SGLang benchmark scripts. Both measure at the client. Both use TPOT = (latency − TTFT) ÷
  (tokens − 1). They differ in small ways that matter (how ITL treats a chunk that carries several
  tokens, and how goodput counts failed requests). We should copy their definitions exactly.
- Sampling (temperature, top-k, top-p, min-p, penalties) and stop rules (EOS, stop strings, max
  tokens) are simple maths. The hard parts are doing them on the GPU without sorting, and matching
  stop strings that cross token boundaries while streaming.
- Multi-token decoding (speculative decoding, EAGLE, multi-token prediction) helps most when the
  GPU is memory-bound, that is at low batch. The engine should allow "several tokens per sequence
  per step" in its interfaces from day one, and add the feature later.
- **R2 (own kernels or reuse):** the evidence supports a split. Reuse vendor libraries for the
  compute-bound GEMM. Write our own kernels for the simple memory-bound parts (norms, RoPE,
  activations, sampling, paged-decode attention), where the roofline gives a clear target and the
  learning value is high. Put every kernel behind one interface and keep a mature library
  (FlashInfer, FlashAttention) as the baseline and fallback where one exists. Confidence: medium-high.

## Questions to answer
- Prefill vs decode: work done, bottlenecks, how each scales with batch and length
- Compute-bound vs memory-bound; arithmetic intensity; roofline for our target GPUs
- Definitions we will use for TTFT, TPOT, ITL, end-to-end latency (align with vLLM/SGLang benchmark tools)
- Sampling methods and stopping conditions
- Multi-token decoding options (speculative, multi-token prediction) and where they fit
- (Added) What this means for R2: which kernels are worth writing ourselves and which should be reused

## Sources to start from
Primary sources used (all checked 2026-11-24 unless marked):

| Source | Used for |
|---|---|
| Williams, Waterman, Patterson, "Roofline: an insightful visual performance model", CACM 2009 ([doi](https://doi.org/10.1145/1498765.1498785)) | Roofline model |
| Yu et al., "Orca", OSDI 2022 ([paper](https://www.usenix.org/conference/osdi22/presentation/yu)) | Iteration-level (continuous) batching |
| Kwon et al., "PagedAttention / vLLM", SOSP 2023 ([arXiv 2309.06180](https://arxiv.org/abs/2309.06180)) | KV cache, memory-bound decode |
| Zhong et al., "DistServe", OSDI 2024 ([arXiv 2401.09670](https://arxiv.org/abs/2401.09670)) | Goodput definition, prefill/decode interference |
| Patel et al., "Splitwise" ([arXiv 2311.18677](https://arxiv.org/abs/2311.18677)) | Prefill vs decode phase characteristics |
| Agrawal et al., "Sarathi-Serve" ([arXiv 2403.02310](https://arxiv.org/abs/2403.02310)) | Chunked prefill, stall-free batching |
| Yuan et al., "LLM Inference Unveiled: Survey and Roofline Model Insights" ([arXiv 2402.16363](https://arxiv.org/abs/2402.16363)) | Roofline applied to LLM layers |
| Dao et al., FlashAttention ([2205.14135](https://arxiv.org/abs/2205.14135)), FlashAttention-2 ([2307.08691](https://arxiv.org/abs/2307.08691)) | Prefill attention, IO-awareness |
| Leviathan et al. ([2211.17192](https://arxiv.org/abs/2211.17192)); Chen et al. ([2302.01318](https://arxiv.org/abs/2302.01318)) | Speculative decoding / sampling |
| Medusa ([2401.10774](https://arxiv.org/abs/2401.10774)); EAGLE ([2401.15077](https://arxiv.org/abs/2401.15077)); EAGLE-3 ([2503.01840](https://arxiv.org/abs/2503.01840)); Lookahead ([2402.02057](https://arxiv.org/abs/2402.02057)) | Multi-token decoding methods |
| Gloeckle et al., multi-token prediction ([2404.19737](https://arxiv.org/abs/2404.19737)); DeepSeek-V3 report ([2412.19437](https://arxiv.org/abs/2412.19437)) | Multi-token prediction (MTP) |
| Holtzman et al., nucleus sampling ([1904.09751](https://arxiv.org/abs/1904.09751)); Nguyen et al., min-p ([2407.01082](https://arxiv.org/abs/2407.01082)) | Sampling methods |
| vLLM `vllm/benchmarks/serve.py` and `vllm/benchmarks/lib/endpoint_request_func.py` ([main](https://github.com/vllm-project/vllm/tree/main/vllm/benchmarks), release v0.34.0) | Benchmark metric definitions |
| vLLM metrics design doc ([docs](https://docs.vllm.ai/en/latest/design/metrics/)) | Server-side Prometheus metrics |
| vLLM `vllm/sampling_params.py` ([main](https://github.com/vllm-project/vllm/blob/main/vllm/sampling_params.py)) | Sampling and stop parameters |
| SGLang `python/sglang/benchmark/serving.py`, `goodput.py`, bench_serving guide ([repo](https://github.com/sgl-project/sglang/tree/main/python/sglang/benchmark), [guide](https://github.com/sgl-project/sglang/blob/main/docs/docs/developer_guide/bench_serving.mdx), release v0.5.23) | Benchmark metric definitions |
| NVIDIA spec pages: [T4](https://www.nvidia.com/en-us/data-center/tesla-t4/), [L4](https://www.nvidia.com/en-us/data-center/l4/), [A10](https://www.nvidia.com/en-us/data-center/products/a10-gpu/), [A100](https://www.nvidia.com/en-us/data-center/a100/), [H100](https://www.nvidia.com/en-us/data-center/h100/) | Roofline numbers |
| AMD: [MI300X data sheet](https://www.amd.com/content/dam/amd/en/documents/instinct-tech-docs/data-sheets/amd-instinct-mi300x-data-sheet.pdf), [RX 7900 XTX page](https://www.amd.com/en/products/graphics/desktops/radeon/7000-series/amd-radeon-rx-7900xtx.html) | Roofline numbers |
| [FlashAttention README](https://github.com/Dao-AILab/flash-attention), [FlashInfer README](https://github.com/flashinfer-ai/flashinfer), [llama.cpp ggml-cuda](https://github.com/ggml-org/llama.cpp/tree/master/ggml/src/ggml-cuda) | Kernel library coverage (R2) |
| Qwen2.5-1.5B-Instruct [config.json](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct/blob/main/config.json) | Worked examples |

Current releases (GitHub "latest release" API, checked 2026-11-24): vLLM v0.34.0, SGLang v0.5.23,
TensorRT-LLM v1.3.0, FlashAttention v2.8.3.post2, FlashInfer v0.7.5.post1, Triton v3.9.0.

## Findings

### F1. Prefill and decode do different work
| | Prefill (prompt processing) | Decode (token generation) |
|---|---|---|
| Input per sequence per step | All S prompt tokens at once | 1 new token (or k with speculative decoding) |
| Main operation | GEMM: [S × d] × [d × d'] | GEMV-like: [B × d] × [d × d'], B = batch size |
| Attention | S queries against S keys (causal), O(S²) work | 1 query against all C cached keys, O(C) work |
| KV cache | Written (created) for all S tokens | Read in full, 1 new entry appended |
| Bottleneck | Compute (tensor-core FLOPs) | Memory bandwidth (weights + KV read every step) |
| Drives which metric | TTFT | TPOT / ITL |
| Scales with | Prompt length (linear for GEMMs, quadratic for attention) | Number of steps = output length; step cost grows with batch × context (KV reads) |

Sources: Splitwise and DistServe both measure this split and build systems around it
([2311.18677](https://arxiv.org/abs/2311.18677), [2401.09670](https://arxiv.org/abs/2401.09670)).
Orca's iteration-level scheduling exists because decode steps are short and uniform, so new
requests can join between steps ([Orca](https://www.usenix.org/conference/osdi22/presentation/yu)).
Sarathi-Serve shows that one long prefill in a batch stalls everyone's decode, which is why
chunked prefill exists ([2403.02310](https://arxiv.org/abs/2403.02310)). Scheduling details belong
to domain 6.

Step-by-step, one request:
1. Tokenize the prompt (CPU).
2. Prefill: run all prompt tokens through every layer; write K and V for each token into the cache.
3. Take the logits of the **last** prompt position; sample token 1. This is the first token (TTFT).
4. Decode loop: feed the last token, read the whole KV cache, append one K/V entry, sample the next
   token, detokenize, check stop conditions, stream it.
5. Stop: free the KV blocks, send the final message with usage counts.

### F2. Arithmetic intensity and the roofline
Roofline model ([Williams et al. 2009](https://doi.org/10.1145/1498765.1498785)): attainable
FLOP/s = min(peak FLOP/s, bandwidth × arithmetic intensity). The **ridge point** = peak ÷
bandwidth. Below it a kernel is memory-bound; above it, compute-bound.

Arithmetic intensity (AI) of the main LLM operations, fp16 (2 bytes per value). Derived here from
first principles; the same analysis is in [2402.16363](https://arxiv.org/abs/2402.16363):

| Operation | FLOPs | Bytes moved (dominant) | AI (FLOP/byte) |
|---|---|---|---|
| Linear layer, M tokens × weight K×N | 2·M·K·N | 2·K·N (weights) when M ≪ K, N | **≈ M** (tokens in the batch) |
| Decode attention, GQA group size g | 2·2·g per K/V element pair | 2 bytes per K or V element | **≈ g** (fp16 KV); ≈ 2g with fp8 KV |
| Prefill attention (FlashAttention, tiled) | O(S²·d) | O(S·d) per tile pass | high: compute-bound for long S |
| RMSNorm, RoPE, SiLU×mul, residual add | a few per element | read + write each element | **< 1**: always memory-bound |
| Weight-only int4 linear (decode) | 2·M·K·N | 0.5·K·N | ≈ 4·M |

What this means:
- Decode linear layers have AI ≈ batch size. They stay memory-bound until the batch reaches the
  ridge point (about 130 to 400 on our GPUs, table F3). Real batches rarely get there, because KV
  memory runs out first.
- Decode attention never becomes compute-bound by batching. Each sequence reads its own KV.
  Its AI is fixed by the GQA group size (Qwen2.5-1.5B: 12 query heads ÷ 2 KV heads = 6).
- Elementwise ops are always memory-bound. The only way to speed them up is to move fewer bytes:
  **fuse** them (e.g. residual-add + RMSNorm in one pass).
- Quantising weights speeds up decode almost in proportion to bytes saved, because decode is
  bandwidth-bound (domain 7).

### F3. Roofline numbers for the candidate GPUs
Peak dense (no sparsity) FP16 tensor/matrix throughput and memory bandwidth, from vendor pages
(checked 2026-11-24). NVIDIA's L4 and H100 pages show figures **with sparsity**; the dense value is
half (the L4 page says so explicitly). Ridge point = dense FP16 ÷ bandwidth.

| GPU | Memory | Bandwidth | FP16 dense tensor | Ridge (FLOP/B) | Decode ceiling, Qwen2.5-1.5B fp16, batch 1 | Source |
|---|---|---|---|---|---|---|
| NVIDIA T4 (Turing, SM 7.5) | 16 GB GDDR6 | 320 GB/s | 65 TFLOPS | ~203 | ~104 tok/s | [T4](https://www.nvidia.com/en-us/data-center/tesla-t4/) |
| NVIDIA L4 (Ada, SM 8.9) | 24 GB | 300 GB/s | 121 TFLOPS (242 sparse); FP8 242 dense | ~403 | ~97 tok/s | [L4](https://www.nvidia.com/en-us/data-center/l4/) |
| NVIDIA A10 (Ampere, SM 8.6) | 24 GB GDDR6 | 600 GB/s | 125 TFLOPS | ~208 | ~194 tok/s | [A10](https://www.nvidia.com/en-us/data-center/products/a10-gpu/) |
| NVIDIA A100 80GB SXM (SM 8.0) | 80 GB HBM2e | 2,039 GB/s (PCIe: 1,935) | 312 TFLOPS | ~153 | ~660 tok/s | [A100](https://www.nvidia.com/en-us/data-center/a100/) |
| NVIDIA H100 SXM (Hopper, SM 9.0) | 80 GB | 3,350 GB/s | ~989 TFLOPS (1,979 sparse) | ~295 | ~1,080 tok/s | [H100](https://www.nvidia.com/en-us/data-center/h100/) |
| AMD MI300X (CDNA 3) | 192 GB HBM3 | 5,300 GB/s (theoretical) | 1,307.4 TFLOPS (2,614.9 sparse) | ~247 | ~1,700 tok/s | [MI300X data sheet](https://www.amd.com/content/dam/amd/en/documents/instinct-tech-docs/data-sheets/amd-instinct-mi300x-data-sheet.pdf) |
| AMD RX 7900 XTX (RDNA 3) | 24 GB GDDR6 | 960 GB/s | ~123 TFLOPS matrix (61.4 vector) | ~128 (matrix) | ~310 tok/s | [AMD page](https://www.amd.com/en/products/graphics/desktops/radeon/7000-series/amd-radeon-rx-7900xtx.html) (via search result; page fetch timed out) |
| Owner's CPU (Ryzen 7 7735HS, Zen 3+, AVX2, no AVX-512) | 14 GB system RAM | ~77 GB/s theoretical if dual-channel DDR5-4800 (**unverified**; must be measured) | ~1 TFLOPS FP32 estimate (8 cores × 32 FLOP/cycle × ~4 GHz, **unverified**) | ~13 | ~25 tok/s fp16 weights, ~12 fp32 (estimate) | `lscpu` on the dev machine |

Notes:
- Decode ceiling = bandwidth ÷ 3.09 GB. Qwen2.5-1.5B: 28 layers, hidden 1536, 12 heads, 2 KV heads,
  FFN 8960, vocab 151,936, tied embeddings ([config.json](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct/blob/main/config.json),
  checked 2026-11-24). Non-embedding weights ≈ 1.31 B (2.62 GB fp16); the LM head reads the
  151,936 × 1,536 embedding matrix (0.47 GB) each step. Total ≈ 3.09 GB per decode step, matching
  the draft PRD's worked example.
- These are ceilings. Real kernels reach a fraction of spec bandwidth; T4 also clocks down at its
  70 W limit. Typical achieved copy bandwidth is commonly reported at 70-90% of spec
  (**unverified**; the [benchmark protocol](../../design-history/benchmarking.md) already requires a measured copy
  benchmark per GPU, which is the right fix).
- The dev machine reports 8 cores / 16 threads (`lscpu`, 2026-11-24), not the 6 cores in the
  README constraints. Worth correcting in the README.
- T4 has no BF16 tensor cores (FP16 only). Qwen2.5 ships BF16 weights; on T4 we must run FP16 and
  watch for overflow (FlashAttention README states bf16 needs Ampere or newer,
  [README](https://github.com/Dao-AILab/flash-attention), checked 2026-11-24).

### F4. Worked numbers: where the batch stops helping
Qwen2.5-1.5B fp16 on an L4. KV per token = 2 × 28 layers × 2 KV heads × 128 dims × 2 bytes =
28,672 bytes.

| Case | Bytes per step | FLOPs per step | Memory time | Compute time (121 TF) | Bound by |
|---|---|---|---|---|---|
| Decode, B=1, context 1k | 3.09 GB + 0.03 GB | ~3.1 GFLOP | ~10.4 ms | ~0.03 ms | Memory (≈96 tok/s) |
| Decode, B=64, context 1k | 3.09 + 1.83 GB | ~197 GFLOP | ~16.4 ms | ~1.6 ms | Memory (≈3,900 tok/s total) |
| Prefill, 512-token prompt | ~3.1 GB | ~1.34 TFLOP (2 × 1.31 B × 512) | ~10 ms | ~11 ms | Balanced, tips to compute as S grows |
| Prefill, 4,096-token prompt | ~3.1 GB | ~10.7 TFLOP + attention | ~10 ms | ~90 ms | Compute |

Lessons for the design:
- Batching gives 40× more tokens per step for only ~1.6× the step time here. This is why
  continuous batching is the core throughput feature (NFR-P3).
- At B=64 the KV read (1.83 GB) is already 60% of the weight read. At large batch and long context
  the **attention kernel**, not the GEMMs, dominates decode time. This makes the paged-decode
  attention kernel the most important hand-written kernel in the engine.
- Prefill crosses the ridge at roughly a few hundred tokens on an L4. One long prompt costs as much
  as many decode steps, which is the case for chunked prefill.

### F5. Latency metrics, exactly as the benchmark tools compute them
Both tools measure at the **client**, with `time.perf_counter()` around a streaming HTTP request.
Read from source on 2026-11-24 (vLLM main ≈ v0.34.0; SGLang main ≈ v0.5.23).

| Metric | vLLM `vllm bench serve` ([serve.py](https://github.com/vllm-project/vllm/blob/main/vllm/benchmarks/serve.py), [endpoint_request_func.py](https://github.com/vllm-project/vllm/blob/main/vllm/benchmarks/lib/endpoint_request_func.py)) | SGLang `sglang.benchmark.serving` ([serving.py](https://github.com/sgl-project/sglang/blob/main/python/sglang/benchmark/serving.py), [goodput.py](https://github.com/sgl-project/sglang/blob/main/python/sglang/benchmark/goodput.py)) |
|---|---|---|
| Start time | Just before the HTTP request is sent. With `--max-concurrency`, time waiting for a client slot is recorded separately as `client_queue_time` | Just before the request is sent |
| **TTFT** | Arrival of the first SSE chunk that has `choices`, **even if its text is empty** (e.g. a special token) | First chunk with non-empty text |
| **ITL** | Gap between consecutive chunks. A chunk carrying several tokens counts as **one** gap (not split) | OpenAI-style backends: gap between chunks. Native SGLang backend: chunk gap ÷ new tokens in that chunk, repeated per token |
| **TPOT** (per request) | (e2e latency − TTFT) ÷ (output tokens − 1); only requests with > 1 token enter TPOT stats | Same formula; doc calls it "token processing time after first token" |
| Output token count | `usage.completion_tokens` from the server if present, else re-tokenize the text | `completion_tokens` from server; also prints "retokenized" counts |
| **E2E latency (e2el)** | Time of last chunk − start | Same |
| **Goodput** | `--goodput ttft:<ms> tpot:<ms> e2el:<ms>`; good = met every listed SLO; goodput = good completed requests ÷ duration (req/s); single-token responses count TPOT = 0. Cites DistServe | Same keys and rule; also prints **SLO attainment** = good ÷ requests **sent** (failures count as misses) and attainment per metric |
| Percentiles | Default ttft, tpot, itl; configurable `--percentile-metrics` (also e2el) | mean / median / std / p90 / p95 / p99 (+ max ITL) |
| Throughput | Output tokens ÷ duration; request throughput; also peak output tok/s | Request, input, output, total token throughput |

Server-side (vLLM Prometheus, [metrics design doc](https://docs.vllm.ai/en/latest/design/metrics/),
checked 2026-11-24): `vllm:time_to_first_token_seconds`, `vllm:inter_token_latency_seconds` (one
sample per streamed output event), `vllm:request_time_per_output_token_seconds` (per finished
request, same formula as above), `vllm:e2e_request_latency_seconds`,
`vllm:request_queue_time_seconds`, `vllm:request_prefill_time_seconds`,
`vllm:request_decode_time_seconds`. The doc notes ITL and TPOT differ when one output carries
several tokens, as with speculative decoding.

Two definitions of goodput exist; we must say which:
- **DistServe paper:** the highest request rate at which a target share of requests (e.g. 90%)
  meets the SLOs ([2401.09670](https://arxiv.org/abs/2401.09670)). A capacity number found by sweeping rate.
- **Benchmark tools:** good requests per second at one given rate. SGLang's guide says to sweep
  `--request-rate` to recover the DistServe meaning
  ([guide](https://github.com/sgl-project/sglang/blob/main/docs/docs/developer_guide/bench_serving.mdx)).

Differences from the draft PRD ([../../prd/performance.md](../../prd/performance.md)): its TTFT
starts at "request received by the server", which is server-side; the tools are client-side. Its
goodput "requests/s meeting TTFT ≤ 2 s and TPOT ≤ 100 ms" matches the tools' form. Its ITL does not
say what happens to multi-token chunks.

### F6. Sampling
vLLM's `SamplingParams` ([source](https://github.com/vllm-project/vllm/blob/main/vllm/sampling_params.py),
checked 2026-11-24) is a good reference list, since our API is OpenAI-compatible:

| Group | Parameters (vLLM default) | What they do |
|---|---|---|
| Basic | `temperature` (1.0), `seed` (None), `n` (1) | Temperature 0 means greedy (argmax). Seed makes one request reproducible |
| Truncation | `top_k` (0 = off), `top_p` (1.0), `min_p` (0.0) | Keep the k most likely; keep the smallest set with total probability ≥ p ([nucleus](https://arxiv.org/abs/1904.09751)); keep tokens with prob ≥ min_p × max prob ([min-p](https://arxiv.org/abs/2407.01082)) |
| Penalties | `presence_penalty` (0), `frequency_penalty` (0), `repetition_penalty` (1.0) | OpenAI-style additive penalties, and the multiplicative CTRL-style penalty |
| Masks / bias | `logit_bias`, `allowed_token_ids`, `bad_words` | Edit logits before sampling |
| Structured output | `structured_outputs` (json, regex, choice, grammar) | Grammar-constrained token masks (domain 9) |
| Outputs | `logprobs`, `prompt_logprobs` | Return top log-probabilities |

Facts that affect the design:
- **Order matters.** Temperature changes which tokens survive top-p. Engines apply masks and
  penalties first, then temperature, then truncation, then the draw. The exact order in vLLM's V1
  sampler was not re-read for this note (**unverified**). We should fix one order, write it down
  and test it against Hugging Face `generate` for the same seed-free greedy cases.
- **GPU sampling without sorting.** A full sort of a 152k vocabulary per sequence per step is slow.
  FlashInfer provides sorting-free top-k, top-p and min-p kernels ([README](https://github.com/flashinfer-ai/flashinfer),
  [blog](https://flashinfer.ai/2025/03/10/sampling.html), checked 2026-11-24). vLLM uses
  FlashInfer's sampler when available and falls back to its own PyTorch/Triton path otherwise
  (e.g. on GPUs with ≤ 16 SMs) ([topk_topp_sampler.py](https://github.com/vllm-project/vllm/blob/main/vllm/v1/sample/ops/topk_topp_sampler.py),
  checked 2026-11-24).
- **Determinism is not guaranteed across batch sizes.** vLLM's docs state that batch size
  changes can alter outputs and logprobs are not stable
  ([spec decode docs](https://docs.vllm.ai/en/latest/features/speculative_decoding/), checked
  2026-11-24). Tests must compare greedy tokens with tolerance rules, not bit-exact logits, across
  batch sizes.

### F7. Stop conditions
From vLLM `SamplingParams` (checked 2026-11-24): `stop` (strings), `stop_token_ids`, `ignore_eos`
(False), `max_tokens` (16 in vLLM's internal default; the OpenAI server sets its own),
`min_tokens` (0), `include_stop_str_in_output` (False), `skip_special_tokens` (True).

| Condition | Checked on | Notes |
|---|---|---|
| EOS token(s) from the model's generation config | Token id | Some models have several EOS ids (e.g. Qwen2.5 `eos_token_id` 151645 in config; generation config may list more, **unverified**) |
| `stop_token_ids` | Token id | Cheap: check before detokenizing |
| `stop` strings | Detokenized text | A stop string can span several tokens. To stream safely, hold back up to (longest stop string − 1) characters before sending; vLLM keeps an `output_text_buffer_length` field for this |
| `max_tokens` | Count | Finish reason `length` |
| Context limit | Prompt + output ≥ max model length | Also `length` |
| `min_tokens` | Count | Suppresses EOS/stop until reached (mask the EOS logit) |
| Client disconnect, cancel, timeout | Server | Free KV at once (domain 11) |

Finish reasons must map to the OpenAI values (`stop`, `length`, plus errors).

### F8. Multi-token decoding
All of these try to produce more than one token per weight read, which only pays off while decode
is memory-bound (F4).

| Method | Needs | Output exactness | Fit for tinyserve |
|---|---|---|---|
| Speculative decoding with a draft model ([Leviathan](https://arxiv.org/abs/2211.17192), [Chen](https://arxiv.org/abs/2302.01318)) | A small model with the same tokenizer | Lossless via rejection sampling | Later; two models to load and schedule |
| N-gram / prompt lookup; suffix decoding | Nothing extra | Lossless | Best first step: no extra model, good on RAG/code/chat with repetition |
| Medusa heads ([2401.10774](https://arxiv.org/abs/2401.10774)) | Extra trained heads; tree attention | Lossless with rejection sampling; the paper's "typical acceptance" mode is lossy | Superseded in practice by EAGLE |
| EAGLE / EAGLE-3 ([2401.15077](https://arxiv.org/abs/2401.15077), [2503.01840](https://arxiv.org/abs/2503.01840)) | A small trained draft head per target model | Lossless | Strong; needs published EAGLE heads for our models |
| Multi-token prediction (MTP) ([Gloeckle](https://arxiv.org/abs/2404.19737), [DeepSeek-V3](https://arxiv.org/abs/2412.19437)) | A model trained with MTP modules | Lossless when used as drafts | Only for models that ship MTP weights |
| Lookahead decoding ([2402.02057](https://arxiv.org/abs/2402.02057)) | Nothing extra; Jacobi iterations | Lossless | Research interest; complex |

vLLM's docs (checked 2026-11-24) list EAGLE, MTP, draft model, n-gram and suffix decoding among
others. They say model-based methods give the largest latency cuts, gains are highest at low QPS,
the standard rejection sampler is lossless up to numerical precision, and pipeline parallelism did
not compose with speculative decoding as of vLLM ≤ 0.15.0
([docs](https://docs.vllm.ai/en/latest/features/speculative_decoding/)).

Engine-level consequence: verification of k draft tokens is a small **prefill** over k positions
on top of an existing KV cache. That is the same code path as chunked prefill. If the runtime
treats "number of new tokens per sequence in this step" as variable from the start, speculative
decoding fits later without a rewrite.

### F9. What existing engines do about kernels (evidence for R2)
| Engine / library | GEMM | Attention | Small ops, sampling | Source (checked 2026-11-24) |
|---|---|---|---|---|
| vLLM | cuBLAS via PyTorch; own/third-party quant GEMMs | Pluggable backends: FlashAttention, FlashInfer, Triton and others | Own CUDA/Triton ops; FlashInfer sampler when available | [topk_topp_sampler.py](https://github.com/vllm-project/vllm/blob/main/vllm/v1/sample/ops/topk_topp_sampler.py); backend list from vLLM docs (**not re-read in detail**) |
| llama.cpp (ggml) | Vendor BLAS for large batches **and** own quantised matmul (MMQ) tuned per arch, including CDNA and RDNA configs | Own FlashAttention kernels (`fattn-*`) | Own | [ggml-cuda dir](https://github.com/ggml-org/llama.cpp/tree/master/ggml/src/ggml-cuda); one CUDA source also built for HIP |
| FlashAttention 2 | – | Ampere/Ada/Hopper; **no Turing (T4)**, separate community repo for Turing; ROCm via Composable Kernel (MI200/MI300/MI355, RDNA 3/4) or Triton (aiter) | – | [README](https://github.com/Dao-AILab/flash-attention) |
| FlashInfer v0.7.5 | – | Paged/ragged attention, **SM 7.5 (T4) through Blackwell**, NVIDIA only per README; JIT plus prebuilt cubins; CUDA 12.9 / 13.0 / 13.4 | Sorting-free top-k/p, min-p; RMSNorm; fused activations | [README](https://github.com/flashinfer-ai/flashinfer) |

Facts that matter:
- Every serious engine reuses vendor GEMM for the big compute-bound matmuls, even llama.cpp,
  which writes almost everything else itself.
- llama.cpp proves a single developer-led project can own its attention and quantised-matmul
  kernels across NVIDIA and AMD from one CUDA/HIP source. It also shows the cost: per-architecture
  tuning files for each GPU family.
- No single attention library covers all our targets: FlashAttention 2 skips T4 (our free GPU);
  FlashInfer skips AMD; AMD needs CK or Triton-based kernels. A C++-only engine (D6) cannot easily
  call Triton/Python-JIT kernels; FlashInfer's C++ headers might be usable directly
  (**unverified**; it is now packaged as a Python JIT library).

## Options

### Metric definitions
| Option | Effort | Comparability | Notes |
|---|---|---|---|
| M1. Own definitions (draft PRD: server-side TTFT) | Low | Poor: numbers not comparable with vLLM/SGLang | Rejected |
| **M2. Copy vLLM's `bench serve` definitions exactly; also run SGLang's tool; expose server-side histograms with vLLM-style names** | Low | High; can run `vllm bench serve` against tinyserve directly since it speaks OpenAI API | Recommended |
| M3. Write our own load generator | Medium | Risky: subtle definition drift | Only if the tools cannot drive our server |

### R2: GPU kernels
| Option | Effort | Performance | Portability (T4 / L4 / AMD / CPU) | Learning value | Risk |
|---|---|---|---|---|---|
| K1. **All own kernels incl. GEMM** | Very high | GEMM likely 30-70% of cuBLAS for a long time (**estimate**) | Full control | Highest | Prefill and TTFT targets missed; months on GEMM alone |
| K2. **Earlier D7:** vendor GEMM; own attention, norms, RoPE, sampling, KV kernels | High | Decode near roofline is realistic for simple ops; prefill attention below FlashAttention for a long time (**estimate**) | Full; one CUDA/HIP source | High | Prefill attention is the hard part; no fallback if own kernel is slow or wrong |
| K3. **Brief:** reuse everything (cuBLAS + FlashAttention/FlashInfer + library sampling) | Low-medium | Best early numbers | Gaps: FA2 no T4, FlashInfer no AMD, Python-JIT packaging clashes with C++-only build (R1) | Low on kernels; shifts learning to runtime/scheduler | Engine becomes glue; weaker portfolio story for "inference engineer"; dependency churn (FlashInfer requires exact wheel matching) |
| K4. **Split by roofline class, all behind one kernel interface:** vendor GEMM; own memory-bound kernels (norms, RoPE, activations, residual fusion, KV write, sampling, paged-decode attention); prefill attention own as a learning step but with a library path (FlashInfer/FA on NVIDIA, CK/aiter-FA on AMD) as baseline and fallback where it builds | Medium-high | Library path guarantees competitive prefill; own decode kernels measurable against bandwidth roofline | Own kernels cover gaps (T4, AMD) where libraries don't; library used where it exists | High, and every own kernel has an honest comparison point | Two paths to test per op; mitigated by shared tests (CPU twin + library twin) |

## Recommendation

1. **Metrics (high confidence):** adopt vLLM `bench serve` definitions word for word (F5): client
   timing, TTFT at the first chunk with `choices`, ITL per chunk, TPOT = (e2el − TTFT) ÷ (n − 1),
   goodput = requests/s meeting every given SLO. Also report SGLang-style SLO attainment (failures
   count as misses). Publish numbers measured with the real `vllm bench serve` and
   `sglang.benchmark.serving` against tinyserve, pinned to stated versions. Expose server-side
   histograms with matching names and formulas. Stream one token per SSE chunk by default, so ITL
   and TPOT agree; document it when they do not (speculative decoding).
2. **Roofline as a first-class tool (high confidence):** every GPU in the reference configs gets a
   measured copy-bandwidth and GEMM-peak number, and every decode result is shown as a % of the
   bandwidth ceiling and every prefill result as % of measured GEMM peak (MFU). Keep NFR-P2.
3. **Sampling and stop (high confidence):** build a CPU reference sampler first (simple, exact,
   seeded), then a GPU sampler. Fixed, documented order of logit processing. Stop strings with a
   hold-back buffer. EOS ids from the model's generation config.
4. **Multi-token decoding (medium confidence):** design for it now (variable tokens per sequence per
   step; verification = prefill path), implement later: n-gram first, then EAGLE-style if published
   heads exist for our models.
5. **R2 (medium-high confidence): option K4.** The fundamentals give a clear, testable line:
   - **Compute-bound GEMM → reuse** cuBLAS(Lt)/hipBLAS(Lt). Both the earlier D7 and the brief
     agree here, and every engine studied does this.
   - **Memory-bound, simple ops → build.** Their target is the bandwidth roofline, which is easy to
     state and measure. They are small enough for one developer. They are where an inference
     engineer is expected to show skill. This meets the brief's test only partly: the brief asks
     for a "compelling performance or architectural reason". The architectural reason is real (no
     library covers T4 + AMD + C++-only build); the rest is the owner's learning goal, which
     should be said openly.
   - **Prefill attention → build as a learning milestone, but ship a library path** and make it the
     default wherever it is faster. Hand-written FlashAttention-class kernels take expert teams
     years to tune; expecting to match them is not realistic.
   - **Abstract all of it:** one kernel interface per op, three implementations where possible
     (CPU reference, own GPU, library GPU), one shared test suite.
   What would change this: if R1 settles on a Python runtime, reusing FlashInfer becomes much
   cheaper and K3 gets stronger for attention. If FlashInfer gains AMD support, the coverage
   argument for own attention weakens.

### Reuse / abstract / build
| Component | Approach | Choice | Why |
|---|---|---|---|
| GEMM (dense fp16/bf16) | Reuse + abstract | cuBLAS(Lt) / hipBLAS(Lt); CPU via an established BLAS (domain 1) | Compute-bound; vendor libraries near peak |
| Own GEMM | Defer | Learning step after v1 (FR-G7) | Only as a study, never on the hot path unless it wins |
| Paged-decode attention | Build + abstract | Own CUDA/HIP kernel; FlashInfer as NVIDIA baseline | Memory-bound; biggest decode cost at scale (F4); needed on T4 and AMD |
| Prefill attention | Build (learning) + reuse (default) | Own tiled kernel; FlashInfer / FlashAttention (CK on AMD) where available | Compute-bound and hard; libraries far ahead |
| RMSNorm, RoPE, SiLU×mul, residual, KV write, embedding | Build | Own kernels, fused where measured | Memory-bound; roofline target; small |
| Sampling (greedy, temperature, top-k/p, min-p, penalties) | Build + reuse as reference | Own CPU reference and GPU kernels; FlashInfer sampler as comparison | Simple maths; GPU version teaches sorting-free selection |
| Stop conditions, detokenize-and-match | Build | Engine code | Engine logic, not a kernel |
| Metrics definitions | Reuse | vLLM / SGLang benchmark definitions and tools | Comparability |
| Load generator | Reuse | `vllm bench serve`, `sglang.benchmark.serving` | Avoid definition drift |
| Roofline / bandwidth probes | Build | Small copy and GEMM benchmarks per backend | Needed for honest % of peak |
| Speculative / multi-token decoding | Abstract now, build later | Variable-tokens-per-step interface; n-gram first | Fits without a rewrite |

## Impact on the PRD
Requirements to add or change:
- **performance.md, metric table:** replace the draft TTFT definition with client-side, vLLM-exact
  definitions (F5). Add "server-side TTFT" as a separate metric. Say ITL is per streamed chunk and
  that the server streams one token per chunk by default. Define goodput as the tools do, and add
  "max rate at ≥ 90% SLO attainment" as the DistServe-style capacity number.
- **performance.md, reference configs:** T4 runs FP16, not BF16. Add the dense-vs-sparse note to
  any spec figure. Add the roofline table (F3) with measured bandwidth columns to fill in.
- **New NFR (Should):** prefill reported as % of measured GEMM peak (MFU) at 512 and 4,096 tokens.
- **New NFR (Must):** decode reports % of measured bandwidth ceiling at batch 1 and 64 (extends NFR-P2).
- **functional-requirements.md, 8.4 GPU kernels:** keep FR-G4, FR-G5, FR-G6 as own/vendor. Change
  FR-G1/FR-G2 to "own kernel **and** a library path behind the same interface; library is default
  where faster". Add an FR for a kernel interface with CPU, own-GPU and library implementations
  and a shared correctness suite.
- **New FRs for sampling and stop:** parameter list from F6/F7 (OpenAI subset first: temperature,
  top_p, max_tokens, stop, seed, n=1, presence/frequency penalty, logprobs later; plus top_k,
  min_p, repetition_penalty, min_tokens, ignore_eos as extensions), documented processing order,
  stop-string hold-back buffer, OpenAI finish reasons.
- **Architecture:** the runtime step takes "k new tokens per sequence" (k = prompt chunk, 1, or
  draft length), so chunked prefill and speculative verification share one path.
- **testing-and-benchmarking.md:** greedy-equality tests vs Hugging Face at batch 1; tolerance
  rules across batch sizes (F6); sampling statistical tests (distribution matches reference for a
  fixed seed count).
- **README constraints:** correct the dev machine to 8 cores / 16 threads, ~14 GB RAM.

Risks:
- Own prefill attention may stay far behind libraries; mitigated by the library default.
- FlashInfer packaging (Python JIT, exact wheel matching) may not fit a C++-only build (R1).
- T4 (free tier) lacks FA2 and BF16, so T4 results are not representative of L4/A100.
- Benchmark tools change fast (e.g. vLLM added `client_queue_time`); pin versions in every result.

Open questions:
- Can FlashInfer's kernels be called from C++ without Python at run time (needs a hands-on test)?
- Actual memory type and bandwidth of the dev machine (run a STREAM-style test).
- Measured bandwidth and GEMM peak on rented L4 / A10 / MI300X / RX 7900 XTX (domain 1 picks GPUs and prices).
- Exact order of logit processors in vLLM V1 and Hugging Face; do we match one of them?
