# ULIE non-functional requirements

| Field | Value |
|---|---|
| Document | ULIE non-functional requirements (NFRs) |
| Version | v1.0 draft |
| Status | Accepted, pending owner review |
| Date | 2026-11-24 |
| Inputs | [recommended-stack](research/recommended-stack.md), [feasibility](research/feasibility.md), [decisions D1-D21](decisions.md), [ADRs](adr/README.md), [benchmark protocol](design-history/benchmarking.md), [owner's brief](research/brief.md) |
| Supersedes | The NFR parts of the pre-research drafts ([requirements.md](design-history/requirements.md), [platform-support.md](design-history/platform-support.md)). Those drafts are not evidence |

> **Amendment 2026-11-30 (Santhosh; D23, D26, D32, D33).** Read the targets below with these changes. (1) Performance targets are a % of each device's measured roofline; the REF-* configs are worked examples, not the only targets, and the Kaggle T4 is a development GPU only ([D23](decisions.md)). (2) Portability rows (NFR-SC26 to NFR-SC32) report validation status per target in the [compatibility matrix](testing/compatibility-matrix.md), filled from the test kit ([D33](decisions.md)). (3) Any model size that fits is in scope; INT4 weight-only is a v1.0 Must ([D32](decisions.md)). (4) "By M1-M5" means the long-term [roadmap](plan/roadmap.md); December work follows [plan/scope.md](plan/scope.md) ([D26](decisions.md)). (5) Vendor code rules (CUDA/HIP only in `src/backends` and `src/kernels`) are [D31](decisions.md).

## Why this document exists

Functional requirements say **what** ULIE does: load a model, answer a chat request, stream tokens. Non-functional requirements say **how well** it does it: how fast, how safe, how visible, how it fails, and where it runs.

NFRs are cheap to design in now and painful to add later. Some examples:

- A request ID and a timing record on every request cost a few lines today. Adding them after the scheduler and server are built means touching every layer.
- A tenant ID in the prefix-cache hash is one field today. Adding it later changes every cached block and every test.
- Fuzzing the model-file parser from the first commit finds crashes while the parser is small. Fuzzing it later finds them in production.
- A benchmark protocol fixed before the first run keeps the numbers honest. Changing it after seeing results makes them worthless.

The owner's brief asks for six things: hardware agnostic, model agnostic, environment agnostic, performance, production reliability and extensibility ([brief](research/brief.md)). The sections below turn the performance, reliability and environment goals into checks. Hardware and model coverage are mostly functional and live in the PRD.

Every requirement has an ID, a priority, a verification method and a first milestone. Every claim cites the research note it comes from. Where a number is our own estimate rather than a measurement or a source, the text says so.

## How to read this document

### ID scheme

| Prefix | Section | Example |
|---|---|---|
| NFR-P | 1. Performance | NFR-P07 |
| NFR-S | 2. Security and auth | NFR-S03 |
| NFR-LG | 3. Logging | NFR-LG10 |
| NFR-M | 4. Monitoring and observability | NFR-M04 |
| NFR-R | 5. Error handling and reliability | NFR-R06 |
| NFR-SC | 6. Scalability limits and portability | NFR-SC12 |

- IDs are two digits and numbered in order inside each section. Once the owner accepts this document, IDs are never reused: a dropped requirement keeps its ID, marked as removed.
- Each requirement is stated once. Where two sections touch the same topic, one ID owns it and the other section points to it.
- Other IDs used here: D1-D21 are [decisions](decisions.md), ADR-nnnn are [architecture decision records](adr/README.md), F-1 to F-13 are rows of the failure table in section 5, REF-x are the reference configurations in section 1, and AR-nn are [architecture](design-history/architecture.md) rules.

### Priorities

| Priority | Meaning |
|---|---|
| Must | v1.0 does not ship without it |
| Should | Planned for v1.0; can slip with a written reason |
| Could | Done if time allows |
| Later | Designed for, built after v1.0 |
| Won't | Out of scope for v1.0, stated so nobody expects it |

### Milestones

| Milestone | Meaning |
|---|---|
| M1 | Foundations on CPU: loader, model, tokenizer, CLI, CI |
| M2 | GPU and API: CUDA backend on a T4, OpenAI-compatible server |
| M3 | Serving core: paged KV, continuous batching, prefix cache, CPU and CUDA Docker images |
| M4 | Models and optimisation: more architectures, GGUF, quantization, graphs and fusions |
| M5 | Production and breadth (v1.0): worker mode, AMD MI300X run, release hardening |
| after v1.0 | Not in v1.0 |

"First milestone" is when a requirement is first checked. A later milestone in brackets means the full target is checked then.

---

## 1. Performance

A performance number means nothing without its conditions. Every target below names the **model, GPU, precision and workload**. Every run follows the [benchmark protocol](design-history/benchmarking.md).

These are targets, not promises. **If we miss a target, we publish the miss and the reason. We never tune the numbers to fit, and we never change the workload after seeing results** (NFR-P01). This section covers speed, memory and start-up. Correctness gates, security limits, metrics and reliability live in their own sections. The only exception is the accuracy gate (NFR-P03): a speed number is not valid without it.

### Metric definitions (client side)
All latency metrics here are measured at the **client**, the same way the pinned `vllm bench serve` measures them, so our numbers can be compared with vLLM and SGLang ([inference-fundamentals F5](research/domains/inference-fundamentals.md)). The server-side versions that `/metrics` exports are defined in section 4.

| Metric | Definition |
|---|---|
| TTFT (client) | Request sent → first SSE chunk with `choices`, even if its text is empty (vLLM rule) |
| TTFT (server) | Request accepted by the server → first token written. Reported separately from client TTFT (section 4) |
| ITL | Gap between consecutive streamed chunks. ULIE streams one token per chunk by default, so ITL is per token |
| TPOT | (end-to-end latency − TTFT) ÷ (output tokens − 1). Only requests with more than one output token count |
| E2E latency | Request sent → last chunk received |
| Output throughput | Total output tokens ÷ run duration, across all requests |
| Goodput | Completed requests per second that meet every SLO. The default SLO is TTFT ≤ 2 s and TPOT ≤ 100 ms. This is the testing note's proposal for 0.5-3B models on a T4, and the owner can change it ([testing-and-benchmarking](research/domains/testing-and-benchmarking.md)) |
| Capacity | The highest request rate at which at least 90% of requests meet the SLO (DistServe/MLPerf style) |
| % of roofline | Measured decode tokens/s ÷ (measured copy bandwidth ÷ bytes read per step) |
| MFU (prefill) | Achieved prefill FLOP/s ÷ measured GEMM peak on that device |
| KV waste | KV slots allocated but holding no token ÷ KV slots allocated, sampled during the run |
| Percentiles | p50 / p95 / p99 over all requests. Each figure is the median of 3 runs, with the min-max range |

### Reference configurations
The T4 has no BF16 or FP8 compute, so **every engine runs FP16 on the T4** ([recommended-stack §6](research/recommended-stack.md), [testing-and-benchmarking](research/domains/testing-and-benchmarking.md)). All models are Apache-2.0 ([licensing-and-maintainability](research/domains/licensing-and-maintainability.md)). Prices were checked 2026-11-24 ([feasibility §5](research/feasibility.md)).

| Name | Model | Hardware | Precision (weights / KV) | Use | First milestone |
|---|---|---|---|---|---|
| **REF-C** | Qwen3-0.6B | Dev laptop: Ryzen 7 7735HS, AVX2, no AVX-512, ~14 GB RAM | FP32 / FP32 (reference); FP16 weights as a variant | CPU path, roofline vs measured STREAM bandwidth, vs llama.cpp on CPU | M1 |
| **REF-T0** | Qwen3-0.6B | Kaggle T4 16 GB (free) | FP16 / FP16 | First GPU model; quick checks | M2 |
| **REF-T** | Qwen2.5-1.5B-Instruct | Kaggle T4 16 GB (free) | FP16 / FP16 (watch for FP16 overflow; model ships BF16) | Main free-GPU numbers; batching and paging effects | M2 |
| **REF-L** | Qwen2.5-1.5B-Instruct | Rented L4 24 GB ($0.44/h community) | BF16 / BF16; FP8 KV as a variant | **Headline NVIDIA numbers**; TensorRT-LLM ceiling run (Could) | M3 |
| **REF-D** | Qwen2.5-1.5B-Instruct | Rented RTX 4090 24 GB ($0.34/h community; $0.89 Secure) or 3090 ($0.22/h community; $0.50 Secure) | BF16 / BF16 | Main rented dev box; FlashInfer fast path | M3 |
| **REF-A** | Qwen2.5-1.5B-Instruct | Rented MI300X 192 GB ($2.39/h, RunPod Secure) | BF16 / BF16 | AMD milestone numbers | M5 |

Notes:
- The task brief calls the laptop 6-core. `lscpu` on 2026-11-24 reported 8 cores / 16 threads ([inference-fundamentals F3](research/domains/inference-fundamentals.md)). Every result records what `lscpu` reports.
- The RTX 3090/4090 are not in the roofline table in [inference-fundamentals F3](research/domains/inference-fundamentals.md) yet. For them we use only measured bandwidth until a spec value is added to that note.
- Workloads come from the [benchmark protocol](design-history/benchmarking.md): fixed lengths of 128/512/2,048 tokens in and 128/512 out; shared prefix (8 system prompts of about 1,000 tokens, each with a short question); and a mixed set of ShareGPT-style prompts. Synthetic runs use a fixed output length (`ignore_eos`). Headline runs last 600 s. Concurrency levels are 1, 2, 4, 8, 16, 32, 64, 128, plus the brief's 1/10/50/100 ([testing-and-benchmarking](research/domains/testing-and-benchmarking.md)).

### Worked example 1: KV cache size
Formula: KV bytes per token = 2 (K and V) × layers × KV heads × head dim × bytes per value ([memory-and-kv-cache F1](research/domains/memory-and-kv-cache.md)).

| Model | Layers | KV heads | Head dim | KV per token, 16-bit | Source |
|---|---|---|---|---|---|
| Qwen2.5-1.5B | 28 | 2 | 128 | 28,672 B = **28 KiB** | [memory-and-kv-cache F1](research/domains/memory-and-kv-cache.md) |
| Qwen3-0.6B | 28 | 8 | 128 | 114,688 B = **112 KiB** | Our arithmetic from the public Qwen3-0.6B `config.json`. **Not yet in a research note; check it in spike S0** |

Qwen3-0.6B is the smaller model, but it needs **4× more KV per token** than Qwen2.5-1.5B, because it has 8 KV heads instead of 2. So on the same GPU it fits far fewer tokens. This is why Qwen2.5-1.5B is the headline model for batching and paging ([memory-and-kv-cache](research/domains/memory-and-kv-cache.md)).

What fits. The assumptions come from [memory-and-kv-cache F1](research/domains/memory-and-kv-cache.md): 15 GiB usable on a T4, 22 GiB usable on an L4, and 1.5 GiB held back for the CUDA context, activations and workspace.

| Config | Weights | KV budget | Tokens in cache, 16-bit KV | 4K-token sequences, 16-bit / int8 KV |
|---|---|---|---|---|
| Qwen2.5-1.5B FP16, T4 | ≈ 2.9 GiB | ≈ 10.6 GiB | ≈ 398K | 97 / 194 |
| Qwen2.5-1.5B BF16, L4 | ≈ 2.9 GiB | ≈ 17.6 GiB | ≈ 660K | 161 / 322 |
| Qwen3-0.6B FP16, T4 (our arithmetic) | ≈ 1.4 GiB (0.75 B params × 2 B) | ≈ 12.1 GiB | ≈ 113K | 27 / 55 |

Waste with paging. Only the last block of each sequence is partly empty. On average it wastes (block size − 1) ÷ 2 tokens: 7.5 tokens at block size 16, and 31.5 at block size 64 ([memory-and-kv-cache F3](research/domains/memory-and-kv-cache.md)). Example: Qwen2.5-1.5B with 64 live sequences on the 512-in / 128-out workload (640 tokens each):
- Used KV = 64 × 640 × 28 KiB ≈ 1,120 MiB.
- Waste at block 16 = 64 × 7.5 × 28 KiB ≈ 13 MiB ≈ **1.2%**. At block 64: ≈ 53 MiB ≈ **4.9%**.
- Earlier systems that reserved KV for each request's `max_tokens` used only 20.4-38.2% of KV memory for real tokens. PagedAttention reports under 4% waste ([memory-and-kv-cache F2](research/domains/memory-and-kv-cache.md)).

Prefix example. One 1,000-token system prompt for Qwen2.5-1.5B takes ≈ 27 MiB of KV, so all 8 prompts of the shared-prefix workload take ≈ 219 MiB. At block size 16, 62 full blocks (992 tokens) can be cached. The last 8 tokens are recomputed, because only full blocks are cached ([memory-and-kv-cache F4](research/domains/memory-and-kv-cache.md)).

### Worked example 2: decode roofline
At batch 1, decode is limited by memory bandwidth. Every step reads all the weights plus the KV. So the best possible speed is **bandwidth ÷ bytes read per step** ([inference-fundamentals F2-F4](research/domains/inference-fundamentals.md), [benchmark protocol](design-history/benchmarking.md)).

For Qwen2.5-1.5B at 16 bits, each step reads ≈ 2.62 GB of non-embedding weights plus 0.47 GB for the LM head, so **≈ 3.09 GB per step**. At a 1k context, KV adds ≈ 0.03 GB ([inference-fundamentals F3, F4](research/domains/inference-fundamentals.md)).

| Device | Spec bandwidth | Ceiling at spec, B=1 | Example: if measured = 80% of spec | 70% target at that measured value | Implied TPOT |
|---|---|---|---|---|---|
| T4 | 320 GB/s | ~104 tok/s | 256 GB/s → ~83 tok/s | ~58 tok/s | ≤ ~17 ms |
| L4 | 300 GB/s | ~97 tok/s | 240 GB/s → ~78 tok/s | ~54 tok/s | ≤ ~18 ms |
| MI300X | 5,300 GB/s (theoretical) | ~1,700 tok/s | measured | report only (see NFR-P21) | – |
| Laptop CPU | ~77 GB/s (**unverified**, must be measured) | ~25 tok/s with FP16 weights | measured with STREAM | 50% target (NFR-P20) | – |

- The 80% column is only an illustration. Achieved copy bandwidth is "commonly reported at 70-90% of spec" (**unverified**). The real target always uses the copy bandwidth **we measure** on that machine ([inference-fundamentals F3](research/domains/inference-fundamentals.md)).
- For Qwen3-0.6B, the Hub lists 0.75 B parameters ([model-architectures F8](research/domains/model-architectures.md)). Bytes per step are at most ≈ 1.5 GB at FP16, or 3.0 GB at FP32. So the T4 ceiling is at least ~210 tok/s, and the laptop FP32 ceiling at least ~26 tok/s. The engine counts the exact bytes it reads per step, and the roofline uses that count.
- Batching ([inference-fundamentals F4](research/domains/inference-fundamentals.md)): on an L4 at B=64 and a 1k context, a step reads 3.09 + 1.83 GB and takes ≈ 16.4 ms. The ceiling is then ≈ 3,900 tok/s in total. That is 40× the tokens of B=1 for about 1.6× the step time. Here the KV read is already 60% of the weight read, so paged decode attention matters most.
- Prefill: a 512-token prompt costs ≈ 1.34 TFLOP, which is ≈ 11 ms at the L4's 121 TFLOPS dense peak. At 4,096 tokens, prefill is compute-bound (≈ 90 ms at peak) ([inference-fundamentals F4](research/domains/inference-fundamentals.md)).

### Requirements: method and fairness
| ID | Requirement | Priority | How verified | First milestone |
|---|---|---|---|---|
| NFR-P01 | **Misses are published, never tuned.** Each target's result is published as met or missed, with the reason. The workload, SLO and settings are fixed before the run. A run that breaks the protocol is thrown away and repeated, never adjusted ([benchmark protocol](design-history/benchmarking.md), [feasibility risk 7](research/feasibility.md)) | Must | Review of every `results/<version>/` report: each NFR-P target appears with its status. Settings are committed before the run (git history shows this) | M1 |
| NFR-P02 | Every published number follows the [benchmark protocol](design-history/benchmarking.md). It names its reference config. It reports the median and min-max of 3 runs. Warm-up is excluded and reported on its own. Raw CSV/JSON and `environment.json` are saved (GPU, driver, CUDA/ROCm, compiler, preset, OS, commit, client version, licence and revision of the model) | Must | A script checks that each result folder has these files and fields | M1 |
| NFR-P03 | **Accuracy gate.** No speed number is published for a config that fails the correctness suite (HF logprob closeness, ≥ 99% greedy match at batch 1) or the quality check (perplexity/KL within the stated limits) ([testing-and-benchmarking](research/domains/testing-and-benchmarking.md)) | Must | The benchmark script refuses to write a result unless the correctness run for the same commit and config has passed | M1 |
| NFR-P04 | **Roofline probes.** Each reference device gets a measured copy-bandwidth number and a measured GEMM-peak number. Our probes and the decode roofline use the measured numbers, not spec sheets ([inference-fundamentals](research/domains/inference-fundamentals.md), [recommended-stack §13](research/recommended-stack.md)) | Must | Probe output is committed per device. The roofline chart shows spec bandwidth, measured bandwidth and achieved speed | M1 (CPU), M2 (T4) |
| NFR-P05 | **Fair comparisons.** Each comparison uses the same GPU, model, precision, prompts, output length, tokenizer/chat template and pinned client (`vllm bench serve`; AIPerf as a cross-check once per milestone). The KV budget is equal across engines (vLLM `gpu_memory_utilization`, SGLang `mem_fraction_static`, llama.cpp `--ctx-size`/`--parallel` set to the same KV capacity). Prefix caching is off for the main comparison and on for the shared-prefix run, with caches flushed between runs. Each engine is reported at its defaults and at its tuned settings, with the same written search budget for every engine ([testing-and-benchmarking](research/domains/testing-and-benchmarking.md), [D20](decisions.md)) | Must | The results report lists each engine's version and flags. A reviewer checks the KV capacity reported by each engine | M2 |
| NFR-P06 | **Client sanity check.** A `--fake-model` mode streams tokens at a fixed rate with no model. The pinned client must measure it within 5% of the set rate at 100 concurrent streams. Otherwise the client machine is the bottleneck and the run is invalid ([testing-and-benchmarking](research/domains/testing-and-benchmarking.md)) | Must | Run the fake engine before each benchmark round and record the result | M2 |

### Requirements: latency
| ID | Requirement | Priority | How verified | First milestone |
|---|---|---|---|---|
| NFR-P07 | **Single-stream decode ≥ 70% of the measured bandwidth roofline.** Conditions: Qwen2.5-1.5B on REF-T (FP16) and REF-L (BF16), batch 1, 128 tokens in / 512 out, prefix cache off. Roofline = measured copy bandwidth ÷ bytes the engine reads per step (Worked example 2) ([inference-fundamentals](research/domains/inference-fundamentals.md)) | Must (met by M5) | `ulie-bench` tg run plus the roofline chart. The % is computed by script from the probe and the byte count | M2 (reported), M5 (target) |
| NFR-P08 | **Decode at batch 64 is reported as % of roofline**, counting weight + KV bytes. Target ≥ 50%. Conditions: Qwen2.5-1.5B on REF-L, 1k context per sequence ([inference-fundamentals F4](research/domains/inference-fundamentals.md)) | Must (report); Should (50% target) | `ulie-bench` with 64 sequences; roofline chart | M3 |
| NFR-P09 | **Single-user TPOT** follows from NFR-P07: p50 TPOT ≤ 1 ÷ (0.7 × measured ceiling). Example from Worked example 2: ≤ ~17 ms on the T4 and ≤ ~18 ms on the L4. Conditions as NFR-P07, measured over HTTP at concurrency 1 | Must | `vllm bench serve` at concurrency 1; TPOT p50/p99 reported | M2 |
| NFR-P10 | **Single-user TTFT** for a 512-token prompt at concurrency 1, Qwen2.5-1.5B: client p50 ≤ 150 ms on REF-T and ≤ 100 ms on REF-L. Prefill math is ≈ 11 ms at L4 peak and ≈ 21 ms at T4 peak ([inference-fundamentals F4](research/domains/inference-fundamentals.md)), so these budgets leave room for host and HTTP time. **These are our estimates, not measurements**; re-check after the phase-0b baselines | Should | `vllm bench serve`, fixed 512 in / 128 out, concurrency 1. Client and server TTFT both reported | M2 |
| NFR-P11 | **Prefill MFU** is reported at 512 and 4,096 tokens for each prefill attention path (own, FlashInfer if spike S1 passes). No v1 target. Conditions: Qwen2.5-1.5B on REF-L and REF-D ([inference-fundamentals](research/domains/inference-fundamentals.md), [D10](decisions.md)) | Should | `ulie-bench` pp run plus the measured GEMM peak from NFR-P04 | M3 |
| NFR-P12 | **Latency under load.** At 32 concurrent users on REF-T and REF-L (mixed workload), p99 TTFT ≤ 2 s and p99 TPOT ≤ 100 ms (the default SLO). Capacity (≥ 90% SLO attainment) is reported as a headline number next to throughput ([testing-and-benchmarking](research/domains/testing-and-benchmarking.md)) | Must (report capacity); Should (p99 targets) | `vllm bench serve --goodput ttft:2000 tpot:100`, 600 s runs | M3 |
| NFR-P13 | **Chunked prefill protects running streams.** While a 4,096-token prompt is prefilled, p95 ITL of the running short requests rises by at most 2× over their baseline. Without chunking it is expected to rise by much more; we report that case too. Conditions: Qwen2.5-1.5B on REF-L, 16 short streams (128 in / 512 out) plus one long prompt ([scheduling-and-batching](research/domains/scheduling-and-batching.md), Sarathi-Serve "stall-free" batches) | Should | Mixed long/short workload with chunking on and off; ITL p95 is compared | M3 |

### Requirements: throughput and batching
| ID | Requirement | Priority | How verified | First milestone |
|---|---|---|---|---|
| NFR-P14 | **Throughput vs vLLM.** Output throughput at 64 concurrent users is ≥ 50% of vLLM's (tuned) on the same GPU. The gap is explained from profiles (Nsight/rocprof). Conditions: Qwen2.5-1.5B on REF-L (headline) and REF-T, fixed 512 in / 128 out, equal KV budget, prefix cache off. vLLM version pinned ([feasibility risk 7](research/feasibility.md), [D20](decisions.md)) | Must (comparison); Should (50% target) | NFR-P05 protocol. Report with raw files, defaults and tuned settings | M3 (first run), M5 (published) |
| NFR-P15 | **Comparison with llama.cpp.** (a) Single-user decode ≥ 70% of `llama-server`'s at the same precision, on REF-C (Qwen3-0.6B; F16/F32 GGUF) and REF-T. (b) At 16 or more concurrent users on REF-T, ULIE output throughput ≥ `llama-server` with `--parallel` set to the same slot count. llama.cpp's throughput was reported to stay "almost perfectly flat" with load, but that report did not state the `-np` setting ([llama-cpp](research/engines/llama-cpp.md)) | Must (comparison); Should (targets) | `vllm bench serve` against both servers; `llama-bench` for single-stream; settings recorded | M2 (a), M3 (b) |
| NFR-P16 | **Other engines.** SGLang is added to the comparison from the prefix-cache milestone, with the shared-prefix workload and the radix cache on and off. TensorRT-LLM is run once as an "NVIDIA ceiling" on a rented L4, and labelled as such ([D20](decisions.md), [sglang](research/engines/sglang.md)) | Should (SGLang); Could (TRT-LLM) | Same protocol; results labelled per engine | M3 (SGLang), M5 (TRT-LLM) |
| NFR-P17 | **Batching gain.** Continuous batching gives ≥ 3× the output throughput of one-request-at-a-time at 32 concurrent users. The roofline predicts far more (40× tokens per step for 1.6× step time at B=64 on L4, [inference-fundamentals F4](research/domains/inference-fundamentals.md)), so 3× is a floor. Conditions: Qwen2.5-1.5B on REF-T and REF-L, fixed 512 / 128 | Must | Same run with `max_num_seqs=1` vs the default; ratio reported | M3 |
| NFR-P18 | **Prefix-cache TTFT.** With a cached ~1,000-token system prompt, p50 TTFT ≤ 20% of the uncached TTFT. Hit rate reported. Outputs are identical with the cache on and off. Conditions: shared-prefix workload, Qwen2.5-1.5B on REF-T and REF-L ([memory-and-kv-cache F4](research/domains/memory-and-kv-cache.md), [sglang](research/engines/sglang.md)) | Must | Shared-prefix workload with the cache on and off; hit rate from `/metrics`; output diff | M3 |
| NFR-P19 | **GPU graphs and fusions are measured and reported**, including misses. Expected gain from CUDA graphs is up to about 1.2× at batch 1, based on NVIDIA's llama.cpp measurement. No fixed target ([quantization-and-optimization §7](research/domains/quantization-and-optimization.md)) | Should | `ulie-bench` decode step time with graphs on and off, at batch 1, 2, 4, 8 | M4 |
| NFR-P20 | **CPU decode** at batch 1 reaches ≥ 50% of the measured STREAM-bandwidth ceiling. Conditions: Qwen3-0.6B, REF-C, FP32 and FP16-weight variants ([inference-fundamentals F3](research/domains/inference-fundamentals.md)) | Should | STREAM-style probe plus `ulie-bench` | M1 |
| NFR-P21 | **AMD MI300X numbers are published** with the same tests as REF-L: decode % of roofline, TTFT/TPOT, throughput at 64 users vs vLLM-ROCm. No % target for a 1.5B model at batch 1: a step reads ≈ 3.09 GB in ≈ 0.6 ms at spec bandwidth, so launch overhead is expected to dominate (our reasoning, not measured) ([hardware-and-accelerators](research/domains/hardware-and-accelerators.md), [D12](decisions.md)) | Should | Milestone run on REF-A; results committed | M5 |

### Requirements: memory
KV pool sizing and the start-up estimate are in section 6 (NFR-SC08, NFR-SC09). This section sets the accuracy and efficiency targets.

| ID | Requirement | Priority | How verified | First milestone |
|---|---|---|---|---|
| NFR-P22 | **KV waste < 5%** of allocated KV slots at block size 16 on the mixed workload. Results are also reported for block sizes 32 and 64 (vLLM's default became 64 in v0.34.0). The block size is chosen by this benchmark ([memory-and-kv-cache F3](research/domains/memory-and-kv-cache.md)) | Must | Engine samples allocated vs filled slots each second; waste % is reported with the median and peak | M3 |
| NFR-P23 | **KV capacity matches the formula.** The KV capacity the engine reports at start-up is within ±5% of the Worked example 1 calculation for the same memory budget ([memory-and-kv-cache F1](research/domains/memory-and-kv-cache.md)) | Must | Start-up log vs the formula, on REF-T and REF-L | M3 |
| NFR-P24 | **Memory efficiency vs vLLM** is reported as "max concurrent sequences at context X" at an equal KV budget (X = 2,048 and 4,096 tokens) ([testing-and-benchmarking](research/domains/testing-and-benchmarking.md)) | Should | Ramp concurrency until preemption or rejection; NVML sampled every 100 ms | M3 |
| NFR-P25 | **Quantized KV.** int8 KV (T4) and FP8 KV (L4) give ≥ 1.9× the token capacity of 16-bit KV. The data is half the size, minus a few % for scales ([memory-and-kv-cache F1](research/domains/memory-and-kv-cache.md)). Speed at a 4K context and KL vs 16-bit are reported | Should | Capacity from the start-up log; decode speed and KL from the quality tool | M4 |

### Requirements: start-up and overhead
| ID | Requirement | Priority | How verified | First milestone |
|---|---|---|---|---|
| NFR-P26 | **Load time.** Load Qwen2.5-1.5B (≈ 3.1 GB) to the GPU in < 10 s from local NVMe with a warm page cache. The cold page cache result is reported separately, with the disk type. The host-to-GPU copy itself is ≈ 0.2 s at PCIe 3.0 x16's ≈ 16 GB/s theoretical, so disk and set-up dominate ([memory-and-kv-cache](research/domains/memory-and-kv-cache.md), [model-formats-and-loading F8](research/domains/model-formats-and-loading.md)) | Should | Cold-start script (NFR-P27), "weights loaded" stage | M2 |
| NFR-P27 | **Cold-start and restart breakdown** is measured and published each release for each reference model: process start → weights loaded → KV allocated → warm-up/graph capture done → `/ready` true → first token. Page-cache state is recorded. This is also the restart time after a crash (section 5). Target: ready in ≤ 30 s for REF-L with a warm cache, and the same in the CUDA Docker image (our estimate; re-check after M2) ([testing-and-benchmarking](research/domains/testing-and-benchmarking.md), [reliability F3](research/domains/reliability.md)) | Must (breakdown); Should (30 s target) | Own cold-start script with NVML/`rocm-smi` sampling | M2 (binary), M3 (Docker) |
| NFR-P28 | **Server overhead.** Host time for HTTP, tokenize, detokenize, scheduling and SSE writing is < 5% of step time at 64 users on REF-L. vLLM rewrote its runner twice to cut host overhead, and with small models on a T4 it matters even more ([vllm](research/engines/vllm.md), [api-and-serving F5](research/domains/api-and-serving.md)) | Should | Step trace (Perfetto) plus NVTX ranges; fake-engine run for the HTTP path alone | M3 |

Metrics overhead (< 1% of step time) is NFR-M12. Logging overhead is NFR-LG07.

### Requirements: regressions
| ID | Requirement | Priority | How verified | First milestone |
|---|---|---|---|---|
| NFR-P29 | **Release regression budget.** On each REF-T and REF-L headline config, a release may not lose more than 5% of output throughput, or add more than 5% to p50 TTFT or TPOT, vs the previous release (median of 3). The check counts only when the min-max ranges of the two releases do not overlap. Otherwise we rerun before deciding. A real regression blocks the release or is published with its reason (NFR-P01) | Must | Script compares `results/<new>/` against `results/<prev>/` | M2 |
| NFR-P30 | **Per-change CPU check.** `ulie-bench` runs REF-C (pp512 / tg128) on every merge to main on a fixed self-run machine or the laptop. A drop of more than 10% raises a flag for review. Shared CI runners are too noisy for gating, so they are used only for trends | Should | CI job with stored history; flagged changes linked in the PR | M1 |

### Open points for owner review
- The goodput SLO (TTFT ≤ 2 s, TPOT ≤ 100 ms) is the testing note's proposal. The owner sets the final value ([testing-and-benchmarking](research/domains/testing-and-benchmarking.md)).
- NFR-P10 and NFR-P27 targets are estimates. They should be re-checked against the phase-0b vLLM and llama.cpp baseline runs on T4 and CPU ([feasibility §7](research/feasibility.md)).
- The Qwen3-0.6B KV numbers (112 KiB per token) come from our own arithmetic on its `config.json`. They should be added to [memory-and-kv-cache](research/domains/memory-and-kv-cache.md) once checked.
- The RTX 3090/4090 spec bandwidth should be added to the roofline table in [inference-fundamentals F3](research/domains/inference-fundamentals.md).
- The dev laptop's core count differs between the task brief (6) and `lscpu` (8C/16T). Measured laptop bandwidth is still **unverified** (~77 GB/s theoretical).

---

## 2. Security and auth

**Scope in one line.** ULIE treats every model file and every request body as hostile input. Most real bugs in inference engines are in parsers and missing limits, not in crypto ([security F1](research/domains/security-and-supply-chain.md#f1-threat-model-who-attacks-an-inference-engine-and-how)). ULIE reuses standard tools for TLS, scanning and SBOMs. It builds only the small parsers, checks and auth code that belong in the engine ([recommended-stack §11](research/recommended-stack.md#11-security)).

### Threat model

| # | Attacker | Entry point | What they want | Real example | Main defences |
|---|---|---|---|---|---|
| T1 | Malicious model publisher | Weight files (safetensors, GGUF, pickle) | Run code on the host; crash it | nullifAI pickles got past Picklescan (Feb 2025). `torch.load(weights_only=True)` RCE (CVE-2025-32434). GGUF heap overflows in llama.cpp (CVE-2025-53630, CVE-2026-27940) ([security F2](research/domains/security-and-supply-chain.md#f2-model-file-safety)) | NFR-S01 to NFR-S06 |
| T2 | Malicious model publisher | Chat template (`tokenizer_config.json`, GGUF key) | Code execution or a stalled server | Jinja RCE in llama-cpp-python (CVE-2024-34359). Unbounded template render DoS in vLLM (CVE-2026-115911) ([security F2](research/domains/security-and-supply-chain.md#f2-model-file-safety)) | NFR-S07, NFR-S08 |
| T3 | Network attacker on the download path, or a silently changed repo | Model download | Swap or corrupt weights | No public case found. SHA-256 plus a pinned commit makes this cheap to block ([security F3](research/domains/security-and-supply-chain.md#f3-integrity-and-signing)) | NFR-S09 to NFR-S11 |
| T4 | Network client, with or without a key | HTTP API | Crash, stall or run up cost; reach admin routes | About 167 vLLM advisories, many "one request crashes the server". vLLM's `--api-key` leaves `/metrics`, `/tokenize`, `/pause` open ([security F5, F6](research/domains/security-and-supply-chain.md#f5-api-security); [api-and-serving F8](research/domains/api-and-serving.md)) | NFR-S12 to NFR-S21; NFR-R10 |
| T5 | Co-tenant | Shared prefix cache (timing) | Guess another user's prompt | SafeKV, CacheSolidarity/PrefixWall papers ([security F7](research/domains/security-and-supply-chain.md#f7-tenant-isolation-and-prompt-privacy)) | NFR-S22, NFR-S23 |
| T6 | Insider or ops mistake | Flags, logs, error bodies, crash dumps | Leak prompts, API keys, HF token | Flags show in `ps` and `/proc/<pid>/cmdline` ([security F4, F8](research/domains/security-and-supply-chain.md#f8-tls-and-secrets)) | NFR-S24; NFR-LG14, NFR-LG16, NFR-LG20 |
| T7 | Upstream dependency or CI attacker | C++ libraries, GitHub Actions, base images | Get code into our build or release | Trivy action tags rewritten, March 2026 ([security F9](research/domains/security-and-supply-chain.md#f9-dependency-scanning-sbom-and-build-provenance)) | NFR-S25 to NFR-S31 |

**Out of scope for v1.** Multimodal inputs and URL fetching: no media decoders, so no SSRF surface. Most new vLLM advisories are multimodal ([security F6](research/domains/security-and-supply-chain.md#f6-resource-exhaustion-attacks)). Also out: strong isolation between tenants. Only separate instances give that ([security F7](research/domains/security-and-supply-chain.md#f7-tenant-isolation-and-prompt-privacy)). Also out: zeroing freed KV blocks.

### Model files: strict parsers, fuzzing, no pickle

| ID | Requirement | Priority | How verified | First milestone |
|---|---|---|---|---|
| NFR-S01 | ULIE never loads pickle checkpoints (`.bin`, `.pt`, `.pth`, `.ckpt`). It refuses them with a clear message that points to safetensors or to the offline converter `tools/convert_to_safetensors.py` (PyTorch ≥ 2.6). Source: [D15](decisions.md), [security F2](research/domains/security-and-supply-chain.md#f2-model-file-safety), [recommended-stack](research/recommended-stack.md) | Must | Unit test: each pickle extension, and a pickle renamed to `.safetensors`, is rejected with a stable error code. The process never runs Python | M1 |
| NFR-S02 | Nothing in ULIE runs code from a model repo. There is no `trust_remote_code` equivalent and no request field that selects code or revisions ([security F2](research/domains/security-and-supply-chain.md#f2-model-file-safety)) | Must | Design review. A test confirms that request fields like `code_revision` are rejected as unknown | M1 |
| NFR-S03 | The safetensors reader is strict and follows the reference rules: header ≤ 100 MB and starts with `{`; no duplicate keys; only `dtype`, `shape`, `data_offsets` and string-to-string `__metadata__`; dtype allow-list; checked arithmetic for `dtype_size × product(shape)`; `begin ≤ end ≤ buffer size`; no overlaps and no holes (this blocks polyglot files); tensor-count cap. Shapes and the shard index are checked against the model config before use. A load error names the file and the tensor, and the process exits with a non-zero code (failure F-4) ([security F2](research/domains/security-and-supply-chain.md#f2-model-file-safety), [recommended-stack](research/recommended-stack.md), [model-formats-and-loading F5, F10](research/domains/model-formats-and-loading.md)) | Must | Unit tests from a valid/invalid corpus made with Python `safetensors` in `tools/` (truncated file, flipped header byte, wrong shape, overlapping offsets, and more). Each rule has at least one bad file that fails with a clear load error, not a crash | M1 |
| NFR-S04 | Fuzz targets (libFuzzer + ASan/UBSan) cover the safetensors header and offsets, `config.json`, `tokenizer.json` handling at our shim boundary, the chat-template renderer, and request JSON → internal request (sampling params). They run in CI through ClusterFuzzLite on every PR (short run) and on a schedule (long run) ([security F10](research/domains/security-and-supply-chain.md#f10-fuzzing-parsers)) | Must | CI job green. Every fuzzer crash is fixed and added to the regression corpus. Fuzz hours are logged per release | M1 (safetensors, config); M2 (request JSON, templates) |
| NFR-S05 | The GGUF v3 reader is strict, with explicit caps: `general.alignment` ≤ 1 MiB and a power of two; strings ≤ 64 MB; array lengths capped; tensor dims ≤ 4; type enums validated; no divide by zero; checked offsets. It meets the same error rules as NFR-S03 and has its own fuzz target before GGUF ships ([D15](decisions.md), [security F2 and recommendation 3](research/domains/security-and-supply-chain.md#recommendation), [llama-cpp](research/engines/llama-cpp.md)) | Should (GGUF is a v1 Should) | Unit tests that rebuild the known llama.cpp CVE patterns (overflowing counts, huge alignment, bad enum). The fuzz target runs in CI | M4 |
| NFR-S06 | Optional: validate model files in a short-lived child process before the engine maps them, so a parser crash cannot take down a running server ([security option E3](research/domains/security-and-supply-chain.md#e-parser-hardening-and-crash-containment)) | Could | Test: a crafted file that crashes the validator leaves the server process up and logs a load failure | M5 |

### Chat templates

| ID | Requirement | Priority | How verified | First milestone |
|---|---|---|---|---|
| NFR-S07 | Chat templates run in a reused C++ Jinja subset engine (llama.cpp `common/jinja` or minja, after a licence and fit review). It has no `exec`, imports, file or network access. Each render has limits on steps (loop iterations), output size and wall time. Over a limit, the request fails with a 4xx and the server keeps running ([recommended-stack](research/recommended-stack.md), [security F2](research/domains/security-and-supply-chain.md#f2-model-file-safety)) | Must | Tests: an infinite-loop template, a huge-output template and a deep-recursion template each return 4xx within the time limit. The fuzz target from NFR-S04 covers it | M2 |
| NFR-S08 | Templates come from the model only. A request-supplied template is refused unless the operator turns on a config key (default off) ([security recommendation 4](research/domains/security-and-supply-chain.md#recommendation)) | Must | API test: a request with a template field gets 400 by default and is accepted only with the key on | M2 |

### Integrity of model files

| ID | Requirement | Priority | How verified | First milestone |
|---|---|---|---|---|
| NFR-S09 | Models are named as `repo@commit`, a full commit hash. A branch name such as `main` gets a warning, and the resolved commit is logged and recorded. ULIE resolves the files in the standard Hugging Face cache, filled by `hf download` ([recommended-stack](research/recommended-stack.md), [security F3](research/domains/security-and-supply-chain.md#f3-integrity-and-signing)) | Must | Test: the same `repo@commit` resolves to the same files on two machines. A branch name logs a warning and the resolved hash | M1 |
| NFR-S10 | Before first use, each weight file's SHA-256 is checked against the Hub's LFS hash. The result is cached in a local manifest (path, size, SHA-256, revision), so later starts only check size and mtime unless asked to re-verify. A mismatch blocks loading ([security F3, option B2](research/domains/security-and-supply-chain.md#b-integrity-verification)) | Must | Test: flip one byte in a cached file, then load and expect a refusal with a named file and both hashes. Measure hash time for a 1.2 GB model on the dev CPU | M1 |
| NFR-S11 | Opt-in `--verify-signature`. When an OpenSSF OMS signature exists, ULIE calls the official `model_signing verify` tool. ULIE does not include its own C++ Sigstore client, because none exists ([security F3, option B3](research/domains/security-and-supply-chain.md#b-integrity-verification)) | Later | Test with a model signed by `model_signing` locally: a valid signature passes, a tampered file fails | after v1.0 |

### API authentication and network exposure

| ID | Requirement | Priority | How verified | First milestone |
|---|---|---|---|---|
| NFR-S12 | ULIE binds to `127.0.0.1` by default. Listening on other interfaces needs an explicit host setting. ULIE warns at start-up if it binds beyond localhost with no API key set ([api-and-serving](research/domains/api-and-serving.md), [security option C1](research/domains/security-and-supply-chain.md#c-api-auth-and-tls)) | Must | Integration test: the default config cannot be reached from another network namespace. Binding to `0.0.0.0` without a key logs the warning | M2 |
| NFR-S13 | Static Bearer API keys (`Authorization: Bearer <key>`), from env or a key file holding one or more keys. Keys are compared in constant time. When keys are set, **every route except `/health` and `/ready`** needs one, including `/metrics`, `/tokenize`, `/v1/models` and any later route. Routes are protected by default and exceptions are listed, the opposite of vLLM ([recommended-stack](research/recommended-stack.md), [api-and-serving F8](research/domains/api-and-serving.md), [security F5](research/domains/security-and-supply-chain.md#f5-api-security)) | Must | A route-table test lists every registered route and asserts 401 without a key, except the two exceptions, so a new route fails CI until it is classified. A unit test checks the compare function | M2 |
| NFR-S14 | A separate admin key protects control routes (reload, abort, pause, profiling). If no admin key is set, control routes return 403 (SGLang pattern). A user key never opens an admin route ([recommended-stack](research/recommended-stack.md), [api-and-serving F8](research/domains/api-and-serving.md)) | Must | API test: no key gives 401, user key gives 403, admin key gives 2xx, no admin key configured gives 403 | M2 (first control route); M3 at the latest |
| NFR-S15 | Auth failures return 401 or 403 with an OpenAI-style error body. The body never echoes the key or the request content. Failed attempts are counted in a metric with no key value in its labels ([security F5](research/domains/security-and-supply-chain.md#f5-api-security)) | Must | API test inspects error bodies and metric labels | M2 |
| NFR-S16 | TLS is terminated by a reverse proxy or ingress (nginx, Envoy, Kubernetes ingress). The engine does not own OpenSSL patching in v1. Docs include a tested nginx example that turns off gzip for streamed completions, because of BREACH ([recommended-stack](research/recommended-stack.md), [security F8](research/domains/security-and-supply-chain.md#f8-tls-and-secrets), [ADR-0020](adr/0020-security-model.md)) | Must (docs and example) | The example config runs in CI against the CPU image. A `curl` over HTTPS gets a streamed reply | M3 |
| NFR-S17 | Built-in TLS through cpp-httplib + OpenSSL, as an opt-in build flag. The default build has no TLS ([security option C2](research/domains/security-and-supply-chain.md#c-api-auth-and-tls), [ADR-0020](adr/0020-security-model.md)) | Could | Integration test with a self-signed certificate | M5 |
| NFR-S18 | Per-key quotas (request and token buckets) with `429`, `Retry-After` and `x-ratelimit-*` headers. 429 is used only for this, never for overload (NFR-R12). Admission-control overload (bounded queue → 503) is NFR-R10 ([api-and-serving F8](research/domains/api-and-serving.md)) | Could | Load test: one key over its budget gets 429 and the other keys are unaffected | after v1.0 |

### Input limits

All limits are config keys ([D18](decisions.md)) with safe defaults. Each limit has its own test. Invalid input returns a 4xx. It never crashes the server or trips an `assert`.

| ID | Requirement | Priority | How verified | First milestone |
|---|---|---|---|---|
| NFR-S19 | Request limits: body size (default and 413 response in NFR-SC14), prompt tokens, `max_tokens` (and prompt + output ≤ context, NFR-SC13), `n` (default cap 8), `top_logprobs` (≤ 20, OpenAI's cap), number and length of stop strings and stop token IDs, number of messages. Every token ID must be `< vocab_size` before the forward pass, which blocks vLLM's CVE-2026-115916 class ([recommended-stack §11](research/recommended-stack.md#11-security), [security F6](research/domains/security-and-supply-chain.md#f6-resource-exhaustion-attacks)) | Must | One API test per limit: just under passes, just over gets 400 (or 413) with the limit named. Out-of-vocab token IDs get 400 on the CPU and GPU backends | M2 |
| NFR-S20 | Connection limits: max concurrent connections and streams, header read timeout, body read timeout, idle and slow-client timeouts, and a per-request wall-time limit. These defend against slowloris on cpp-httplib's thread-per-connection model. The connection model itself is in section 6 (NFR-SC17 to NFR-SC19) ([security F6](research/domains/security-and-supply-chain.md#f6-resource-exhaustion-attacks), [api-and-serving](research/domains/api-and-serving.md)) | Must | Load test with slow clients: once the limit is reached, new connections are refused or time out, and `/health` still answers | M2 |
| NFR-S21 | No `assert`, abort or unchecked index uses a value derived from input. Every input failure maps to a typed error and a 4xx. Engine crashes on input are treated as security bugs ([security, impact on PRD](research/domains/security-and-supply-chain.md#impact-on-the-prd)) | Must | The request-JSON fuzz target (NFR-S04) runs with sanitizers. Code review checklist item | M2 |

### Tenancy and prompt privacy

| ID | Requirement | Priority | How verified | First milestone |
|---|---|---|---|---|
| NFR-S22 | v1 is documented as **single-tenant**. The docs say plainly that the prefix cache can leak prompt prefixes through timing, and that strongly separated tenants need separate instances ([security F7](research/domains/security-and-supply-chain.md#f7-tenant-isolation-and-prompt-privacy), [recommended-stack](research/recommended-stack.md)) | Must | Doc review: the security page and README state it | M3 |
| NFR-S23 | A tenant ID lives in the request context (from the API key, or an optional ~256-bit salt) and is mixed into the first block hash of the prefix cache. Requests with different tenant IDs never share cached blocks. Every cache hit still does a token compare ([recommended-stack](research/recommended-stack.md), [memory-and-kv-cache](research/domains/memory-and-kv-cache.md), [security option D2](research/domains/security-and-supply-chain.md#d-tenant-isolation)) | Must (designed in; cheap now, costly later) | Unit test: same prompt, two tenant IDs, zero shared blocks. Same tenant ID gives a hit | M3 |

Keeping prompts, outputs and keys out of logs, traces, error bodies and metric labels is owned by section 3 (NFR-LG12, NFR-LG14 to NFR-LG16) and section 4 (NFR-M05).

### Secrets

| ID | Requirement | Priority | How verified | First milestone |
|---|---|---|---|---|
| NFR-S24 | Secrets (API keys, admin key, HF token) come only from env vars or files (for example `api_key_file`, `HF_TOKEN` or the standard HF token file). They work with Docker and Kubernetes secrets mounted as files. They are never accepted as CLI flags or plain YAML values, and never logged or echoed (NFR-LG16) ([D18](decisions.md), [security F4, F8](research/domains/security-and-supply-chain.md#f8-tls-and-secrets)) | Must | Config test: a secret passed as a flag or a plain YAML value is rejected with an error. Log scan as in NFR-LG16. `ps` output in the Docker test shows no secret | M1 (HF token); M2 (API keys) |

### Supply chain

| ID | Requirement | Priority | How verified | First milestone |
|---|---|---|---|---|
| NFR-S25 | Every C++ dependency is pinned by hash (CMake FetchContent `URL_HASH`, per [D21](decisions.md)). Rust crates for the tokenizers shim are pinned by `Cargo.lock`. Docker base images are pinned by digest ([security F9](research/domains/security-and-supply-chain.md#f9-dependency-scanning-sbom-and-build-provenance), [licensing-and-maintainability](research/domains/licensing-and-maintainability.md)) | Must | A CI check fails on any unpinned `FetchContent_Declare`, a missing lockfile or a `FROM` line without a digest | M1 |
| NFR-S26 | Every GitHub Action is pinned by full commit SHA, with the tag in a comment. Dependabot updates Actions versions. This is the protection that worked in the Trivy attack ([security F9](research/domains/security-and-supply-chain.md#f9-dependency-scanning-sbom-and-build-provenance)) | Must | CI lint step fails on `uses:` lines without a 40-character SHA | M1 |
| NFR-S27 | OSV-Scanner runs in CI on the SBOM, lockfiles and Docker images, on every PR and weekly. A known high or critical vulnerability blocks a release unless it is waived in writing ([security F9](research/domains/security-and-supply-chain.md#f9-dependency-scanning-sbom-and-build-provenance)) | Must | CI job output kept per release. Waivers listed in the release notes | M1 (source); M3 (images) |
| NFR-S28 | An SBOM in SPDX 2.3 JSON plus a CycloneDX copy for each release, merged from the hand-kept dependency list (FetchContent and vendored libraries), `cargo-cyclonedx`, and Syft run over each Docker image. `THIRD_PARTY_NOTICES` is generated from the same data ([D21](decisions.md), [licensing-and-maintainability](research/domains/licensing-and-maintainability.md), [recommended-stack](research/recommended-stack.md)) | Must | CI produces the SBOM files. A script checks that every pinned dependency appears in them | M1 (source deps); M3 (images) |
| NFR-S29 | Release artifacts (tarballs, images) carry GitHub artifact attestations (`actions/attest`, SLSA Build L2). This is free for public repos ([security F9](research/domains/security-and-supply-chain.md#f9-dependency-scanning-sbom-and-build-provenance)) | Should (needs the repo public or Enterprise Cloud) | `gh attestation verify` passes on a release artifact | M5 |
| NFR-S30 | Docker images run as a non-root user and ship no model weights. Gated or restricted weights are never baked into published images ([security, R11 note](research/domains/security-and-supply-chain.md#impact-on-the-prd), [deployment-and-environments](research/domains/deployment-and-environments.md), [ADR-0014](adr/0014-deployment-and-hosting.md)) | Must | Image test: `id -u` ≠ 0. The image layer listing contains no `.safetensors` or `.gguf` files | M3 |
| NFR-S31 | `SECURITY.md` with a private reporting route, plus a threat-model page kept in sync with the table above ([licensing-and-maintainability](research/domains/licensing-and-maintainability.md)) | Should | Doc review at each milestone | M3 |

### Notes for the owner
- **Milestone choices.** Server-side limits and auth land in M2 because the API first appears there. The security note says limits ship "from the first server release" ([security recommendation 7](research/domains/security-and-supply-chain.md#recommendation)). If the API slips to M3, these slip with it. Image checks (NFR-S27, NFR-S28, NFR-S30) start at M3, when the CPU and CUDA images become Must ([ADR-0014](adr/0014-deployment-and-hosting.md)).
- **No new decisions.** Nothing here reopens D1 to D21. Built-in TLS (NFR-S17) and per-key quotas (NFR-S18) stay Could, as the research recommended.
- **Unverified points carried over from the research.** OSV-Scanner's C/C++ coverage for FetchContent projects is not confirmed, which is why NFR-S27 scans the SBOM and images. The exact Hub API field name for the LFS SHA-256 is also unverified ([security F3, F9](research/domains/security-and-supply-chain.md#f3-integrity-and-signing)).

---

## 3. Logging

Logs are one of three ways to see what the engine is doing. Metrics are the second and traces the third ([observability](research/domains/observability.md), summary). ULIE writes JSON lines, one event per line. Each request also gets one finish line that carries all of its timings. In a single binary, that finish line gives most of what tracing would give, for much less cost ([observability](research/domains/observability.md) F3, option B1). OpenTelemetry tracing is deferred until after v1, behind an optional build flag (NFR-M22; [D21](decisions.md), [ADR-0019](adr/0019-observability-metrics-and-profiling-markers.md)).

**Where the design comes from**

| Topic | Source |
|---|---|
| JSON lines, request id, one finish line, no prompt text by default | [ADR-0019](adr/0019-observability-metrics-and-profiling-markers.md) decision 6; [observability](research/domains/observability.md), reuse/build table |
| Logging library: spdlog, pinned by hash | [ADR-0018](adr/0018-build-and-dependencies.md); MIT licence, so OK to ship ([licensing](research/domains/licensing-and-maintainability.md)) |
| Logs are the most common place prompts and secrets leak | [security](research/domains/security-and-supply-chain.md) F7, F5, F8; [ADR-0020](adr/0020-security-model.md) |
| Secrets come only from env vars or files, are never printed, and are masked in the effective config | [D18](decisions.md), [ADR-0013](adr/0013-configuration-flags-env-yaml.md); [deployment](research/domains/deployment-and-environments.md), impact on the PRD |
| No silent fallback: the start-up log shows the backend, dtype and quant format actually in use | [reliability](research/domains/reliability.md), "No silent fallback"; [recommended-stack](research/recommended-stack.md), fallback policy |
| Opt-in step trace (Chrome/Perfetto JSON) | [observability](research/domains/observability.md), option B2; ADR-0019 decision 7 |
| Volume limits, log levels, stderr as the output | **No research source; this is our own design choice.** Flagged for owner review |

**Levels**

| Level | Used for | On by default |
|---|---|---|
| `error` | A request failed, or the engine must stop (for example a sticky GPU error) | Yes |
| `warn` | Something unusual that the engine survived, such as an opted-in fallback, a deprecated key, prompt logging switched on, or suppressed repeats | Yes |
| `info` | Start-up summary, effective config, ready, shutdown, one finish line per request | Yes (the default level) |
| `debug` | Unknown request fields, admission decisions, model load steps | No |
| `trace` | One line per engine step | No |

### Format and levels

| ID | Requirement | Priority | How verified | First milestone |
|---|---|---|---|---|
| NFR-LG01 | Every log line is a single valid JSON object (JSON Lines), written to stderr. Stdout is left for CLI output such as `ulie generate` text. | Must | Unit test: parse every line from a test run as JSON. CLI test: stdout holds only the generated text | M1 |
| NFR-LG02 | Every line has the fields `ts` (RFC 3339 UTC, milliseconds), `level`, `event` (a stable snake_case name, e.g. `request_finished`), `msg` and `component` (e.g. `server`, `scheduler`, `loader`) | Must | Schema test on a sample of lines from every component | M1 |
| NFR-LG03 | Five levels: `error`, `warn`, `info`, `debug`, `trace`. Default `info`. Set through the config key `log.level` with the usual precedence: CLI > env > file > default ([D18](decisions.md)) | Must | Unit test: each level filters correctly; config precedence test | M1 |
| NFR-LG04 | `log.format: text` gives a human-readable form for terminals. It carries the same fields as JSON. JSON stays the default for `ulie serve` | Should | Test: the same event in both formats holds the same field values | M1 |
| NFR-LG05 | The log schema is versioned and documented in `docs/`. Renaming or removing a field follows the same deprecation policy as metrics (NFR-M21): deprecated, then hidden, then removed ([licensing](research/domains/licensing-and-maintainability.md), vLLM policy) | Should | Docs review. A schema snapshot test fails when a field changes without a changelog entry | M3 |
| NFR-LG06 | Logging never blocks the decode loop. The hot path hands log records to a background writer (spdlog async mode or similar) with a bounded queue. If the queue is full, records are dropped and counted, never waited on | Should | Unit test: a slow sink does not slow the step loop. Counter `ulie_log_dropped_total` rises in a full-queue test | M3 |
| NFR-LG07 | Running at `info` level costs less than 1 % of throughput compared with logging off (`log.level: error`). This is the same budget as metrics (NFR-M12) ([observability](research/domains/observability.md), impact on the PRD) | Should | Benchmark with logging on and off at 64 concurrent users, using the [benchmark protocol](design-history/benchmarking.md) | M3 |

### Request fields and the finish line

| ID | Requirement | Priority | How verified | First milestone |
|---|---|---|---|---|
| NFR-LG08 | Every request gets a `request_id`. It is returned in the `X-Request-Id` response header and is the `id` of the OpenAI response object. A client-sent `X-Request-Id` is reused only if it is at most 64 characters from `[A-Za-z0-9._-]`; otherwise a new id is made | Must | Integration test: the header, the response body and all log lines for that request carry the same id. Invalid client ids are replaced | M2 |
| NFR-LG09 | Every line written while serving a request carries `request_id`, `model_name`, `backend`, `device` and `worker` (`0` in one-process mode, [D17](decisions.md)). These are the same label names the metrics use ([ADR-0019](adr/0019-observability-metrics-and-profiling-markers.md) decision 3) | Must | Integration test on all lines for one request | M2 |
| NFR-LG10 | When a request ends, for any reason, exactly one `request_finished` line is written at `info`. It holds the ids from NFR-LG09 plus: `endpoint`, `stream`, `http_status`, `finish_reason` (`stop`, `length`, `timeout`, `abort`, `error`), `error_code` if any, `prompt_tokens`, `output_tokens`, `cached_tokens`, `preemptions` | Must | Integration test covering each finish reason (client disconnect for `abort`, deadline for `timeout`, NaN injection for `error`) | M2 (`cached_tokens` and `preemptions` from M3) |
| NFR-LG11 | The finish line holds the raw timestamps `t_arrival`, `t_scheduled`, `t_first_token`, `t_finished`, plus derived `queue_ms`, `ttft_ms`, `tpot_ms` and `e2e_ms`. TPOT = (e2e − TTFT) / (output_tokens − 1), left out when the request has 1 token or fewer (ADR-0019 decision 2). The raw timestamps are kept so they can become OpenTelemetry spans later (NFR-M22) without a redesign | Must | Test: the derived values match the timestamps. Over a benchmark run, the finish-line medians agree with the `/metrics` histogram medians within one bucket width | M2 (match with metrics from M3) |
| NFR-LG12 | A failed request writes its cause once, at `error` level, with the `request_id`. This covers NaN/Inf logits, which also log the engine step number ([reliability](research/domains/reliability.md), failure table). The error body sent to the client contains no request content ([security](research/domains/security-and-supply-chain.md) F5) | Must | Fault-injection test: one error line per failed request, and no prompt text in the HTTP error body | M2 |
| NFR-LG13 | Unknown request fields are ignored and logged at `debug`, by field name only, never by value ([api-and-serving](research/domains/api-and-serving.md), validation row) | Should | Integration test with an unknown field at `debug` and at `info` | M2 |

### Privacy and secrets

| ID | Requirement | Priority | How verified | First milestone |
|---|---|---|---|---|
| NFR-LG14 | By default, no prompt text, output text, token ids of the prompt, or tool or schema content is ever logged, at any level. This covers logs, the step trace, error lines, error bodies and crash output. Prompt text never appears in log field names or metric labels (NFR-M05) ([security](research/domains/security-and-supply-chain.md) F7; [ADR-0020](adr/0020-security-model.md) decision 8) | Must | Canary test: send a request with a unique marker string at `trace` level, then grep all logs, traces, metrics and error bodies for the marker. It must not be found | M2 |
| NFR-LG15 | `log.prompts: true` (flag `--log-prompts`) opts in to logging prompt and output text on the finish line. Each text is cut to `log.prompts_max_chars` (default 2,000) and marked when cut. While it is on, the start-up log writes a `warn` line saying so | Should | Test: text appears only when opted in, is cut at the limit, and the warning appears at start-up | M2 |
| NFR-LG16 | API keys, the HF token and any other secret never appear in logs. The `Authorization` header is always removed before any request or header logging ([security](research/domains/security-and-supply-chain.md) F5, F8; ADR-0020 decisions 5–6) | Must | Canary test: start with known canary secrets from env and from a file, run requests including auth failures, and grep all logs and the effective-config line for the canaries ([ADR-0013](adr/0013-configuration-flags-env-yaml.md) check) | M1 (HF token); M2 (API keys) |

### Start-up summary and effective config

| ID | Requirement | Priority | How verified | First milestone |
|---|---|---|---|---|
| NFR-LG17 | At start, ULIE writes one `startup` line with: version, git commit, build type, compiled-in backends, detected CPU features (AVX2, AVX-512, NEON), detected devices (name, architecture or compute capability, total and free memory, driver and runtime versions) | Must | Test on CPU CI. Manual check on a T4 (Kaggle) at M2 | M1 (devices from M2) |
| NFR-LG18 | Once the model is loaded, ULIE writes one `model_loaded` line with: model name, path or Hub id and revision, architecture, format (safetensors or GGUF), the **effective** backend, device, weight dtype, KV dtype and quant format, load time, and memory split (weights / KV / workspace / free, from `Backend::memory_stats()`). Any difference from what was requested (for example BF16 → FP16 on a T4, or an opted-in fallback) is written as a separate `warn` line (NFR-R14) ([reliability](research/domains/reliability.md); [recommended-stack](research/recommended-stack.md), precisions row) | Must | Test: a request for BF16 on a device without BF16 logs the `warn` line with `--allow-fallback` and refuses to start without it | M1 (memory split and fallback from M2) |
| NFR-LG19 | The `model_loaded` line includes the model's licence when one is found in the card YAML or a GGUF key. It is logged only, not enforced ([security](research/domains/security-and-supply-chain.md), proposal 10) | Should | Test on a Qwen3 model (Apache-2.0) and on a model with no licence field | M4 |
| NFR-LG20 | At start, ULIE writes one `effective_config` line listing every config key, its final value, and where it came from (`cli`, `env`, `file`, `default`). Secret values are shown as `"***"` together with their source, e.g. `{"value":"***","source":"file:/run/secrets/key"}` ([deployment](research/domains/deployment-and-environments.md); [D18](decisions.md)) | Must | Test: values match the config precedence rules. The canary secret from NFR-LG16 is absent | M1 |
| NFR-LG21 | A `ready` line is written when `/ready` first returns 200. A `shutdown` line with the reason (signal, drain done, fatal error) is written before exit. A fatal error such as a sticky GPU error writes one `error` line naming the cause before the process exits ([ADR-0012](adr/0012-staged-process-model.md)) | Must | Test: SIGTERM during load shows the drain and shutdown lines. Fault-injection test for the fatal path | M2 |
| NFR-LG22 | Deprecated config keys, flags and env vars write one `warn` line at start, naming the replacement ([licensing](research/domains/licensing-and-maintainability.md), deprecation policy) | Should | Test with a key marked deprecated in the test schema | M5 |

### Volume limits

| ID | Requirement | Priority | How verified | First milestone |
|---|---|---|---|---|
| NFR-LG23 | At `info`, a request that succeeds writes exactly one line (its finish line). A request that fails writes at most two lines (the error and the finish line). Start-up writes a fixed number of lines, independent of model size | Must | Load test: 1,000 requests at `info` give 1,000 finish lines plus a fixed start-up block | M2 |
| NFR-LG24 | The same `warn` or `error` event (same `event` and `component`) is written at most once per second. When writing resumes, the line carries `suppressed: <count>`. Finish lines are never rate-limited | Should | Unit test: a burst of 10,000 identical warnings in 1 s gives 1 line plus one line with the count | M3 |
| NFR-LG25 | `debug` and `trace` work while serving, but are documented as development levels. At `trace`, one step line is about 200 bytes or less and holds only counts (batch size, prefill and decode tokens, KV blocks used, step time), never request content | Should | Test: size of a step line. Canary test from NFR-LG14 at `trace` | M3 |
| NFR-LG26 | The engine does not rotate or ship log files. It writes to stderr and leaves rotation and collection to Docker, systemd or Kubernetes ([D19](decisions.md)) | Won't | Docs: the deployment guide shows the Docker `json-file` log options | M2 |

### Step trace (opt-in)

| ID | Requirement | Priority | How verified | First milestone |
|---|---|---|---|---|
| NFR-LG27 | `--trace-file <path>` writes a Chrome/Perfetto JSON trace of engine steps (schedule, prefill, decode, sample) with batch composition. It is off by default, works on CPU, and holds no request content. It can be opened at ui.perfetto.dev ([observability](research/domains/observability.md) B2; ADR-0019 decision 7) | Could | Test: the file loads in Perfetto's trace processor and shows one slice per step with batch details. A CPU run shows the expected phases. Canary grep for content | M3 |
| NFR-LG28 | The step trace is capped by `trace.max_steps` (default 10,000) or `trace.max_mb` (default 100). When the cap is reached, the file is closed cleanly and one `warn` line is written | Could | Test: a long run stops at the cap and the file is still valid | M3 |

**Open points for owner review**
- Volume limits (NFR-LG23 to NFR-LG26), stderr as the log output, and the default numbers (2,000 characters, 1 line per second, 10,000 steps, 100 MB) are our own design choices. No research note backs them.
- Turning off OpenTelemetry for v1 (NFR-M22) differs from the brief ([D21](decisions.md)).

---

## 4. Monitoring and observability

**Scope.** This section covers what ULIE measures, how the numbers are exposed, and how the engine is profiled. Logging is in section 3 (NFR-LG). Who can read `/metrics` is in section 2 (NFR-S13). Watchdog and restart behaviour are in section 5 (NFR-R).

**Basis.** [ADR-0019](adr/0019-observability-metrics-and-profiling-markers.md), [D21](decisions.md) (OpenTelemetry row), [observability](research/domains/observability.md), [inference-fundamentals](research/domains/inference-fundamentals.md) F5, [recommended-stack](research/recommended-stack.md) section 10, [reliability](research/domains/reliability.md).

**In short:**
- The engine serves Prometheus `/metrics` itself. It uses a small registry we write, with no extra dependency (ADR-0019, option A1).
- Every name is the vLLM name with the prefix `ulie_` in place of `vllm:`. Dashboards can be ported by search-and-replace.
- The engine reports only what it alone knows: requests, tokens, KV blocks, step times and its own memory split. Vendor exporters report GPU utilisation, power and temperature ([observability](research/domains/observability.md) F5).
- Percentiles are not computed in the engine. Prometheus computes them from histograms. Benchmark reports use exact percentiles from the client ([benchmarking](design-history/benchmarking.md)).
- **Differs from the brief:** the brief asks for "Prometheus + OpenTelemetry" ([brief](research/brief.md)). OpenTelemetry tracing is deferred to an optional build after v1 ([D21](decisions.md), NFR-M22). Each request's timestamps are logged now (NFR-LG11), so spans can be added later without a redesign. The owner has not yet confirmed this.

### Metric definitions (server side)

All times are taken on the server with a monotonic clock. The clock points match vLLM's server-side metrics ([observability](research/domains/observability.md) F1; [inference-fundamentals](research/domains/inference-fundamentals.md) F5). The client-side versions used for published benchmarks are in section 1.

| Term | Definition in ULIE | Notes |
|---|---|---|
| Arrival | The HTTP request body has been read and parsed by the front end | Start point for TTFT, queue time and e2e |
| **TTFT** (time to first token) | Arrival → first output token handed to the HTTP layer (the first SSE chunk with `choices`, even if its text is empty) | Matches vLLM. SGLang's client waits for the first non-empty text, so its numbers can be a little higher |
| **TPOT** (time per output token) | Per finished request: (e2e − TTFT) ÷ (output tokens − 1) | Same formula as vLLM and OTel GenAI. **Requests with 1 token or fewer are skipped.** vLLM records 0 for them. We document this difference |
| **ITL** (inter-token latency) | One sample per streamed output event: the gap between two consecutive events. A chunk that carries several tokens counts as **one** gap | Matches vLLM. ITL and TPOT differ when one chunk carries several tokens (for example with speculative decoding) |
| **E2E latency** | Arrival → last token sent, or → error / cancel / timeout | |
| Queue time | Arrival → the request is first scheduled | |
| Prefill time | First scheduled → first token | Time lost to preemption is counted here or in decode time, not in queue time. This is our choice; not yet checked against vLLM source (check at M3) |
| Decode time | First token → last token | |
| Throughput | `rate()` over the token and request counters | Not exported as a gauge |
| **Goodput** | **A benchmark metric, not an engine metric** (section 1). Tool form: good requests ÷ run time (req/s), where "good" means the request met every SLO given (`vllm bench serve --goodput ttft:… tpot:…`). DistServe form: the highest request rate at which a target share of requests meets the SLOs, found by sweeping the rate (section 1 calls this "capacity") | We always say which form we mean. Proposed SLO: TTFT ≤ 2 s and TPOT ≤ 100 ms; the owner sets the final value ([testing-and-benchmarking](research/domains/testing-and-benchmarking.md)) |

Server-side and client-side numbers differ by the network and HTTP time. Published benchmark numbers always come from the client (`vllm bench serve`, pinned). Server histograms are for live monitoring and cross-checks ([ADR-0021](adr/0021-testing-and-benchmarking-approach.md)).

### Metric list (v1)

Naming follows Prometheus rules: base units in the name, `_total` on counters, `_ratio` for 0-1 values, no colons ([observability](research/domains/observability.md) F2). **Labels on every series:** `model_name`, `backend` (`cpu`, `cuda`, `hip`, …), `device` (index), `worker` (`0` in the one-process mode of [D17](decisions.md)). Extra labels appear only where shown.

| Metric | Type | Extra labels | vLLM equivalent | Meaning | First milestone |
|---|---|---|---|---|---|
| `ulie_time_to_first_token_seconds` | histogram | | `vllm:time_to_first_token_seconds` | TTFT | M2 |
| `ulie_request_time_per_output_token_seconds` | histogram | | `vllm:request_time_per_output_token_seconds` | TPOT | M2 |
| `ulie_inter_token_latency_seconds` | histogram | | `vllm:inter_token_latency_seconds` | ITL | M2 |
| `ulie_e2e_request_latency_seconds` | histogram | | `vllm:e2e_request_latency_seconds` | E2E | M2 |
| `ulie_request_queue_time_seconds` | histogram | | `vllm:request_queue_time_seconds` | Queue time | M3 |
| `ulie_request_prefill_time_seconds` | histogram | | `vllm:request_prefill_time_seconds` | Prefill time | M3 |
| `ulie_request_decode_time_seconds` | histogram | | `vllm:request_decode_time_seconds` | Decode time | M3 |
| `ulie_prompt_tokens_total` | counter | | `vllm:prompt_tokens_total` | Input tokens | M2 |
| `ulie_generation_tokens_total` | counter | | `vllm:generation_tokens_total` | Output tokens | M2 |
| `ulie_requests_total` | counter | `status` = `ok`, `length`, `cancelled`, `error`, `rejected`, `timeout` | `vllm:request_success_total{finished_reason}` | Finished requests by outcome (gives req/s and error rate) | M2 |
| `ulie_request_rejections_total` | counter | `reason` = `queue_full`, `rate_limited`, `too_long`, `never_fits` | `vllm:admission_rejections` (close) | Why requests were turned away ([scheduling](research/domains/scheduling-and-batching.md), [memory](research/domains/memory-and-kv-cache.md) F9) | M3 |
| `ulie_num_requests_running` | gauge | | `vllm:num_requests_running` | Requests in the running batch | M3 |
| `ulie_num_requests_waiting` | gauge | | `vllm:num_requests_waiting` | Requests in the wait queue | M3 |
| `ulie_num_preemptions_total` | counter | | `vllm:num_preemptions` | Preempted sequences (recompute) | M3 |
| `ulie_kv_cache_usage_ratio` | gauge | | `vllm:kv_cache_usage_perc` (we use `_ratio`, 0-1) | Used KV blocks ÷ total KV blocks | M3 |
| `ulie_kv_cache_blocks` | gauge | `state` = `free`, `used`, `cached` | none | Block accounting; free + used + cached = total | M3 |
| `ulie_prefix_cache_queries_total` | counter | | `vllm:prefix_cache_queries` | Prompt tokens looked up in the prefix cache | M3 |
| `ulie_prefix_cache_hits_total` | counter | | `vllm:prefix_cache_hits` | Prompt tokens found (hit rate by tokens, as the memory note asks) | M3 |
| `ulie_prefix_cache_evictions_total` | counter | | none | Cached blocks evicted | M3 |
| `ulie_engine_step_seconds` | histogram | `phase` = `prefill`, `decode`, `mixed` | none | Time for one engine iteration | M3 |
| `ulie_batch_size` | histogram | | none | Sequences per step | M3 |
| `ulie_scheduled_tokens_per_step` | histogram | `kind` = `prefill`, `decode` | none | Use of the token budget ([scheduling](research/domains/scheduling-and-batching.md)) | M3 |
| `ulie_device_memory_bytes` | gauge | `kind` = `weights`, `kv`, `workspace`, `free` | none | From `Backend::memory_stats()` | M2 |
| `ulie_device_oom_total` | counter | | none | Runtime device out-of-memory events (NFR-R02) | M2 |
| `ulie_engine_last_step_timestamp_seconds` | gauge | | none | Heartbeat. The watchdog (NFR-R33) and alerts read it | M3 |
| `ulie_worker_restarts_total` | counter | | none | Worker restarts by the supervisor ([D17](decisions.md)) | M5 |
| `ulie_build_info` | gauge = 1 | `version`, `commit` | none | What binary is running | M2 |
| `ulie_engine_info` | gauge = 1 | `device_name`, `dtype`, `kv_dtype`, `quant` | none | The backend and dtype actually in use, so a fallback is visible (NFR-R15; [recommended-stack](research/recommended-stack.md) section 8) | M2 |

**Histogram buckets.** Start from the OTel GenAI boundaries ([observability](research/domains/observability.md) F2):
- TTFT: 0.001 … 10 s, plus 2.0 s, 20 s and 60 s.
- TPOT and ITL: 0.01 … 2.5 s, plus 5 s and 10 s, because CPU decode of larger models can be slower than 2.5 s per token.
- E2E: 0.01 s doubling to 81.92 s, plus 300 s.

The proposed SLO thresholds (2 s TTFT, 0.1 s TPOT) are bucket edges. That lets the dashboard show SLO attainment directly from the histograms.

### Requirements

| ID | Requirement | Priority | How verified | First milestone |
|---|---|---|---|---|
| NFR-M01 | ULIE serves Prometheus text format on `/metrics` through its own HTTP server (cpp-httplib). There is no second HTTP stack. Access follows the auth rules in NFR-S13 (an API key is needed when keys are set; [ADR-0020](adr/0020-security-model.md)) | Must | `promtool check metrics` on a scrape, in CPU CI | M2 |
| NFR-M02 | Metrics come from our own registry behind a `Metrics` interface: atomic counters and gauges, fixed-bucket histograms, and a text writer. prometheus-cpp `core` is the fallback if this slips ([ADR-0019](adr/0019-observability-metrics-and-profiling-markers.md)) | Must | Unit tests: concurrent increments are exact; histogram `_count`/`_sum`/`_bucket` are consistent; the text writer passes `promtool` | M1 |
| NFR-M03 | Metric names, types and units are exactly as in the metric list above. Every series carries `model_name`, `backend`, `device` and `worker` | Must | Golden test: the scraped name/type/label set equals a checked-in list | M2 (list grows at M3) |
| NFR-M04 | TTFT, TPOT, ITL, E2E, queue, prefill and decode follow the definitions table. TPOT skips requests with 1 token or fewer | Must | Unit tests on a fake clock. Cross-check: run the same load with `vllm bench serve` and compare against our histograms; TTFT and TPOT medians agree within one bucket width (allowing for network time) | M2 (unit), M3 (cross-check) |
| NFR-M05 | Labels have low cardinality and carry no user content. No request IDs, user IDs, API keys, prompt text or file paths in labels ([security](research/domains/security-and-supply-chain.md) F7) | Must | Test: after 1,000 distinct requests, the number of series is unchanged. Label values after the NFR-LG14 canary run hold no marker | M2 |
| NFR-M06 | The engine computes no percentiles and exposes no Prometheus summaries. Percentiles come from histograms in PromQL; benchmark reports use client percentiles | Must | Code review; `promtool` output shows no `summary` type | M2 |
| NFR-M07 | KV block accounting holds: free + used + cached = total blocks at every scrape, and `kv_cache_usage_ratio` = used ÷ total. It is asserted after every step, after every drain, and after every cancel, timeout and disconnect test | Must | Fuzzed trace-replay test checks the invariant after each step and after each drain; the same assertion runs in the cancel, timeout and disconnect tests and after load tests ([reliability](research/domains/reliability.md)) | M3 |
| NFR-M08 | Each backend implements `Backend::memory_stats()` (weights / KV / workspace / free bytes), and it feeds `ulie_device_memory_bytes`. This works where DCGM cannot run (Kaggle, Windows, CPU) | Must | On a T4: the sum of `kind` values is within 5 % of the device total reported by NVML. On CPU: weights match the file size within 5 % | M2 |
| NFR-M09 | `/health` is liveness. It returns 200 while the front end's event loop is alive, including while a model loads. It does no GPU work. In one-process mode, a dead engine means the process exits. In worker mode, it stays 200 while the supervisor restarts the worker, so Kubernetes does not kill a recovering front ([reliability](research/domains/reliability.md) F4, lifecycle rules) | Must | Integration test per state. M5: `kill -9` the worker, and `/health` stays 200 throughout | M2 (one-process), M5 (worker mode) |
| NFR-M10 | `/ready` is readiness. It returns 200 only when the model is loaded, warm-up is done, the engine or worker is alive, the server is not draining and it is not in a crash loop. Otherwise it returns 503 with a small JSON body naming the state (`loading`, `draining`, `engine_dead`, `crash_loop`) | Must | Integration tests: 503 during load, after SIGTERM (drain) and after an injected fatal error; 200 otherwise | M2 |
| NFR-M11 | `/health` and `/ready` need no API key and answer quickly at full load: p99 ≤ 100 ms with 100 concurrent streams. This target is ours and is confirmed at M3 | Must | Probe loop during a saturation run with `vllm bench serve` | M3 |
| NFR-M12 | Metrics overhead is below 1 % of engine step time. `observe()` is called once per request event or once per step, never per kernel. It takes no lock and allocates no memory. A scrape never blocks the engine loop ([observability](research/domains/observability.md)) | Must | Benchmark with metrics on and off on REF-T (same seed and load, 3 runs each, per [benchmarking](design-history/benchmarking.md)): the step-time difference is < 1 %. A microbenchmark of `observe()` is also run and reported | M3 |
| NFR-M13 | Profiling markers: one `ULIE_RANGE(name)` / `ULIE_MARK(name)` macro, compiled to NVTX v3 (NVIDIA), ROCTx (AMD) or a no-op. Ranges cover at least: `schedule`, `prepare_inputs`, `prefill`, `decode`, `sample`, `detokenize`. A build flag compiles them out | Must | `nsys profile` on a Kaggle T4 shows the ranges on the timeline | M2 |
| NFR-M14 | Vendor marker and telemetry headers (NVTX, ROCTx, ITT, NVML) appear only under `src/backends/` and `src/kernels/` (architecture rule AR-01 in [architecture](design-history/architecture.md)) | Must | CI include check | M1 |
| NFR-M15 | ROCTx markers appear in AMD profiler output | Should | HIP compile-only CI builds the ROCTx path (M2). `rocprofv3` marker trace on a rented MI300X shows the ranges (M5) | M2 (build), M5 (run) |
| NFR-M16 | An ITT (Intel VTune) implementation of the marker macro for CPU profiling | Could | VTune timeline on the laptop shows the ranges | M4 |
| NFR-M17 | Device telemetry (GPU utilisation, power, temperature, ECC/XID errors) comes from vendor exporters: DCGM exporter (NVIDIA), AMD Device Metrics Exporter (AMD), node_exporter (host). The engine does not collect it. Exporter versions are pinned, because DCGM metric names changed between versions ([observability](research/domains/observability.md) F5) | Should | Compose profile on a rented NVIDIA GPU: Prometheus scrapes dcgm-exporter, and the dashboard device panels show data | M3 |
| NFR-M18 | AMD Device Metrics Exporter wired into the same compose and dashboard. Metric names are checked when AMD work starts (unverified today) | Should | Run on a rented MI300X; device panels show data | M5 |
| NFR-M19 | The docs say plainly that NVML "GPU utilisation" means "a kernel was running", not "the chip was busy". The dashboard prefers DCGM profiling fields (SM, tensor, DRAM activity) where they exist | Should | Doc review; dashboard panel titles | M3 |
| NFR-M20 | `deploy/monitoring/`: a docker compose file (ULIE + Prometheus 3.x + Grafana) and one Grafana dashboard JSON. Panels: TTFT/TPOT/ITL p50/p95/p99, SLO attainment, tokens/s, req/s, error rate by `status`, rejections by `reason`, running and waiting requests, KV usage, preemptions, prefix hit rate, memory split, step time, batch size, and device panels when an exporter is present. Runs on the laptop CPU | Should | CI smoke test: compose up with the CPU image, run a short benchmark, then query the Prometheus API for every panel's expression and check that each returns data | M3 |
| NFR-M21 | The metric list is versioned and documented (name, type, labels, unit, definition). A rename or removal follows a deprecation policy: deprecated in release X, hidden in X+1, removed in X+2, as vLLM does ([observability](research/domains/observability.md) F1) | Should | Golden test (NFR-M03) fails on any change that is not documented; release-notes check | M3 |
| NFR-M22 | OpenTelemetry tracing (OTLP export, W3C `traceparent` propagation) as an optional CMake flag, off by default. **Differs from the brief's "Prometheus + OpenTelemetry"**: deferred by [D21](decisions.md) because opentelemetry-cpp pulls in protobuf and gRPC or curl ([observability](research/domains/observability.md) F3). The finish-line timestamps (NFR-LG11) are the input. Owner to confirm | Later | Spans for a request appear in Jaeger in the compose example | after v1.0 |
| NFR-M23 | Direct NVML / AMD SMI polling by the engine, for places where no exporter can run (Windows, Colab) | Later | Gauges match `nvidia-smi` within 5 % | after v1.0 |
| NFR-M24 | The engine computes GPU utilisation, power or temperature itself in v1 | Won't | n/a (covered by NFR-M17) | n/a |

Request timestamps in the finish line are NFR-LG11. The opt-in step trace is NFR-LG27.

### Trade-offs and open points

| Item | Note | Source |
|---|---|---|
| OpenTelemetry deferred | Differs from the brief. Owner to confirm at review. Prometheus 3's OTLP receiver keeps a push path open later | [D21](decisions.md), [observability](research/domains/observability.md) F2-F3 |
| TPOT for single-token requests | We skip them; vLLM records 0. A small difference in averages, documented | [ADR-0019](adr/0019-observability-metrics-and-profiling-markers.md) |
| `requests_total{status}` vs vLLM `request_success_total{finished_reason}` | The one deliberate name change apart from `_ratio`; it also counts failures. Dashboards need one query edit | [observability](research/domains/observability.md) recommendation |
| Profiler access on Kaggle | Nsight Systems timelines are likely to work; Nsight Compute counters may be blocked (`ERR_NVGPUCTRPERM`). Kernel deep-dives may need a rented VM with root. Unverified | [observability](research/domains/observability.md) F6 |
| Health p99 target (NFR-M11), the extra bucket edges and `ulie_device_oom_total` | Our own proposals, not taken from a source. Confirm at M3 | n/a |

---

## 5. Error handling and reliability

This section covers how ULIE fails: what it detects, what the client sees, what gets cleaned up and how each case is tested. It follows [D16](decisions.md) (HTTP + SSE), [D17](decisions.md) (staged process model) and [ADR-0012](adr/0012-staged-process-model.md). The main evidence is [reliability](research/domains/reliability.md). The other sources are [scheduling-and-batching](research/domains/scheduling-and-batching.md), [api-and-serving](research/domains/api-and-serving.md), [memory-and-kv-cache](research/domains/memory-and-kv-cache.md), [hardware-and-accelerators](research/domains/hardware-and-accelerators.md), [model-formats-and-loading](research/domains/model-formats-and-loading.md), [security-and-supply-chain](research/domains/security-and-supply-chain.md) and [testing-and-benchmarking](research/domains/testing-and-benchmarking.md).

### Principles
- **Fail loudly, fail small.** A request-level problem fails only that request. A process-level problem stops the process with a clear message. Nothing hangs in silence.
- **Some GPU errors cannot be fixed in the process.** After an illegal memory access, CUDA says "the process must be terminated and relaunched". So recovery means a new process, never an in-place reset ([reliability](research/domains/reliability.md) F1).
- **Out-of-memory is a normal error.** A failed allocation is not sticky. ULIE refuses or preempts work and keeps serving ([reliability](research/domains/reliability.md) F1).
- **No silent fallback.** Device, backend and precision never change unless the user asked for it ([hardware-and-accelerators](research/domains/hardware-and-accelerators.md), [recommended-stack](research/recommended-stack.md) "Fallback policy").
- **The server never retries a generation.** The `openai` SDK already retries 429 and 5xx twice by default ([reliability](research/domains/reliability.md) F6).

### Failure table
| # | Failure | How it is detected | What ULIE does | What the client sees | Cleanup | Source |
|---|---|---|---|---|---|---|
| F-1 | Out of memory at start (RAM or VRAM) | Memory estimate before loading; allocation fails while sizing the KV pool or during the profile run | Prints memory needed and memory free, plus fixes (smaller `max_model_len`, quantised weights, smaller KV dtype). Exits with a non-zero code | Nothing: the server never becomes ready | RAII frees every partial allocation | [reliability](research/domains/reliability.md) failure table; [memory-and-kv-cache](research/domains/memory-and-kv-cache.md) F9 |
| F-2 | Device out of memory while serving (`cudaErrorMemoryAllocation`, `hipErrorOutOfMemory`) | Error code from the allocation call (not sticky) | Fails or preempts only the requests affected. Keeps serving. Counts it in a metric | 503 + `Retry-After` for those requests; nothing for the rest | That batch's scratch memory is freed | [reliability](research/domains/reliability.md) F1 |
| F-3 | KV pool exhausted | Scheduler block accounting | GPU: preempt by recompute (newest request first, all of its blocks or none). CPU: no-evict admission, so new work waits in the queue. Never crashes | A longer wait. 400 if the request can never fit | Blocks go back to the pool | [scheduling-and-batching](research/domains/scheduling-and-batching.md) F6; [recommended-stack](research/recommended-stack.md) "Preemption" |
| F-4 | Model load failure or invalid weights (truncated file, bad header, wrong dtype or shape, offsets past end of file, pickle, hash mismatch) | Strict checks in the safetensors (later GGUF) reader; SHA-256 check (NFR-S10) | Error names the file and the tensor. Exits with a non-zero code. Pickle files are refused | Nothing: the server never becomes ready | RAII frees partial allocations | [model-formats-and-loading](research/domains/model-formats-and-loading.md) F5, F10; [security-and-supply-chain](research/domains/security-and-supply-chain.md) |
| F-5 | Sticky device error (CUDA 700 illegal address, 719 launch failure, 214 uncorrectable ECC; HIP illegal address, prior launch failure) or a fatal Xid | Error code at the next sync point (end of step), looked up in the backend's sticky-error table | `/ready` returns 503. In-flight requests fail. Logs the code, the step and the request IDs. Exits with a non-zero code. Docker, systemd or K8s restarts it. In v1.0 worker mode, the front restarts the worker instead | 500 `engine_restarting`, or a final SSE `error` event if streaming. New requests get 503 | The OS frees the device context with the process | [reliability](research/domains/reliability.md) F1, F2; ADR-0012 |
| F-6 | Worker crash (segfault, abort), worker mode only | Child process exits, or the IPC channel hits EOF | Same as F-5. The front stays up | Same as F-5 | Parent-death signal or Job Object, so no orphan holds VRAM | [reliability](research/domains/reliability.md) F5 |
| F-7 | Engine hang (no error raised) | Step heartbeat is older than the watchdog limit while work is pending | Soft limit: dump state to the log. Hard limit: treat as F-5 | As F-5 after the hard limit | As F-5 | [reliability](research/domains/reliability.md) F2 (SGLang watchdog) |
| F-8 | NaN or Inf in logits | Cheap check on the logits each step (full check in debug mode) | Fails that request only and logs the step. Other requests continue | 500 `server_error`, or an SSE `error` event | That request's blocks are freed | [reliability](research/domains/reliability.md) failure table |
| F-9 | Request timeout | Per-request deadlines (total time; optionally queue time and TTFT), checked each step | Aborts the request | 504 if nothing was sent yet. Otherwise the partial text, then an error or timeout ending | KV blocks freed in the same step | [reliability](research/domains/reliability.md) failure table; [scheduling-and-batching](research/domains/scheduling-and-batching.md) F2 |
| F-10 | Client disconnect | Socket write fails or the socket closes | Aborts within one engine step | n/a | KV blocks freed | [scheduling-and-batching](research/domains/scheduling-and-batching.md) F8; [api-and-serving](research/domains/api-and-serving.md) R9 |
| F-11 | Overload | Bounded wait queue, limited by request count and by queued prompt tokens | Rejects new arrivals early. Running requests keep their latency | 503 `server_is_overloaded` + `Retry-After` | n/a | [reliability](research/domains/reliability.md) F6; [scheduling-and-batching](research/domains/scheduling-and-batching.md) F8 |
| F-12 | Unsupported hardware or dtype (no GPU, driver too old, BF16 on T4, op not supported on device) | Device discovery, driver version check and op `supports()` check at start | Refuses to start, with diagnostics: what was found, what is needed, how to fix it. Never falls back unless asked | Nothing: the server never becomes ready | n/a | [hardware-and-accelerators](research/domains/hardware-and-accelerators.md) |
| F-13 | Network failure while downloading a model | HTTP error | Retries GETs with exponential backoff and Range resume | n/a (happens at start) | Partial file kept as `.part`, checked before use | [reliability](research/domains/reliability.md) failure table |

### Failure handling requirements
Weight-file checks (F-4) are owned by section 2: NFR-S01, NFR-S03, NFR-S05 and NFR-S10. KV pool reservation at start is NFR-SC08.

| ID | Requirement | Priority | How verified | First milestone |
|---|---|---|---|---|
| NFR-R01 | Before loading, ULIE prints its memory estimate (weights + KV + workspace, NFR-SC09). If the model cannot fit, it exits with a non-zero code and states memory needed, memory free and possible fixes (F-1). | Must | Test with a fake memory budget flag on CPU (and on T4 at M2); check the message and exit code | M1 |
| NFR-R02 | A runtime device OOM fails or preempts only the affected requests. The server keeps serving, and the event is counted in `ulie_device_oom_total` (F-2). | Must | Fault injection (`alloc_fail`): other requests finish with correct output; metric goes up | M2 |
| NFR-R03 | When the KV pool is full, the GPU backend preempts by recompute (newest first, all-or-nothing). The CPU backend uses no-evict admission by default and queues new work, because recompute is very slow on CPU ([ADR-0017](adr/0017-token-budget-step-scheduler.md)). A request that can never fit is rejected at admission (NFR-SC13). The engine never crashes (F-3). | Must | Overfill test and trace replay on CPU: no preemption events on CPU, outputs identical with and without memory pressure | M3 |
| NFR-R04 | Each GPU backend classifies errors with a table of sticky and recoverable codes. Unknown codes count as sticky. HIP is treated as sticky even where the docs do not say so (F-5). | Must | Unit test of the classifier for every listed code; review the table against the vendor docs | M2 |
| NFR-R05 | Device errors are checked at every step's sync point, because CUDA reports them later than the call that caused them. | Must | Code review; the OOB-kernel test (NFR-R36) shows the error caught within one step | M2 |
| NFR-R06 | On a sticky error: readiness goes to 503. In-flight requests end with 500 `engine_restarting` or a final SSE `error` event. One log line gives the error code, the step and the request IDs. The process exits with a non-zero code within 10 s (target). | Must | Fault injection `illegal_address` on Kaggle T4; check client responses, log line, exit code and time | M2 |
| NFR-R07 | NaN or Inf in a request's logits fails that request only (500 or SSE `error`). Other requests in the batch continue (F-8). | Must | Fault injection `nan` on one request in a batch of 4; the other 3 match their reference output | M2 |
| NFR-R08 | Per-request deadlines (total time; optional queue time and TTFT) are checked every step. On expiry, ULIE returns 504 if nothing was sent, or the partial text plus a timeout ending if something was. Blocks are freed in the same step (F-9). | Must | Deadline test: streaming and non-streaming; block count back to baseline | M3 |
| NFR-R09 | On client disconnect, the request is aborted and its KV blocks freed within one engine step (F-10). | Must | Disconnect test mid-stream; block accounting returns to baseline by the next step | M2 |
| NFR-R10 | The wait queue is bounded by request count and by queued prompt tokens. When full, new requests get 503 `server_is_overloaded` with `Retry-After` (F-11). | Must | Load test above the limit: rejected requests get 503 + `Retry-After` | M3 |
| NFR-R11 | Overload must not hurt admitted requests: p99 TPOT of admitted requests stays within 10% of a run at exactly the limit. The 10% is a target, to be fixed after the first measurement. | Must | Same load test; compare p99 under the [benchmarking](design-history/benchmarking.md) protocol | M3 |
| NFR-R12 | 429 `rate_limit_error` is used only for per-key rate limits (NFR-S18), never for server overload. | Could | API test once per-key limits exist | after v1.0 |
| NFR-R13 | At start, ULIE detects devices, driver and runtime versions, CPU ISA and capability flags. If the requested setup is missing or unsupported, it refuses to start with a one-line diagnostic: found / needed / how to fix (F-12). Cases: no GPU; driver older than the build needs (for example the CUDA 13 build on a driver below 580); GPU arch not in the fat binary and no PTX; ROCm arch not compiled; missing CPU ISA; unsupported dtype (BF16 on a T4); too little memory for the weights (NFR-R01). | Must | Run the GPU build with `CUDA_VISIBLE_DEVICES=""`; load a BF16 model on T4 without `--dtype fp16`; `ulie info` tests with a mocked device and driver query; check message and exit code (a diagnostic, not a raw CUDA error code) | M2 |
| NFR-R14 | No silent fallback. Backend, device, weight dtype, KV dtype and quant format are fixed at start. Any change from what was requested is an error unless the user passed `--allow-fallback` or an explicit flag. Precision never changes at run time. | Must | Tests for each fallback case (no GPU, unsupported dtype); code review of the selection path | M2 |
| NFR-R15 | The effective backend, device, dtypes and quant format appear in the start-up log (NFR-LG18), in `GET /v1/models` metadata and as a metric label (`ulie_engine_info`). | Must | API and metrics test reads all three and compares them | M2 |
| NFR-R16 | An unsupported op + dtype + device combination fails at load time, never in the middle of a request. | Must | Test with a deliberately unsupported op registration | M2 |
| NFR-R17 | Model downloads (if ULIE downloads) retry with exponential backoff and Range resume. The partial `.part` file is checked before use (F-13). | Should | Kill the network mid-download, then resume; hash matches | M3 |

### Error schema and HTTP codes
Every error response uses the OpenAI error envelope: `{"error": {"message", "type", "param", "code"}}` ([api-and-serving](research/domains/api-and-serving.md), "Validation"). The `429`/`rate_limit_error` and `503`/`server_is_overloaded` pairs come from OpenAI's docs as cited in [api-and-serving](research/domains/api-and-serving.md). The other `code` values are ULIE's own.

| HTTP | `type` | Example `code` | When |
|---|---|---|---|
| 400 | `invalid_request_error` | `invalid_parameter`, `context_length_exceeded`, `unsupported_content` | Bad JSON, out-of-range values (NFR-S19), image or audio parts before multimodal, a prompt that can never fit |
| 401 | `authentication_error` | `invalid_api_key` | Missing or wrong key on any route except health and readiness (NFR-S13, [ADR-0020](adr/0020-security-model.md)) |
| 403 | `permission_error` | `admin_key_required` | User key on an admin route, or no admin key configured (NFR-S14) |
| 404 | `not_found_error` | `model_not_found` | Unknown `model` |
| 413 | `invalid_request_error` | `request_too_large` | Body over the size cap (NFR-SC14) |
| 429 | `rate_limit_error` | `rate_limit_exceeded` | Per-key rate limit only (Could, after v1.0) |
| 500 | `server_error` | `engine_restarting`, `internal_error`, `numerical_error` | Sticky device error, worker crash, NaN/Inf |
| 503 | `server_error` | `server_is_overloaded`, `not_ready`, `draining` | Queue full, still loading, restarting, shutting down. Always sent with `Retry-After` |
| 504 | `server_error` | `request_timeout` | Deadline reached before any token was sent |

Once streaming has started, the status code is already 200. From then on, every failure ends the stream with a final SSE `error` event carrying the same envelope, and the connection is closed. Input limits themselves are owned by section 2 (NFR-S19 to NFR-S21).

| ID | Requirement | Priority | How verified | First milestone |
|---|---|---|---|---|
| NFR-R18 | Every error response is JSON in the OpenAI envelope with the status code from the table above. No HTML, no plain text, no stack traces. | Must | API tests with the official `openai` SDK: each case raises the SDK's matching exception class (`BadRequestError`, `AuthenticationError`, and so on) | M2 |
| NFR-R19 | A failure after streaming has started ends with a final SSE `error` event, then the stream closes. It never hangs. | Must | Fault injection mid-stream (`nan`, `illegal_address`); the client gets the event and EOF | M2 |
| NFR-R20 | The server never retries a generation. The docs warn that the `openai` SDK retries 429 and 5xx twice by default, so one prompt may be generated more than once. | Must | Code review; a docs check | M2 |
| NFR-R21 | `Retry-After` is worked out from queue state (at least 1 s), not a fixed constant. | Should | Load test: the value grows with queue depth | M3 |
| NFR-R22 | The timeout ending for a stream that already sent tokens (`finish_reason` value or `error` event) is chosen so the `openai` SDK parses it without raising an exception. | Must | SDK test against both streaming and non-streaming timeouts | M3 |

### Process model (D17, ADR-0012)
Restart time (process start to ready, split into load, allocation and warm-up) is measured by NFR-P27.

| ID | Requirement | Priority | How verified | First milestone |
|---|---|---|---|---|
| NFR-R23 | HTTP threads and the engine thread talk only through `EngineChannel` (submit, stream, cancel, stats). They pass messages and share no mutable state. | Must | Code review; the engine test suite runs behind a fake channel | M2 |
| NFR-R24 | Single-process mode (v0.x) fails fast on sticky errors and relies on an outside restart. The repo ships a Docker restart policy, a systemd unit and K8s probe examples (including a startup probe for slow loads). | Must | Fault-injection test in the CUDA Docker image on T4: container exits and restarts, then serves again | M3 |
| NFR-R25 | Worker mode (v1.0): a front process plus an engine-worker process, with a supervisor in the front. It is on by default when it lands; `--single-process` stays for debugging. While the worker restarts, the front keeps `/health` at 200, returns 503 to new requests and fails in-flight requests cleanly. | Should | `kill -9` of the worker under load, on Linux and Windows | M5 |
| NFR-R26 | No orphan worker holds device memory after the front dies. Linux uses `PR_SET_PDEATHSIG` (workers spawned from a long-lived thread), Windows uses a Job Object with `KILL_ON_JOB_CLOSE`, and the worker exits on channel EOF ([reliability](research/domains/reliability.md) F5). | Should | `kill -9` of the front; `nvidia-smi` shows the VRAM freed within 5 s; repeated on Windows | M5 |
| NFR-R27 | Crash-loop breaker: more than 3 worker restarts in 5 minutes means no more restarts. ULIE stays not-ready and exits with a non-zero code, so an outside supervisor or a person takes over. Restarts use backoff. | Should | Fault-injection test that crashes the worker on every start | M5 |
| NFR-R28 | In worker mode, a load failure (F-4) is reported as `load_failed`. The front stays not-ready and does not restart in a loop. | Should | Start with a corrupted model in worker mode | M5 |
| NFR-R29 | The per-token cost of IPC in worker mode, compared with single-process mode, is measured and published. | Should | Benchmark both modes with the same settings ([benchmarking](design-history/benchmarking.md)) | M5 |

### Health, shutdown and drain
`/health` (liveness) and `/ready` (readiness) are defined once, in section 4: NFR-M09, NFR-M10 and NFR-M11.

| ID | Requirement | Priority | How verified | First milestone |
|---|---|---|---|---|
| NFR-R30 | On SIGTERM or SIGINT, ULIE sets `/ready` to 503, refuses new requests with 503 `draining`, lets in-flight requests finish for up to `drain_timeout` (default 25 s, under K8s's 30 s grace period), aborts the rest with an error event, frees resources and exits with code 0. | Must | SIGTERM under load: no request cut before the timeout; exit code 0; total time ≤ 25 s + 2 s | M3 |
| NFR-R31 | A second SIGTERM or SIGINT during drain aborts everything at once and exits. | Should | Signal test | M3 |
| NFR-R32 | Graceful shutdown works on Windows through a console control handler (Ctrl-C, window close). The Windows behaviour is unverified in the research. | Should | Manual and CI test on Windows | M5 |

### Watchdog
| ID | Requirement | Priority | How verified | First milestone |
|---|---|---|---|---|
| NFR-R33 | The engine updates a heartbeat (`ulie_engine_last_step_timestamp_seconds`) at every step. A watchdog thread (in the front, in worker mode) checks it only while work is pending, so an idle engine never counts as hung. | Must | Unit test: idle for longer than the hard limit causes no trip | M3 |
| NFR-R34 | Soft limit: the watchdog writes the step number, running requests and KV stats to the log, then keeps running. Hard limit: it treats the hang as a sticky error (NFR-R06). The hard limit defaults to 300 s (SGLang's default) until ULIE's own step times are measured. Both limits are configurable. | Must | Fault injection `hang` (sleep inside a step): soft dump first, then the crash path | M3 |

### Leak checks
KV block accounting (free + used + cached = total) is NFR-M07.

| ID | Requirement | Priority | How verified | First milestone |
|---|---|---|---|---|
| NFR-R35 | Host code is free of leaks and undefined behaviour under AddressSanitizer, LeakSanitizer and UBSan. | Must | Sanitizer CI job on the full CPU test suite: zero reports | M1 |
| NFR-R36 | GPU code has no device leaks or out-of-bounds accesses: `compute-sanitizer --leak-check full` and memcheck report nothing on the GPU test suite ([reliability](research/domains/reliability.md) F7). | Must | Run on Kaggle T4 at every GPU milestone | M2 |
| NFR-R37 | Soak: 1 hour at moderate load. After warm-up, RSS, device memory and KV block counts grow by less than 1%. The 1% is ULIE's target; the research note says "flat". | Must | Soak runner at each release ([testing-and-benchmarking](research/domains/testing-and-benchmarking.md)) | M3 |

### Fault-injection tests
| ID | Requirement | Priority | How verified | First milestone |
|---|---|---|---|---|
| NFR-R38 | Debug-only fault-injection flags: `alloc_fail`, `illegal_address` (a kernel that writes out of bounds), `nan`, `hang`, `slow_client`, `kill_worker`. They are compiled only into debug or test builds, never into release binaries. | Must | Build test: the release binary rejects the flags; symbol check | M2 (first flags), M3 (full set) |
| NFR-R39 | Every row F-1 to F-13 has at least one automated test. A table in the test docs maps each row to its test. Rows that need a GPU run on the T4 job; the rest run in CPU CI. | Must | Review of the mapping table; CI results | M3 |
| NFR-R40 | The crash-and-restart path is proven on real hardware: an out-of-bounds kernel on Kaggle T4 leads to non-zero exit, Docker restart and serving again. | Must | Fault-injection run on T4, logged in the milestone write-up | M3 |
| NFR-R41 | HIP behaviour is checked on MI300X: run `illegal_address` and record whether the context recovers. ULIE keeps treating HIP errors as sticky either way. | Should | Test run on rented MI300X; result in the AMD write-up | M5 |

### Won't (v1)
| ID | Requirement | Priority | Reason | First milestone |
|---|---|---|---|---|
| NFR-R42 | Recovery inside the process after a sticky device error | Won't | CUDA requires a new process ([reliability](research/domains/reliability.md) F1, option B rejected) | n/a |
| NFR-R43 | Server-side retry of generations | Won't | Clients retry already; only the layer directly above should retry ([reliability](research/domains/reliability.md) F6) | n/a |
| NFR-R44 | Idempotency keys | Won't | The IETF draft is still not an RFC, and generation has no side effects. Revisit after v1 | n/a |
| NFR-R45 | Cross-machine high availability or failover | Won't | One node in v1; restarts come from Docker, systemd or K8s | n/a |
| NFR-R46 | Client-side circuit breakers | Won't | They belong in gateways. ULIE has only the crash-loop breaker (NFR-R27) | n/a |

### Risks and open points
| Item | Note | Source |
|---|---|---|
| HIP stickiness is not documented | Design as if sticky; test at the AMD milestone (NFR-R41) | [reliability](research/domains/reliability.md) F1 |
| Windows signal and console handling is unverified | NFR-R32 is a Should until tested | [reliability](research/domains/reliability.md) |
| Restart time is unknown | Estimated at seconds to tens of seconds for 0.5B-8B models; measure (NFR-P27) | [reliability](research/domains/reliability.md) F3 |
| Watchdog hard-limit default | 300 s is borrowed from SGLang; set ULIE's own value from measured step times | [reliability](research/domains/reliability.md) F2 |
| Whether the `openai` SDK honours `Retry-After` | Unverified; check during the M3 API tests | [reliability](research/domains/reliability.md) F6 |
| IPC transport for worker mode | libzmq or our own framing; decide at M5 | [reliability](research/domains/reliability.md), ADR-0012 |
| NFR-R11, NFR-R37 and NFR-R06 thresholds | 10%, 1% and 10 s are targets, not measurements; confirm after the first runs | ULIE's own targets |

---

## 6. Scalability limits and portability

This section states what ULIE v1 can and cannot scale to, and where it runs. A limit written here is a design choice, not a bug. Each one is documented, shown in `ulie info` or `/metrics`, and tested.

**Short version**
- v1 runs on **one node, one process, one model and one device**. Tensor parallelism has interfaces in the code but no working implementation. Scale-out means several replicas behind a router that someone else provides.
- The KV pool sets how many sequences can run at once and how long a context can be. Both come from a formula printed at start-up, not from fixed numbers.
- The HTTP layer is cpp-httplib, which uses one blocking thread per connection. That puts a hard cap on open streams. The cap is a setting, and load tests at 1, 10, 50 and 100 streams check it.
- Platforms follow tiers ([D13](decisions.md), [ADR-0008](adr/0008-platform-support-tiers.md)). Tier 1 is Linux x86-64 CPU and Linux + NVIDIA sm_75 or newer. Toolchain: CUDA 13.x (driver ≥ 580) with a CUDA 12.x fallback, and ROCm 10.x for AMD.

### Scale model (v1)
| ID | Requirement | Priority | How verified | First milestone |
|---|---|---|---|---|
| NFR-SC01 | One `ulie` process serves **one model on one device**. Other GPUs on the host are not touched. | Must | Integration test on Kaggle 2× T4: with `--device cuda:0`, `nvidia-smi` shows no ULIE memory on GPU 1. README states the limit | M2 |
| NFR-SC02 | A host with several GPUs is served by **several processes, one per GPU**, each with its own `--device` and port. | Should | Two instances on Kaggle 2× T4 serve load at the same time. Neither one's memory appears on the other's GPU | M3 |
| NFR-SC03 | Tensor parallelism has interfaces in v1 but no working implementation. `ParallelConfig`, `Communicator` with `NullCommunicator`, a sharding rule per weight with `load(rank, world)`, layers and KV sized from *local* head counts, and `StepPlan` + `Executor` (`LocalExecutor`) all exist and run with world = 1 ([distributed-inference](research/domains/distributed-inference.md), [ADR-0017](adr/0017-token-budget-step-scheduler.md)) | Must | Unit tests call the loader with `(0, 1)` and run the scheduler through `LocalExecutor`. Code review checks that no layer reads a global head count | M3 |
| NFR-SC04 | A CPU test with TP = 2 and a thread communicator gives the same output as TP = 1. This tests sharding without a GPU ([distributed-inference](research/domains/distributed-inference.md)) | Should | CPU CI: logits match within the tolerance used by the model-correctness tests | M4 |
| NFR-SC05 | GPU tensor parallelism over NCCL/RCCL. First target is TP = 2 on Kaggle 2× T4 ([recommended-stack](research/recommended-stack.md) section 9) | Later | Post-v1 milestone | after v1.0 |
| NFR-SC06 | Pipeline, expert and context parallelism, multi-node, and disaggregated prefill/decode are **not in v1**. These need hardware outside the budget, and vLLM's docs say disaggregation does not raise throughput ([scheduling-and-batching](research/domains/scheduling-and-batching.md), [distributed-inference](research/domains/distributed-inference.md)) | Won't | The README out-of-scope list names them | M1 |
| NFR-SC07 | **One model per process.** Serving several models means running several processes behind a router. This follows the one-model-per-server pattern of vLLM, SGLang and llama-server ([reliability](research/domains/reliability.md)) | Must | `/v1/models` lists exactly one model. A request for any other model name gets 404 `model_not_found` | M2 |

### Capacity: sequences, context and request size
Capacity comes from the memory estimator in [memory-and-kv-cache](research/domains/memory-and-kv-cache.md) F9 and [ADR-0016](adr/0016-paged-kv-cache-and-prefix-index.md). Section 1, Worked example 1, gives the numbers for the reference models.

```
kv_per_token = 2 × layers × kv_heads × head_dim × kv_bytes   (+ scales)
kv_pool      = (device_free × fraction) − weights − workspace(profiled) − safety_margin
blocks       = floor(kv_pool / (block_size × kv_per_token))
```

| ID | Requirement | Priority | How verified | First milestone |
|---|---|---|---|---|
| NFR-SC08 | The KV pool and workspace are allocated **once at start-up** from the formula. Workspace is measured by a profiled worst-case forward at `max_num_batched_tokens`. After warm-up, the serving loop makes no device allocations ([memory-and-kv-cache](research/domains/memory-and-kv-cache.md), [reliability](research/domains/reliability.md)) | Must | An allocation counter shows zero device allocations during a 10-minute load run. Test with a device mock | M3 |
| NFR-SC09 | Before the model loads, start-up prints the estimate: weights, KV bytes per token, block size, blocks and tokens in cache. The same values are exported as metrics | Must | Qwen2.5-1.5B fp16 prints 28 KiB per token. Accuracy of the reported capacity against the formula is NFR-P23 | M3 |
| NFR-SC10 | **Max concurrent sequences** = the smaller of `--max-num-seqs` and what the pool can hold with the per-sequence block reserve (watermark). The default `--max-num-seqs` is chosen by benchmark at M3 (vLLM's code default is 128, [scheduling-and-batching](research/domains/scheduling-and-batching.md)) and printed at start-up | Must | Scheduler test with a fake runner and a tiny pool: sequence N + 1 waits in the queue, and nothing runs out of memory or preempts endlessly | M3 |
| NFR-SC11 | **Max tokens per step** (`--max-num-batched-tokens`) bounds the workspace and the size of a prefill chunk | Must | Unit test: no step plan exceeds the budget. The profiled workspace is taken at this value | M3 |
| NFR-SC12 | **Max context** = the smallest of: the model's `max_position_embeddings` (after the config's own RoPE scaling), `--max-model-len`, and the pool size. ULIE never extends context beyond what the config declares | Must | Config-normaliser tests for `rope_scaling` and `rope_parameters`. Setting `--max-model-len` above the model limit fails at start-up | M2 |
| NFR-SC13 | A request whose `prompt + max_tokens` is longer than max context, or can **never** fit in the pool, is rejected with 400 before it is queued. Otherwise it would loop forever in preemption ([memory-and-kv-cache](research/domains/memory-and-kv-cache.md) F9) | Must | Negative API tests, one per limit. On the fake runner, the request never reaches the scheduler | M3 |
| NFR-SC14 | **Max request size:** the body-size limit is a setting with a ULIE default far below cpp-httplib's built-in 100 MB ([security-and-supply-chain](research/domains/security-and-supply-chain.md)). Proposed default is 8 MiB, which leaves room for a full 128K-token prompt as JSON (an estimate, to confirm at M2). The prompt-token cap defaults to max context | Must | A body over the limit gets 413. Too many prompt tokens gets 400. Neither crashes, and memory does not grow | M2 |
| NFR-SC15 | A published capacity table for each reference setup (model × GPU × KV dtype: tokens in cache, 4K-token sequences) agrees with measurement within 10%. The planning numbers come from [memory-and-kv-cache](research/domains/memory-and-kv-cache.md) F1, for example Qwen2.5-1.5B fp16 on T4 ≈ 398K tokens at fp16 KV | Should | Measured on T4 and on one rented L4 or 4090. Results committed under `results/` per [benchmarking](design-history/benchmarking.md) | M4 |

CPU no-evict admission and GPU preemption are NFR-R03. The other input limits (`n`, `top_logprobs` ≤ 20, stop strings, token-id range, wall time) are in NFR-S19 and NFR-S20. The bounded queue and 503 + Retry-After are NFR-R10. Neither set is repeated here ([ADR-0020](adr/0020-security-model.md)).

### HTTP connection model
cpp-httplib uses blocking I/O. Its thread pool is max(8, cores − 1) and can grow to 4×. One connection holds one thread for its whole life, including idle keep-alive and SSE streams. On the 8-core/16-thread dev box (16 logical CPUs) that is 15 to 60 threads, from the formula in httplib.h v0.67.0 ([api-and-serving](research/domains/api-and-serving.md) F9). It warns that slow clients can use up all the threads.

| ID | Requirement | Priority | How verified | First milestone |
|---|---|---|---|---|
| NFR-SC16 | The HTTP server sits behind ULIE's own `HttpServer` interface. cpp-httplib is the v1 implementation ([ADR-0011](adr/0011-openai-compatible-http-api.md)) | Must | Code review: no cpp-httplib types outside `server/` | M2 |
| NFR-SC17 | Thread-pool size and max concurrent connections are **explicit settings** with printed defaults. The docs say that each open connection, including idle keep-alive and SSE, uses one thread | Must | Config test. `ulie info` and start-up log show the effective values | M2 |
| NFR-SC18 | When connections reach the cap, a new connection is refused or closed quickly. It is not left hanging. `/health`, `/ready` and `/metrics` stay answerable at the cap because some thread headroom is kept for them (design choice, to confirm against the library at M3) | Must | Load test at cap + 10 connections: extra clients get a 503 or a closed connection within 1 s. `/health` p99 stays under 100 ms (NFR-M11) | M3 |
| NFR-SC19 | Idle keep-alive, header-read and write timeouts are set by default, so slow or stalled clients cannot hold threads. The values are in NFR-S20 | Must | slowloris-style test: stalled connections are closed within the timeout and the thread count returns to baseline | M3 |
| NFR-SC20 | **Load-test gates** (table below) pass on CPU and on T4 before M3 closes, and are re-run at M4 and M5 and at every release. This is the mitigation for risk R-1 in [api-and-serving](research/domains/api-and-serving.md) | Must | Script in `tools/` using pinned `vllm bench serve`. Results saved with `environment.json` per [benchmarking](design-history/benchmarking.md) | M3 |
| NFR-SC21 | **Swap trigger:** if the 100-stream gate fails because of the HTTP thread model rather than GPU capacity, the `HttpServer` interface gets an async implementation, and the change is recorded as a decision. This is not done unless a measurement calls for it | Should | Gate result plus a profile showing time spent in HTTP threads. Fake-engine mode separates HTTP cost from model cost | M3 |
| NFR-SC22 | HTTP/1.1 only: no HTTP/2 in the binary. TLS, quotas and routing belong to a reverse proxy (NFR-S16, [api-and-serving](research/domains/api-and-serving.md)). The only exception is the optional built-in TLS build flag (NFR-S17, Could) | Won't | Docs show an nginx/Envoy example in front of ULIE | M3 |

**Load-test gates** (concurrent SSE streams; the connection cap is set ≥ 50 for this run):

| Streams | Model run | Pass criteria |
|---|---|---|
| 1 | Fake engine (`--fake-model`), then the real model | 0 errors. SSE byte-compatible with the pinned `openai` SDK. TTFT and ITL recorded as the baseline |
| 10 | Same | 0 errors. ITL p99 stays within the bound set from the M3 baseline (fake engine: ULIE overhead per token reported) |
| 50 | Same | 0 errors. `/health` p99 under 100 ms. Thread count and RSS return to baseline within 30 s after the run |
| 100 | Same | No crash and no deadlock. Every request is either served or rejected cleanly (503 / connection close) within 1 s. Disconnected clients free their KV blocks within one step. Block accounting holds afterwards (NFR-M07) |

The 1 s, 30 s and 100 ms figures are proposed targets. M3 sets them as fixed values once the first measurements exist. The client-sanity rule (NFR-P06) applies: if the fake engine cannot be measured cleanly at 100 streams, the bottleneck is the client machine, and the run is thrown away.

### Scale-out by replicas
| ID | Requirement | Priority | How verified | First milestone |
|---|---|---|---|---|
| NFR-SC23 | Horizontal scale means **N independent replicas** behind an external router, proxy or Kubernetes Service. ULIE builds no router or gateway in v1. For dense models, data-parallel copies need no engine changes ([distributed-inference](research/domains/distributed-inference.md), [api-and-serving](research/domains/api-and-serving.md) option C3) | Won't (build a router) | README out-of-scope list | M1 |
| NFR-SC24 | Replicas share no state: no database ([ADR-0015](adr/0015-no-database-in-v1.md)) and no shared files except the read-only model. `/ready` is false while loading or draining (NFR-M10). SIGTERM drains (default 25 s, NFR-R30) so a router can move traffic | Should | Docker Compose or kind with 2 CPU replicas behind nginx: stop one mid-load. The other keeps serving, and in-flight requests on the stopped one finish or fail cleanly | M5 |
| NFR-SC25 | The prefix cache is **per replica**. Cache-aware routing (sending a prefix to the replica that holds it) is out of scope. The docs note that hit rates drop with round-robin routing | Should | Docs statement. One measured hit-rate comparison with 1 and 2 replicas | M5 |

### Platform tiers
From [D13](decisions.md) and [ADR-0008](adr/0008-platform-support-tiers.md). "Tested" means the full test suite passes on that platform. Performance claims are made only for Tier 1. An unsupported setup fails at start-up with a clear message (NFR-R13).

| ID | Requirement | Priority | How verified | First milestone |
|---|---|---|---|---|
| NFR-SC26 | **Tier 1: Linux x86-64 CPU.** AVX2 baseline. Built and tested on every push. Benchmarks published | Must | GitHub Actions Linux x64. Laptop runs per [benchmarking](design-history/benchmarking.md) | M1 |
| NFR-SC27 | **Tier 1: Linux + NVIDIA sm_75 and newer.** Fat binary for sm_75, sm_80, sm_86, sm_89 and sm_90, plus PTX for the newest arch ([hardware-and-accelerators](research/domains/hardware-and-accelerators.md)). Tested at each milestone and release | Must | Kaggle T4 (sm_75) every milestone. Rented 3090/4090/L4 (sm_86/89) from M2. Scheduled Modal T4 job | M2 |
| NFR-SC28 | **Tier 2 CPU: Linux arm64 (NEON), Windows x64 (MSVC) and macOS arm64.** Built and tested in CI. No performance claims ([deployment-and-environments](research/domains/deployment-and-environments.md)) | Must | Free GitHub runners on every push. Feasibility lists "CI green on Linux/Windows/macOS" as an early exit check ([feasibility](research/feasibility.md)) | M1 |
| NFR-SC29 | **Tier 2: Windows + CUDA.** Built in CI, not GPU-tested | Should | Windows CUDA compile job passes | M5 |
| NFR-SC30 | **Tier 2: Linux AMD ROCm.** The same CUDA sources compile with HIP from early on (compile-only CI job). The full test suite runs on a rented MI300X (gfx942) before v1.0, and results are published ([ADR-0007](adr/0007-gpu-backend-order-cuda-first-hip-portable.md)) | Must (compile) / Must (MI300X run at M5) | ROCm container compile job on every push from M2. MI300X run at $2.39/h with results committed | M2 (compile), M5 (run) |
| NFR-SC31 | An AVX-512 CPU variant is chosen at start-up when the CPU has it, with AVX2 as the fallback. One release archive serves both ([deployment-and-environments](research/domains/deployment-and-environments.md)) | Should | CI runner with AVX-512 picks the AVX-512 variant. The laptop (AVX2 only) picks AVX2. Outputs match | M4 |
| NFR-SC32 | AMD wave32 (RDNA) consumer GPUs: the code takes warp size from the capability struct, but they are untested because they are not rentable ([feasibility](research/feasibility.md) risk 5) | Later | None in v1. Stated as untested | after v1.0 |

### Toolchain matrix
| Component | Version | Rule | Source |
|---|---|---|---|
| Language | C++20 (core and server); CUDA C++ for kernels | One language from socket to kernel | [ADR-0003](adr/0003-language-cpp-core-and-server.md) |
| Build | CMake 4.x with `CMakePresets.json` (CPU, CUDA, ROCm compile-only, debug, sanitizer) | Dependencies pinned by `URL_HASH` (NFR-S25) | [ADR-0018](adr/0018-build-and-dependencies.md) |
| Linux compilers | GCC and Clang with C++20 support. **Exact versions are not set by the research.** Pin at M1 from the CI images, and check that the GCC version is an accepted nvcc host compiler for the chosen CUDA | Open item | [deployment-and-environments](research/domains/deployment-and-environments.md) |
| Windows compiler | MSVC, latest Visual Studio (cpp-httplib supports only the latest VS; MinGW/MSYS2 unsupported). MSVC 2022 is known to work with CUDA (llama.cpp ships it) | No MinGW builds | [api-and-serving](research/domains/api-and-serving.md), [deployment-and-environments](research/domains/deployment-and-environments.md) |
| macOS compiler | Apple Clang on arm64 runners (version not researched; pin at M1) | CPU only | [ADR-0008](adr/0008-platform-support-tiers.md) |
| NVIDIA primary | **CUDA 13.x** (13.5 latest, driver branch R620). Needs **driver ≥ 580**. Targets sm_75 to sm_90 + PTX | Turing is the oldest arch CUDA 13 supports | [deployment-and-environments](research/domains/deployment-and-environments.md) F1 |
| NVIDIA fallback | **CUDA 12.x** (12.9 proposed; driver ≥ 525), built as a second package if Kaggle's T4 driver is below 580. Decided after the first `nvidia-smi` on Kaggle. `cuda-compat` is also tested, but its use there is unverified | Same pattern as llama.cpp, which ships both | [feasibility](research/feasibility.md) risk 2, [recommended-stack](research/recommended-stack.md) section 7 |
| AMD | **ROCm 10.x** (10.2.0, 18 Nov 2026), hipcc, hipBLAS(Lt). Target gfx942. Compiling without an AMD GPU is believed to work but is unverified | Compile-only job in a ROCm container | [deployment-and-environments](research/domains/deployment-and-environments.md) F2, [hardware-and-accelerators](research/domains/hardware-and-accelerators.md) |
| Rust | Stable toolchain, pinned, for the tokenizer shim only. `Cargo.lock` committed | In the CI matrix. Fallback is tokenizers-cpp | [ADR-0006](adr/0006-tokenizer-hf-tokenizers-via-c-shim.md), [ADR-0018](adr/0018-build-and-dependencies.md) |
| Python | Only in `tools/` and tests. Never needed at run time | Not shipped in runtime images | [D9](decisions.md) |
| Linux distro | CUDA 13.5 supports Ubuntu 22.04, 24.04 and 26.04 (the laptop runs 26.04). Proposed release-build base: the oldest supported LTS, to keep the glibc floor low (to confirm at M1) | Recorded in release notes | [deployment-and-environments](research/domains/deployment-and-environments.md) F1 |
| Containers | NVIDIA Container Toolkit 1.20.2 on the host (CDI mode). ROCm images pass `/dev/kfd` + `/dev/dri` | CPU + CUDA images at M3, ROCm image at M5 | [ADR-0014](adr/0014-deployment-and-hosting.md) |

| ID | Requirement | Priority | How verified | First milestone |
|---|---|---|---|---|
| NFR-SC33 | Every toolchain version (compiler, CUDA/ROCm, CMake, Rust, driver) is pinned, shown by `ulie info`, and saved in `environment.json` with every result (NFR-P02) | Must | CI checks that `ulie info` output matches the pinned list. Benchmark script refuses to run without the environment file | M1 |
| NFR-SC34 | The CUDA 13.x build is primary. A CUDA 12.x build is produced as well if any Tier 1 test platform (Kaggle T4) has a driver below 580. The choice is recorded in decisions | Must | `nvidia-smi` output from Kaggle committed. Both packages pass the T4 suite if both exist | M2 |
| NFR-SC35 | Toolchain and support facts (CUDA, ROCm, drivers, Kaggle image) are re-checked before each milestone closes, because upstreams move fast. ROCm already renumbered from 7.x to 10.x ([feasibility](research/feasibility.md) risk 8) | Should | Milestone checklist item with dated links | M2 |

### Out of scope for v1
| Item | Status | Why | Source |
|---|---|---|---|
| Multi-GPU in one process (TP/PP/EP/CP), multi-node | Later (TP first, after v1.0) | Needs hardware outside the budget. Interfaces exist now | [distributed-inference](research/domains/distributed-inference.md) |
| Disaggregated prefill/decode, KV transfer (NIXL, LMCache) | Won't | Needs 2+ GPUs and RDMA | [scheduling-and-batching](research/domains/scheduling-and-batching.md) |
| Built-in router, gateway, autoscaler, cache-aware routing | Won't | Existing routers and Kubernetes do this | [api-and-serving](research/domains/api-and-serving.md) |
| Several models in one process, hot model swap | Won't | One model per server, as in vLLM, SGLang and llama-server | [reliability](research/domains/reliability.md) |
| HTTP/2, gRPC public API, WebSocket | Won't | [D16](decisions.md). TLS goes to a proxy (NFR-S16); built-in TLS is only an optional Could (NFR-S17) | [ADR-0011](adr/0011-openai-compatible-http-api.md) |
| Intel GPU (SYCL), Apple Metal, Vulkan, NPUs | Later (designed for, not built) | Untestable on this budget | [ADR-0008](adr/0008-platform-support-tiers.md) |
| OpenVINO, QNN, TensorRT as backends | Won't (v1) | Graph runtimes bypass the KV manager and scheduler | [hardware-and-accelerators](research/domains/hardware-and-accelerators.md) |
| Pre-Turing NVIDIA (Maxwell, Pascal, Volta, incl. Kaggle P100) | Won't, ever | CUDA 13 cannot target them | [deployment-and-environments](research/domains/deployment-and-environments.md) |
| WSL2 as a benchmark platform | Won't | Limited pinned memory and partial NVML | [deployment-and-environments](research/domains/deployment-and-environments.md) F4 |
| CPU offload tier for KV, swap preemption | Later | vLLM V1 removed swap. Offload helps the T4 later | [memory-and-kv-cache](research/domains/memory-and-kv-cache.md) |

**Known risk:** GCP stops supporting the T4 on 2027-08-01. The suggested replacement is the L4 (sm_89), which is already in the rented test set ([deployment-and-environments](research/domains/deployment-and-environments.md) F1).

---

## Summary of headline targets

The numbers a reviewer will look at first. Each row links back to its requirement for the full conditions. Numbers marked "estimate" are our own and are re-checked after the first measurements.

| Area | Target | Conditions | Priority | ID | First milestone |
|---|---|---|---|---|---|
| Single-stream decode | ≥ 70% of measured bandwidth roofline | Qwen2.5-1.5B, REF-T and REF-L, batch 1 | Must | NFR-P07 | M2 (reported), M5 (target) |
| Batched decode | ≥ 50% of roofline (weights + KV) | Qwen2.5-1.5B, REF-L, batch 64, 1k context | Should | NFR-P08 | M3 |
| Single-user TPOT | p50 ≤ ~17 ms (T4), ≤ ~18 ms (L4) | As NFR-P07, over HTTP | Must | NFR-P09 | M2 |
| Single-user TTFT | p50 ≤ 150 ms (T4), ≤ 100 ms (L4) (estimate) | 512-token prompt, concurrency 1 | Should | NFR-P10 | M2 |
| Latency under load | p99 TTFT ≤ 2 s, p99 TPOT ≤ 100 ms | 32 users, mixed workload, REF-T and REF-L | Should | NFR-P12 | M3 |
| Throughput vs vLLM | ≥ 50% of tuned vLLM | 64 users, equal KV budget, REF-L | Should | NFR-P14 | M3 (first run), M5 (published) |
| vs llama.cpp | Single-user ≥ 70%; ≥ `llama-server` at 16+ users | REF-C and REF-T | Should | NFR-P15 | M2, M3 |
| Batching gain | ≥ 3× one-at-a-time | 32 users, REF-T and REF-L | Must | NFR-P17 | M3 |
| Prefix cache | Cached TTFT ≤ 20% of uncached | Shared-prefix workload | Must | NFR-P18 | M3 |
| CPU decode | ≥ 50% of measured STREAM ceiling | Qwen3-0.6B, REF-C | Should | NFR-P20 | M1 |
| KV waste | < 5% at block size 16 | Mixed workload | Must | NFR-P22 | M3 |
| KV capacity | Within ±5% of the formula | REF-T and REF-L | Must | NFR-P23 | M3 |
| Quantized KV | ≥ 1.9× token capacity | int8 (T4), FP8 (L4) | Should | NFR-P25 | M4 |
| Load time | < 10 s, warm page cache | Qwen2.5-1.5B from NVMe | Should | NFR-P26 | M2 |
| Ready time | ≤ 30 s (estimate) | REF-L, warm cache, binary and CUDA image | Should | NFR-P27 | M2 |
| Server overhead | < 5% of step time | 64 users, REF-L | Should | NFR-P28 | M3 |
| Regression budget | ≤ 5% loss per release | REF-T and REF-L headline configs | Must | NFR-P29 | M2 |
| Metrics overhead | < 1% of step time | REF-T, metrics on vs off | Must | NFR-M12 | M3 |
| Logging overhead | < 1% of throughput at `info` | 64 users | Should | NFR-LG07 | M3 |
| Health probes | p99 ≤ 100 ms at full load | 100 concurrent streams | Must | NFR-M11 | M3 |
| Sticky-error exit | Non-zero exit within 10 s | Injected illegal address on T4 | Must | NFR-R06 | M2 |
| Overload isolation | Admitted p99 TPOT within 10% | Load above the queue limit | Must | NFR-R11 | M3 |
| Graceful drain | Exit 0 within 25 s + 2 s | SIGTERM under load | Must | NFR-R30 | M3 |
| Soak | < 1% growth in RSS, device memory, KV blocks | 1 hour, moderate load | Must | NFR-R37 | M3 |
| Connection gates | 0 errors at 1/10/50 streams; clean reject at 100 | CPU and T4 | Must | NFR-SC20 | M3 |
| Security baseline | No pickle, strict parsers, fuzzed in CI, hash-checked weights | Every model load | Must | NFR-S01, NFR-S03, NFR-S04, NFR-S10 | M1 |
| API auth | Every route but `/health` and `/ready` needs a key when keys are set | Every route | Must | NFR-S13 | M2 |
