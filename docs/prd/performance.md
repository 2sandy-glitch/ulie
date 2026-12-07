# 10. Performance

**Status:** 🟢 v1.0 draft, 2026-11-24, accepted pending owner review · **Built from:** [nfr.md §1 Performance](../nfr.md#1-performance), [benchmark protocol](../design-history/benchmarking.md), [decisions D10, D12, D20](../decisions.md), [ADR-0004](../adr/0004-kernel-strategy-split-hybrid.md), [ADR-0016](../adr/0016-paged-kv-cache-and-prefix-index.md), [ADR-0017](../adr/0017-token-budget-step-scheduler.md), [ADR-0019](../adr/0019-observability-metrics-and-profiling-markers.md), [ADR-0021](../adr/0021-testing-and-benchmarking-approach.md), [inference-fundamentals](../research/domains/inference-fundamentals.md), [memory-and-kv-cache](../research/domains/memory-and-kv-cache.md), [testing-and-benchmarking](../research/domains/testing-and-benchmarking.md), [feasibility](../research/feasibility.md)

> **Amendment 2026-11-30 (Santhosh; D23-D35).** This PRD is now a detailed requirements reference under the doc freeze ([D25](../decisions.md)). Where it disagrees with the December plan, the plan wins: v0.1.0 scope and dates are in [plan/scope.md](../plan/scope.md) and [plan/timeline.md](../plan/timeline.md) ([D26](../decisions.md)); M1-M5 are now the long-term [roadmap](../plan/roadmap.md). Targets are a % of each device's measured roofline; REF-* configs are examples, not the only targets ([D23](../decisions.md)). Method: [developer-guide/benchmarking.md](../developer-guide/benchmarking.md).

This section is a **summary**. The performance requirements are defined once, in [nfr.md §1](../nfr.md#1-performance) (IDs NFR-P01 to NFR-P30). This page groups them, explains why they matter, and shows when each one is first checked. If this page and nfr.md disagree, **nfr.md wins**. This section owns no requirement IDs of its own.

## 10.1 Why performance is a goal

Performance is one of the six goals in the [owner's brief](../research/brief.md). For ULIE it has two parts:

1. **Speed close to the hardware limit.** At batch 1, decode is limited by memory bandwidth. So the target is a share of the measured bandwidth roofline, not a fixed tokens/s ([inference-fundamentals F2-F4](../research/domains/inference-fundamentals.md)).
2. **Honest numbers.** This is a public learning project. A number is only worth something if a reviewer can trust it. So the method rules (NFR-P01 to NFR-P06) are Must, even where a speed target is only Should ([feasibility risk 7](../research/feasibility.md)).

## 10.2 Rules every number follows

| Rule | What it means | NFR ID |
|---|---|---|
| Misses are published | A missed target is published with the reason. Settings are fixed before the run. Numbers are never tuned to fit | [NFR-P01](../nfr.md#requirements-method-and-fairness) |
| Protocol and raw data | Every number names its reference config, reports median and min-max of 3 runs, and keeps raw files plus `environment.json` | [NFR-P02](../nfr.md#requirements-method-and-fairness) |
| Accuracy gate | No speed number for a config that fails the correctness or quality checks | [NFR-P03](../nfr.md#requirements-method-and-fairness) |
| Measured ceilings | Rooflines use measured copy bandwidth and GEMM peak, not spec sheets | [NFR-P04](../nfr.md#requirements-method-and-fairness) |
| Fair comparisons | Same GPU, model, precision, prompts, client and KV budget for every engine. Defaults and tuned settings both reported | [NFR-P05](../nfr.md#requirements-method-and-fairness) |
| Client sanity check | A fake engine proves the benchmark client is not the bottleneck | [NFR-P06](../nfr.md#requirements-method-and-fairness) |

Metric definitions (TTFT, ITL, TPOT, goodput, capacity, % of roofline, MFU, KV waste) are in [nfr.md "Metric definitions"](../nfr.md#metric-definitions-client-side). They match how the pinned `vllm bench serve` client measures, so our numbers compare directly with vLLM and SGLang ([inference-fundamentals F5](../research/domains/inference-fundamentals.md)).

## 10.3 Reference configurations (summary)

Full table and notes: [nfr.md "Reference configurations"](../nfr.md#reference-configurations). Every engine runs FP16 on the T4, because the T4 has no BF16 or FP8 compute ([recommended-stack §6](../research/recommended-stack.md)).

| Name | Model | Hardware | First milestone |
|---|---|---|---|
| REF-C | Qwen3-0.6B | Dev laptop CPU (AVX2) | M1 |
| REF-T0 | Qwen3-0.6B | Kaggle T4 (free) | M2 |
| REF-T | Qwen2.5-1.5B-Instruct | Kaggle T4 (free) | M2 |
| REF-L | Qwen2.5-1.5B-Instruct | Rented L4 (headline NVIDIA numbers) | M3 |
| REF-D | Qwen2.5-1.5B-Instruct | Rented RTX 4090 or 3090 | M3 |
| REF-A | Qwen2.5-1.5B-Instruct | Rented MI300X (AMD numbers) | M5 |

## 10.4 Three numbers to keep in mind

These come from the worked examples in [nfr.md](../nfr.md#worked-example-1-kv-cache-size). They explain most targets below.

| Fact | Value | Why it matters | Source |
|---|---|---|---|
| Qwen2.5-1.5B reads per decode step (16-bit) | ≈ 3.09 GB | Sets the batch-1 ceiling: ~104 tok/s on a T4 at spec bandwidth | [inference-fundamentals F3, F4](../research/domains/inference-fundamentals.md) |
| Qwen2.5-1.5B KV per token (16-bit) | 28 KiB | ≈ 398K tokens of cache fit on a T4. This is why it is the headline model for batching | [memory-and-kv-cache F1](../research/domains/memory-and-kv-cache.md) |
| Batching on an L4 at B=64, 1k context | 40× the tokens of B=1 for ~1.6× the step time | Continuous batching is where most throughput comes from | [inference-fundamentals F4](../research/domains/inference-fundamentals.md) |

## 10.5 Performance requirements (summary of NFR-P)

Short form only. The full conditions (model, GPU, precision, workload) are in the linked nfr.md subsection. "First milestone" follows nfr.md: a later milestone in brackets is when the full target is checked.

### Method and fairness ([nfr.md](../nfr.md#requirements-method-and-fairness))

| ID | Requirement (short) | Priority | How verified | First milestone | Source |
|---|---|---|---|---|---|
| NFR-P01 | Misses published, never tuned | Must | Review of every results report; settings committed before the run | M1 | [benchmark protocol](../design-history/benchmarking.md), [feasibility](../research/feasibility.md) |
| NFR-P02 | Every number follows the protocol, with raw data | Must | Script checks each result folder | M1 | [benchmark protocol](../design-history/benchmarking.md) |
| NFR-P03 | Accuracy gate before any speed number | Must | Benchmark script refuses without a passing correctness run | M1 | [testing-and-benchmarking](../research/domains/testing-and-benchmarking.md) |
| NFR-P04 | Measured bandwidth and GEMM peak per device | Must | Probe output committed; roofline chart | M1 (CPU), M2 (T4) | [inference-fundamentals](../research/domains/inference-fundamentals.md) |
| NFR-P05 | Fair comparisons, equal KV budget | Must | Report lists engine versions and flags; reviewer checks KV capacity | M2 | [testing-and-benchmarking](../research/domains/testing-and-benchmarking.md), [D20](../decisions.md) |
| NFR-P06 | Client sanity check with a fake engine | Must | Fake-engine run before each round | M2 | [testing-and-benchmarking](../research/domains/testing-and-benchmarking.md) |

### Latency ([nfr.md](../nfr.md#requirements-latency))

| ID | Requirement (short) | Priority | How verified | First milestone | Source |
|---|---|---|---|---|---|
| NFR-P07 | Batch-1 decode ≥ 70% of measured roofline (REF-T, REF-L) | Must (met by M5) | `ulie bench` tg run + roofline chart | M2 (reported), M5 (target) | [inference-fundamentals](../research/domains/inference-fundamentals.md) |
| NFR-P08 | Batch-64 decode reported as % of roofline; target ≥ 50% | Must (report); Should (target) | `ulie bench` at 64 sequences | M3 | [inference-fundamentals F4](../research/domains/inference-fundamentals.md) |
| NFR-P09 | Single-user p50 TPOT ≤ ~17 ms (T4), ≤ ~18 ms (L4) | Must | `vllm bench serve`, concurrency 1 | M2 | [inference-fundamentals](../research/domains/inference-fundamentals.md) |
| NFR-P10 | Single-user p50 TTFT ≤ 150 ms (T4), ≤ 100 ms (L4), 512-token prompt (estimate) | Should | `vllm bench serve`, concurrency 1 | M2 | [inference-fundamentals F4](../research/domains/inference-fundamentals.md) |
| NFR-P11 | Prefill MFU reported at 512 and 4,096 tokens | Should | `ulie bench` pp run + measured GEMM peak | M3 | [inference-fundamentals](../research/domains/inference-fundamentals.md), [D10](../decisions.md) |
| NFR-P12 | At 32 users: p99 TTFT ≤ 2 s, p99 TPOT ≤ 100 ms; capacity reported | Must (capacity); Should (p99) | `vllm bench serve --goodput`, 600 s runs | M3 | [testing-and-benchmarking](../research/domains/testing-and-benchmarking.md) |
| NFR-P13 | Chunked prefill: short-stream p95 ITL rises ≤ 2× during a 4,096-token prefill | Should | Mixed workload, chunking on vs off | M3 | [scheduling-and-batching](../research/domains/scheduling-and-batching.md) |

### Throughput and batching ([nfr.md](../nfr.md#requirements-throughput-and-batching))

| ID | Requirement (short) | Priority | How verified | First milestone | Source |
|---|---|---|---|---|---|
| NFR-P14 | Throughput at 64 users ≥ 50% of tuned vLLM; gap explained from profiles | Must (comparison); Should (target) | NFR-P05 protocol | M3 (first run), M5 (published) | [feasibility](../research/feasibility.md), [D20](../decisions.md), [vllm](../research/engines/vllm.md) |
| NFR-P15 | vs llama.cpp: batch-1 ≥ 70%; ≥ `llama-server` at 16+ users | Must (comparison); Should (targets) | `vllm bench serve` + `llama-bench` | M2 (a), M3 (b) | [llama-cpp](../research/engines/llama-cpp.md) |
| NFR-P16 | SGLang added at prefix-cache milestone; TensorRT-LLM once as NVIDIA ceiling | Should (SGLang); Could (TRT-LLM) | Same protocol, labelled per engine | M3 (SGLang), M5 (TRT-LLM) | [D20](../decisions.md), [sglang](../research/engines/sglang.md), [tensorrt-llm](../research/engines/tensorrt-llm.md) |
| NFR-P17 | Continuous batching ≥ 3× one-at-a-time at 32 users | Must | Same run with `max_num_seqs=1` vs default | M3 | [inference-fundamentals F4](../research/domains/inference-fundamentals.md) |
| NFR-P18 | Cached-prefix TTFT ≤ 20% of uncached; identical outputs | Must | Shared-prefix workload, cache on vs off | M3 | [memory-and-kv-cache F4](../research/domains/memory-and-kv-cache.md), [sglang](../research/engines/sglang.md) |
| NFR-P19 | GPU graphs and fusions measured and reported, misses included | Should | Step time with graphs on vs off at batch 1-8 | M4 | [quantization-and-optimization §7](../research/domains/quantization-and-optimization.md) |
| NFR-P20 | CPU batch-1 decode ≥ 50% of measured STREAM ceiling | Should | STREAM probe + `ulie bench` | M1 | [inference-fundamentals F3](../research/domains/inference-fundamentals.md) |
| NFR-P21 | MI300X numbers published with the REF-L tests | Should | Milestone run on REF-A | M5 | [hardware-and-accelerators](../research/domains/hardware-and-accelerators.md), [D12](../decisions.md) |

### Memory ([nfr.md](../nfr.md#requirements-memory))

| ID | Requirement (short) | Priority | How verified | First milestone | Source |
|---|---|---|---|---|---|
| NFR-P22 | KV waste < 5% at block size 16; 32 and 64 also reported | Must | Allocated vs filled slots sampled each second | M3 | [memory-and-kv-cache F3](../research/domains/memory-and-kv-cache.md) |
| NFR-P23 | Reported KV capacity within ±5% of the formula | Must | Start-up log vs formula on REF-T and REF-L | M3 | [memory-and-kv-cache F1](../research/domains/memory-and-kv-cache.md) |
| NFR-P24 | Max concurrent sequences at 2K and 4K context vs vLLM, equal KV budget | Should | Concurrency ramp until preemption | M3 | [testing-and-benchmarking](../research/domains/testing-and-benchmarking.md) |
| NFR-P25 | int8 KV (T4) and FP8 KV (L4) give ≥ 1.9× token capacity | Should | Start-up capacity; speed and KL from quality tool | M4 | [memory-and-kv-cache F1](../research/domains/memory-and-kv-cache.md) |

### Start-up and overhead ([nfr.md](../nfr.md#requirements-start-up-and-overhead))

| ID | Requirement (short) | Priority | How verified | First milestone | Source |
|---|---|---|---|---|---|
| NFR-P26 | Load Qwen2.5-1.5B to GPU in < 10 s, warm page cache | Should | Cold-start script, "weights loaded" stage | M2 | [model-formats-and-loading F8](../research/domains/model-formats-and-loading.md) |
| NFR-P27 | Cold-start breakdown published; ready ≤ 30 s on REF-L (estimate) | Must (breakdown); Should (30 s) | Own cold-start script with NVML/`rocm-smi` sampling | M2 (binary), M3 (Docker) | [testing-and-benchmarking](../research/domains/testing-and-benchmarking.md), [reliability F3](../research/domains/reliability.md) |
| NFR-P28 | Host overhead < 5% of step time at 64 users | Should | Perfetto step trace + NVTX; fake-engine run | M3 | [vllm](../research/engines/vllm.md), [api-and-serving F5](../research/domains/api-and-serving.md) |

### Regressions ([nfr.md](../nfr.md#requirements-regressions))

| ID | Requirement (short) | Priority | How verified | First milestone | Source |
|---|---|---|---|---|---|
| NFR-P29 | A release loses ≤ 5% throughput and adds ≤ 5% to p50 TTFT/TPOT | Must | Script compares this release's results with the previous release's | M2 | [benchmark protocol](../design-history/benchmarking.md) |
| NFR-P30 | CPU benchmark on every merge; > 10% drop flagged | Should | CI job with stored history | M1 | [testing-and-benchmarking](../research/domains/testing-and-benchmarking.md) |

## 10.6 What is checked at each milestone

| Milestone | Performance work first checked | NFR IDs |
|---|---|---|
| M1 (CPU foundations) | Protocol, accuracy gate, CPU roofline probe, CPU decode, per-merge CPU check | NFR-P01 to NFR-P04, NFR-P20, NFR-P30 |
| M2 (T4 + API) | Fair-comparison set-up, client check, batch-1 decode reported, single-user TTFT/TPOT, llama.cpp batch-1, load and cold-start, release regression budget | NFR-P05 to NFR-P07, NFR-P09, NFR-P10, NFR-P15a, NFR-P26, NFR-P27, NFR-P29 |
| M3 (serving core) | Batched decode, MFU, latency under load, chunked prefill, first vLLM run, llama.cpp at 16+ users, SGLang, batching gain, prefix cache, all KV memory checks, Docker cold start, server overhead | NFR-P08, NFR-P11 to NFR-P14, NFR-P15b, NFR-P16, NFR-P17, NFR-P18, NFR-P22 to NFR-P24, NFR-P27, NFR-P28 |
| M4 (models + optimisation) | GPU graphs and fusions, quantized KV | NFR-P19, NFR-P25 |
| M5 (v1.0) | Batch-1 decode hits 70%, vLLM comparison published, TensorRT-LLM ceiling, MI300X numbers | NFR-P07, NFR-P14, NFR-P16, NFR-P21 |

## 10.7 Related requirements in other sections

| Topic | Owned by |
|---|---|
| Metrics overhead < 1% of step time | [NFR-M12](../nfr.md#4-monitoring-and-observability) |
| Logging overhead < 1% at `info` | [NFR-LG07](../nfr.md#3-logging) |
| Health probes stay fast under full load | [NFR-M11](../nfr.md#4-monitoring-and-observability) |
| Admitted requests keep their TPOT under overload | [NFR-R11](../nfr.md#5-error-handling-and-reliability) |
| KV pool allocated once at start; start-up memory estimate | [NFR-SC08, NFR-SC09](../nfr.md#6-scalability-limits-and-portability) |
| Correctness suite behind the accuracy gate | [Section 14](testing-and-benchmarking.md) |

## 10.8 How the design makes the targets reachable

| Target area | Design choice | Where |
|---|---|---|
| Batch-1 decode near the roofline | Split hybrid kernels behind one ops registry; GPU graphs | [ADR-0004](../adr/0004-kernel-strategy-split-hybrid.md), [architecture §4.6](../design-history/architecture.md#46-kernels-and-ops-registry) |
| Batching gain, latency under load, chunked prefill | Token-budget step scheduler on one engine thread | [ADR-0017](../adr/0017-token-budget-step-scheduler.md), [architecture §4.3](../design-history/architecture.md#43-runtime-and-scheduler) |
| KV waste, KV capacity, prefix-cache TTFT | Own paged KV cache with a hash-chain prefix index | [ADR-0016](../adr/0016-paged-kv-cache-and-prefix-index.md), [architecture §4.4](../design-history/architecture.md#44-kv-cache-and-memory) |
| Explaining gaps from profiles, host overhead | Metrics registry and NVTX/ROCTX profiling markers | [ADR-0019](../adr/0019-observability-metrics-and-profiling-markers.md) |
| Fair, repeatable numbers | Testing and benchmarking approach; pinned client | [ADR-0021](../adr/0021-testing-and-benchmarking-approach.md), [benchmark protocol](../design-history/benchmarking.md) |

## 10.9 Open points for the owner

These are listed in full in [nfr.md "Open points for owner review"](../nfr.md#open-points-for-owner-review). In short:

- The goodput SLO (TTFT ≤ 2 s, TPOT ≤ 100 ms) is the research note's proposal. The owner sets the final value.
- NFR-P10 and NFR-P27 targets are our estimates. Re-check them after the first vLLM and llama.cpp baseline runs ([feasibility §7](../research/feasibility.md)).
- The laptop's memory bandwidth (~77 GB/s) is **unverified** until measured (NFR-P04).
