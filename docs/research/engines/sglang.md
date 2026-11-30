# Engine teardown: SGLang

**Status:** ✅ researched 2026-11-24 (draft, awaiting owner review) · **Study:** RadixAttention, prefix caching, zero-overhead scheduler, structured generation, disaggregated prefill/decode, hardware support · **Reference for:** Efficient serving and complex workloads · **Decisions covered:** R2 (GPU kernels), R8 (API transports)
Deeper source read: [../landscape/engines/sglang.md](../landscape/engines/sglang.md).

## Plain-English summary
- SGLang is a large (about 300k lines of Python, per its own team), very active, Apache-2.0 serving engine. It released v0.5.23 on 2 Nov 2026. It is Linux-only in practice.
- Its best-known idea is **RadixAttention**: keep the KV cache of finished requests in a tree keyed by tokens, so any new request that starts the same way skips that part of the prefill. vLLM gets a similar result with hashed blocks. Both work; the tree is nicer for learning and for "longest match" scheduling.
- Its second idea is the **overlap ("zero-overhead") scheduler**: the CPU prepares batch N+1 while the GPU runs batch N. This hides Python and bookkeeping cost. It matters more as GPUs get faster.
- **Structured output** (JSON schema, regex, grammar) is done by a reused library, **XGrammar**, whose token masks are computed on the CPU while the GPU runs. SGLang does not write its own grammar engine.
- **Disaggregated prefill/decode** puts the two phases on different GPUs and ships the KV cache between them over RDMA (Mooncake, NIXL). It needs at least two GPUs and fast networking. It is not a v1 feature for us.
- **R2 (kernels):** SGLang, with a big team, still reuses most heavy kernels (FlashInfer, FlashAttention 3/4, TRT-LLM kernels, AMD AITER) behind one attention-backend interface, and writes its own only where there is a gap. That supports the "split" option: vendor/library for the heavy parts, own kernels for simple memory-bound ops, all behind an interface. Confidence: medium.
- **R8 (transports):** SGLang's public API is HTTP + JSON + SSE (OpenAI-compatible). gRPC appears only *inside* the system, between a Rust gateway and engine workers. So: HTTP + SSE for v1, gRPC later and internal only. Confidence: high for v1.
- What to copy: the radix tree prefix cache with reference counts and LRU leaf eviction, the overlap loop, the attention-backend interface, the cache-aware router idea. What to do differently: one C++ process instead of Python subprocesses talking over ZMQ, and portability (T4, CPU, Windows) that SGLang does not aim for.

## Questions
1. What are SGLang's main parts and how does a request flow through them?
2. How does RadixAttention work, and how does it compare with vLLM's hashed-block prefix caching? Which should tinyserve copy (PRD FR-K3)?
3. What is the "zero-overhead" overlap scheduler, and what does it need from the engine design?
4. How is structured generation done, and should tinyserve reuse or build it?
5. How does disaggregated prefill/decode work, and is it realistic on our hardware?
6. What hardware and OS does SGLang support today, and can we run it on a Kaggle/Colab T4 for benchmarks (R13)?
7. **R2:** what does SGLang do about kernels: build, reuse, or both?
8. **R8:** what transports does SGLang expose, and where is gRPC used?
9. What do we reuse, abstract, or build ourselves?

## Sources
| # | Source | Type | Used for |
|---|---|---|---|
| S1 | [github.com/sgl-project/sglang](https://github.com/sgl-project/sglang) (checked 2026-11-24) | Repo | Licence, stars, hardware list |
| S2 | [SGLang releases](https://github.com/sgl-project/sglang/releases) (checked 2026-11-24) | Release notes | v0.5.18 to v0.5.23 features |
| S3 | Zheng et al., [SGLang: Efficient Execution of Structured Language Model Programs, arXiv:2312.07104](https://arxiv.org/abs/2312.07104), v2 6 Jun 2024; [HTML v2](https://arxiv.org/html/2312.07104v2) | Paper | RadixAttention, cache-aware scheduling, compressed FSM |
| S4 | [LMSYS blog, 17 Jan 2024: Fast and expressive LLM inference with RadixAttention and SGLang](https://lmsys.org/blog/2024-01-17-sglang/) | Official blog | RadixAttention overview, 5× claim |
| S5 | [LMSYS blog, 4 Dec 2024: SGLang v0.4](https://lmsys.org/blog/2024-12-04-sglang-v0-4/) | Official blog | Zero-overhead scheduler, cache-aware router, XGrammar |
| S6 | [LMSYS blog, 17 Dec 2025: Mini-SGLang](https://lmsys.org/blog/2025-12-17-minisgl) | Official blog | 5k-line teaching version; codebase size |
| S7 | [Docs: structured outputs](https://docs.sglang.io/docs/advanced_features/structured_outputs.md) (checked 2026-11-24) | Docs | Grammar backends |
| S8 | [Docs: PD disaggregation](https://docs.sglang.io/docs/advanced_features/pd_disaggregation.md) (checked 2026-11-24) | Docs | Transfer backends, router |
| S9 | [Docs: attention backends](https://docs.sglang.io/docs/advanced_features/attention_backend.md) (checked 2026-11-24) | Docs | Kernel reuse (R2) |
| S10 | [Docs: install](https://docs.sglang.io/docs/get-started/install.md) (checked 2026-11-24) | Docs | CUDA 13, Python, T4/sm75 |
| S11 | Docs: [CPU server](https://docs.sglang.io/docs/hardware-platforms/cpu_server.md), [AMD](https://docs.sglang.io/docs/hardware-platforms/amd_gpu.md), [Intel XPU](https://docs.sglang.io/docs/hardware-platforms/xpu.md) (checked 2026-11-24) | Docs | Hardware support |
| S12 | [Docs: HiCache design](https://docs.sglang.io/docs/advanced_features/hicache_design.md) (checked 2026-11-24) | Docs | Tiered prefix cache |
| S13 | [Docs: router guide](https://docs.sglang.io/docs/advanced_features/dp_dpa_router_guide.md) and [model gateway](https://docs.sglang.io/docs/advanced_features/sgl_model_gateway.md) (checked 2026-11-24) | Docs | Router, gRPC mode (R8) |
| S14 | [PyTorch blog: SMG, the case for disaggregating CPU from GPU in LLM serving](https://pytorch.org/blog/lightseek-smg/) (updated 2026-06-02) and [github.com/lightseekorg/smg](https://github.com/lightseekorg/smg) | Project blog + repo | gRPC gateway design and numbers (R8) |
| S15 | Dong et al., [XGrammar, arXiv:2411.15100](https://arxiv.org/abs/2411.15100) (MLSys '25) | Paper | Structured generation engine |
| S16 | [FlashInfer README](https://github.com/flashinfer-ai/flashinfer) (checked 2026-11-24) | Repo | Licence, sm75 support, users |
| S17 | [vLLM docs: automatic prefix caching design](https://docs.vllm.ai/en/latest/design/prefix_caching.html) (checked 2026-11-24) | Docs | Comparison with RadixAttention |
| S18 | [NVIDIA CUDA 13.0 release notes](https://docs.nvidia.com/cuda/archive/13.0.0/cuda-toolkit-release-notes/) | Vendor docs | sm < 7.5 dropped |
| S19 | [PyPI: sgl-kernel](https://pypi.org/project/sgl-kernel/) (checked 2026-11-24) | Package registry | Kernel package status |
| S20 | Secondary walkthroughs: [DeepWiki: multi-process architecture](https://deepwiki.com/sgl-project/sglang/3.1-multi-process-architecture-and-ipc), [Life of a Request in SGLang](https://hungchun0201.github.io/agentic-ai-survey/ai-infra-basics/sglang/index.html) | Secondary | Process layout (cross-checked against S5, S6) |

## Findings

### F1. Facts (checked 2026-11-24)
| Item | Value | Source |
|---|---|---|
| Repo | github.com/sgl-project/sglang | S1 |
| Licence | Apache-2.0 | S1 |
| Popularity | ~39.0k stars, ~10.8k forks | S1 |
| Latest release | **v0.5.23, 2 Nov 2026** (v0.5.22 19 Oct, v0.5.21 2 Oct, v0.5.20 18 Sep). About one release every 2-3 weeks | S2 |
| Size | "nearly 300k lines of Python" (team's own figure, Dec 2025) | S6 |
| Languages | Mostly Python; CUDA/C++ kernels (sgl-kernel and JIT kernels); Rust in the router/gateway and, since v0.5.17-v0.5.21, in the front end and prefix-cache core. Exact split **unverified** (GitHub language stats did not load; API rate-limited) | S2, S13 |
| Python / CUDA | Python ≥ 3.11; **CUDA 13 required**; v0.5.19 is the last CUDA 12 (`cu129`) build | S10 |
| OS | Linux. No Windows or WSL statement in the install docs; the Mini-SGLang docs say Linux-only and suggest WSL2 or Docker on Windows | S10, S6 |
| Teaching version | **Mini-SGLang**, ~5k lines of Python: radix cache, chunked prefill, overlap scheduling, tensor parallelism, OpenAI API | S6 |

### F2. Architecture: how a request flows
SGLang runs as several cooperating processes (S20, consistent with S5):

```
client ──HTTP/SSE──▶ HTTP server + TokenizerManager (main process; tokenise, chat template)
                          │  ZMQ
                          ▼
                     Scheduler (one per GPU / TP rank): radix cache match, batch building,
                     KV allocation, ModelRunner forward, sampling, grammar masks
                          │  ZMQ
                          ▼
                     DetokenizerManager: token ids → text, back to the main process → SSE
```

- The scheduler's loop is: receive requests → build next batch → run forward → process results. There is a normal loop and an overlap loop; the overlap loop is the default (`--disable-overlap-schedule` turns it off) (S5, S20).
- Detokenising runs in its own process so string work does not stall the GPU loop (S20).
- Recent releases are moving the CPU-side front end out of Python: a "multi-threaded Rust implementation" from ingress through tokenisation (v0.5.17), a Rust prefix-cache core by default (v0.5.21) (S2). The reason, stated by the SMG gateway authors: tokenisation behind the Python GIL became a bottleneck at scale (S14).
- Lesson for us: SGLang's process split exists largely to escape Python's GIL. A C++ engine (D6) does not have that problem, so tinyserve can keep one process with a few threads for v1 and still copy the *ideas* (separate detokenise thread, overlap loop).

### F3. RadixAttention and prefix caching
How it works (S3 §3, S4):
- Finished requests do not throw their KV cache away. The KV of prompts **and** generated outputs is kept in a **radix tree** on the CPU. Keys are token sequences; values point to KV slots on the GPU.
- Originally the KV pool was paged with **page size = 1 token** (S3). Today most attention backends support page sizes > 1 (S9).
- A new request walks the tree and reuses the longest matching prefix. When two requests diverge, a node is split.
- Each node has a **reference counter** of running requests. Only nodes with count 0 are evictable; eviction is **LRU, leaves first**, recursively (S3).
- **Cache-aware scheduling:** waiting requests are sorted by matched-prefix length, "longest-shared-prefix-first". The paper proves this equals a depth-first walk of the tree, which gives the best hit rate in the offline case (S3, Theorem 3.1). Pure longest-prefix-first can starve requests; SGLang offers other policies (FCFS etc.) (scheduling policy details **unverified** at source).
- Claimed gains: up to 5× throughput vs vLLM/Guidance/TGI of that time (S4, Jan 2024), up to 6.4× in the paper (S3). "No noticeable overhead" without hits, so it is always on (S4). These are 2024 numbers against 2024 baselines; vLLM has had prefix caching since.

How it has grown (S2, S12):
- **HiCache:** a three-tier cache (GPU → host RAM → storage such as Mooncake, 3FS, files). A "HiRadixTree" records where each span lives. Prefetch and write-back policies are configurable (S12).
- **Unified radix tree** with sliding-window and Mamba-state handling became the default for all models in v0.5.19 (S2). Hybrid models make prefix caching harder because recurrent state cannot be split at any token.

Comparison with vLLM (S17):

| | SGLang radix tree | vLLM hashed blocks |
|---|---|---|
| Key | Token sequence in a tree | Hash of (parent hash, block tokens, extra keys) per full block |
| Granularity | Any token (page size 1 at first); now page-aligned | Full blocks only |
| Lookup | Walk the tree | Hash each prompt block, find the longest run of hits |
| Eviction | LRU leaf with ref count 0 | Free queue in LRU order; blocks with ref count 0 |
| Extras | Natural "longest match" sort for scheduling; easy to visualise | Simple flat hash map; extra keys for LoRA, images, salts |
| Effort for us | Medium (tree split/merge, careful ref counts) | Low-medium (hash map + free list) |

Both are good. The PRD's FR-K3 already describes vLLM's design. The tree is the better teaching artefact and enables cache-aware scheduling; the hash is simpler and fits our paged blocks directly. See the Recommendation.

### F4. The overlap ("zero-overhead") scheduler
- Problem: while the GPU runs a batch, the CPU must schedule, allocate memory and match prefixes. An unoptimised engine can spend up to half its time on this (claim cited in S5).
- Fix: run the CPU **one batch ahead**. While the GPU computes batch N, the CPU prepares batch N+1. The dependency (batch N+1 needs batch N's sampled tokens) is solved with **"future tokens"**: placeholders that the GPU fills in, synchronised with CUDA events (S5).
- Result: Nsight showed no GPU idle gap across five decode steps; 1.1× over v0.3, 1.3× over other baselines, largest for small models and large TP (S5).
- Cost: harder code. Sampled tokens are not on the CPU when the next batch is built, so stop checks and grammar updates happen one step late or need special care. Mini-SGLang credits the technique to NanoFlow and keeps a switch to disable it for ablation (S6).
- For us: a C++ loop has less CPU overhead than Python, but on a T4 with a 0.5B model the CPU part is still a large share of a ~10 ms step (**estimate**). Design the step loop so that "build batch" and "run batch" can overlap later: GPU-side token buffers, no forced host sync after each step.

### F5. Structured generation
- The 2024 paper introduced a **compressed FSM**: chains of single-choice FSM edges are merged so several tokens can be emitted at once ("jump-forward") (S3 §4, App. B). Whether jump-forward is still on in current releases is **unverified**.
- Today SGLang **reuses** grammar libraries (S7):

| Backend | JSON schema | Regex | EBNF | Default |
|---|---|---|---|---|
| XGrammar | ✅ | ✅ | ✅ | **Yes** ("better performance and utility") |
| Outlines | ✅ | ✅ | ❌ | No |
| llguidance | ✅ | ✅ | ✅ | No |

- Also `structural_tag` (for tool calls inside free text), and the OpenAI `response_format` field (S7).
- XGrammar (MLSys '25): splits the vocabulary into tokens checkable in advance and tokens that need the runtime stack, uses a persistent stack, and overlaps mask computation with the GPU forward. Claims up to 100× over earlier engines and near-zero overhead end to end (S15). SGLang v0.4 reported up to 10× faster JSON decoding after adopting it (S5).
- For us: XGrammar has a C++ core (the domain 9 note covers versions and licence). The engine needs only a hook: "apply a token mask to the logits before sampling, then advance the grammar with the chosen token". That hook is ours to build; the grammar engine should be reused.

### F6. Disaggregated prefill/decode (PD)
- Why: prefill is compute-bound, decode is memory-bound. In one engine, prefill batches interrupt decode and spike inter-token latency. Separate pools can be tuned separately (S8).
- How: prefill servers compute the KV cache and send it to decode servers. Transfer backends: **Mooncake** (RDMA, AWS EFA, NVLink/intra-node; a TCP mode exists), **NIXL** (UCX by default), plus Ascend and Intel XPU builds. A Rust `sgl-router` sits in front and pairs prefill and decode workers (S8).
- Minimum: the single-node example uses **two GPUs** (one prefill, one decode) plus the router (S8). Real gains need RDMA-class links and many GPUs.
- Recent: PD workers can switch roles without restart (v0.5.21); up to 27% more throughput on long prompts (v0.5.22) (S2).
- For us: v1 Won't (the PRD already says so). The design hook is a **KV export/import interface** on the cache manager (copy a sequence's blocks out, register them in), which also serves CPU offload and HiCache-like tiers later. A two-T4 Kaggle demo over TCP is a possible stretch (**unverified** that Kaggle's 2×T4 and Mooncake TCP work together).

### F7. Router / gateway
- `sgl-router` is written in Rust. Policies: `cache_aware` (recommended), `round_robin`, `random`, `power_of_two`. Cache-aware keeps an approximate radix tree per worker and routes to the longest match, with load balancing fallback (S13).
- Reliability features: retries before first byte (`--retry-max-attempts`), circuit breaker (`--cb-threshold`), `/readiness`, Prometheus `/metrics`, Kubernetes EndpointSlice discovery (S13).
- v0.4 claim: 1.9× throughput and 3.8× hit rate on a multi-prefix workload with several workers (S5).
- The gateway has grown into **SMG (Shepherd Model Gateway)**, now under the LightSeek Foundation (Apache-2.0, ~739 stars), fronting SGLang, vLLM, TensorRT-LLM and MLX (S14). Exact history of the move out of the SGLang repo is **unverified**.

### F8. Transports (evidence for R8)
| Layer | Transport | Who uses it | Source |
|---|---|---|---|
| Client → server | HTTP + JSON, SSE streaming; OpenAI-compatible endpoints plus native `/generate` | Every SGLang user | S7, S8 |
| Client → server (Python) | Official `openai` SDK; SGLang's own Python "frontend language" (`gen`, `select`, etc.) for programs | Optional | S3, docs index (frontend pages) |
| Gateway → engine | **gRPC**: workers start with `--grpc-mode`; the Rust gateway tokenises and parses, the engine gets token ids in, streams token ids out | Large deployments | S13 (search summary of docs), S14 |
| Engine internals | ZMQ between processes | Internal | S20 |

- SMG's numbers for gRPC vs HTTP between gateway and engine, on H100s: within noise at concurrency 1; about +8% throughput at concurrency 256; +12.2% with 7,800-token prompts; one outlier of 3.5× (70B FP8, long prompts) (S14). These are project-run benchmarks, not independent.
- The SMG gRPC proto (`smg-grpc-proto`) was reportedly adopted upstream by vLLM and TensorRT-LLM (S14; PyPI page did not load, so version and licence of the proto package are **unverified**).
- Conclusion: in SGLang, gRPC is an **internal, scale-out** link. It pays off with fast GPUs, high concurrency and long prompts. No public client depends on it.

### F9. Kernels (evidence for R2)
- SGLang ships **14 MHA attention backends and 9 MLA backends** behind one `--attention-backend` switch (S9). Most are reused: FlashInfer (default on non-Hopper NVIDIA), FlashAttention 3 (default on Hopper), FlashAttention 4, TRT-LLM kernels (Blackwell), PyTorch SDPA/FlexAttention, AMD AITER and Wave, Intel XPU, Ascend. A Triton backend is the portable fallback (S9).
- FlashInfer: Apache-2.0, NVIDIA only, **sm75 (Turing/T4) to Blackwell**; used by SGLang, vLLM, TensorRT-LLM, TGI, MLC-LLM and others (S16).
- In-house kernels: **sgl-kernel** (AOT, CUDA/C++) and a newer **JIT kernel** path (CUDA C++ with tvm-ffi bindings, building blocks such as RMSNorm, warp/CTA reductions, vector loads) (docs JIT guide, S19). The PyPI `sgl-kernel` project shows 0.3.21 (14 Jan 2026) and "archived" (S19), while release notes bump "sgl-kernel 0.4.6.post1" (S2); the package was likely renamed or moved (**unverified**).
- GEMM: vendor and library paths (cuBLAS, CUTLASS, DeepGEMM, FlashInfer for NVFP4: "NVFP4 GEMM now requires FlashInfer", v0.5.16) (S2; DeepGEMM/CUTLASS use **unverified** at source this session).
- Takeaway: even a large, well-funded team builds few kernels from scratch. It builds **an interface** that lets it swap the best kernel per GPU, and writes its own only to fill gaps or fuse small ops.

### F10. Hardware and OS support (checked 2026-11-24)
| Platform | Status | Notes | Source |
|---|---|---|---|
| NVIDIA datacenter (A100 → GB300) | Main target | CUDA 13 | S1, S10 |
| NVIDIA T4 / Turing (sm75) | Listed as a FlashInfer example; fallback `--attention-backend triton --sampling-backend pytorch` if problems | Needs a CUDA 13 driver for current builds; **unverified** on Kaggle/Colab drivers. v0.5.19-cu129 is the fallback | S10, S18 |
| NVIDIA consumer RTX 30/40/50, Jetson Orin, DGX Spark | Listed | | S1 |
| AMD Instinct MI300X/MI325X/MI350X/MI355X | Supported, Docker recommended; AITER kernels | No ROCm version list; consumer Radeon not covered; Strix Halo nightly images | S1, S11 |
| Intel Arc B-series GPU | Source install only; several features "Experimental" | | S11 |
| Intel Xeon CPU | AMX (4th gen Xeon+) path; prefill graph "experimental" | No AMD/ARM CPU mention | S11 |
| Apple Silicon | v0.5.22: Mac via PyTorch backend alongside MLX | | S2 |
| Google TPU v6e/v7, Ascend NPU, Moore Threads | Supported via plugins/backends | | S1, S2 |
| Windows | Not supported natively (no statement in docs); WSL2/Docker route | | S10, S6 |

Our own laptop (6-core CPU without AMX, likely) cannot run SGLang's CPU path usefully (**unverified**: CPU model not checked). Benchmarks against SGLang (R13) must run on a cloud GPU.

### F11. Hands-on
**Not run in this session** (no GPU here). Plan, following the [benchmark protocol](../../design-history/benchmarking.md):
1. Kaggle or Colab T4. Check `nvidia-smi` driver version first. If it supports CUDA 13, install current SGLang; if not, use v0.5.19 (`cu129`, last CUDA 12 build) and record the version.
2. Model: Qwen2.5-0.5B-Instruct or 1.5B (fits T4 in fp16).
3. Workloads: (a) random prompts; (b) shared-prefix (1,000-token system prompt + short questions) with radix cache on and off (`--disable-radix-cache`); (c) overlap on/off (`--disable-overlap-schedule`).
4. Measure with SGLang's `bench_serving` and `vllm bench serve` (same definitions, as the fundamentals note recommends). Record TTFT, TPOT, throughput, hit rate.
5. This gives the reference numbers for PRD NFR-P4 ("cached 1,000-token prefix TTFT ≤ 20% of uncached").

### F12. What it does well / its limits
| Does well | Limits (for our goals) |
|---|---|
| Prefix reuse across turns, agents, few-shot (RadixAttention, HiCache) | Linux-only; no Windows path |
| Low scheduling overhead (overlap loop) | Python core with several processes and ZMQ; complexity is high (~300k lines) |
| Structured output via best-in-class library | CPU path needs Intel AMX; no general x86/ARM CPU story |
| Huge kernel menu per GPU; fast support for new models and GPUs | Fast release churn; CUDA 12 dropped already; older GPUs second-class |
| Large-scale features: PD, EP, DP attention, router | Large-scale features need many GPUs and RDMA; not testable on our budget |

## Options

### Prefix cache design (feeds FR-K3)
| Option | Effort | Performance | Learning value | Risk |
|---|---|---|---|---|
| P1. vLLM-style block hash chain (current FR-K3) | Low-medium | Same hit rate at block granularity | Medium | Weak "longest match" scheduling unless added |
| P2. Radix tree over **pages** (SGLang today), ref counts, LRU leaf eviction | Medium | Same; enables cache-aware ordering and later cache-aware routing | High (classic data structure, interview topic) | Split/merge bugs; must stay page-aligned |
| P3. Both, behind one `PrefixIndex` interface | Medium-high | Best for A/B | Highest | Two codepaths to test |

### R2: kernels
| Option | Evidence from SGLang | Fit with our constraints |
|---|---|---|
| K2. Earlier D7: vendor GEMM; all LLM kernels own | SGLang does **not** do this; it reuses most attention kernels | Highest learning; no fallback when own kernels are slow; prefill attention a big risk |
| K3. Brief: reuse almost everything | SGLang's pattern for heavy kernels | Good numbers; but FlashInfer is NVIDIA-only, Python-packaged, CUDA-version-sensitive; little kernel learning |
| K4. Split: vendor GEMM, own memory-bound ops and simple paged decode, library attention as default where faster, **all behind an attention-backend interface** (as in the fundamentals and memory notes) | Matches SGLang's *structure* (interface + many backends + own kernels for gaps) at a much smaller scale | Keeps learning; honest comparison point per kernel; covers T4/AMD gaps |

### R8: transports
| Option | Evidence from SGLang | Fit |
|---|---|---|
| T1. HTTP + JSON + SSE, OpenAI-compatible (earlier decision) | SGLang's only public transport | Enough for every client, including the `openai` SDK |
| T2. T1 + public gRPC | SGLang has no public gRPC; gRPC is gateway↔engine | Extra API to version and secure; no client need |
| T3. T1 now, plus an internal "tokens in, tokens out" engine boundary that can later be served over gRPC (optionally the SMG proto) | Mirrors the SGLang/SMG split | Low cost now (a clean C++ interface); a later portfolio stretch: "SMG can front tinyserve" |
| T4. Own Python SDK | SGLang's frontend DSL is niche; users use the `openai` SDK | Not worth it |

## Recommendation

1. **Prefix cache: P2, a radix tree over pages, with FR-K3's guarantees kept** (shared, ref-counted, LRU among unreferenced leaves). Confidence: medium. Why: same hit rate as hashed blocks once page-aligned, but it supports longest-prefix-first scheduling and later cache-aware routing, and it is a stronger learning and portfolio piece. Keep the interface (`match_prefix`, `insert`, `lock/unlock`, `evict(n_pages)`) small so a hash-based index could be swapped in. If the tree slips the schedule, fall back to P1; the interface stays the same.
2. **Scheduler:** design the step loop for **overlap later** (GPU-resident token buffers, no host sync per step, a "future token" slot). Implement plain first, overlap as a measured optimisation in M4. Add longest-prefix-first as a policy with an aging rule against starvation. Confidence: medium.
3. **Structured output:** reuse **XGrammar** (C++ core) behind a `LogitsMask` hook. Do not write a grammar engine. Confidence: high.
4. **Disaggregation:** Won't for v1. Add a KV export/import method to the cache manager so PD, CPU offload and tiered caching are possible later. Confidence: high.
5. **R2: option K4, the split, with an attention-backend interface modelled on SGLang's.** Confidence: **medium**. SGLang shows that the winning structure is an interface plus several backends, not "all own" or "all reused". Its kernels are mostly reused because its goal is peak speed on many GPUs. Our goal also includes learning, so we keep own kernels where they are small, memory-bound and measurable (norms, RoPE, activations, KV write, sampling, paged decode), and use FlashInfer (T4-capable, Apache-2.0) as the default prefill/attention path on NVIDIA where it builds. This agrees with the fundamentals and memory notes. It partly overrides D7 (attention no longer "own only") and partly the brief (we still write kernels, for a stated learning and portability reason).
6. **R8: HTTP/1.1 + JSON + SSE only in v1 (T3).** Confidence: **high** for v1; medium for the later gRPC step. SGLang, at a much larger scale, still exposes only HTTP + SSE publicly and uses gRPC inside. No own Python SDK: the official `openai` SDK is the SDK. Keep a clean token-level engine boundary so gRPC (possibly SMG-compatible) can be added when the process split or multi-replica routing happens. This agrees with the domain 9 note.
7. **R13 (side note):** benchmarking against SGLang is feasible on a T4 if the driver supports CUDA 13 or with v0.5.19. Its shared-prefix workload is the right test for our prefix cache.

### Reuse / abstract / build
| Component | Decision | Why |
|---|---|---|
| Prefix cache index (radix tree, ref counts, LRU) | **Build** | CPU logic, no kernels; core learning; SGLang's design is public and well documented |
| Cache-aware (longest-prefix-first) scheduling policy | **Build** | Small once the tree exists; aging rule needed |
| Overlap scheduler (CPU one batch ahead) | **Build later** (design for it now) | Big gain only once kernels are fast; needs GPU-side token buffers from day one |
| Attention kernels | **Abstract** (backend interface); **reuse** FlashInfer on NVIDIA; **build** simple paged decode for learning and for gaps (AMD, CPU twin) | SGLang's own pattern: 14+ backends behind one switch |
| GEMM | **Reuse** cuBLAS(Lt) / hipBLAS(Lt) | Every engine does this, SGLang included |
| Small fused kernels (norm, RoPE, act, sampling) | **Build** | Memory-bound, measurable against roofline; SGLang also writes these in-house |
| Grammar engine (JSON schema, regex, EBNF) | **Reuse** XGrammar | SGLang reuses it too; state of the art; C++ core |
| Logits-mask hook in the sampler | **Build** | Small; engine-specific |
| Tiered KV (HiCache-style host/disk) | **Defer**; abstract KV export/import now | Valuable but not v1 |
| PD disaggregation, KV transfer (Mooncake/NIXL) | **Skip for v1**; reuse NIXL/Mooncake if ever done | Needs 2+ GPUs and RDMA |
| Router / gateway, cache-aware routing | **Defer**; reuse SGLang router / SMG in front of tinyserve if multi-replica is ever shown | Out of scope for a single-engine v1 |
| Public API | **Build** HTTP + SSE, OpenAI-compatible | SGLang's public surface; domain 9 |
| gRPC | **Defer**; internal only; consider SMG proto | Used inside SGLang only |
| Python frontend DSL / own SDK | **Skip** | `openai` SDK covers clients |
| Multi-process Python + ZMQ layout | **Do differently**: one C++ process, threads | SGLang's split mainly escapes the GIL, which C++ does not have |

## Impact on the PRD
- **FR-K3 (change):** prefix cache as a page-granular radix tree (or hashed blocks behind the same `PrefixIndex` interface), ref-counted, LRU leaf eviction; caches generated tokens too, not just prompts. Test: shared-prefix workload, identical outputs with cache on/off (NFR-C2).
- **New FR-S (Should, M3/M4):** "longest-prefix-first" scheduling policy with aging; FCFS stays default until measured.
- **New FR-S (Should, M4):** overlap of batch preparation with GPU execution, with an off switch and an A/B benchmark. Architecture: GPU-resident sampled-token buffer, no per-step host sync (add to `architecture.md`).
- **FR-G1/G2 (change, R2):** attention through an `AttentionBackend` interface (init metadata per batch, prefill/extend, decode). Backends: own simple kernels + FlashInfer on NVIDIA. FR-G2 own prefill becomes a learning milestone compared against FlashInfer, not the only path.
- **Structured output (Later → Should, v1.x):** via XGrammar behind a logits-mask hook; `response_format` json_schema in the API.
- **Cache manager:** add "export/import a sequence's KV blocks" to the interface (enables offload, PD, tiered cache later). No feature promised.
- **R8 → api.md:** transports = HTTP/1.1 + JSON + SSE; gRPC "Later, internal first, consider SMG proto"; no own SDK.
- **R13 → testing-and-benchmarking.md:** SGLang benchmark becomes Should for the prefix-cache workload, on T4 with a pinned version.
- **Risks:** SGLang's CUDA 13 requirement may not match Kaggle/Colab drivers (fallback v0.5.19); radix-tree bugs (ref counts) cause silent wrong outputs, so NFR-C2 A/B tests are essential; overlap scheduling complicates stop handling and grammar updates.
- **Open questions:** do Kaggle/Colab T4 drivers support CUDA 13 today? Is FlashInfer usable from a C++-only build without Python (its `include/` headers suggest yes, not verified)? Should the radix tree be the default or the hash index (decide after a small prototype)?

### Not verified in this session
- Exact language split of the repo; SGLang venue (NeurIPS 2024 is widely cited but not confirmed here).
- Whether jump-forward decoding is still active.
- Current name/location of the sgl-kernel package (PyPI shows it archived; release notes cite 0.4.6.post1).
- `smg-grpc-proto` version and licence; history of the router's move to LightSeek.
- Kaggle/Colab driver support for CUDA 13; SGLang running on T4 in practice.
- FlashInfer C++-only usability.
