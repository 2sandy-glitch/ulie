# Feasibility summary

**Status:** Proposed 2026-11-24, awaiting owner approval. Written from the 15 domain notes, the 5
engine teardowns and the cross-check report. The full component list is in
[recommended-stack.md](recommended-stack.md). Prices and versions were checked 2026-11-24 in the
linked notes and change often.

**In one paragraph:** a v1 that runs dense Llama-layout models (and MoE) on CPU and NVIDIA GPUs,
serves an OpenAI-compatible API with continuous batching, paged KV cache and prefix caching, reads
safetensors and GGUF, and is built so AMD compiles from day one, is realistic for one developer on
roughly **$100-200 of GPU rental** across phases 1-4. It is not realistic to *validate* Intel GPU,
Apple GPU, NPUs, multi-node, or multimodal in v1. The biggest unknowns are whether Kaggle's free
T4 can run CUDA 13 builds, whether FlashInfer can be used from plain C++, and the total effort,
which is large (estimate below).

## 1. What v1 includes
| Area | v1 includes | Reason |
|---|---|---|
| Backends | x86-64 CPU (AVX2 baseline + AVX-512 variant); NVIDIA Turing sm_75 (T4) to Hopper sm_90; AMD MI300X validated at milestones through the same HIP-compiled source | T4 is free; Ampere/Ada rent from $0.22-0.44/h; MI300X is the only rentable AMD GPU ([hardware note](domains/hardware-and-accelerators.md)) |
| Platforms (tiers) | **Tier 1:** Linux x86-64, CPU + NVIDIA. **Tier 2:** Linux arm64 CPU, Windows x64 CPU, macOS arm64 CPU (all tested on free CI runners); Windows + CUDA (built, not GPU-tested); Linux ROCm on MI300X once validated | Test only what can be run; one harmonised table from the cross-check (C9) |
| Models | Llama-layout dense family: Qwen3 (first model **Qwen3-0.6B**), Qwen2/2.5, Llama 3.x, SmolLM3, Mistral; reasoning templates and `<think>` parsing (Must). Per-layer sliding window and MoE (Qwen3-MoE, Mixtral, OLMoE) as Should | About half of Hub downloads among top text-generation repos use the Llama layout ([model-architectures](domains/model-architectures.md)) |
| Formats | Safetensors (own strict reader, v0.1); GGUF v3 with F32/F16/BF16/Q8_0/Q4_K/Q5_K/Q6_K, CPU first then CUDA (Should for v1.0) | GGUF is the common CPU format and allows a fair llama.cpp comparison; Q4_K_M files need all three K types ([llama-cpp](engines/llama-cpp.md)) |
| Precisions | FP32 (CPU reference), FP16, BF16 (FP16 on T4, logged), INT4 weight-only GPTQ/AWQ, int8 KV; FP8 KV on L4+ as Should | T4 has no BF16 or FP8 ([quantization note](domains/quantization-and-optimization.md)) |
| Runtime | Paged KV, continuous batching with one token budget, chunked prefill, recompute preemption, hash-based prefix cache, CUDA graphs for decode | Core of any serving engine; all evidence-backed ([memory](domains/memory-and-kv-cache.md), [scheduling](domains/scheduling-and-batching.md)) |
| Kernels | Vendor GEMM; own memory-bound kernels and paged decode attention; FlashInfer as NVIDIA fast path if the spike passes; ops registry with CPU reference for every op | Split hybrid (R2) |
| API | HTTP/1.1 + JSON + SSE; `/v1/chat/completions`, `/v1/completions` (logprobs), `/v1/models`, health/ready/metrics; API keys; admission control; official `openai` SDK compatibility tests | OpenAI compatibility is first-class in the brief ([api-and-serving](domains/api-and-serving.md)) |
| Reliability | Fail fast + external restart, message-passing `EngineChannel`, watchdog, 503 + Retry-After, cancellation, worker-process mode (Should for v1.0), fault-injection tests | Sticky CUDA errors cannot be recovered in-process ([reliability](domains/reliability.md)) |
| Observability | Prometheus `/metrics` with vLLM-compatible definitions, engine memory accounting, Grafana dashboard JSON, NVTX/ROCTx markers | Comparable numbers ([observability](domains/observability.md)) |
| Deploy | tar/zip releases without admin; CPU and CUDA Docker images; config by flags + env + optional file | Brief: Docker first ([deployment](domains/deployment-and-environments.md)) |
| Security | Fuzzed parsers, no pickle, checksum + pinned revision, input limits, tenant salt in cache hash, SBOM, Actions pinned by SHA | Hostile model files and missing limits are the real risks ([security](domains/security-and-supply-chain.md)) |

## 2. What comes later, and in which phase
| Item | When | Note |
|---|---|---|
| Hybrid linear attention (Qwen3.5 Gated DeltaNet), then Mamba-2 hybrids | First target after v1 | Per-layer cache spec reserves the `State` type |
| Structured outputs (XGrammar), tool calling (Qwen first) | v1.x | Behind `GrammarBackend` / `ToolParser` |
| Tensor parallelism (TP=2 on Kaggle 2× T4, then TP=4 rented) | Phase 5 | Seams built in v1 |
| Speculative decoding (n-gram, then EAGLE) | Phase 5 | k-token step built in v1 |
| FP8 W8A8, SmoothQuant, FP4, 2-bit KV, GGUF i-quants | v1.x / Phase 5 | Need L4/H100 or newer |
| CPU KV offload tier, hybrid CPU-GPU weight offload | Phase 5 | Helps T4 and laptops |
| Radix-tree prefix index, overlap scheduling, priority + aging, fairness | Phase 5 (after measurement) | |
| Responses API (stateless subset), gRPC internal protocol | v1.x / Phase 5 | |
| OpenTelemetry tracing (optional build) | Phase 5 | Differs from the brief; owner to confirm |
| Dynamic backend loading (.so/.dll), Python bindings | v1.x | Interface designed ABI-ready |
| Kubernetes example manifest (kind, CPU image) | Phase 4-5 | No Helm/operator |
| Multimodal (vision encoders, M-RoPE), MLA (DeepSeek-style), gpt-oss, Gemma extras | Phase 5+ | `inputs_embeds` hook in v1 |
| Metal, Vulkan, Intel SYCL, possible ggml adapter backend | Later, as plugins | Untestable on budget today |
| Own GEMM | After v1, learning step | Benchmarked against cuBLAS |

## 3. What is out of scope, and why
| Item | Why |
|---|---|
| Pre-Turing NVIDIA (incl. Kaggle P100) | CUDA 13 cannot target Maxwell, Pascal or Volta ([CUDA release notes](https://docs.nvidia.com/cuda/cuda-toolkit-release-notes/index.html), checked 2026-11-24) |
| OpenVINO, Qualcomm QNN, TensorRT as v1 backends | Graph-level runtimes that bypass our KV manager and scheduler; QNN binaries version-locked; no hardware to test |
| Intel GPU and Apple GPU validation | Not rentable cheaply; designed for only |
| Pickle, ONNX, TensorRT plans, MLX as input formats | Unsafe / another runtime's graph / version-locked / mostly safetensors anyway |
| Encoder-decoder (T5, BART), pure Mamba-1, RWKV, diffusion LMs | Low usage; separate scheduler path; vLLM moved encoder-decoder to plugins |
| Multi-node, disaggregated prefill/decode, expert parallelism, context parallelism | Need several GPUs and RDMA; brief excludes multi-node from v1 |
| Swap-to-CPU preemption | vLLM V1 removed it; recompute is simpler |
| Lossy KV eviction (H2O, StreamingLLM) | Changes outputs, breaks HF-match tests |
| Own quantizer, own downloader, own Python SDK, own load generator, WebSocket | Mature tools exist |
| Idempotency keys, cross-machine HA, server-side retry of generations | Generation has no side effects; not v1 |

## 4. What to reuse, abstract, build
Short version; the full per-layer tables are in [recommended-stack.md](recommended-stack.md).

| Reuse | Abstract (own interface, swappable inside) | Build |
|---|---|---|
| cuBLAS(Lt) / hipBLAS(Lt) / oneDNN / KleidiAI | Backend interface (Device/Buffer/Stream + ops registry) | KV block pool, prefix cache, admission control |
| HF tokenizers (Rust, via C shim) | Attention backend (own / FlashInfer / CK) | Token-budget scheduler, preemption, cancellation |
| FlashInfer, Marlin, CK / aiter | `WeightSource` (safetensors / GGUF) | Model registry, config normaliser, layer blocks |
| C++ Jinja engine, XGrammar | `PrefixIndex` (hash / radix) | Safetensors + GGUF readers (fuzzed) |
| cpp-httplib, nlohmann::json, CLI11 | `EngineChannel` (in-process / IPC) | Memory-bound kernels, paged decode attention, GGUF dequant, int8 KV |
| NCCL / RCCL (later) | `Communicator`, `StepPlan` + `Executor` | OpenAI API layer, SSE, auth, limits |
| vllm bench serve, AIPerf, lm-eval | `GrammarBackend`, `ToolParser`, scheduler `Policy` | Metrics registry, device report, watchdog, supervisor |
| Prometheus, Grafana, exporters, Nsight/rocprof | `TS_RANGE` profiler markers | Kernel test harness, tinyserve-bench, fault injection |

## 5. Hardware and cost plan
Prices per GPU-hour, on demand, checked 2026-11-24. RunPod from its
[pricing page](https://www.runpod.io/pricing) and [MI300X page](https://www.runpod.io/gpu-models/mi300x);
Vast.ai from its public offers API (live sample, moves daily); Modal from its
[pricing page](https://modal.com/pricing). Details in
[hardware-and-accelerators](domains/hardware-and-accelerators.md) F7 and
[testing-and-benchmarking](domains/testing-and-benchmarking.md).

| GPU | Price | Use it for |
|---|---|---|
| Kaggle T4 / 2× T4 | Free, about 30 h/week (secondary source, varies; [NVIDIA blog on Kaggle](https://developer.nvidia.com/blog/how-kaggle-makes-gpus-accessible-to-5-million-data-scientists/)) | Phase 1 GPU work, FP16 kernels, TP=2 later. Driver version vs CUDA 13 **unverified** |
| Colab T4 | Free, limits not published ([Colab FAQ](https://research.google.com/colaboratory/faq.html)) | Backup for quick checks |
| Modal T4 | ≈ $0.59/h, $30/month free credit on Starter | Scheduled GPU CI jobs |
| RTX 3090 (Ampere, 24 GB) | RunPod $0.22 community / $0.50 secure; Vast median ~$0.21 | Cheapest BF16 + FlashInfer/FA2 box |
| RTX 4090 (Ada, 24 GB) | RunPod $0.34 / $0.89; Vast median ~$0.45 | Main rented dev box; FP8 |
| L4 (Ada, 24 GB) | RunPod $0.44 / $0.69; Modal ≈ $0.80 | Headline benchmarks, FP8 KV, TensorRT-LLM ceiling run |
| A100 80 GB | RunPod $1.19 / $2.09 (PCIe) | Optional larger-model runs |
| H100 SXM | RunPod $2.69 / $4.39; Vast median ~$2.22 | Final benchmark runs only; optional 70B TP=4 demo (~$11-18/h for 4 GPUs) |
| AMD MI300X | RunPod Secure $2.39 (no community price) | AMD milestone validation only |

Estimated hours (estimates, not quotes):

| Phase | Hours | Cost |
|---|---|---|
| 0b spikes + baselines | ~6 h Kaggle; 2-4 h RTX 4090 | $0-5 |
| 1 Basic runtime | ~30-50 h Kaggle | $0 |
| 2 Performance engine | ~60 h Kaggle + ~60-100 h RTX 3090/4090 + ~5 h L4 | ~$30-50 |
| 3 Production serving | ~30-50 h RTX 4090/L4 | ~$15-30 |
| 4 Breadth (v1.0) | ~15-20 h MI300X + ~20 h RTX 4090 + 5 h H100 | ~$50-80 |
| 5 Advanced (optional) | Kaggle 2× T4; one 70B demo (~1-2 h); TRT-LLM ceiling (~4 h L4) | $0-40 |
| **Total phases 1-4** | | **~$100-170** (+ up to $40 optional) |

Cost rules: develop on CPU and Kaggle first; rent only for things a T4 cannot show (BF16,
FlashInfer fast paths, FP8, AMD); stop pods when idle; commit results so runs are not repeated.

## 6. Biggest risks and how each is reduced
| # | Risk | Effect | Mitigation |
|---|---|---|---|
| 1 | **Total effort is too large for one developer** (dozens of "build" components; no note summed them) | v1 slips for many months | Strict Must/Should split; phases end in usable demos; MoE, GGUF and worker mode are Should and can slip to v1.x without breaking anything |
| 2 | **Kaggle/Colab T4 driver older than 580** (CUDA 13 needs ≥ 580; one dated third-party Kaggle output shows 535) | Our CUDA 13 build, SGLang (needs CUDA 13) and vLLM's default wheels may not run on the free GPU | Run `nvidia-smi` in the first session; keep a CUDA 12.x build (llama.cpp does this); test `cuda-compat`; fall back to cheap rented 3090s |
| 3 | **FlashInfer cannot be used from a C++-only build** (packaged as Python JIT/AOT, TVM-FFI involved) | No fast prefill on NVIDIA; R2 leans more on own kernels | 1-2 day spike before R2 is recorded; own simple prefill as fallback; report the gap honestly; reconsider only if R1 changes |
| 4 | **Silent wrong output** (RoPE layout, GGUF layout, prefix-cache ref counts, FP16 overflow on T4) | Fluent garbage that tests miss | HF logprob-closeness tests per model; cache on/off A/B; kernel-vs-CPU-twin grids; ggml as oracle for GGUF; FP16-safe model list for T4 |
| 5 | **HIP portability rots** without regular AMD runs | AMD milestone becomes a rewrite | Compile-only ROCm CI job from phase 1-2; one vendor header; MI300X run at each milestone. MI300X is wave64, so RDNA (wave32) stays untested |
| 6 | Security bugs in own C++ parsers (llama.cpp's GGUF parser had several CVEs) | Crash or RCE from a model file | Fuzzing + sanitizers from v0.1; strict caps; optional child-process validation |
| 7 | Our engine looks slow next to vLLM / llama.cpp | Weak portfolio numbers | Make the story concurrency, memory efficiency and honest roofline percentages; publish own-vs-library kernels; tuned competitor flags |
| 8 | Fast-moving upstreams (vLLM release every ~2 weeks, TensorRT-LLM 1.3 removed its C++ runtime, ROCm renumbered 7.x → 10.x) | Facts and comparisons go stale | Pin every version; record versions in benchmark results; re-check before the PRD freeze |
| 9 | Rust toolchain in a C++ build (tokenizers shim) | Windows/cross builds harder | tokenizers-cpp fallback; llama.cpp `llama_vocab` (C++) as GGUF fallback |
| 10 | Model licences trap (Qwen2.5-3B and Mistral research licences; Llama gated) | Can't publish results | Apache/MIT models only in CI and public benchmarks; licence recorded per result |

## 7. Effort estimate per phase
Steps with done-checks, not dates. Effort figures are rough **estimates (unverified)** in
person-weeks of focused work, including the owner's review time; they exist so the owner can judge
scope, not as commitments. Total for phases 1-4: roughly **30-50 person-weeks**.

### Phase 0b: close the research gaps (≈ 1-2 weeks)
| Step | Done when |
|---|---|
| Record `nvidia-smi` and CUDA version on Kaggle and Colab T4 | Driver version written into the hardware note; CUDA 12 vs 13 build decision made |
| FlashInfer C++ spike on Kaggle T4 | Decode and prefill headers compile from plain CMake/nvcc and pass a numeric check on sm75, or the failure is documented |
| Baseline runs: vLLM and llama.cpp on T4 + local CPU with Qwen3-0.6B / Qwen2.5-1.5B | Results JSON committed with pinned versions, per the benchmark protocol |
| Owner decisions on R1-R13 | Each recorded in decisions.md |
| PRD rewritten | Owner agrees the PRD |

### Phase 1: basic runtime (≈ 8-12 weeks)
| Step | Done when |
|---|---|
| CMake skeleton, CI (CPU on 3 OSes), licence/SBOM checks, fuzz target | CI green on Linux/Windows/macOS; fuzzer runs on the safetensors reader |
| Safetensors reader + config normaliser + registry entry for Qwen3 | Loads Qwen3-0.6B; rejects every malformed test file |
| Tokenizer shim (HF tokenizers) | Token ids identical to HF on the test corpus |
| CPU forward pass + sampling + stop handling | Greedy output matches HF; logprobs within tolerance |
| CUDA backend: device report, allocator, own kernels + cuBLAS, HIP compile-only job | Qwen3-0.6B FP16 on T4 matches HF; HIP build compiles in CI |
| Kernel test harness + tinyserve-bench | Every GPU kernel passes its CPU twin grid; tok/s recorded |

### Phase 2: performance engine (≈ 10-16 weeks)
| Step | Done when |
|---|---|
| Paged KV pool + memory estimator + admission | Block accounting invariant holds under fuzzed traces |
| Token-budget scheduler + chunked prefill + recompute preemption (fake runner first) | Trace-replay tests pass on CPU; outputs identical under memory pressure |
| Paged decode attention kernel (own) + attention backend interface + FlashInfer path | Own and library paths pass one shared test grid; decode reported as % of measured bandwidth |
| Prefix cache (hash chain, tenant salt, token compare) | Cache on/off outputs identical; hit rate in metrics |
| int8 KV, CUDA graphs, fused small kernels | Measured gains recorded, including misses |
| Llama 3.x, Qwen2.5, Mistral families | Each passes tiny-random CI test + real-model logits test |

### Phase 3: production serving (≈ 6-10 weeks)
| Step | Done when |
|---|---|
| OpenAI API + SSE + auth + limits + EngineChannel | Official `openai` SDK test suite passes; invalid input never crashes |
| Admission, cancellation, fail-fast, watchdog, drain | Fault-injection tests (OOM, out-of-bounds kernel on T4, hang, disconnect) behave as specified |
| Metrics + Grafana compose | Dashboard shows TTFT/TPOT/KV usage; metrics overhead < 1% of step time |
| CPU + CUDA Docker images, releases | Image runs on RunPod; tar/zip runs without admin |
| Benchmarks vs vLLM and llama.cpp at 1/10/50/100 concurrency | Report published with raw files, defaults and tuned settings |

### Phase 4: breadth, v1.0 (≈ 8-14 weeks)
| Step | Done when |
|---|---|
| GGUF reader + Q8_0/Q4_K/Q5_K/Q6_K (CPU, then CUDA) | Real Q4_K_M file matches llama.cpp logits within tolerance; KL vs FP16 reported |
| Sliding window (per-layer `layer_types`) + MoE (naive, then grouped GEMM) | OLMoE / Qwen3-MoE match HF; MoE speed reported honestly |
| INT4 GPTQ/AWQ (Marlin-style) | Quality and speed vs FP16 reported |
| AMD MI300X validation | Same test suite passes on gfx942; numbers published |
| Worker-process mode + supervisor | `kill -9` of the worker: front stays up, returns 503, worker restarts; no orphan holds VRAM |
| SGLang added to benchmarks; compatibility matrix published | Every cell marked tested / untested / out of scope |

### Phase 5: advanced (post-v1, pick by interest)
TP=2/4, hybrid linear attention, speculative decoding, structured outputs and tools, FP8 W8A8,
CPU offload, radix tree, overlap scheduling, K8s example, Responses API. Each gets its own
done-check when planned.
