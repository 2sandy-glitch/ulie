# Recommended stack: what we will use

**Status:** Proposed 2026-11-24, awaiting owner approval. Nothing here is settled until the owner
records it in [../decisions.md](../decisions.md).

**Built from:** the 15 domain notes and 5 engine teardowns in this folder, plus the cross-check
report of 24 Nov 2026. Where notes disagreed, the cross-check verdict is used and the
disagreement is named (see "Contradictions resolved" at the end). Versions, prices and support
claims come from the linked notes, which carry the primary sources; they were checked 2026-11-24
unless marked otherwise.

## Plain-English summary
- **Shape of the engine:** a C++ core library (scheduler, KV cache manager, model runner, kernel
  registry) with a small C API. The HTTP server is also C++ and lives in the same binary. Python
  is used for tools, tests and reference outputs, and later perhaps as optional bindings, but it
  is never needed to run the server.
- **Reuse the heavy, mature parts:** matrix multiply (cuBLAS / hipBLAS / oneDNN), the tokenizer
  (Hugging Face tokenizers), chat templates (a C++ Jinja library), grammars (XGrammar), multi-GPU
  comms (NCCL / RCCL), the load generators used for benchmarks, Prometheus/Grafana, and vendor
  profilers.
- **Build the parts that make an engine an engine:** KV cache manager, scheduler, model registry,
  safetensors and GGUF readers, the small memory-bound GPU kernels, a paged decode-attention
  kernel, the OpenAI-compatible API layer, metrics and reliability logic. These are also where the
  learning and the portfolio story are.
- **Abstract where hardware or libraries differ:** every kernel sits behind one registry with a CPU
  version, an own-GPU version and (where it exists) a library version, chosen by device
  capability at load time. Fast attention from FlashInfer plugs in here, if a short test shows it
  can be called from plain C++.
- **Hardware in order:** CPU and NVIDIA (free Kaggle T4, cheap rented RTX 3090/4090/L4) first.
  The code is written so AMD's HIP compiler can build it from day one, and AMD is tested on a
  rented MI300X at milestones. Intel GPU, Apple Metal and NPUs stay "designed for, not built".
- **Models in order:** the "Llama layout" dense family (Qwen3, Qwen2.5, Llama 3, Mistral) first,
  starting with Qwen3-0.6B; then sliding window and Mixture-of-Experts; hybrid linear-attention
  models (Qwen3.5) are the first target after v1.
- **Two things must be checked before coding starts:** which NVIDIA driver Kaggle's T4 has
  (CUDA 13 needs driver 580 or newer), and whether FlashInfer works from C++ on a T4.

## Layer by layer

Column key. **Approach:** reuse (use an existing component as is), abstract (our own interface
with one or more implementations behind it), build (we write it), defer (later phase), skip (not
planned). **Confidence:** high / medium / low.

### 1. Client and API layer
| Component | Choice | Approach | Why | Confidence | Source note |
|---|---|---|---|---|---|
| Public transport | HTTP/1.1 + JSON + Server-Sent Events | build | Every OpenAI client path uses it; vLLM, SGLang and llama.cpp expose nothing else publicly | high | [api-and-serving](domains/api-and-serving.md), [sglang](engines/sglang.md) |
| Endpoints (v1) | `/v1/chat/completions`, `/v1/completions` (with logprobs, needed by lm-eval), `/v1/models`, `/health`, `/ready`, `/metrics` | build | Brief makes OpenAI compatibility first-class; testing note needs logprobs | high | [api-and-serving](domains/api-and-serving.md), [testing-and-benchmarking](domains/testing-and-benchmarking.md) |
| Request schema + SSE writer | Own C++ structs; usage chunk, `max_completion_tokens` and array-form content accepted | build | Small, must be byte-compatible, core learning surface | high | [api-and-serving](domains/api-and-serving.md) |
| JSON | nlohmann::json | reuse | Mature, used by llama.cpp's server | high | [api-and-serving](domains/api-and-serving.md) |
| Python SDK | None of our own; the official `openai` SDK pointed at `base_url`, pinned in CI | skip | Zero maintenance, already what users use | high | [api-and-serving](domains/api-and-serving.md) |
| gRPC | None in v1; internal protocol only when processes split | defer | Used only inside multi-process systems; no client need | medium | [api-and-serving](domains/api-and-serving.md), [sglang](engines/sglang.md) |
| WebSocket | None | skip | Only helps stateful Responses agent loops | high | [api-and-serving](domains/api-and-serving.md) |
| Structured outputs | `GrammarBackend` interface, XGrammar first (C++/CMake native), llguidance second | abstract | Default in vLLM, SGLang and TRT-LLM; Should for v1.x | medium | [api-and-serving](domains/api-and-serving.md), [sglang](engines/sglang.md) |
| Tool calling | `ToolParser` interface, Qwen/Hermes style first | build | Per model family, small, nothing reusable in C++ outside llama.cpp | medium | [api-and-serving](domains/api-and-serving.md) |
| Reasoning output | Streaming `<think>` splitter returning `reasoning_content` | build | Cheap; reasoning models need no new layers | high | [model-architectures](domains/model-architectures.md) |
| Responses API | Stateless subset tested against the Open Responses spec, after tool calling | defer | Spec still moving | medium | [api-and-serving](domains/api-and-serving.md) |

### 2. Serving layer
| Component | Choice | Approach | Why | Confidence | Source note |
|---|---|---|---|---|---|
| HTTP server | cpp-httplib (MIT, header-only) behind an `HttpServer` interface; swap to an async server only if load tests demand it | reuse | Proven in llama-server; it is blocking thread-per-connection, so stream limits and load tests at 1/10/50/100 streams are required | medium | [api-and-serving](domains/api-and-serving.md), [llama-cpp](engines/llama-cpp.md) |
| Engine request API | Versioned token-in / token-stream-out interface (submit, stream, cancel, stats) with a C ABI | build | Separates serving from runtime as the brief asks; keeps R1 and R9 reversible | high | [api-and-serving](domains/api-and-serving.md) |
| Front ↔ engine boundary | `EngineChannel`: message passing only, in-process queue first, IPC later | abstract | Lets single process become front + worker without a rewrite | high | [reliability](domains/reliability.md), [scheduling-and-batching](domains/scheduling-and-batching.md) |
| Admission and backpressure | Bounded queue by request count and queued tokens; 503 + Retry-After when full; 429 only for per-key rate limits | build | Reliability goal; small code | medium | [scheduling-and-batching](domains/scheduling-and-batching.md), [reliability](domains/reliability.md) |
| Cancellation | Abort at a step boundary, free blocks; on client disconnect or write failure | build | Needed for disconnects; matches vLLM and SGLang | high | [scheduling-and-batching](domains/scheduling-and-batching.md) |
| Streaming detokenizer + stop strings | Own code with a hold-back buffer for stop strings spanning tokens | build | Serving-specific, small, testable | high | [model-formats-and-loading](domains/model-formats-and-loading.md), [inference-fundamentals](domains/inference-fundamentals.md) |
| Chat templates | Reused C++ Jinja engine (llama.cpp `common/jinja` or minja, after a licence and fit review) with step, output and time limits; request-supplied templates off | reuse | Templates ship with models; full Jinja2 led to RCE (CVE-2024-34359) | medium | [model-formats-and-loading](domains/model-formats-and-loading.md), [security-and-supply-chain](domains/security-and-supply-chain.md) |
| Auth | Static Bearer keys from env or file, constant-time compare, on all routes except `/health` and `/ready`; separate admin key | build | vLLM's partial route coverage shows the risk | high | [api-and-serving](domains/api-and-serving.md), [security-and-supply-chain](domains/security-and-supply-chain.md) |
| TLS, quotas, multi-replica routing | Reverse proxy / ingress / existing routers | reuse | Not the engine's job; avoids owning OpenSSL patching | medium | [api-and-serving](domains/api-and-serving.md) |

### 3. Runtime and scheduler
| Component | Choice | Approach | Why | Confidence | Source note |
|---|---|---|---|---|---|
| Batching model | Continuous, iteration-level batching under one per-step token budget | build | Industry standard; no reusable scheduler library exists | high | [scheduling-and-batching](domains/scheduling-and-batching.md) |
| Step scheduler | vLLM V1 design (`{request: num_tokens}` per step, running first, then waiting) ported to C++, crediting vLLM (Apache-2.0); chunked prefill falls out of the budget | build | Current best design; pure CPU logic; testable without a GPU | high | [scheduling-and-batching](domains/scheduling-and-batching.md), [vllm](engines/vllm.md) |
| Policy | `Policy` interface (queue order + preemption victim); FCFS first, priority with aging later | abstract | vLLM and SGLang both make this pluggable | high | [scheduling-and-batching](domains/scheduling-and-batching.md) |
| Preemption | Recompute only; "no-evict" admission mode, default on the CPU backend | build | vLLM V1 removed swap; recompute is very slow on CPU | high | [scheduling-and-batching](domains/scheduling-and-batching.md), [tensorrt-llm](engines/tensorrt-llm.md) |
| Multi-token steps | Step takes k new tokens per sequence (prompt chunk, 1, or draft length) plus rollback | abstract | Keeps speculative decoding addable without a rewrite | medium | [inference-fundamentals](domains/inference-fundamentals.md), [scheduling-and-batching](domains/scheduling-and-batching.md) |
| Engine thread | One engine thread owns all scheduler and KV state (no locks) | build | vLLM EngineCore and SGLang scheduler both do this | medium | [scheduling-and-batching](domains/scheduling-and-batching.md) |
| Model runner | Persistent batch (fixed state row per request, flat token batch, inputs prepared on the GPU, no sync in the loop) | build | Host overhead forced two vLLM rewrites | medium | [vllm](engines/vllm.md) |
| Scheduler → executor seam | Serializable `StepPlan` + `Executor` interface; `LocalExecutor` in v1 | abstract | Lets multi-GPU workers come later | medium | [distributed-inference](domains/distributed-inference.md) |
| Scheduler test harness | Fake model runner + trace replay in CPU CI | build | SGLang ships the same idea; fits the CPU-only dev machine | high | [scheduling-and-batching](domains/scheduling-and-batching.md) |
| CUDA/HIP graphs | Capture decode per batch-size bucket | defer (phase 2 end) | Up to ~1.2x at batch 1 per NVIDIA's llama.cpp measurements | high | [quantization-and-optimization](domains/quantization-and-optimization.md) |
| Overlap (async) scheduling | Synchronous loop first; overlap after profiling | defer | Gains mostly for small models; one-step lag complicates stop and cancel | medium | [scheduling-and-batching](domains/scheduling-and-batching.md), [sglang](engines/sglang.md) |
| Speculative decoding | n-gram first, EAGLE later | defer | Helps at low batch; the k-token step keeps it cheap to add | medium | [scheduling-and-batching](domains/scheduling-and-batching.md) |
| Disaggregated prefill/decode | Won't in v1; KV export/import hook only | skip | Needs 2+ GPUs and RDMA; vLLM docs say it does not raise throughput | high | [scheduling-and-batching](domains/scheduling-and-batching.md) |

### 4. KV cache and memory
| Component | Choice | Approach | Why | Confidence | Source note |
|---|---|---|---|---|---|
| KV block pool | Own C++ paged pool (block tables, ref counts, LRU free list), allocated once at start-up | build | No reusable C++ library exists; most valuable thing to learn and show | high | [memory-and-kv-cache](domains/memory-and-kv-cache.md), [vllm](engines/vllm.md) |
| Block size | Configurable; start at 16, decide 16/32/64 by benchmark (vLLM's default became 64 in v0.34.0) | build | Measure, don't guess | medium | [memory-and-kv-cache](domains/memory-and-kv-cache.md) |
| Prefix cache | Hash chain per full block (vLLM style) with tenant salt and a token compare on every hit, behind a `PrefixIndex` interface; radix tree is a later swap | abstract | Simpler; a hash collision becomes a miss, never wrong output | high (hash first), medium (radix later) | [memory-and-kv-cache](domains/memory-and-kv-cache.md), [sglang](engines/sglang.md), [security-and-supply-chain](domains/security-and-supply-chain.md) |
| Per-layer cache spec | Each layer declares PagedKV, SlidingKV, Latent (MLA) or State (linear attention / Mamba); v1 implements PagedKV and SlidingKV | abstract | Hybrid models are where the ecosystem is going; adding cache types later would otherwise be a rewrite | high | [model-architectures](domains/model-architectures.md) |
| Page-table format | CSR int32 (indptr, indices, last_page_len), FlashInfer-compatible | abstract | Own kernels and FlashInfer read the same tables | medium | [memory-and-kv-cache](domains/memory-and-kv-cache.md) |
| Device memory | One start-up KV allocation + workspace arena; no device malloc on the per-token path | build | `cudaFree` synchronizes the device | high | [memory-and-kv-cache](domains/memory-and-kv-cache.md), [hardware-and-accelerators](domains/hardware-and-accelerators.md) |
| Memory estimator + admission | KV formula + a profiled worst-case forward; reject requests that can never fit | build | Prevents endless preemption loops | high | [memory-and-kv-cache](domains/memory-and-kv-cache.md) |
| KV quantization | int8 per-token-head first (runs on the T4); FP8 E4M3 on sm89+ (L4); 2-bit later | build / defer | T4 has no FP8 compute | medium | [memory-and-kv-cache](domains/memory-and-kv-cache.md), [quantization-and-optimization](domains/quantization-and-optimization.md) |
| CPU offload tier | Own pinned-host tier later | defer | Helps small GPUs like the T4 | medium | [memory-and-kv-cache](domains/memory-and-kv-cache.md) |
| Lossy eviction (H2O etc.), virtual-memory KV (vAttention) | Not planned | skip | Changes outputs / CUDA-only | high / medium | [memory-and-kv-cache](domains/memory-and-kv-cache.md) |

### 5. Model registry, formats and tokenizer
| Component | Choice | Approach | Why | Confidence | Source note |
|---|---|---|---|---|---|
| Architecture registry | Architecture string → {config normaliser, weight-name map, layer builder, RoPE layout, options}; many strings share one builder | build | Same pattern as vLLM and llama.cpp | high | [model-architectures](domains/model-architectures.md) |
| Config normaliser | C++ on nlohmann::json; handles `rope_scaling`/`rope_parameters`, `layer_types`, `text_config` nesting; refuses unknown keys that change the maths | build | Config keys changed three times in a year | high | [model-architectures](domains/model-architectures.md) |
| Layer blocks | RMSNorm/LayerNorm, QK-norm, RoPE (default/linear/llama3/yarn, partial rotary), gated MLP, MoE router | build | Core of the engine | high | [model-architectures](domains/model-architectures.md) |
| Weight source | `WeightSource` interface (safetensors, GGUF) producing named tensors; backends never parse files | abstract | Brief: format and backend are separate | high | [model-formats-and-loading](domains/model-formats-and-loading.md) |
| Safetensors reader | Own strict C++ reader (100 MB header cap, checked arithmetic, no holes or overlaps, dtype allow-list), mmap, sharded index; fuzzed with libFuzzer from v0.1 | build | Small spec, security-relevant, good learning | high | [model-formats-and-loading](domains/model-formats-and-loading.md), [security-and-supply-chain](domains/security-and-supply-chain.md) |
| GGUF reader | Own fuzzed v3 reader, bit-compatible with ggml block layouts; ggml (MIT) as reference and oracle | build | Container is simple; validation must be ours; llama.cpp's parser had several CVEs | high | [llama-cpp](engines/llama-cpp.md), [security-and-supply-chain](domains/security-and-supply-chain.md) |
| Pickle checkpoints | Refused; offline `tools/convert_to_safetensors.py` (PyTorch ≥ 2.6) | skip | Pickle bypassed `weights_only=True` (CVE-2025-32434) | high | [model-formats-and-loading](domains/model-formats-and-loading.md) |
| ONNX / TensorRT plans / MLX as inputs | Not input formats | skip | Another runtime's graph / GPU- and version-locked / mostly safetensors | high | [model-formats-and-loading](domains/model-formats-and-loading.md) |
| Tokenizer | Hugging Face tokenizers (pinned stable v0.23.x; v1.0 still in release candidates) through our own Rust `extern "C"` shim, or mlc-ai/tokenizers-cpp as fallback, behind a `Tokenizer` interface | reuse | Qwen2.5 needs NFC + Unicode regex with lookahead; llama.cpp's tokenizer took ~4,900 lines + ~12,700 lines of Unicode code and tables | high | [model-formats-and-loading](domains/model-formats-and-loading.md), [llama-cpp](engines/llama-cpp.md) |
| Own BPE | GPT-2 byte-level BPE as optional learning milestone, passing the same corpus test; never the default | build (Could) | Keeps learning value without correctness risk | medium | [model-formats-and-loading](domains/model-formats-and-loading.md) |
| Download / cache | `hf download`; engine resolves `repo@commit` in the HF cache; SHA-256 checked against the Hub LFS hash | reuse + build | Free caching and pinning; checksum is a few lines | high | [model-formats-and-loading](domains/model-formats-and-loading.md), [security-and-supply-chain](domains/security-and-supply-chain.md) |
| Correctness oracle | HF transformers (in `tools/` only) producing reference logits; tiny random-weight checkpoints for CI | reuse | The reference implementation | high | [model-architectures](domains/model-architectures.md), [testing-and-benchmarking](domains/testing-and-benchmarking.md) |

### 6. Kernels per hardware
All kernels go through one **ops registry**: op × dtype × device capability → implementation,
with a CPU reference for every op, an own-GPU version for most, and a library version where one
exists. The choice is made once at load time; an op with no implementation fails at load with a
clear error, never silently.

| Op family | CPU (x86 / ARM) | NVIDIA | AMD | Approach | Confidence | Source note |
|---|---|---|---|---|---|---|
| Dense GEMM | oneDNN or OpenBLAS (x86), KleidiAI (ARM); own simple reference | cuBLAS(Lt) | hipBLAS(Lt) | reuse | high | [inference-fundamentals](domains/inference-fundamentals.md), [hardware-and-accelerators](domains/hardware-and-accelerators.md) |
| RMSNorm, RoPE, SiLU-mul, residual, embedding, KV write | Own C++ (AVX2 / NEON) | Own CUDA, fused where measured | Same source via HIP | build | high | [inference-fundamentals](domains/inference-fundamentals.md) |
| Sampling (greedy, temperature, top-k/p, min-p, penalties) | Own reference | Own kernels; FlashInfer sampler as a comparison | Own via HIP | build | medium | [inference-fundamentals](domains/inference-fundamentals.md) |
| Paged decode attention | Own | Own kernel (reference + T4 path); FlashInfer as fast path if the spike passes | Own via HIP; CK / aiter later | build + reuse | medium | [memory-and-kv-cache](domains/memory-and-kv-cache.md), [quantization-and-optimization](domains/quantization-and-optimization.md) |
| Prefill / chunked-prefill attention | Own | FlashInfer default if the spike passes; own simple kernel as fallback; own FlashAttention-style kernel as a learning milestone (Should) | FlashAttention CK backend or aiter (MIT) later; own fallback | abstract | medium | [inference-fundamentals](domains/inference-fundamentals.md), [memory-and-kv-cache](domains/memory-and-kv-cache.md), [sglang](engines/sglang.md) |
| KV int8 quantize / dequant | Own | Own fused | Own via HIP | build | medium | [memory-and-kv-cache](domains/memory-and-kv-cache.md) |
| GGUF dequant + GEMV (Q8_0, Q4_K, Q5_K, Q6_K) | Own, checked against ggml's reference | Own after CPU; dequant to FP16 at load first | Own via HIP later | build | medium | [llama-cpp](engines/llama-cpp.md), [quantization-and-optimization](domains/quantization-and-optimization.md) |
| INT4 weight-only GEMM (GPTQ/AWQ) | n/a in v1 | Marlin-style kernel (Apache-2.0) + own dequant-GEMV for batch 1 | Later | reuse | medium | [quantization-and-optimization](domains/quantization-and-optimization.md) |
| MoE expert compute | Naive gather/scatter | Naive first, grouped GEMM behind the same op later | Same | abstract | medium | [model-architectures](domains/model-architectures.md) |
| Own GEMM | Learning step after v1, benchmarked against cuBLAS | | | defer | high | [inference-fundamentals](domains/inference-fundamentals.md) |

Notes on attention libraries (checked 2026-11-24, details in the linked notes):
- **FlashAttention-2** runs only on Ampere, Ada and Hopper, not on the T4 (Turing), and needs
  page sizes in multiples of 256 ([repo](https://github.com/Dao-AILab/flash-attention)).
- **FlashInfer** 0.7.5.post1 (Apache-2.0) lists "SM75 (Turing) and later", names the T4, and also
  says "not all features are supported across all compute capabilities"
  ([repo](https://github.com/flashinfer-ai/flashinfer), [PyPI](https://pypi.org/project/flashinfer-python/)).
  The vLLM teardown said FlashInfer needs CC ≥ 8.0; that is vLLM's own backend limit, not the
  library's. Which FlashInfer kernels actually work on sm75 from C++ is **unverified**: this is
  the spike in phase 0b.
- The T4 has no BF16 and no FP8 compute, so T4 runs use FP16.

### 7. Backends
| Backend | Plan | Approach | Why | Confidence | Source note |
|---|---|---|---|---|---|
| Backend interface | Two layers modelled on ggml-backend and ONNX Runtime's plugin EP: Device / Buffer / Stream / Event + the ops registry; `supports(op, dtype)`, `memory_stats()`, `api_version` | abstract | The brief's single `execute()` class is too coarse for a kernel-level engine | medium | [hardware-and-accelerators](domains/hardware-and-accelerators.md), [llama-cpp](engines/llama-cpp.md), [onnx-runtime](engines/onnx-runtime.md) |
| Device detection + `tinyserve info` | Wrapper over CUDA runtime + NVML, HIP + amd-smi, CPUID/HWCAP; checks driver vs runtime, arch vs compiled code, ISA, memory before model load | build | The brief requires clear failure on unsupported setups | high | [hardware-and-accelerators](domains/hardware-and-accelerators.md), [deployment-and-environments](domains/deployment-and-environments.md) |
| Fallback policy | Explicit device selection; refuse on missing device or unsupported dtype (e.g. BF16 on T4) unless `--allow-fallback`; effective backend/dtype logged and in metrics | build | Brief: never change precision silently. ONNX Runtime falls back to CPU silently by default; we deliberately differ | high | [hardware-and-accelerators](domains/hardware-and-accelerators.md), [onnx-runtime](engines/onnx-runtime.md), [reliability](domains/reliability.md) |
| NVIDIA | CUDA C++, sm_75 (T4) to sm_90 + PTX; CUDA 13.x build (driver ≥ 580) **and** a CUDA 12.x build if Kaggle's driver is older | build | T4 is free; CUDA 13 dropped Maxwell/Pascal/Volta but keeps Turing ([CUDA release notes](https://docs.nvidia.com/cuda/cuda-toolkit-release-notes/index.html), checked 2026-11-24) | high | [hardware-and-accelerators](domains/hardware-and-accelerators.md), [deployment-and-environments](domains/deployment-and-environments.md) |
| AMD GPU | Same CUDA sources compiled with HIP through one vendor header (llama.cpp pattern); no inline PTX in shared kernels; warp size from the capability struct; compile-only ROCm job in CI early; MI300X (gfx942) runs at milestones | abstract | Only realistic AMD rental is MI300X at $2.39/GPU-hr on RunPod Secure ([RunPod MI300X](https://www.runpod.io/gpu-models/mi300x), checked 2026-11-24). Latest ROCm is 10.2.0 ([release notes](https://rocm.docs.amd.com/en/docs-10.2.0/about/release-notes.html), checked 2026-11-24) | high | [hardware-and-accelerators](domains/hardware-and-accelerators.md), [llama-cpp](engines/llama-cpp.md) |
| x86 CPU (Intel + AMD) | Own CPU backend: AVX2 baseline + AVX-512 variant chosen at start-up; GEMM via oneDNN/OpenBLAS; AMX and ZenDNN later | build + reuse | llama.cpp pattern at small scale; dev machine is AVX2-only | medium | [deployment-and-environments](domains/deployment-and-environments.md), [hardware-and-accelerators](domains/hardware-and-accelerators.md) |
| ARM CPU | NEON path; KleidiAI for GEMM later; tested on free GitHub ARM runners | build + reuse | Cheap to test | medium | [deployment-and-environments](domains/deployment-and-environments.md) |
| Apple | macOS arm64 CPU only (Tier 2); Metal/MLX designed for, not built | defer | No Apple hardware to test on | high | [hardware-and-accelerators](domains/hardware-and-accelerators.md) |
| Intel GPU | SYCL / oneDNN designed for, not built; IPEX is archived and end-of-life | defer | Not rentable cheaply; untestable | high | [hardware-and-accelerators](domains/hardware-and-accelerators.md), [quantization-and-optimization](domains/quantization-and-optimization.md) |
| OpenVINO / QNN / TensorRT | Possible "whole-model delegate" backend kind after v1 | skip (v1) | Graph-level runtimes bypass our KV manager and scheduler; QNN binaries are version-locked | high | [hardware-and-accelerators](domains/hardware-and-accelerators.md), [onnx-runtime](engines/onnx-runtime.md) |
| Dynamic loading of backends (.so/.dll) | Interface designed ABI-ready now; loading added after CPU and CUDA backends exist | defer | ggml had compiled-in backends long before it added loading | medium | [licensing-and-maintainability](domains/licensing-and-maintainability.md), [onnx-runtime](engines/onnx-runtime.md) |
| ggml as execution layer | Not in v1; a "ggml adapter backend" is a later spike for breadth (Vulkan, SYCL, Metal) | defer | ggml would own the KV layout and kernels, which is the learning core | medium | [llama-cpp](engines/llama-cpp.md) |

### 8. Quantization
| Item | Plan | Approach | Why | Confidence | Source note |
|---|---|---|---|---|---|
| Precisions in v1 | FP32 (CPU reference), FP16, BF16 (automatic FP16 on sm75, logged, never silent), INT4 weight-only (GPTQ/AWQ), int8 KV | build | Covers the free T4 and cheap Ampere/Ada rentals | medium | [quantization-and-optimization](domains/quantization-and-optimization.md) |
| GGUF types in v1 | F32, F16, BF16, Q8_0, Q4_K, Q5_K, Q6_K (CPU first, then CUDA) | build | Q4_K_M files contain Q4_K, Q5_K and Q6_K tensors, so all three are needed | medium | [llama-cpp](engines/llama-cpp.md) |
| FP8 W8A8 | cuBLASLt FP8 with per-tensor scales on L4 / H100 | defer (v1.x) | Needs sm89+ | medium | [quantization-and-optimization](domains/quantization-and-optimization.md) |
| SmoothQuant, FP4, 2-bit KV, i-quants | After v1 | defer | Help mostly compute-bound or need Blackwell/MI350 | high | [quantization-and-optimization](domains/quantization-and-optimization.md) |
| Making quantized checkpoints | llm-compressor, GPTQModel, `llama-quantize` offline; the engine only reads checkpoints | skip | Mature tools exist | high | [quantization-and-optimization](domains/quantization-and-optimization.md) |
| Quality checks | Own perplexity / KL-divergence / top-token tool vs FP16 + lm-evaluation-harness | build + reuse | KL catches shifts that perplexity hides | high | [quantization-and-optimization](domains/quantization-and-optimization.md) |

### 9. Distributed (designed now, built later)
| Item | Plan | Approach | Why | Confidence | Source note |
|---|---|---|---|---|---|
| v1 seams | `ParallelConfig`, `Communicator` (with `NullCommunicator`), per-weight sharding rules + `load(rank, world)`, layers sized from local head counts, KV sized from local heads, `StepPlan` + `Executor`, typed fatal/recoverable errors | abstract | Hardest things to retrofit | high | [distributed-inference](domains/distributed-inference.md) |
| CPU TP test | TP=2 with a thread communicator must match TP=1 | build | Tests sharding without a GPU | high | [distributed-inference](domains/distributed-inference.md) |
| Collectives | NCCL (NVIDIA), RCCL (AMD, same API); oneCCL if Intel ever lands | reuse | Brief: never build comms | high | [distributed-inference](domains/distributed-inference.md) |
| Tensor parallelism | Megatron-style layers; first TP=2 on Kaggle 2× T4 (7B), then TP=4 rented | defer (post-v1) | Free to test; strong interview story | high | [distributed-inference](domains/distributed-inference.md) |
| PP, EP, CP, multi-node, Ray | Not planned for v1 | defer / skip | Need hardware outside budget | high | [distributed-inference](domains/distributed-inference.md) |

### 10. Observability
| Item | Plan | Approach | Why | Confidence | Source note |
|---|---|---|---|---|---|
| Metrics registry | Own atomic counters/gauges/fixed-bucket histograms + Prometheus text writer behind a `Metrics` interface (prometheus-cpp core as fallback) | build | A few hundred lines, no dependencies, hot path under our control | medium | [observability](domains/observability.md) |
| Names and definitions | Prometheus naming + vLLM suffixes; TPOT = (e2e − TTFT)/(n − 1); labels `model_name`, `backend`, `device`, `worker` | reuse | Numbers stay comparable with vLLM, SGLang and OTel GenAI | high | [observability](domains/observability.md), [inference-fundamentals](domains/inference-fundamentals.md) |
| Engine memory accounting | `Backend::memory_stats()` → weights / KV / workspace / free bytes | build | Works where DCGM cannot (Kaggle, Windows) | high | [observability](domains/observability.md) |
| Storage + dashboards | Prometheus 3.x + Grafana (separate containers) + one dashboard JSON | reuse | Free, standard, good demo | high | [observability](domains/observability.md) |
| Device telemetry | DCGM exporter / AMD Device Metrics Exporter / node_exporter | reuse | No engine collects this itself | high | [observability](domains/observability.md) |
| Profiling markers | `TS_RANGE` macro → NVTX v3 / ROCTx / ITT / no-op | abstract | Keeps engine code vendor-neutral | high | [observability](domains/observability.md) |
| Step trace | Opt-in Chrome/Perfetto JSON writer | build | Debugs the scheduler on the laptop | medium | [observability](domains/observability.md) |
| OpenTelemetry tracing | Optional CMake flag later; v1 logs per-request timestamps | defer | opentelemetry-cpp pulls protobuf + gRPC/curl. **Differs from the brief's "Prometheus + OpenTelemetry"**: owner to confirm | medium | [observability](domains/observability.md) |
| Profilers | Nsight Systems/Compute, rocprofv3, VTune, perf | reuse | Never worth building | high | [observability](domains/observability.md) |

### 11. Security
| Item | Plan | Approach | Why | Confidence | Source note |
|---|---|---|---|---|---|
| Model file safety | Strict, fuzzed safetensors and GGUF parsers (libFuzzer + ASan/UBSan, ClusterFuzzLite in CI); no pickle; no `trust_remote_code` | build | Hostile model files are the biggest real risk | high | [security-and-supply-chain](domains/security-and-supply-chain.md) |
| Integrity | SHA-256 vs Hub LFS hash + pinned revision (Must); OpenSSF model-signing as later opt-in via the official tool | build / defer | Cheap; no C++ Sigstore client | high | [security-and-supply-chain](domains/security-and-supply-chain.md) |
| Input limits | Caps on tokens, `n`, `top_logprobs`, stop strings, token-ID range, slow clients, template rendering; invalid input → 4xx, never a crash or assert | build | Single-request DoS is the most common vLLM advisory class | high | [security-and-supply-chain](domains/security-and-supply-chain.md) |
| Tenant isolation | Tenant ID in request context and prefix-cache hash; v1 documented as single-tenant | abstract | Prefix-cache timing leaks prompts across tenants | high | [security-and-supply-chain](domains/security-and-supply-chain.md) |
| Secrets | Env vars or files only, never flags or logs | build | Flags show in `ps` | high | [security-and-supply-chain](domains/security-and-supply-chain.md) |
| Supply chain | Dependencies pinned by hash; GitHub Actions pinned by commit SHA; OSV-Scanner; Syft + SBOM; GitHub artifact attestations | reuse | All free; Trivy tag-rewrite attack (Mar 2026) shows why SHA pinning | high | [security-and-supply-chain](domains/security-and-supply-chain.md) |

### 12. Build, CI, deploy, licensing
| Item | Plan | Approach | Why | Confidence | Source note |
|---|---|---|---|---|---|
| Licence | Apache-2.0 + NOTICE + SPDX headers (confirms D5); block GPL/AGPL deps | reuse | Same as vLLM, SGLang, FlashInfer; CUDA EULA also forbids putting the SDK under copyleft | high | [licensing-and-maintainability](domains/licensing-and-maintainability.md) |
| Build system | CMake 4.x presets; pinned dependencies | reuse | Standard | high | [deployment-and-environments](domains/deployment-and-environments.md) |
| Dependency manager | **Owner's call:** FetchContent (current repo rule, simple) or vcpkg manifest (automatic SPDX SBOM, strong Windows support) | reuse | Trade-off: SBOM automation vs simplicity | low | [licensing-and-maintainability](domains/licensing-and-maintainability.md), [deployment-and-environments](domains/deployment-and-environments.md) |
| Rust toolchain | Needed for the tokenizers shim (and llguidance, if used); add to CI matrix and SBOM (cargo-cyclonedx); fallback tokenizers-cpp | reuse | A real cost not counted elsewhere (cross-check gap G6) | medium | [licensing-and-maintainability](domains/licensing-and-maintainability.md) |
| Python bindings | Not in v1. If added later: a thin binding over the C API (nanobind or pybind11, packaged with scikit-build-core) | defer | No note chose a tool yet (gap G5); low confidence | low | cross-check G5 |
| Config | Flags are the source of truth; each flag also an env var; optional config file whose keys are the long flag names; CLI > env > file > defaults; unknown keys are errors | build on CLI11 | vLLM and llama.cpp both work this way | medium | [deployment-and-environments](domains/deployment-and-environments.md) |
| Config file format | TOML (CLI11 reads it natively) **or** YAML (brief's choice, adds yaml-cpp); same design either way; `version:` key from first release | reuse | Not settled by evidence: owner's call | low | [deployment-and-environments](domains/deployment-and-environments.md), [licensing-and-maintainability](domains/licensing-and-maintainability.md) |
| CPU CI | GitHub Actions standard runners (Linux x64/arm64, Windows, macOS) on every push | reuse | Free on public repos; private repos get $12/month of compute on GitHub Free ([billing docs](https://docs.github.com/en/billing/concepts/product-billing/github-actions), checked 2026-11-24) | high | [testing-and-benchmarking](domains/testing-and-benchmarking.md), cross-check |
| CUDA/HIP compile checks | Compile-only jobs in vendor containers | reuse | Catches portability rot | high | [licensing-and-maintainability](domains/licensing-and-maintainability.md) |
| GPU tests | Scheduled jobs on Modal (T4 ≈ $0.59/h, $30/month free credit on Starter, [pricing](https://modal.com/pricing), checked 2026-11-24) + manual release runs on RunPod/Kaggle with results committed | reuse + build | GitHub GPU runners are paid even on public repos | medium | [testing-and-benchmarking](domains/testing-and-benchmarking.md), [licensing-and-maintainability](domains/licensing-and-maintainability.md) |
| Releases | tar/zip with RPATH `$ORIGIN` / DLLs beside the exe; CPU variant dispatch; SemVer + Keep a Changelog; warn → off by default → removed deprecation | build | Install without admin (except GPU driver) | high | [deployment-and-environments](domains/deployment-and-environments.md), [licensing-and-maintainability](domains/licensing-and-maintainability.md) |
| Docker | CPU and CUDA images (multi-stage, non-root, probes, model mounted read-only) at the first serving milestone; ROCm image when AMD lands | build | Brief: Docker first; testable on RunPod | high | [deployment-and-environments](domains/deployment-and-environments.md) |
| Kubernetes | Example Deployment + Service + probes tested on kind with the CPU image; no Helm, operator or DRA in v1 | build (later) | GPU scheduling is solved by vendor device plugins | high | [deployment-and-environments](domains/deployment-and-environments.md) |

### 13. Testing and benchmarking
| Item | Plan | Approach | Why | Confidence | Source note |
|---|---|---|---|---|---|
| Load generator | `vllm bench serve` (pinned) as the single client for all engines; AIPerf as cross-check; GenAI-Perf not used (being phased out) | reuse | Same client = same metric definitions | high | [testing-and-benchmarking](domains/testing-and-benchmarking.md) |
| Engine micro-bench | Own `tinyserve-bench` modelled on llama-bench | build | Needs hooks inside the engine | high | [testing-and-benchmarking](domains/testing-and-benchmarking.md) |
| Kernel tests | Each GPU kernel vs its CPU twin over a shape grid (llama.cpp test-backend-ops style) | build | Central to the own-kernels goal | high | [testing-and-benchmarking](domains/testing-and-benchmarking.md) |
| Model correctness | Top-k logprob closeness vs HF (vLLM method) + 99% greedy-match target at batch 1; tolerance rules across batches | reuse | Proven tolerance scheme | high | [testing-and-benchmarking](domains/testing-and-benchmarking.md) |
| Other tests | Statistical sampler tests, stop strings across token boundaries, fake-engine mode, cold-start breakdown, fault injection, soak/leak checks | build | Engine-specific | high | [testing-and-benchmarking](domains/testing-and-benchmarking.md), [reliability](domains/reliability.md) |
| Engines compared | vLLM + llama.cpp (Must); SGLang (Should, from the prefix-cache milestone); TensorRT-LLM (Could, one-off "NVIDIA ceiling" on a rented L4) | reuse | See R13 | medium | [testing-and-benchmarking](domains/testing-and-benchmarking.md) |
| Roofline probes | Copy-bandwidth and GEMM-peak probes per device; report % of measured peak | build | Spec sheets overstate | high | [inference-fundamentals](domains/inference-fundamentals.md) |

## What we build ourselves and why
The brief says: don't build kernels, tokenizers or comms from scratch without a compelling
reason. The owner's goal is a portfolio that proves inference-engineering depth. Both are fair.
The evidence lets us satisfy both, mostly, by splitting along one line: **reuse what is
compute-bound, huge or security-critical text processing; build what is serving-specific,
memory-bound or small.**

| We build | Why it is worth it | Honest cost |
|---|---|---|
| KV cache manager, scheduler, prefix cache, admission control | No reusable library exists outside full engines. This is what interviewers ask about. Pure CPU logic, testable on the laptop | Moderate. Bugs here give silently wrong output, so cache on/off A/B tests are required |
| Memory-bound kernels (norm, RoPE, activation, KV write, sampling) | Arithmetic intensity below 1, so the target is a clear bandwidth roofline. Small, measurable, great for learning CUDA | Small |
| Paged decode attention | Memory-bound; the biggest decode cost at high batch and long context. Needed on AMD and as a reference for FlashInfer | Medium. May stay slower than FlashInfer on NVIDIA; that is fine and reported |
| Own prefill attention (FlashAttention-style) | Learning milestone only | High effort; will very likely trail the libraries. Shipped as an option, not the default |
| Safetensors and GGUF readers | Small specs, security-relevant, must be strict and fuzzed | Small for the readers. GGUF *kernels* are the real cost (three K-quant types just to read Q4_K_M) |
| Model registry, config normaliser, layer blocks | Model support lives here | Ongoing: every new family needs tests |
| HTTP/OpenAI layer, metrics registry, reliability logic, device report | Small, engine-specific, visible | Small to medium. cpp-httplib needs load tests |

| We reuse | Why not build |
|---|---|
| GEMM (cuBLAS / hipBLAS / oneDNN) | A competitive GEMM is a project of its own (D7 already said so) |
| Tokenizer (HF tokenizers) | Unicode regex, normalisers and 60+ pre-tokenizer variants; a wrong id is silent |
| Fast attention on NVIDIA (FlashInfer) and AMD (CK / aiter) | Years of tuning by large teams; licences are permissive |
| INT4 GEMM (Marlin) | Up to ~2.8x end to end in vLLM per the Marlin paper |
| Chat templates, grammars, comms, HTTP parsing, JSON | Mature libraries; not where the engine differs |
| Load generators, Prometheus, Grafana, exporters, profilers | Standard tools give comparable numbers |

What this means for D7: it is **amended, not reversed**. "Own kernels for everything
LLM-specific" becomes "own kernels for the memory-bound ops and paged decode; libraries for
compute-bound attention where they are faster; every op behind one registry, and own-vs-library
benchmarks published." Part of the reason we still write kernels is the owner's learning goal,
and the PRD should say so openly. There is also an architectural reason: no single library covers
the T4, AMD and a C++-only build.

## Backend plan by phase
Phases follow the brief's six phases, adjusted to what can be rented. Prices are from
[hardware-and-accelerators](domains/hardware-and-accelerators.md) F7 (RunPod
[pricing](https://www.runpod.io/pricing), Vast.ai public API; checked 2026-11-24) and move daily.

| Phase | Hardware validated | Where it runs | Rough cost |
|---|---|---|---|
| 0b. Spikes | Kaggle T4 driver check; FlashInfer-from-C++ on T4; vLLM and llama.cpp baseline runs | Kaggle (free), local CPU | $0-5 |
| 1. Basic runtime | x86 CPU (AVX2); NVIDIA T4 (sm75) FP16 | Laptop; Kaggle T4 | $0 |
| 2. Performance engine | T4 + one Ampere/Ada card (RTX 3090 $0.22 / 4090 $0.34 / L4 $0.44 per h, RunPod community) for BF16, FlashInfer and FP8-KV | Kaggle + RunPod/Vast | ~$30-50 |
| 3. Production serving | Same; Docker images tested on RunPod pods; CPU image on kind | RunPod; laptop | ~$15-30 |
| 4. Breadth (v1.0) | AMD MI300X (gfx942) milestone runs ($2.39/h RunPod Secure); ARM64, Windows, macOS CPU on free CI runners; Windows + CUDA built, not GPU-tested | RunPod; GitHub Actions | ~$40-70 |
| 5. Advanced (post-v1) | TP=2 on Kaggle 2× T4; optional 70B TP=4 demo on 4× H100 (~$11-18/h); one-off TensorRT-LLM ceiling on L4 (~$2-3) | Kaggle; RunPod | $0-40 optional |

Never in scope on this budget: pre-Turing NVIDIA (CUDA 13 cannot target it; this includes
Kaggle's P100), consumer AMD Radeon (not rentable on the markets checked), Intel GPU, Apple GPU,
Qualcomm NPU.

## How the six goals are met
| Goal | How | Honest limit |
|---|---|---|
| 1. Hardware agnostic | Two-layer backend interface + ops registry with capability checks; HIP-portable CUDA; CPU reference for every op; tiered support matrix | v1 *validates* only CPU + NVIDIA (+ AMD MI300X at milestones). Intel/Apple/NPU are designed for, not built |
| 2. Model agnostic | Architecture registry, config normaliser, per-layer cache spec, `WeightSource` for safetensors and GGUF | v1 covers the Llama-layout dense family, sliding window and MoE; hybrids, MLA, vision come later |
| 3. Environment agnostic | One native binary without Python; tar/zip releases; Docker images; K8s example; Linux + Windows + macOS CPU in CI | Windows GPU and K8s are lighter-tested; WSL2 not for benchmarks |
| 4. Performance | Paged KV, continuous batching with chunked prefill, prefix caching, FlashInfer fast path, CUDA graphs, int8/FP8 KV, INT4 weights; roofline-based reporting | Will not beat vLLM or llama.cpp everywhere; the story is concurrency and memory efficiency, measured honestly |
| 5. Production reliable | Bounded admission + 503, cancellation, fail-fast on sticky CUDA errors + external restart, watchdog, worker mode by v1.0, fault-injection tests, no silent fallback | Recovery inside the process after a sticky CUDA error is impossible ("the process must be terminated and relaunched", CUDA Runtime docs v13.5, per [reliability](domains/reliability.md)) |
| 6. Extensible | Registries for models, ops, quant methods, grammar backends, tool parsers, policies; versioned backend interface; seams for TP and disaggregation | A frozen plugin ABI is deferred on purpose; until then, new backends are added in-tree |

## Contradictions resolved
From the cross-check report of 24 Nov 2026.

| # | Topic | Resolution used here |
|---|---|---|
| C1 | FlashInfer on the T4 | Supported per FlashInfer's own README and PyPI page; vLLM's CC ≥ 8.0 is its own backend limit. Kernel-level coverage on sm75 unverified → spike |
| C2 | R2 label (K3 vs K4) | One name: "split hybrid". Own prefill attention is a Should learning milestone, not the default path |
| C3 | Language of the API server | C++ in the main binary (medium). If the owner picks Python, it runs as a separate process with worker mode as default |
| C4 | Prefix index | Hash chain first behind a `PrefixIndex` interface; radix tree later if measured |
| C5 | Dynamic backend loading | Deferred; interface designed ABI-ready |
| C6 | FetchContent vs vcpkg | Owner's call |
| C7 | GGUF types | F32/F16/BF16/Q8_0/Q4_K/Q5_K/Q6_K (Q4_K_M files need Q5_K and Q6_K) |
| C8 | How early for AMD | HIP-portable from the first kernel + compile-only CI early |
| C9 | Tier placement | One table: see R5 in [README](README.md) and [feasibility](feasibility.md) |
| C10 | Tokenizer variant count | Counting difference; no effect |
| C11 | Config format | Owner's call (TOML or YAML), same design |
| C12 | R9 timing | Worker mode is a v1.0 Should, default on when it lands |

Corrections to individual notes (to apply when the notes are next edited): ROCm latest is 10.2.0,
not 7.14.1; ONNX Runtime's ROCm EP was removed in 1.23, not just deprecated; RunPod does list
MI300X ($2.39/h Secure); GitHub Free includes $12/month of Actions compute for private repos;
ROCm 10.2.0 lists Windows 11 for Radeon GPUs and Ryzen APUs.
