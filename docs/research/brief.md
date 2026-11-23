# Research brief (from the owner, 23 Nov 2026)

This is the research scope the owner gave for the engine, kept as given (formatting cleaned,
content unchanged). Every domain below has its own working note in [domains/](domains/), and
every engine teardown in [engines/](engines/). The [README](README.md) tracks progress.

Where this brief differs from earlier decisions in [../decisions.md](../decisions.md) (for
example "C++ / Python hybrid" vs "all C++"), the difference is listed in the README under
"Decisions to re-examine" and settled by the research, not silently.

---

## 1. First define what we are building

**Universal LLM Inference Engine (ULIE)**: an inference runtime and serving platform that can
load, optimize, execute, and serve LLMs across different hardware and deployment environments
through a unified API.

### Proposed inference engine architecture
```
Client / Application Layer
  Python SDK · REST API · OpenAI-compatible API · gRPC
        │
Inference Serving Layer
  Request handling · Continuous batching · Streaming · Rate limiting
        │
Inference Runtime / Scheduler
  Token scheduler · KV cache manager · Memory manager · Execution planner
        │
Backend Abstraction Layer
  CUDA · ROCm · Intel GPU · CPU · Metal · Other accelerators
        │
   CPU      GPU      NPU
```
Cross-cutting capabilities: observability, security, reliability, configuration and model
management.

The important architectural decision: **separate the serving system, inference runtime, and
hardware execution backend.** This separation is what will allow us to support multiple
environments without coupling the entire engine to CUDA or a particular model framework.

## 2. Research areas before development
Divided into 15 major engineering domains.

### Domain 1: Hardware and accelerator compatibility (critical priority)
We need to understand how inference workloads execute on different hardware, rather than simply
checking whether a GPU is available.

| Hardware | Execution technology |
|---|---|
| NVIDIA GPU | CUDA, TensorRT, Triton |
| AMD GPU | ROCm, HIP |
| Intel GPU | oneAPI, SYCL, OpenVINO |
| Intel CPU | oneDNN, OpenVINO |
| AMD CPU | BLAS, ZenDNN |
| Apple Silicon | Metal, MLX |
| ARM CPU | ARM Compute Library, KleidiAI |
| Qualcomm NPU | QNN |
| Other NPUs | Vendor-specific SDKs |

Also research:
- GPU discovery and capability detection.
- VRAM and system RAM detection.
- Compute capability and architecture detection.
- Driver and runtime version compatibility.
- Multi-GPU topology and interconnects.
- GPU memory allocation and fragmentation.
- CPU-GPU data transfer.
- Hardware fallback when an accelerator is unavailable.

**Important architectural decision:** use a backend abstraction interface. For example:
```
class ExecutionBackend:
    def initialize(self, config): pass
    def load_model(self, model): pass
    def allocate_memory(self, size): pass
    def execute(self, inputs): pass
    def synchronize(self): pass
    def release(self): pass
```
Every hardware backend implements the same contract. This is similar to the Execution Provider
architecture of ONNX Runtime, which separates the execution framework from hardware-specific
implementations.

### Domain 2: Model architecture compatibility (critical priority)
Do not assume every LLM follows the same architecture.

| Architecture | Models to investigate |
|---|---|
| Dense decoder-only | Llama, Qwen, Mistral |
| Mixture of Experts | Mixtral, DeepSeek |
| Multimodal LLM | Qwen-VL, Llama Vision |
| Reasoning models | Qwen reasoning models, DeepSeek |
| Encoder-decoder | T5, FLAN-T5 |
| State-space models | Mamba |
| Hybrid architectures | Transformer + Mamba |

Research technical differences:
- Multi-Head Attention (MHA).
- Multi-Query Attention (MQA).
- Grouped-Query Attention (GQA).
- Multi-head Latent Attention (MLA).
- Rotary Positional Embeddings (RoPE).
- Sliding Window Attention.
- Mixture of Experts routing.
- Shared experts.
- Different normalization layers.
- Different activation functions.
- Model-specific attention implementations.

Why it matters: imagine the engine supports Llama but fails to load a Qwen model because its
attention implementation is different. That is a model compatibility problem, not a hardware
problem. **You need a model architecture registry and a standardized execution interface.**

### Domain 3: Model formats and loading
| Format | Research purpose |
|---|---|
| Safetensors | Hugging Face model weights |
| PyTorch checkpoints | Native PyTorch models |
| GGUF | Quantized and CPU-friendly LLM deployment |
| ONNX | Interoperable computation graphs |
| TensorRT engines | NVIDIA-optimized execution |
| MLX format | Apple Silicon execution |

Investigate:
- Model configuration parsing.
- Tokenizer loading.
- Weight mapping.
- Sharded checkpoints.
- Lazy loading.
- Memory-mapped loading.
- Model conversion.
- Checkpoint validation.
- Remote model downloading.
- Model caching and versioning.

Key distinction: **a model format and an execution backend are different things.** Loading a
Safetensors model does not automatically mean you can execute it efficiently on every accelerator.

### Domain 4: LLM inference fundamentals
Before optimizing anything, deeply understand the actual inference process.
- **A. Prefill phase:**
  - Input tokenization.
  - Processing prompt tokens.
  - Parallel processing of prompt tokens.
  - Attention computation.
  - KV cache creation.
- **B. Decode phase:**
  - Autoregressive token generation.
  - One-token or multi-token decoding.
  - KV cache retrieval.
  - Sampling.
  - Stopping conditions.
- **C. Performance characteristics:**
  - Compute-bound versus memory-bound workloads.
  - Memory bandwidth.
  - Arithmetic intensity.
  - Time to First Token (TTFT).
  - Time Per Output Token (TPOT).
  - Inter-token latency.
  - End-to-end latency.

You must understand the difference between prompt processing and token generation because their
performance bottlenecks are different.

### Domain 5: Memory management and KV cache (critical priority)
Research:
1. KV cache allocation.
2. KV cache paging.
3. PagedAttention.
4. Prefix caching.
5. KV cache eviction.
6. KV cache quantization.
7. CPU offloading.
8. GPU memory fragmentation.
9. Memory pooling.
10. Memory estimation and admission control.

Understand how the cache size changes with:
- Model layers.
- Number of KV heads.
- Head dimension.
- Sequence length.
- Batch size.
- KV data type.

For a conventional decoder-only transformer:

M_KV = 2 × L × B × S × H_KV × D × Bytes

where:
- L = layers
- B = sequences
- S = sequence length
- H_KV = KV heads
- D = head dimension
- Bytes = bytes per cache element

Study PagedAttention and the vLLM KV cache architecture.

### Domain 6: Scheduling and batching
| Technique | Purpose |
|---|---|
| Static batching | Fixed request batches |
| Dynamic batching | Combine incoming requests |
| Continuous batching | Admit and remove requests dynamically |
| Chunked prefill | Break large prompts into chunks |
| Priority scheduling | Serve higher-priority requests |
| Disaggregated serving | Separate prefill and decode resources |
| Speculative decoding | Accelerate token generation |

Also investigate:
- Request queues.
- Fairness.
- Starvation prevention.
- Backpressure.
- Maximum concurrent sequences.
- Token budgets.
- Request cancellation.
- Batch formation timeouts.
- Scheduling under GPU memory pressure.

Study how vLLM and SGLang handle scheduling and prefix caching. vLLM's architecture is especially
worth studying because it combines continuous batching, KV cache management, chunked prefill and
multiple execution optimizations.

### Domain 7: Quantization and model optimization
Do not restrict the engine to FP16 or BF16.

| Technique | Precision |
|---|---|
| FP32 | 32-bit floating point |
| FP16 | 16-bit floating point |
| BF16 | 16-bit brain floating point |
| FP8 | 8-bit floating point |
| INT8 | 8-bit integer |
| INT4 | 4-bit integer |
| GPTQ | Post-training quantization |
| AWQ | Activation-aware weight quantization |
| GGUF quantization | Multiple low-bit representations |

Additional optimization research:
- Weight-only quantization.
- Weight and activation quantization.
- KV cache quantization.
- SmoothQuant.
- Calibration datasets.
- Quantization-aware validation.
- Kernel fusion.
- FlashAttention.
- CUDA graphs.
- Operator fusion.

Do not assume that every quantization method works on every GPU. Kernel availability and hardware
support must be validated independently.

### Domain 8: Distributed inference
Eventually the engine should support multiple GPUs and potentially multiple machines. Research:
- Tensor parallelism.
- Pipeline parallelism.
- Data parallelism.
- Expert parallelism.
- Context parallelism.
- Multi-node inference.
- NCCL and RCCL.
- NVLink and PCIe communication.
- RDMA and InfiniBand.
- Distributed KV cache.
- Failure handling of distributed workers.

Understand how a 70B model can be split across multiple GPUs. **Don't implement multi-node
execution in the first version, but design the interfaces so it can be introduced later.**

### Domain 9: API and serving architecture
The engine should be usable by external applications without requiring knowledge of its internal
runtime. Research:
- OpenAI-compatible Chat Completions API.
- Responses API compatibility, if targeted.
- REST.
- gRPC.
- WebSocket or Server-Sent Events (SSE).
- Streaming token generation.
- Authentication.
- API key management.
- Rate limiting.
- Request validation.
- Structured JSON outputs.
- Tool calling.
- Multimodal request schemas.

Make OpenAI-compatible endpoints (for example `POST /v1/chat/completions`) a first-class
requirement, so existing applications and SDKs can integrate easily.

### Domain 10: Deployment and environment compatibility
This is where many inference projects fail.

| Environment | Requirements |
|---|---|
| Ubuntu | Native Linux runtime |
| Debian | Linux package compatibility |
| Windows | Native execution and WSL2 |
| macOS | Metal / Apple Silicon |
| Docker | Containerized runtime |
| Kubernetes | Distributed deployment |
| Cloud VMs | GPU driver and runtime compatibility |
| Edge devices | Low-memory execution |

Also research:
- CUDA and ROCm version matrices.
- Driver compatibility.
- Container GPU passthrough.
- Runtime dependency management.
- CPU instruction sets (AVX2, AVX-512, AMX, NEON).
- Cross-compilation.
- ARM64 and x86-64.
- Installation without administrator privileges.
- Offline deployment.
- Air-gapped environments.

Important: **don't promise universal compatibility.** Define a tested compatibility matrix and make
unsupported combinations fail with clear diagnostics.

### Domain 11: Reliability and fault tolerance (critical priority)
A production inference engine cannot simply crash when one request fails.

| Failure | Required behavior |
|---|---|
| GPU out of memory | Controlled rejection or recovery |
| Model loading failure | Clear error and cleanup |
| CUDA error | Worker isolation/restart where safe |
| Request timeout | Cancel request and release resources |
| Client disconnect | Stop unnecessary generation |
| Invalid model weights | Validation and safe rejection |
| GPU unavailable | Explicit fallback policy |
| Worker crash | Health detection and recovery |
| Queue overload | Backpressure and load shedding |
| Network failure | Retry only when safe |

Also investigate:
- Graceful shutdown.
- Health checks.
- Readiness checks.
- Watchdog processes.
- Process isolation.
- Resource leak detection.
- Checkpoint integrity.
- Request idempotency.
- Circuit breakers.

One important distinction: **automatic fallback should never silently change model precision or
execution behavior** in a way that produces unexpected output quality.

### Domain 12: Observability and performance monitoring
| Metric | Meaning |
|---|---|
| TTFT | Time to first generated token |
| TPOT | Time per output token |
| Tokens/sec | Generation throughput |
| Requests/sec | Request throughput |
| P50/P95/P99 | Latency distribution |
| GPU utilization | Accelerator usage |
| VRAM utilization | GPU memory consumption |
| KV cache utilization | Cache capacity usage |
| Queue time | Waiting time before execution |
| Error rate | Failed requests |

Tools to investigate:
- Prometheus, Grafana, OpenTelemetry.
- NVIDIA DCGM, PyTorch Profiler, Nsight Systems, Nsight Compute.
- ROCm profiling tools.

Expose metrics per model, backend and worker.

### Domain 13: Security and model supply chain
Research:
- Model repository authentication.
- Signed model artifacts.
- Checksum verification.
- Malicious or malformed checkpoints.
- Safetensors versus unsafe pickle loading.
- API authentication.
- Tenant isolation.
- Request and prompt data privacy.
- TLS.
- Secrets management.
- Dependency vulnerability scanning.
- Model license compliance.
- Resource exhaustion attacks.

A model loader should not blindly execute arbitrary code from downloaded model repositories.

### Domain 14: Testing and benchmarking
A successful model loading test does not mean the engine is production-ready.
- **Functional testing:**
  - Model loading.
  - Tokenization correctness.
  - Generation correctness.
  - Streaming correctness.
  - Sampling parameter correctness.
  - Stop-token behavior.
- **Compatibility testing:**
  - Different operating systems.
  - Different GPUs.
  - Different drivers.
  - Different model architectures.
  - Different model formats.
  - Different quantization methods.
- **Stress testing:**
  - 1, 10, 50 and 100 concurrent requests.
  - Long-context requests.
  - Mixed short and long requests.
- **Performance benchmarking:**
  - TTFT, TPOT, throughput.
  - Memory consumption.
  - Cold-start time, model loading time.

Benchmark against vLLM, SGLang, TensorRT-LLM and llama.cpp, using the same model, hardware,
precision, context length and workload when comparing engines.

### Domain 15: Licensing and long-term maintainability
Investigate:
- Apache 2.0, MIT, BSD, GPL, AGPL.
- Model-specific licenses.
- CUDA and vendor SDK licensing.
- Kernel dependency licenses.
- Third-party redistribution requirements.

Maintain a Software Bill of Materials (SBOM). Also establish:
- Backend plugin architecture.
- Versioned interfaces.
- Backward compatibility.
- Configuration migrations.
- Reproducible builds.
- CI/CD.
- Release management.
- Regression testing.

## 3. Existing inference engines: what to research
Do a detailed technical teardown of these five before designing our own runtime.

| Engine | Study | Reference for |
|---|---|---|
| vLLM | PagedAttention, continuous batching, KV cache, scheduling, model execution, distributed inference | High-throughput LLM serving |
| SGLang | RadixAttention, prefix caching, structured generation, scheduling, disaggregated execution | Efficient serving and complex LLM workloads |
| TensorRT-LLM | Kernel optimization, quantization, GPU execution, KV cache, parallelism | NVIDIA-specific performance engineering |
| llama.cpp | GGUF, CPU inference, low-bit quantization, hybrid CPU-GPU execution, backend portability | Portable inference |
| ONNX Runtime | Execution providers, graph optimization, operator support, hardware abstraction | Cross-platform runtime architecture |

Recommendation: don't try to recreate all five. Identify what to reuse, what to abstract, and what
is worth developing independently.

## 4. Critical architectural decisions (to record as ADRs before writing code)
| Decision | Recommended direction |
|---|---|
| Core language | C++ / Python hybrid |
| Runtime | Pluggable execution runtime |
| API server | Python initially, optimized service layer later |
| Model interface | Architecture registry |
| Model formats | Safetensors, GGUF initially |
| GPU backend | CUDA initially |
| CPU backend | CPU kernels through established runtime |
| Memory manager | Dedicated KV cache manager |
| Scheduler | Continuous batching |
| API | OpenAI-compatible |
| Deployment | Docker first, Kubernetes later |
| Monitoring | Prometheus + OpenTelemetry |
| Configuration | YAML |
| Build system | CMake + Python packaging |

One important consideration: don't build GPU kernels, tokenizer implementations and distributed
communication libraries from scratch unless there is a compelling performance or architectural
reason. Reuse mature components where possible.

## 5. Proposed repository structure (target, not all for the first release)
```
universal-inference-engine/
├── core/            engine/ scheduler/ request_manager/ execution/ configuration/
├── backends/        cpu/ cuda/ rocm/ openvino/ metal/
├── models/          registry/ architectures/ loaders/ tokenizer/
├── memory/          kv_cache/ allocator/ paging/ offloading/
├── optimization/    quantization/ attention/ speculative/ kernel_fusion/
├── serving/         rest/ grpc/ streaming/ openai_api/
├── distributed/     tensor_parallel/ pipeline_parallel/ worker_manager/
├── observability/   metrics/ logging/ tracing/
├── deployment/      docker/ kubernetes/ scripts/
├── tests/           unit/ integration/ compatibility/ stress/ benchmarks/
├── docs/            architecture/ research/ adr/
└── CMakeLists.txt
```

## 6. Development roadmap (six phases)
| Phase | Work | Deliverable |
|---|---|---|
| **0. Research and feasibility (do first)** | Benchmark existing engines; study model architectures; research hardware backends; identify reusable libraries; create compatibility matrices; finalize architecture | Research document, ADRs, architecture diagram, feasibility report |
| 1. Basic inference runtime | Load a small LLM; tokenizer integration; prefill and decode; CPU inference; NVIDIA CUDA; basic generation | Working inference runtime |
| 2. Performance engine | KV cache manager; continuous batching; memory pooling; quantization; attention optimization; GPU memory management | High-performance inference engine |
| 3. Production serving | OpenAI-compatible API; streaming; concurrent requests; authentication; rate limiting; health checks; failure recovery | Production-ready inference server |
| 4. Cross-platform support | AMD ROCm; Intel OpenVINO; Apple Metal; ARM; Windows; Docker and Kubernetes | Multiple validated hardware and deployment targets |
| 5. Advanced inference | Multi-GPU; multi-node; speculative decoding; prefix caching; disaggregated prefill/decode; multimodal | Advanced inference platform |

## 7. Compatibility and reliability testing matrix
A formal matrix rather than a claim of supporting every environment. An example initial target:

| Dimension | Test configurations |
|---|---|
| OS | Ubuntu, Debian, Windows, macOS |
| CPU | Intel, AMD, ARM |
| GPU | NVIDIA, AMD, Intel, Apple |
| Memory | 8 GB, 16 GB, 32 GB, 64 GB |
| Model sizes | 0.5B, 1.5B, 3B, 7B, 14B |
| Precision | FP32, FP16, BF16, INT8, INT4 |
| Formats | Safetensors, GGUF |
| Deployment | Native, Docker, Kubernetes |
| Workloads | Single request, concurrent, long context |
| Reliability | OOM, timeout, crash, disconnect |

These are test targets, not guaranteed supported combinations. Each hardware, driver, backend and
model combination needs validation.
