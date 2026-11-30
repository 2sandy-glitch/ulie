# NVIDIA Triton Inference Server (now "NVIDIA Dynamo-Triton")

> Research note for ULIE. Written 2026-11-25. Every version, support or performance claim has a
> link and "(checked 2026-11-25)". **Vendor claim** marks numbers NVIDIA published about its own
> product. **Unverified** marks things not confirmed from a primary source.
>
> **Name trap:** this is *not* "Triton" the GPU kernel language (OpenAI Triton) that
> [decisions.md D2](../../../decisions.md) talks about. Same word, different project.

---

## 1. Plain-English summary

- Triton is a **general model server**. It does not run models itself. It loads **backends**
  (TensorRT, ONNX Runtime, PyTorch, Python, OpenVINO, vLLM, TensorRT-LLM...) and runs models through them.
- You give it a **model repository**: a folder with one sub-folder per model, a `config.pbtxt`
  and numbered version folders. Triton loads what it finds there.
- Each model gets its own **scheduler**. The default one is the **dynamic batcher**: it waits a
  few microseconds to group requests into one batch. That is *request-level* batching, which
  suits CNNs and encoders, not token-by-token LLM decoding.
- For LLMs, the **backend** does the hard work. The vLLM backend wraps vLLM's async engine. The
  TensorRT-LLM backend runs in-flight batching and paged KV cache. Triton adds the HTTP/gRPC
  surface, metrics, model management and pipelines around them.
- **Ensembles** chain models (tokenize → model → detokenize) without the client making 3 calls.
  **BLS** (Business Logic Scripting) does the same with loops and `if` in Python.
- Three front doors: **HTTP/REST and gRPC** (the KServe v2 protocol), and an in-process **C API**.
  A separate Python **OpenAI-compatible frontend** exists for LLMs.
- Built-in **Prometheus metrics** on port 8002: queue time, compute time, GPU use, cache hits.
- In March 2025 NVIDIA renamed it **NVIDIA Dynamo-Triton** and put it under the Dynamo
  platform. **NVIDIA Dynamo** is the newer LLM-specific distributed layer
  ([NVIDIA FAQ](https://forums.developer.nvidia.com/t/nvidia-dynamo-faq/327483), checked 2026-11-25).

**Everyday analogy.** Triton is a **food court manager**, not a cook. Each stall (backend) cooks
its own food. The manager owns the building, the order screens (HTTP/gRPC), the queues in front
of each stall (schedulers), the menu board (model repository) and the till receipts (metrics).
An ensemble is a combo meal that visits three stalls but you pay once. For LLMs the big stall
(vLLM or TensorRT-LLM) runs its own kitchen line inside; the manager just passes orders through.

---

## 2. Facts table

| Item | Value | Source |
|---|---|---|
| Maker | NVIDIA | [GitHub org](https://github.com/triton-inference-server) (checked 2026-11-25) |
| Licence | BSD-3-Clause for `server`, `core`, `backend`, `python_backend`, `vllm_backend`; Apache-2.0 for `tensorrtllm_backend` | GitHub API `repos/triton-inference-server/*` (checked 2026-11-25) |
| Languages | C++ core (`core`, `backend`, `python_backend`); Python for vLLM backend, OpenAI frontend, client and tests | same |
| Latest version | **2.75.0 = NGC container 26.11**, released 17 Nov 2026 | [GitHub releases](https://github.com/triton-inference-server/server/releases), [26.11 notes](https://docs.nvidia.com/deeplearning/triton-inference-server/release-notes/rel-26-11.html) (checked 2026-11-25) |
| Release rhythm | Monthly container (26.09 → 26.10 → 26.11) | same |
| Container contents (26.11) | Ubuntu 24.04, Python 3.12, CUDA 13.5, TensorRT 11.5, ONNX Runtime 1.31.1, vLLM 0.33 | [26.11 notes](https://docs.nvidia.com/deeplearning/triton-inference-server/release-notes/rel-26-11.html) (checked 2026-11-25) |
| GitHub stars | `server` ≈ 11.2k stars, 1.9k forks; `core` 185; `python_backend` 684; `vllm_backend` 364; `tensorrtllm_backend` 944 | GitHub API (checked 2026-11-25) |
| Activity | `server` and `core` pushed on 2026-11-25; backends pushed in Nov 2026 | GitHub API (checked 2026-11-25) |
| PyPI | `tritonclient` 2.75.0 and `tritonserver` (in-process Python API, py ≥3.12, glibc ≥2.39) 2.75.0, both 17 Nov 2026; `nvidia-pytriton` 0.7.0, 13 Aug 2025 | [pypi tritonserver](https://pypi.org/project/tritonserver/), PyPI JSON API (checked 2026-11-25) |
| Main use case | Multi-framework, multi-model production serving on NVIDIA GPUs (and CPU), especially non-LLM models and pipelines. For LLMs it is a wrapper around vLLM or TensorRT-LLM | [architecture doc](https://github.com/triton-inference-server/server/blob/main/docs/user_guide/architecture.md) (checked 2026-11-25) |

---

## 3. Architecture

### 3.1 Layers

```
            clients (curl, tritonclient, openai SDK, perf_analyzer)
                 |  HTTP :8000      |  gRPC :8001        |  metrics :8002
  +--------------v------------------v--------------------v----------------+
  | FRONTENDS  (server repo, src/)                                        |
  |  http_server.cc   grpc/ (infer + bidi stream)   sagemaker / vertex_ai |
  |  python/openai/openai_frontend  (separate Python process, OpenAI API) |
  +-----------------------------+-----------------------------------------+
                                | C API: TRITONSERVER_* (libtritonserver)
  +-----------------------------v-----------------------------------------+
  | CORE  (core repo, src/)                                               |
  |  model_repository_manager/  -> load/unload/versions, model_lifecycle  |
  |  per-model SCHEDULER:                                                 |
  |    default | dynamic_batch_scheduler | sequence_batch_scheduler/      |
  |    | ensemble_scheduler/                                              |
  |  rate_limiter, instance_queue, response cache (cache_manager)         |
  |  memory: pinned_memory_manager, cuda_memory_manager, shared memory    |
  |  metrics.cc (Prometheus, DCGM), infer_trace.cc                        |
  +-----------------------------+-----------------------------------------+
                                | Backend API: TRITONBACKEND_* (shared lib)
  +-----------------------------v-----------------------------------------+
  | BACKENDS (one .so per framework; model instances = threads/devices)  |
  |  tensorrt | onnxruntime | pytorch | openvino | python | fil | dali   |
  |  vllm (Python backend + vLLM AsyncEngine)                              |
  |  tensorrtllm (C++ in-flight batcher, now in NVIDIA/TensorRT-LLM)      |
  +-----------------------------------------------------------------------+
                         GPUs / CPU
```

Key idea: three **stable C APIs** split the system: the server API (`TRITONSERVER_*`), the
backend API (`TRITONBACKEND_*`) and the repo-agent API. Frontends and backends are plug-ins
around the core ([architecture doc](https://github.com/triton-inference-server/server/blob/main/docs/user_guide/architecture.md), checked 2026-11-25).

### 3.2 Request lifecycle (non-LLM, dynamic batching)

1. Client sends `POST /v2/models/resnet/infer` (JSON or binary tensors) or gRPC `ModelInfer`.
2. The frontend parses it into a `TRITONSERVER_InferenceRequest` (`core/src/infer_request.cc`).
   Inputs may point at **system or CUDA shared memory** instead of being copied over the wire.
3. Core checks the model is loaded and ready, then checks the **response cache** (hash of the
   whole request). A hit skips steps 4-6.
4. The request goes to the model's **scheduler**. The dynamic batcher holds it in a (priority)
   queue up to `max_queue_delay_microseconds`, or until `max_batch_size` is full.
5. The **rate limiter** (optional) checks the instance has the resources it declared; the batch
   goes to a free **model instance** (`backend_model_instance.cc`, `instance_queue.cc`).
6. The backend's `TRITONBACKEND_ModelInstanceExecute` runs the batch on the device.
7. Responses are split per request and sent back. Queue, compute-input, compute-infer and
   compute-output times are recorded as metrics.

### 3.3 Request lifecycle (LLM through the vLLM backend)

1. `POST /v2/models/vllm_model/generate_stream` (or `/v1/chat/completions` on the OpenAI frontend).
2. The model is **decoupled**: one request may get many responses. On HTTP this is SSE via the
   provisional generate extension; on gRPC it needs the bidirectional stream RPC.
3. Triton's scheduler passes the request straight to the Python backend (`model.py`). No
   dynamic-batcher wait: vLLM does its own continuous batching.
4. `model.py` submits to vLLM's AsyncEngine and sends each new chunk back through the response
   sender, with a final `TRITONSERVER_RESPONSE_COMPLETE_FINAL` flag at the end.

So for LLMs, **Triton's own scheduler is mostly a pass-through**. The token-level scheduler,
paged KV cache and prefix cache all live inside vLLM or TensorRT-LLM.

---

## 4. Key techniques and how Triton implements them

| Technique | How Triton does it | Where to read |
|---|---|---|
| Model repository + versions | Folder layout `<model>/config.pbtxt`, `<model>/<version>/<file>`. Version policy `latest` (default, 1 version), `all`, `specific`. Modes `none` (load all at start), `explicit` (load/unload API), `poll` (watch folder, "not recommended for production") | `core/src/model_repository_manager/model_repository_manager.cc`, `model_lifecycle.cc`; [model_management.md](https://github.com/triton-inference-server/server/blob/main/docs/user_guide/model_management.md) (checked 2026-11-25) |
| Safe hot reload | In-flight requests finish on the old version; a failed reload keeps the old model loaded | same doc |
| Dynamic (request-level) batching | Queue + timer. `max_queue_delay_microseconds`, `preferred_batch_size`, `priority_levels`, `max_queue_size`, timeouts, `preserve_ordering` | `core/src/dynamic_batch_scheduler.cc`; [batcher.md](https://github.com/triton-inference-server/server/blob/main/docs/user_guide/batcher.md) (checked 2026-11-25) |
| Continuous / in-flight batching | Generic support via **iterative sequence** (provisional): a backend hands a request back to the scheduler after each step, so finished requests free their slot. In practice the LLM backends do it themselves | `core/src/sequence_batch_scheduler/`; [batcher.md](https://github.com/triton-inference-server/server/blob/main/docs/user_guide/batcher.md) (checked 2026-11-25) |
| Stateful models | **Sequence batcher**: correlation ID routes a sequence to the same instance; START/END/READY control inputs; optional implicit state | `core/src/sequence_batch_scheduler/`, `sequence_state.cc` |
| Concurrent model execution | `instance_group { count: 2 kind: KIND_GPU }` = 2 copies per GPU; `KIND_CPU`; `KIND_MODEL` lets the backend place itself (used for multi-GPU vLLM) | `backend_model_instance.cc`; [model_configuration.md](https://github.com/triton-inference-server/server/blob/main/docs/user_guide/model_configuration.md) (checked 2026-11-25) |
| Rate limiting | Instances declare named resources + priority; an instance runs only when its resources are free | `core/src/rate_limiter.cc` |
| Pipelines | **Ensemble**: static DAG, `input_map`/`output_map`, steps run when inputs are ready, `max_inflight_requests` stops memory growth with decoupled steps. **BLS**: Python code calls other models with loops and branches | `core/src/ensemble_scheduler/`; [ensemble_models.md](https://github.com/triton-inference-server/server/blob/main/docs/user_guide/ensemble_models.md) (checked 2026-11-25) |
| Streaming (decoupled) | `model_transaction_policy { decoupled: true }`; response callback called many times; final-flag marks the end. gRPC bidi stream; HTTP via `generate_stream` SSE | [decoupled_models.md](https://github.com/triton-inference-server/server/blob/main/docs/user_guide/decoupled_models.md), [extension_generate.md](https://github.com/triton-inference-server/server/blob/main/docs/protocol/extension_generate.md) (checked 2026-11-25); `server/src/grpc/stream_infer_handler.cc` |
| Response cache | Hash of whole request (model, version, inputs, params, outputs) → stored response. Local CPU cache or Redis. **Not** for decoupled models or the sequence batcher. 64-bit hash, collisions possible. Not a KV prefix cache | `core/src/cache_manager.cc`; [response_cache.md](https://github.com/triton-inference-server/server/blob/main/docs/user_guide/response_cache.md) (checked 2026-11-25) |
| Zero-copy inputs | System and CUDA shared-memory regions registered by the client | `server/src/shared_memory_manager.cc` |
| Memory pools | Pinned host pool and CUDA pool reused across requests | `core/src/pinned_memory_manager.cc`, `cuda_memory_manager.cc` |
| Metrics + tracing | Prometheus text on :8002; DCGM GPU metrics; custom-metric C API for backends; per-request trace | `core/src/metrics.cc`, `metric_model_reporter.cc`, `infer_trace.cc`; [metrics.md](https://github.com/triton-inference-server/server/blob/main/docs/user_guide/metrics.md) (checked 2026-11-25) |
| Cancellation | Client cancel propagates; 26.10 added a check before backend dispatch | [releases](https://github.com/triton-inference-server/server/releases) (checked 2026-11-25) |
| PagedAttention, prefix cache, speculative decoding, TP/PP, quantization | **Not in Triton core.** Provided by vLLM or TensorRT-LLM inside their backend | `vllm_backend/src/model.py`; `NVIDIA/TensorRT-LLM/triton_backend/` |

Source-tree pointers above come from the GitHub contents API listing of `core/src`,
`server/src` and `server/src/grpc` (checked 2026-11-25). The public header paths
(`core/include/triton/core/tritonserver.h`, `tritonbackend.h`) are from memory: **unverified**.

**Where the TensorRT-LLM backend lives now.** The `tensorrtllm_backend` repo README says the
source and tests "have been moved to TensorRT-LLM under the `triton_backend` directory"; the C++
in-flight batcher is in `inflight_batcher_llm`
([README](https://github.com/triton-inference-server/tensorrtllm_backend), checked 2026-11-25).
Its classic repo layout is an ensemble: `preprocessing` (tokenize, Python) → `tensorrt_llm`
(C++) → `postprocessing` (detokenize), or `tensorrt_llm_bls` instead of the ensemble
(sub-folder names **unverified** this time; the directory page did not list them).

---

## 5. Support matrix

| Area | Support | Source |
|---|---|---|
| NVIDIA GPUs | Compute capability **7.5+** (Turing T4 and up, Ampere, Ada, Hopper, Blackwell); 26.09 added initial Rubin support | [26.11 notes](https://docs.nvidia.com/deeplearning/triton-inference-server/release-notes/rel-26-11.html), [releases](https://github.com/triton-inference-server/server/releases) (checked 2026-11-25) |
| CPU | Yes, via ONNX Runtime, OpenVINO, PyTorch, Python, FIL backends (`KIND_CPU`) | [model_configuration.md](https://github.com/triton-inference-server/server/blob/main/docs/user_guide/model_configuration.md) (checked 2026-11-25) |
| Arm / Jetson | Jetson and SBSA builds exist historically; 26.11 known issues mention AGX-Thor, DGX-Spark, IGX. Per-arch list for 26.11 **unverified** | [26.11 notes](https://docs.nvidia.com/deeplearning/triton-inference-server/release-notes/rel-26-11.html) |
| AMD / Intel GPU | No official support (**unverified**: no AMD backend found in the org) | - |
| Windows | Not a supported container target (**unverified**) | - |
| LLM architectures | Whatever the backend supports: vLLM's model list or TensorRT-LLM's | backend docs |
| Model formats | TensorRT plans, ONNX, TorchScript / AOTInductor (26.11 adds AOTI BF16 I/O), OpenVINO IR, Python code, tree models (FIL), HF checkpoints via vLLM / TRT-LLM PyTorch flow | [releases](https://github.com/triton-inference-server/server/releases) (checked 2026-11-25) |
| Quantization | Backend-dependent (TensorRT INT8/FP8; vLLM AWQ/GPTQ/FP8...). Triton adds none | - |
| Parallelism | Model instances across GPUs (data parallel). TP/PP only inside vLLM / TRT-LLM. vLLM TP>1 in explicit mode needs `distributed_executor_backend: ray` | [26.11 notes](https://docs.nvidia.com/deeplearning/triton-inference-server/release-notes/rel-26-11.html) (checked 2026-11-25) |
| TensorRT-LLM container | **Not included** in 26.09, 26.10 or 26.11 | [releases](https://github.com/triton-inference-server/server/releases) (checked 2026-11-25) |

---

## 6. API and deployment surface

| Surface | Details |
|---|---|
| HTTP/REST :8000 | KServe v2: `/v2/health/live`, `/v2/health/ready`, `/v2/models/{m}/infer`, `/v2/models/{m}/config`, repository load/unload, plus extensions (generate, shared memory, statistics, trace, logging) |
| Generate extension | `/v2/models/{m}/generate` and `/generate_stream` (SSE). Body: `{"text_input": ..., "parameters": {...}}`. **Provisional.** Errors after the first chunk come inside a 200 stream ([doc](https://github.com/triton-inference-server/server/blob/main/docs/protocol/extension_generate.md), checked 2026-11-25) |
| gRPC :8001 | `ModelInfer`, `ModelStreamInfer` (bidi, needed for decoupled models) |
| Metrics :8002 | `/metrics`; `--allow-metrics`, `--metrics-port`, `--metrics-config summary_latencies=...` |
| OpenAI frontend | `python3 openai_frontend/main.py --model-repository ... --tokenizer ...` (default port 9000). `/v1/chat/completions`, `/v1/completions`, `/v1/embeddings` (vLLM only), `/v1/models`, load/unload, tool calling with `--tool-call-parser llama3|mistral`; `--enable-kserve-frontends` adds KServe routes in the same process ([README](https://github.com/triton-inference-server/server/blob/main/python/openai/README.md), checked 2026-11-25) |
| C API / in-process | `libtritonserver.so`; Python `tritonserver` package wraps it |
| Cloud adapters | SageMaker and Vertex AI frontends (`server/src/sagemaker_server.cc`, `vertex_ai_server.cc`) |
| Containers | `nvcr.io/nvidia/tritonserver:<yy.mm>-py3` and `-vllm-python-py3` (vLLM image since 23.10) ([vllm_backend](https://github.com/triton-inference-server/vllm_backend), checked 2026-11-25) |
| Kubernetes | Health probes + metrics are made for K8s; KServe uses the same v2 protocol |
| Tooling | `perf_analyzer` (still active); GenAI-Perf being phased out for **AIPerf** ([AIPerf migration](https://docs.nvidia.com/aiperf/latest/getting-started/migrating-from-gen-ai-perf.md), checked 2026-11-25); Model Analyzer for config search |

Example vLLM `model.json` shape (from the vllm_backend sample, values illustrative):

```json
{ "model": "Qwen/Qwen3-0.6B", "gpu_memory_utilization": 0.5, "disable_log_stats": false }
```

---

## 7. Performance

| Claim | Conditions | Source |
|---|---|---|
| Triton "achieved virtually identical performance" to NVIDIA's bare-metal Llama 2 70B submission. **Vendor claim** | MLPerf Inference v4.1, 8× H200, Closed Data Center, entries 4.1-0048 / 4.1-0050; TensorRT-LLM backend | [NVIDIA blog, 28 Aug 2024](https://developer.nvidia.com/blog/nvidia-triton-inference-server-achieves-outstanding-performance-in-mlperf-inference-4-1-benchmarks/) (checked 2026-11-25) |
| Triton GPU submissions averaged ~95% of the server-scenario submissions; CPU ~99%. **Vendor claim** | MLPerf Inference 1.0, non-LLM models | [NVIDIA blog](https://developer.nvidia.com/blog/extending-nvidia-performance-leadership-with-mlperf-inference-1-0-results/) (checked 2026-11-25, via search summary; not re-read) |
| For a small GNN model, Triton's data transfer and packing overhead "masks any speed-up" from the GPU. Independent | Academic study, small model, shared facility | [arXiv 2312.06838](https://arxiv.org/pdf/2312.06838) (checked 2026-11-25) |

No independent, recent Triton-vs-vLLM-vs-SGLang LLM benchmark was found. Since the LLM work is
done by the backend, expect Triton+vLLM ≈ plain vLLM minus some front-end overhead; this is a
reasoned guess, **unverified**.

**Known weaknesses**
- The dynamic batcher is request-level; LLMs need token-level scheduling, which Triton leaves to backends.
- The vLLM backend runs in the **Python backend** (separate stub process, shared memory), an extra hop vs plain `vllm serve`.
- Generate/SSE endpoint is still provisional; OpenAI frontend is a separate Python process.
- Big images (CUDA + TensorRT + several frameworks), many knobs (`config.pbtxt`, backend args).
- Python-backend servers on one host each need a unique `shm-region-prefix-name` ([vllm_backend](https://github.com/triton-inference-server/vllm_backend), checked 2026-11-25).
- Recent fixes show the risk areas: dynamic-batcher use-after-free (26.11), gRPC cancel under backpressure (26.11), HTTP input-size limits (26.10) ([releases](https://github.com/triton-inference-server/server/releases), checked 2026-11-25).
- NVIDIA-only for GPUs.

---

## 8. Strengths, weaknesses, when to choose it

| Strengths | Weaknesses |
|---|---|
| One server for many frameworks and models (LLM + embedder + reranker + vision) | Adds a layer over LLM engines rather than being one |
| Mature model management: versions, hot reload, explicit load/unload | NVIDIA-centric; heavy containers |
| Ensembles/BLS for full pipelines server-side | `config.pbtxt` + protobuf learning curve |
| Production metrics, health, shared memory, cloud adapters | LLM API (generate, OpenAI frontend) is newer and less polished than vLLM/SGLang |
| Clean C plug-in APIs (frontend / core / backend) | TRT-LLM container not shipped in recent months; backend code moved repo |

**Choose Triton when** you serve a *mix* of models (LLM plus classic DL) on NVIDIA GPUs, need
versioned model management and pipelines, or your platform already speaks KServe v2.
**Choose vLLM / SGLang directly** for a single LLM endpoint with the newest features.
**Choose TensorRT-LLM (`trtllm-serve`) or Dynamo** for max NVIDIA LLM throughput or
disaggregated prefill/decode. **Choose llama.cpp / Ollama** for CPU and laptops.

---

## 9. What ULIE should take

ULIE is an LLM engine (one binary, C++, OpenAI API: D9, D16). Triton is a server around engines.
So ULIE copies Triton's *serving-shell ideas*, not its scheduler.

| Idea from Triton | Verdict | ULIE mapping |
|---|---|---|
| Stable narrow C API between frontend, core and backends | **Copy the idea** | D9 "small C API"; `EngineChannel` + engine request API (ADR-0003, ADR-0012). Keep it versioned, like `TRITONSERVER_*` |
| Backend plug-in as shared library | **Do differently** | ULIE's ops registry and backends are compiled in (D10, ADR-0005). No `dlopen` plug-ins in v1 |
| Per-model scheduler choice | **Do differently** | ULIE has one token-budget step scheduler (ADR-0017). Request-level dynamic batching is the wrong tool for decode |
| `max_queue_size`, priority levels, queue timeouts | **Copy the idea** | Admission + backpressure in the serving layer (503 + Retry-After, ADR-0017). Consider priority as a later Should |
| Health live vs ready; model ready only after warm-up | **Copy** | `/health` vs `/ready` (ADR-0012); add a warm-up step before `/ready` = true |
| Safe reload: in-flight requests finish on old version; failed load keeps old | **Copy the idea later** | v1 loads one model at start (D14, ADR-0015). Note for post-v1 multi-model |
| Metric names: queue vs compute split, first-response histogram, pending-request gauge | **Copy the idea** | ADR-0019 uses `ulie_` + vLLM names; add queue-time vs compute-time split and a pending-requests gauge |
| Custom-metric API for backends | **Copy the idea** | Backends report into ULIE's `Metrics` interface, not their own endpoint |
| Generate/SSE errors after 200 must be in-band | **Copy the lesson** | D16 SSE: define an error event format for mid-stream failures |
| Final-response flag on decoupled streams | **Copy** | Engine token stream ends with an explicit "final" message (cancel, stop, length, error) |
| Response cache (whole-request hash) | **Skip** | ULIE's prefix cache (ADR-0016) is the useful one; 64-bit-hash collision risk is a warning for ADR-0016's hash: use a strong hash + token check |
| Ensembles / BLS | **Skip for v1** | Tokenize/detokenize are in-process in ULIE (D11); no pipeline graph needed |
| Shared-memory zero-copy inputs | **Skip** | Text in, text out; not worth it for LLM serving |
| gRPC as public API | **Skip** | D16 says gRPC only later as internal protocol |
| OpenAI frontend as a separate Python process | **Do differently** | D9/D16: OpenAI API inside the one C++ binary |
| Hardening fixes in its release notes (input-size limits, cancel under backpressure, batcher use-after-free) | **Copy the lessons** | ADR-0020 input limits, cancellation tests and ASan/fuzzing (section 4.8) |
| Model Analyzer / perf_analyzer config sweeps | **Copy the idea** | `ulie-bench` sweeps (ADR-0021); AIPerf as an optional client |

**Benchmarks (D20).** Triton is not on the D20 list and need not be: with the vLLM backend it
measures vLLM plus overhead. Optional: one run of Triton+vLLM vs plain vLLM to *learn* what a
serving shell costs.

---

## 10. Hands-on study plan

Hardware notes: Kaggle has **no Docker**, so containers run on the owner's PC (CPU) or a rented
GPU. The owner's Docker may need `sudo` on this machine. NGC images are large (several GB;
exact size **unverified**).

**Exercise 1 - CPU, model repository + dynamic batching (owner's PC, ~1 h).**
```bash
git clone --depth 1 https://github.com/triton-inference-server/server.git
cd server/docs/examples && ./fetch_models.sh   # downloads sample models incl. ONNX densenet
docker run --rm -p8000:8000 -p8001:8001 -p8002:8002 \
  -v $PWD/model_repository:/models nvcr.io/nvidia/tritonserver:26.11-py3 \
  tritonserver --model-repository=/models --model-control-mode=explicit --load-model=densenet_onnx
curl -s localhost:8000/v2/health/ready -o /dev/null -w '%{http_code}\n'
curl -s localhost:8000/v2/models/densenet_onnx/config | python3 -m json.tool | head -40
curl -s localhost:8002/metrics | grep nv_inference_queue_duration_us
```
Then add `instance_group [{ kind: KIND_CPU count: 1 }]` and `dynamic_batching { max_queue_delay_microseconds: 2000 }`
to its `config.pbtxt`, reload with `curl -X POST localhost:8000/v2/repository/models/densenet_onnx/load`,
and compare with `perf_analyzer -m densenet_onnx --concurrency-range 1:8` (from the
`nvcr.io/nvidia/tritonserver:26.11-py3-sdk` image). Note queue vs compute time. (Script name
`fetch_models.sh` and the `-sdk` tag follow the quickstart pattern: **unverified** for 26.11.)

**Exercise 2 - Kaggle T4, PyTriton + a small LLM with batching (~1 h).**
```bash
pip install nvidia-pytriton transformers accelerate
```
```python
import numpy as np, torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from pytriton.decorators import batch
from pytriton.model_config import ModelConfig, Tensor, DynamicBatcher
from pytriton.triton import Triton
tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-0.6B"); tok.padding_side = "left"
m = AutoModelForCausalLM.from_pretrained("Qwen/Qwen3-0.6B", torch_dtype=torch.float16).cuda()
@batch
def infer(prompt):
    texts = [p[0].decode() for p in prompt]
    x = tok(texts, return_tensors="pt", padding=True).to("cuda")
    y = m.generate(**x, max_new_tokens=32)
    out = tok.batch_decode(y[:, x.input_ids.shape[1]:], skip_special_tokens=True)
    return {"text": np.array([[o.encode()] for o in out], dtype=object)}
t = Triton(); t.bind("qwen", infer, inputs=[Tensor(name="prompt", dtype=bytes, shape=(1,))],
  outputs=[Tensor(name="text", dtype=bytes, shape=(1,))],
  config=ModelConfig(max_batch_size=8, batcher=DynamicBatcher(max_queue_delay_microseconds=20000)))
t.run()
```
Fire 8 concurrent requests with `pytriton.client.ModelClient` from threads; watch batch size via
`curl localhost:8002/metrics | grep exec_count`. Lesson: request-level batching makes short
prompts wait for the longest one. That is why LLM engines use continuous batching.
(PyTriton 0.7.0 is from Aug 2025; its fit with Kaggle's Python version is **unverified**.)

**Exercise 3 - rented GPU (L4/A10, ~1 h, a few dollars), vLLM backend and OpenAI frontend.**
```bash
git clone --depth 1 https://github.com/triton-inference-server/vllm_backend.git && cd vllm_backend
sed -i 's#"model":.*#"model": "Qwen/Qwen3-0.6B",#' samples/model_repository/vllm_model/1/model.json
docker run --gpus all --rm --net=host -v $PWD/samples:/samples \
  nvcr.io/nvidia/tritonserver:26.11-vllm-python-py3 \
  tritonserver --model-repository /samples/model_repository
curl -N -X POST localhost:8000/v2/models/vllm_model/generate_stream \
  -d '{"text_input":"What is paged attention?","parameters":{"stream":true,"max_tokens":64}}'
```
Then run plain `vllm serve Qwen/Qwen3-0.6B` in the same container and compare TTFT with
`vllm bench serve`. (T4 is not suggested here: vLLM 0.33 support for sm75 is **unverified**.)

**Exercise 4 - CPU, read the code (~2 h).** Read `core/src/dynamic_batch_scheduler.cc` and
`vllm_backend/src/model.py`. Write down: where the queue-delay timer fires, how a batch is
handed to an instance, and how `model.py` sends many responses for one request. Compare with
ULIE's scheduler sketch in [architecture.md section 4.3](../../../design-history/architecture.md).

**Exercise 5 - CPU, ensemble (~1 h).** In Exercise 1's setup, build a 2-step ensemble:
a Python-backend `upper` model (string → uppercase) feeding an `identity` Python model. Use
`platform: "ensemble"` with `input_map`/`output_map`. Check one client call runs both steps in
`nv_inference_exec_count`.

---

## 11. Quiz

1. Does Triton itself implement PagedAttention or continuous batching for LLMs?
2. What does `max_queue_delay_microseconds` trade off?
3. Why must a streaming LLM model be marked "decoupled", and which gRPC call does it need?
4. What is the difference between Triton's response cache and an LLM prefix cache?
5. Name the three model control modes and which one is not advised for production.
6. Which ULIE decision makes Triton's OpenAI-frontend design (separate Python process) a poor fit?

<details>
<summary>Answers</summary>

1. No. Core Triton has request-level dynamic batching and a provisional iterative-sequence hook.
   PagedAttention and continuous batching live in the vLLM or TensorRT-LLM backend.
2. Latency vs batch size: waiting longer lets more requests join one batch (better throughput),
   but every request in it waits up to that long (worse latency).
3. One request yields many responses (one per token chunk). Normal request/response cannot carry
   that. gRPC needs the bidirectional `ModelStreamInfer` stream; HTTP uses `generate_stream` SSE.
4. The response cache stores a whole response for an *exact* repeat request (hash of everything)
   and skips the model. A prefix cache reuses KV blocks for a *shared opening* of different
   requests and still runs the rest. Also the response cache does not support decoupled models.
5. `none` (load all at start), `explicit` (load/unload API), `poll` (watch the folder). `poll`
   is not recommended for production.
6. D9 (C++ core and server in one binary, Python never needed at run time), together with D16
   (OpenAI-compatible HTTP + SSE as the main API).

</details>

---

## 12. Sources

All checked 2026-11-25.

- Triton server repo and releases: <https://github.com/triton-inference-server/server>, <https://github.com/triton-inference-server/server/releases>
- 26.11 release notes: <https://docs.nvidia.com/deeplearning/triton-inference-server/release-notes/rel-26-11.html>
- 26.10 release notes: <https://docs.nvidia.com/deeplearning/triton-inference-server/release-notes/rel-26-10.html>
- Architecture: <https://github.com/triton-inference-server/server/blob/main/docs/user_guide/architecture.md>
- Batchers: <https://github.com/triton-inference-server/server/blob/main/docs/user_guide/batcher.md>
- Model configuration: <https://github.com/triton-inference-server/server/blob/main/docs/user_guide/model_configuration.md>
- Model management: <https://github.com/triton-inference-server/server/blob/main/docs/user_guide/model_management.md>
- Decoupled models: <https://github.com/triton-inference-server/server/blob/main/docs/user_guide/decoupled_models.md>
- Ensembles: <https://github.com/triton-inference-server/server/blob/main/docs/user_guide/ensemble_models.md>
- Response cache: <https://github.com/triton-inference-server/server/blob/main/docs/user_guide/response_cache.md>
- Metrics: <https://github.com/triton-inference-server/server/blob/main/docs/user_guide/metrics.md>
- Generate extension: <https://github.com/triton-inference-server/server/blob/main/docs/protocol/extension_generate.md>
- OpenAI frontend: <https://github.com/triton-inference-server/server/blob/main/python/openai/README.md>
- Core source tree: <https://github.com/triton-inference-server/core/tree/main/src>
- vLLM backend: <https://github.com/triton-inference-server/vllm_backend>
- TensorRT-LLM backend (moved): <https://github.com/triton-inference-server/tensorrtllm_backend>, <https://github.com/NVIDIA/TensorRT-LLM/tree/main/triton_backend>
- PyTriton: <https://github.com/triton-inference-server/pytriton>; PyPI `tritonserver`: <https://pypi.org/project/tritonserver/>
- Dynamo-Triton naming: <https://forums.developer.nvidia.com/t/nvidia-dynamo-faq/327483>, <https://developer.nvidia.com/dynamo-triton>
- MLPerf v4.1 (vendor): <https://developer.nvidia.com/blog/nvidia-triton-inference-server-achieves-outstanding-performance-in-mlperf-inference-4-1-benchmarks/>
- MLPerf 1.0 (vendor): <https://developer.nvidia.com/blog/extending-nvidia-performance-leadership-with-mlperf-inference-1-0-results/>
- Independent overhead study: <https://arxiv.org/pdf/2312.06838>
- AIPerf replacing GenAI-Perf: <https://docs.nvidia.com/aiperf/latest/getting-started/migrating-from-gen-ai-perf.md>
- ULIE context: [recommended-stack.md](../../recommended-stack.md), [decisions.md](../../../decisions.md), [architecture.md](../../../design-history/architecture.md)
