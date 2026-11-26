# Engine deep dive: LocalAI

**Status:** researched 2026-11-26 (draft, awaiting owner review). Source code was read from a
shallow clone of `master` at commit
[`3ecc82d`](https://github.com/mudler/LocalAI/commit/3ecc82d605c036fd8ba333e590cf86430a65887b)
(committed 2026-11-25), called "@3ecc82d" below. "Own reading" means I read the code myself and
nobody else has confirmed it. "Vendor claim" means the LocalAI team says it and I did not measure it.

## 1. Plain-English summary
- **What it is.** A Go server that speaks the OpenAI API (and the Anthropic, Ollama, ElevenLabs,
  Jina and Open Responses APIs) in front of **many separate inference engines**. It does not run
  models itself. It starts a **backend process** per model and talks to it over **gRPC**.
- **Backends are plug-ins.** llama.cpp, vLLM, SGLang, transformers, MLX, whisper.cpp, diffusers,
  piper and about 80 more. Each backend is an **OCI image** that LocalAI downloads the first
  time a model needs it, picking the right build for the hardware (CPU, CUDA 12/13, ROCm,
  SYCL, Vulkan, Metal, Jetson).
- **Multimodal by design.** One API for chat, embeddings, rerank, images, video, speech-to-text,
  text-to-speech, sound, object detection and more. The gRPC contract (`backend.proto`) has
  about 50 RPCs for these.
- **The text engine is almost always llama.cpp.** LocalAI's own C++ gRPC server wraps
  llama.cpp's server code. So for text, LocalAI's speed is llama.cpp's speed, plus a small hop.
- **Model management is the real product.** A gallery of models, YAML model configs, LRU
  eviction of whole backends when VRAM runs out, idle and busy watchdogs, and a distributed
  mode (PostgreSQL + NATS or P2P) that places models on worker machines.
- **It has grown into a platform.** v5.0 (Nov 2026) adds chats, agents, MCP, add-ons, users
  and a desktop app. The inference part is now one layer of a large product.
- **For ULIE:** LocalAI is the opposite design. ULIE is **one engine** done deeply; LocalAI is
  **many engines** stitched together. Copy its backend-process watchdog and capability-based
  build selection ideas; do not copy its per-model process sprawl or its gRPC hop on the hot path.

**Everyday analogy.** LocalAI is a **food court with one order counter**. You order at one
till (the OpenAI API). Behind it are many separate kitchens (backends): a pizza oven
(llama.cpp), a sushi bar (whisper.cpp), a grill (diffusers). The counter sends your order to
the right kitchen and brings the plate back. It does not cook. ULIE is trying to build **one
very good kitchen**.

## 2. Facts
| Item | Value | Source |
|---|---|---|
| Maker | Ettore Di Giacinto (`mudler`) and community; "LocalAI team" also maintains vllm.cpp | [repo](https://github.com/mudler/LocalAI), `LICENSE` @3ecc82d (checked 2026-11-26) |
| Licence | MIT (code). The name, logo and mascot are reserved (`BRAND-USAGE.md`) | [repo](https://github.com/mudler/LocalAI) (checked 2026-11-26) |
| Languages | Go 1.26 core and server; C++ backends (llama.cpp gRPC server and forks); Go backends that load C libraries with `purego`; Python backends (vLLM, SGLang, transformers, diffusers, MLX ...); one Rust backend; React web UI | repo tree @3ecc82d (own reading) |
| Latest version | **v5.0.1 (20 Nov 2026)**, marked Latest; v5.0.0 on 18 Nov 2026; v4.12.1 security patch 23 Oct 2026 | [releases](https://github.com/mudler/LocalAI/releases) (checked 2026-11-26; year inferred from asset dates) |
| Activity | 50.5k stars, 4.7k forks, 10,687 commits, 124 open issues, 101 open PRs; master commits daily | [repo](https://github.com/mudler/LocalAI) (checked 2026-11-26) |
| Main use | Self-hosted, OpenAI-compatible "do everything" AI server for a home lab, team or edge box; many model types on one host | [architecture doc](https://localai.io/concepts/architecture/) (checked 2026-11-26) |
| Backends | "more than 80", each an on-demand OCI image (vendor claim; `backend/index.yaml` lists the variants) | [backends doc](https://localai.io/models/backends/) (checked 2026-11-26) |
| Pinned llama.cpp | `LLAMA_VERSION?=beb9d49...` in `backend/cpp/llama-cpp/Makefile`; bumped by bot | @3ecc82d (own reading) |

## 3. Architecture

```
 clients: OpenAI / Anthropic / Ollama SDKs, curl, web UI
        │ HTTP + SSE (WebSocket for realtime)
 ┌──────▼──────────────────────────────────────────────────────────────┐
 │ local-ai (Go, one process)                                          │
 │  core/http (echo)  → endpoints/openai, anthropic, ollama, jina ...  │
 │  core/config  model YAML: backend, template, options, parameters    │
 │  core/templates  Go text/template OR backend-side Jinja             │
 │  core/backend  ModelInference(): build PredictOptions, stream reply │
 │  pkg/model  ModelLoader: start/attach backend, LRU, WatchDog        │
 │  core/gallery  model + backend catalogs, OCI download, sha256       │
 │  core/services/distributed  SmartRouter, nodes (optional)           │
 └──────┬─────────────────────┬────────────────────┬───────────────────┘
        │ gRPC 127.0.0.1:port │ gRPC               │ gRPC (via NATS / WS / P2P tunnel)
 ┌──────▼────────┐   ┌────────▼────────┐   ┌───────▼──────────────────┐
 │ llama-cpp     │   │ vllm (Python)   │   │ worker node: one gRPC    │
 │ grpc-server   │   │ AsyncLLMEngine  │   │ process per loaded model │
 │ (C++, libllama│   │ whisper, piper, │   │ (same backends)          │
 │  slots, KV)   │   │ diffusers ...   │   └──────────────────────────┘
 └──────┬────────┘   └────────┬────────┘
        ▼                     ▼
   CPU / CUDA / ROCm / SYCL / Vulkan / Metal (whatever the backend image was built for)
```

**Request lifecycle (chat completion, llama-cpp backend, single node).** Own reading @3ecc82d.
1. `POST /v1/chat/completions` hits `ChatEndpoint` in
   [`core/http/endpoints/openai/chat.go`](https://github.com/mudler/LocalAI/blob/3ecc82d/core/http/endpoints/openai/chat.go).
   It looks up the model's YAML config by name.
2. The prompt is built. Either LocalAI renders a Go template from the config, or, with
   `use_tokenizer_template`, it sends the raw messages and the backend applies the model's own
   Jinja template ([`core/backend/llm.go`](https://github.com/mudler/LocalAI/blob/3ecc82d/core/backend/llm.go) lines ~136-210).
3. `ModelInference()` asks `ModelLoader.Load()` for a gRPC client
   ([`pkg/model/initializers.go`](https://github.com/mudler/LocalAI/blob/3ecc82d/pkg/model/initializers.go)).
   Cache hit: reuse. Miss: enforce the LRU limit, then `spawnGRPCModel()`.
4. `spawnGRPCModel()` gets a free port, starts the backend binary with `127.0.0.1:<port>`, polls
   `Health` until it answers, then calls `LoadModel(ModelOptions)`. It registers the model size
   with the watchdog for size-aware eviction.
5. `PredictStream(PredictOptions)` is called. In the C++ backend, the request becomes a llama.cpp
   server task, joins a **slot**, and is continuously batched with other slots in the same process.
6. Each token comes back as a gRPC `Reply` message. Go converts it to an OpenAI SSE chunk
   (tool-call deltas and reasoning are parsed too) and writes it to the client.
7. The watchdog marks the backend busy during the call and idle after. Idle backends past the
   timeout, or LRU victims, are killed as whole processes.

## 4. Key techniques and how LocalAI implements them
| Technique | How LocalAI does it | Source pointer (@3ecc82d) |
|---|---|---|
| **Process-per-model backends** | Every loaded model is its own OS process with its own gRPC port. A crash kills one model, not the server. Load = spawn + health poll + `LoadModel` RPC | `pkg/model/initializers.go` `spawnGRPCModel()`; `pkg/model/process.go` `startProcess()` |
| **One gRPC contract for all modalities** | `service Backend` with ~50 RPCs: `Predict`, `PredictStream`, `Embedding`, `TokenizeString`, `GenerateImage`, `GenerateVideo`, `AudioTranscription`, `TTS`, `Rerank`, `VAD`, `Detect`, `GetMetrics`, `SlotCache`, `Forward` ... A backend implements only the RPCs it supports | [`backend/backend.proto`](https://github.com/mudler/LocalAI/blob/3ecc82d/backend/backend.proto) (1,709 lines) |
| **Concurrency control at two levels** | Go client: if `parallel` is false, an `opMutex` serialises all calls to that backend. `core/backend/options.go` always enables parallel for model loads. Backend side: Go backends embed `base.SingleThread` (a mutex); the C++ llama-cpp backend batches in-process | [`pkg/grpc/client.go`](https://github.com/mudler/LocalAI/blob/3ecc82d/pkg/grpc/client.go) lines 34-115; `pkg/grpc/base/singlethread.go`; `pkg/grpc/server.go` `PredictStream` |
| **Continuous batching (text)** | Delegated to llama.cpp: `params.cont_batching = true`, but `params.n_parallel = 1` by default, so **one slot** unless `parallel:N` or `LLAMACPP_PARALLEL` is set. On a detected GPU, "hardware defaults" may raise the slot count by VRAM. LocalAI flips `kv_unified` to true by default | [`backend/cpp/llama-cpp/grpc-server.cpp`](https://github.com/mudler/LocalAI/blob/3ecc82d/backend/cpp/llama-cpp/grpc-server.cpp) lines ~600-650; [text-generation doc](https://localai.io/models/capabilities/text/text-generation/) |
| **KV cache** | No KV code of its own for llama.cpp; uses llama.cpp's unified KV buffer, prompt cache (`cache_ram`), idle-slot saving and context checkpoints, exposed as `options:` strings. vLLM/SGLang backends bring their own paged KV | grpc-server.cpp option parser (`kv_unified`, `cache_idle_slots`, `n_ctx_checkpoints`) |
| **Model-level memory management** | Not token-level. `--max-active-backends N` = LRU over whole loaded models; skip busy models unless `--force-eviction-when-busy`; retry 30 x 1 s; optional memory reclaimer evicts when VRAM/RAM > 95 %; per-model "concurrency groups" (anti-affinity); size-aware eviction | [`pkg/model/watchdog.go`](https://github.com/mudler/LocalAI/blob/3ecc82d/pkg/model/watchdog.go) `EnforceLRULimit()`; [VRAM doc](https://localai.io/models/vram-management/) |
| **Watchdogs** | Idle watchdog (default 15 min, off by default) and busy watchdog (5 min, off) kill stuck or unused backends; checked every 500 ms | `core/cli/run.go` lines 148-154 |
| **Capability-based backend selection** | A backend entry is a "meta backend" mapping hardware capability → concrete image (`default: cpu-llama-cpp`, `nvidia-cuda-13: cuda13-llama-cpp`, `amd: rocm-llama-cpp`, `metal`, `vulkan`...). The host's capability is detected at start | [`backend/index.yaml`](https://github.com/mudler/LocalAI/blob/3ecc82d/backend/index.yaml) (generated from `gallery/backends/index.yaml`); `pkg/system/capabilities.go` |
| **OCI distribution of backends** | Backends are OCI images unpacked into a backends folder (no Docker daemon needed); digest + sha256 checked | `core/gallery/backends.go`, `digest.go`, `pkg/oci` |
| **Model gallery + YAML config** | A model = YAML (`name`, `backend`, `parameters.model`, `template`, `options: ["parallel:2", ...]`). Gallery entries download files from HF / OCI / URLs | `core/config/model_config.go`; [setting up models](https://localai.io/models/setting-up-models/) |
| **Prompt templates and tools** | Go `text/template` per model, or backend-side Jinja (`use_tokenizer_template`). Tool-call and reasoning parsing in Go (`pkg/functions`, `pkg/reasoning`) and, for llama.cpp, upstream's chat parser | `core/templates`, `pkg/functions`, `core/backend/llm.go` |
| **Distributed mode** | Stateless frontends + PostgreSQL registry + workers attached over NATS, WebSocket tunnel or libp2p. "SmartRouter": prefer a node with the model loaded, then free VRAM, then idle, else evict LRU idle model; then tell the worker to install the backend and call `LoadModel` | [distributed mode doc](https://localai.io/administration/distributed-mode/); `core/services/distributed`, `core/services/nodes` |
| **Model split across machines** | llama.cpp RPC workers (layers on other hosts) and MLX ring ranks, joined by P2P invite | [p2p model split doc](https://localai.io/administration/p2p-model-split/) |
| **Federation** | One model name served by several LocalAI instances; "least busy" or round-robin routing with failover | [federation doc](https://localai.io/administration/federation/) |
| **External backends** | `LOCALAI_EXTERNAL_GRPC_BACKENDS=name:host:port` or a binary path; anything that implements `backend.proto` plugs in | `core/cli/run.go` line 147; `spawnGRPCModel()` "external backend is a uri" branch |

**A detail worth noticing.** The vLLM backend
([`backend/python/vllm/backend.py`](https://github.com/mudler/LocalAI/blob/3ecc82d/backend/python/vllm/backend.py))
wraps `AsyncLLMEngine` directly, not vLLM's HTTP server. So LocalAI re-implements chat
templating, reasoning splitting and tool parsing in front of vLLM. That is ~1,300 lines of glue
per Python engine.

**Own engines.** The LocalAI team now writes C/C++ ports when the Python stack is "heavier than
the model itself": 18 such backends, including **vllm.cpp**, a C++20 port of vLLM V1 (paged KV,
continuous batching, prefix cache, V1 scheduler; Apache-2.0; ALPHA, "llama-cpp stays the
recommendation for production") ([blog, 24 Jul 2026](https://localai.io/blog/why-we-write-our-own-engines/),
[vllm.cpp repo](https://github.com/mudler/vllm.cpp), checked 2026-11-26; vendor claims).
This is **the closest existing project to ULIE** and must be in ULIE's comparison set.

## 5. Support matrix
Vendor claims from the [compatibility table](https://localai.io/models/compatibility-table/)
(checked 2026-11-26); "tested" columns were not verified by me.

| Area | Support |
|---|---|
| Text LLM backends | llama.cpp (+ forks ik_llama.cpp, turboquant, olala), vllm.cpp (alpha), vLLM, vLLM-Omni, SGLang, transformers, MLX, MLX-VLM, MLX distributed, tinygrad, ds4, RKLLM via proxy |
| Other modalities | STT (whisper.cpp, faster-whisper, WhisperX, NeMo, parakeet.cpp ...), TTS (piper, kokoro, chatterbox, qwen-tts ...), image/video (stable-diffusion.cpp, diffusers), embeddings, rerankers, detection, VAD, diarization |
| Hardware (llama-cpp) | CPU x86-64/arm64, NVIDIA CUDA 12/13, AMD ROCm (10.1 default in v5.0.1), Intel SYCL, Vulkan, Apple Metal, Jetson L4T; native Windows build added in v5.0.1 |
| Hardware (vLLM/SGLang) | CUDA 12/13, ROCm, Intel SYCL, Jetson (whatever upstream supports) |
| OS | Linux amd64/arm64, macOS Apple Silicon (no Intel Mac binary), Windows amd64 ([binaries doc](https://localai.io/reference/binaries/)) |
| Model formats | Whatever the backend reads: GGUF (llama.cpp), safetensors (vLLM, transformers), MLX, ONNX (some audio backends) |
| Quantization | Backend-specific: GGUF k-quants/IQ (llama.cpp), GPTQ/AWQ/FP8 (vLLM), KV quant via llama.cpp `cache_type_k/v` |
| T4 (sm75) | Works through llama-cpp CUDA 12 image (llama.cpp supports sm75). vLLM on T4 depends on upstream support (not checked here). vllm.cpp lists Ampere+ only for CUDA |

## 6. API and deployment
| Item | Details |
|---|---|
| APIs | OpenAI (`/v1/chat/completions`, `/v1/completions`, `/v1/embeddings`, `/v1/images/generations`, `/v1/audio/*`, `/v1/models`, realtime), Anthropic Messages, Open Responses, Ollama, ElevenLabs, Jina rerank ([endpoints dir](https://github.com/mudler/LocalAI/tree/3ecc82d/core/http/endpoints)) |
| Install | `curl -sSL https://localai.io/install.sh \| sh`, release binaries, Docker images per hardware (`localai/localai:latest`, `latest-gpu-nvidia-cuda-12`, `-cuda-13`, `-hipblas`, `-intel`, `-vulkan`), desktop app, Kubernetes ([quickstart](https://localai.io/start/quickstart/)) |
| Config | CLI flags = env vars (`LOCALAI_*`), per-model YAML files in the models folder |
| Auth | API keys (Bearer); users/roles in v5 |
| Metrics | Prometheus endpoint; backend `GetMetrics` RPC |
| Built-in benchmark | `local-ai benchmark <model> --max-tokens 128 --runs 3 --warmup 1 --json` (sequential, single stream) (`core/cli/benchmark/benchmark.go`) |
| Security history | CVE-2024-2029 command injection (CVSS 9.8), CVE-2024-6868 file write → RCE, CVE-2024-5182 path traversal, CVE-2026-59707 SSRF via `/models/apply` (< 4.6.0) ([GitLab advisories](https://advisories.gitlab.com/pkg/golang/github.com/mudler/localai/), [OSV](https://osv.dev/vulnerability/CVE-2026-59707), checked 2026-11-26). Most are in model/gallery management, not inference |

## 7. Performance and weaknesses
**There is no solid public benchmark of LocalAI itself.** What exists:

| Claim | Conditions | Source | Trust |
|---|---|---|---|
| LocalAI's llama.cpp backend "typically 50-65 tok/s" vs Ollama "60-80 tok/s" | Unclear model, GPU and versions | [dev.to comparison](https://dev.to/jovan_chan_9500711396d4e6/localai-vs-ollama-2026-4c7d) (checked 2026-11-26) | Low: blog, no method |
| gRPC wrapper cost "a Dockerfile and a gRPC shim"; overhead not measured | n/a | [LocalAI blog](https://localai.io/blog/why-we-write-our-own-engines/) | Vendor, qualitative |
| vllm.cpp vs vLLM: 1.045x at concurrency 1, 1.007-1.017x at c2-c32 ("ties") | Qwen3.6-27B NVFP4, NVIDIA GB10, greedy, vLLM graphed | [vllm.cpp README](https://github.com/mudler/vllm.cpp) | Vendor claim |
| vllm.cpp install 66 MiB vs vLLM 9.1 GiB; cold start 53 s vs 780 s ("not like-for-like") | same GB10 | same | Vendor claim |
| vllm.cpp vs llama.cpp on CPU: prefill 223.8 vs 177.3 tok/s, decode tie (24.7 vs 25.4) | same GGUF; README says llama.cpp numbers are "SUPERSEDED" | same | Vendor claim, stale |

**Reasoning, not measurement** (to be checked in section 10):
- For text, throughput ≈ the wrapped engine. Each token crosses gRPC once (protobuf encode +
  loopback TCP), then Go re-encodes it as SSE. Expect microseconds per token, small next to a
  10-50 ms decode step, but visible in TTFT and at very high token rates (unverified).
- **Default `parallel = 1`** for llama.cpp means requests to the same model queue up unless the
  user sets slots (or the GPU auto-tune raises it). Out of the box it is a few-users server.

**Weaknesses**
- No scheduler, KV manager or kernels of its own on the main path; it inherits each engine's
  limits (llama.cpp's flat scaling with users, see [llama-cpp.md](llama-cpp.md)).
- Memory management is per **model process**, not per **token**: LRU kills a whole backend,
  and a reload costs seconds to minutes.
- Feature parity varies by backend (tool calls, logprobs, embeddings differ per engine).
- Very large surface (agents, add-ons, P2P, Postgres, NATS) for an inference server; history
  of serious CVEs in model-management endpoints.
- Python backends re-implement templating and tool parsing that the upstream servers already do.

## 8. Strengths, weaknesses, when to choose it
| Strengths | Weaknesses |
|---|---|
| One OpenAI-compatible API for text, vision, audio, images, video | Not an engine: speed and batching come from the backend |
| Crash isolation: one process per model | Per-model processes waste memory; LRU evicts whole models |
| Backends auto-picked per hardware and downloaded on demand | Huge, fast-moving codebase; 5.0 is mostly platform features |
| Runs CPU-only, on Windows, Mac, Jetson, AMD, Intel | Default single slot per llama.cpp model |
| Clear extension point: implement `backend.proto` | Security history in gallery/model endpoints |
| Distributed placement and federation built in | Behaviour differs by backend (tools, logprobs, metrics) |

**Choose LocalAI when** you want one self-hosted box that serves chat + speech + images to a
small team, on mixed or modest hardware, with a web UI. **Do not choose it when** you need the
best tokens/s per GPU under high concurrency: run vLLM, SGLang or TensorRT-LLM directly.

## 9. What ULIE should take
| LocalAI piece | ULIE choice | Notes | ADR |
|---|---|---|---|
| OpenAI drop-in with `base_url` swap | **Same goal, already chosen** | ULIE builds it natively in C++, no gRPC in between | [0011](../../../adr/0011-openai-compatible-http-api.md) |
| gRPC front ↔ engine on every token | **Do differently** | v0.x in-process `EngineChannel`; v1.0 own framing over Unix socket. gRPC only as a later internal protocol (D16) | [0012](../../../adr/0012-staged-process-model.md), [0011](../../../adr/0011-openai-compatible-http-api.md) |
| Process isolation + watchdog (health poll on start, busy timeout, kill and restart) | **Copy idea** | Fits the v1.0 supervisor: start worker, poll `/ready`, kill on stuck step, restart | [0012](../../../adr/0012-staged-process-model.md) |
| Capability → build map (`nvidia-cuda-13: cuda13-...`) | **Copy idea** | ULIE does it inside one binary (ops registry chooses kernels at load); for Docker tags use the same "pick by capability" table | [0004](../../../adr/0004-kernel-strategy-split-hybrid.md), [0005](../../../adr/0005-backend-abstraction.md), [0014](../../../adr/0014-deployment-and-hosting.md) |
| Startup failure shows last stderr lines (`grpcStartupError`, 4 KB tail) | **Copy idea** | Cheap, big help to users; ULIE supervisor should report the worker's last log lines | [0012](../../../adr/0012-staged-process-model.md), [0019](../../../adr/0019-observability-metrics-and-profiling-markers.md) |
| LRU of whole models, multi-model per host | **Skip in v1** | ULIE serves one model per process; multi-model routing belongs to a router in front | [0009](../../../adr/0009-model-architecture-registry-and-scope.md) |
| Per-model YAML with `options: ["k:v"]` strings | **Do differently** | Typed keys, unknown keys are errors, `version:` key | [0013](../../../adr/0013-configuration-flags-env-yaml.md) |
| Model gallery downloading arbitrary URLs | **Do differently** | `hf download` + `repo@commit` + SHA-256; no server-side "apply from URL" route (avoids the SSRF class, CVE-2026-59707) | [0010](../../../adr/0010-model-formats-safetensors-then-gguf.md), [0020](../../../adr/0020-security-model.md) |
| Re-implemented templates/tool parsing per backend | **Lesson** | One chat-template and `ToolParser` layer in ULIE, shared by all models | [0011](../../../adr/0011-openai-compatible-http-api.md) |
| `backend.proto` as a contract | **Reuse as reference** | Read `PredictOptions`/`Reply` fields as a checklist of what a serving API needs (logprobs, tool deltas, timings, prompt tokens) | [0011](../../../adr/0011-openai-compatible-http-api.md) |
| vllm.cpp (C++20 vLLM V1 port, Apache-2.0) | **Study and benchmark against** | Same idea as ULIE. Read its scheduler and block pool next to vLLM's; add to D20 benchmark set as a Could; check Apache-2.0 credit if any code is borrowed | [0017](../../../adr/0017-token-budget-step-scheduler.md), [0016](../../../adr/0016-paged-kv-cache-and-prefix-index.md), [0021](../../../adr/0021-testing-and-benchmarking-approach.md), [0022](../../../adr/0022-licence-and-dependency-licence-policy.md) |
| `local-ai benchmark` (sequential, warm-up, JSON) | **Copy idea** | A tiny built-in smoke benchmark for `ulie bench` alongside `vllm bench serve` | [0021](../../../adr/0021-testing-and-benchmarking-approach.md) |
| Agents, add-ons, P2P, Postgres | **Skip** | Out of scope for an engine | - |

**Proposed updates (for owner review, not made here):** D20 could add vllm.cpp as a "Could"
comparison once it leaves alpha; ADR-0012 could add "report the worker's last stderr lines on
start failure".

## 10. Hands-on study plan
Goal: see the gRPC split with your own eyes and measure its cost. About 3 hours.
Commands are from the docs and source above; I have **not** run them (unverified).

**A. CPU, on the dev machine (6 cores, 14 GB RAM), no Docker needed**
```bash
# 1. Install the binary (checksum is checked by the script)
curl -sSL https://localai.io/install.sh | sh
# 2. Start with a small GGUF from Hugging Face; LocalAI downloads the cpu-llama-cpp backend image
LOCALAI_THREADS=6 local-ai run huggingface://Qwen/Qwen3-0.6B-GGUF/Qwen3-0.6B-Q8_0.gguf --debug
# 3. In a second terminal: see one Go process + one backend process with its own port
ps -ef | grep -E 'local-ai|grpc' | grep -v grep
ss -ltnp | grep -E '8080|127.0.0.1'
# 4. Ask for the model name, then chat
curl -s localhost:8080/v1/models | python3 -m json.tool
curl -s localhost:8080/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"model":"<name from /v1/models>","messages":[{"role":"user","content":"Hi"}],"stream":true}'
# 5. Built-in single-stream benchmark
local-ai benchmark "<name>" --max-tokens 128 --runs 5 --json
```
**B. Measure the wrapper cost.** Run upstream `llama-server` (same llama.cpp commit as
`LLAMA_VERSION`, same GGUF, `-t 6 -np 1`) on port 8081. Run the same prompts against both with
`vllm bench serve --backend openai-chat --base-url ... --num-prompts 50 --max-concurrency 1`,
then `--max-concurrency 4`. Record TTFT and ITL. Expected: near-equal at 1 stream; LocalAI
worse at 4 unless you add `options: ["parallel:4"]` to the model YAML. Then add it and repeat.

**C. Kaggle T4 (GPU on, Internet on).** Kaggle has no Docker; use the binary.
```bash
!curl -sSL https://localai.io/install.sh | sh
!nvidia-smi --query-gpu=name,driver_version --format=csv
!nohup local-ai run huggingface://Qwen/Qwen3-0.6B-GGUF/Qwen3-0.6B-Q8_0.gguf > la.log 2>&1 &
!sleep 120; grep -iE 'backend|cuda|capabil' la.log | head -20   # which image was picked?
!local-ai backends list | head -30
```
Check: did it pick `cuda12-llama-cpp` or `cuda13-llama-cpp`? CUDA 13 needs driver ≥ 580
(the same open question as spike S0 in recommended-stack). Then repeat step B on the T4.

**D. Read the code (1 hour), in this order:** `backend/backend.proto` (service block) →
`pkg/model/initializers.go` `spawnGRPCModel` → `pkg/grpc/client.go` (`opMutex`) →
`pkg/model/watchdog.go` `EnforceLRULimit` → `backend/cpp/llama-cpp/grpc-server.cpp` lines
590-660 (defaults). Write 5 lines on what ULIE's supervisor should copy.

## 11. Quiz
1. Does LocalAI run model math itself? What does?
2. What happens, step by step, the first time a request names a model that is not loaded?
3. Why might two users chatting with the same llama.cpp model in LocalAI wait for each other by default?
4. How does LocalAI's memory management differ from vLLM's paged KV cache?
5. Name one thing ULIE should copy from LocalAI and one thing it should do differently.
6. What is vllm.cpp and why does it matter to ULIE?

<details><summary>Answers</summary>

1. No. Backends do: separate processes (llama.cpp C++ server, Python vLLM, etc.) reached over gRPC.
2. Config lookup → LRU check (maybe evict) → pick backend image by hardware capability (download if
   missing) → spawn process on a free port → poll `Health` → `LoadModel` RPC → `PredictStream`.
3. The llama-cpp backend defaults to `n_parallel = 1` (one slot), so requests queue unless
   `parallel:N` / `LLAMACPP_PARALLEL` is set or GPU auto-tuning raises it.
4. LocalAI evicts **whole models (processes)** by LRU, idle timeouts or a memory threshold. vLLM
   manages **KV blocks per token** inside one model and preempts requests, not models.
5. Copy: process watchdog with health-poll start and stderr tail on failure; or the
   capability → build table. Differently: no gRPC hop per token; typed config instead of `k:v` strings.
6. A C++20 port of vLLM V1 by the LocalAI team (Apache-2.0, alpha). It is the nearest existing
   project to ULIE, so ULIE should read it and benchmark against it.
</details>

## 12. Sources
All checked 2026-11-26.
- LocalAI repo and README: https://github.com/mudler/LocalAI
- Source at commit 3ecc82d: https://github.com/mudler/LocalAI/tree/3ecc82d605c036fd8ba333e590cf86430a65887b
- Releases (v5.0.1, v5.0.0, v4.12.x): https://github.com/mudler/LocalAI/releases
- Architecture: https://localai.io/concepts/architecture/
- Backends: https://localai.io/models/backends/
- Compatibility table: https://localai.io/models/compatibility-table/
- VRAM and memory management: https://localai.io/models/vram-management/
- Text generation options (llama.cpp `parallel`, `kv_unified`): https://localai.io/models/capabilities/text/text-generation/
- Distributed mode: https://localai.io/administration/distributed-mode/
- Federation: https://localai.io/administration/federation/
- Model split over P2P: https://localai.io/administration/p2p-model-split/
- Quickstart: https://localai.io/start/quickstart/
- Binaries: https://localai.io/reference/binaries/
- "Why we write our own engines" (24 Jul 2026): https://localai.io/blog/why-we-write-our-own-engines/
- vllm.cpp: https://github.com/mudler/vllm.cpp
- Secondary comparison (low trust): https://dev.to/jovan_chan_9500711396d4e6/localai-vs-ollama-2026-4c7d
- Advisories: https://advisories.gitlab.com/pkg/golang/github.com/mudler/localai/ ,
  https://osv.dev/vulnerability/CVE-2026-59707
- Related ULIE notes: [llama-cpp.md](llama-cpp.md), [vllm.md](vllm.md),
  [../../recommended-stack.md](../../recommended-stack.md), [../../../decisions.md](../../../decisions.md)
