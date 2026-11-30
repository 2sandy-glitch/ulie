# Engine teardown: Ray Serve and Ray Serve LLM

**Status:** researched 2026-11-25 (draft, awaiting owner review) · **Study:** deployments,
replicas, autoscaling, model multiplexing, request routing, vLLM/SGLang integration, prefill/decode
(PD) disaggregation, data-parallel attention · **Kind of system:** serving *orchestrator*, not an
inference engine · **Relevant ULIE decisions:** D9, D16, D17, D19, D20, D21 and the "multi-replica
routing: reuse" and "disaggregation: hook only" rows of [recommended-stack](../../recommended-stack.md).

All facts were checked 2026-11-25 unless marked otherwise. "Vendor claim" means Anyscale (the
company behind Ray) or a partner published the number about its own product.

---

## 1. Plain-English summary
- **Ray** is a general Python framework for running code on a cluster of machines. **Ray Serve**
  is its library for serving models behind HTTP or gRPC. **Ray Serve LLM** (`ray.serve.llm`) is a
  layer on top of Ray Serve that is specialised for LLMs.
- **Ray Serve LLM does not compute tokens itself.** It wraps an existing engine, **vLLM** by
  default, and **SGLang** experimentally. The GPU work (attention, KV cache, batching) happens
  inside that engine.
- What Ray adds is the **"fleet" layer**: many copies (replicas) of an engine, autoscaling them
  up and down, picking which replica gets each request, serving many models or LoRA adapters,
  and wiring multi-GPU / multi-node patterns such as PD disaggregation and wide expert parallelism.
- Its core unit is the **deployment**: a Python class that Ray runs as N **replicas** (Ray actors).
  A **controller** actor manages them; a **proxy** (now often HAProxy, written in C) takes HTTP
  traffic; a **router** picks a replica.
- Its routing is the interesting part for us: default **power-of-two-choices**, a
  **prefix-cache-affinity** router, and a **KV-aware** router that reads real KV-block events from
  the engines (built on NVIDIA Dynamo's router code).
- Its big historical weakness was **Python overhead in the streaming path**: in 2025 users saw 2-3x
  higher latency than plain vLLM. Fixes in 2026 (HAProxy, direct streaming, a new vLLM executor)
  close the gap, by Anyscale's own numbers.
- **Lesson for ULIE:** ULIE is the engine, Ray Serve is the fleet manager. ULIE should not copy
  Ray, but it should be **easy to put behind** something like Ray: good health checks, load
  metrics, KV events, a clean KV export/import hook, and a stable OpenAI-compatible API.

**Everyday analogy:** a restaurant chain. vLLM (or ULIE) is the **kitchen** that cooks. Ray Serve
is the **head office plus host stand**: it opens or closes kitchens as crowds change
(autoscaling), seats each guest at the least busy kitchen or the one that already has their
favourite dish prepped (prefix-aware routing), and can split one meal so one kitchen does the
starters (prefill) and another the mains (decode). It never touches a frying pan.

---

## 2. Facts table
| Item | Value | Source |
|---|---|---|
| Maker | Ray project, started at UC Berkeley RISELab; led commercially by Anyscale | [GitHub repo](https://github.com/ray-project/ray) (checked 2026-11-25) |
| Licence | Apache-2.0 | [GitHub API](https://api.github.com/repos/ray-project/ray) (checked 2026-11-25) |
| Languages | Python API and most of Serve; Ray core in C++ (raylet, GCS, object store); HAProxy ingress is C | [repo](https://github.com/ray-project/ray), [GKE blog](https://anyscale.com/blog/high-performance-distributed-inference-ray-serve-llm-vllm-google-kubernetes-gke) (checked 2026-11-25) |
| Latest version | **Ray 2.60.1**, released 23 Nov 2026 (2.60.0 on 4 Nov 2026) | [PyPI](https://pypi.org/pypi/ray/json), [releases](https://github.com/ray-project/ray/releases) (checked 2026-11-25) |
| Python | >= 3.10 | [PyPI](https://pypi.org/pypi/ray/json) (checked 2026-11-25) |
| Install | `pip install "ray[serve]"`; LLM layer `pip install "ray[llm]"` | [quickstart](https://docs.ray.io/en/latest/serve/llm/quick-start.html) (checked 2026-11-25) |
| Serve LLM first shipped | Ray 2.43 release notes (early 2025); Anyscale announced it with Ray 2.44 (2 Apr 2025). Import paths changed between the two | [2.43 notes](https://newreleases.io/project/github/ray-project/ray/release/ray-2.43.0), [Anyscale blog](https://anyscale.com/blog/llm-apis-ray-data-serve) (checked 2026-11-25) |
| API stability | `LLMConfig`, `build_openai_app` still marked `@PublicAPI(stability="alpha")` | [ray.serve.llm source](https://docs.ray.io/en/latest/_modules/ray/serve/llm.html) (checked 2026-11-25) |
| GitHub activity | ~44.4k stars, ~8.3k forks, ~3.9k open issues, last push 25 Nov 2026 (whole Ray monorepo, not Serve alone) | [GitHub API](https://api.github.com/repos/ray-project/ray) (checked 2026-11-25) |
| Release cadence | Minor release roughly every 2-3 weeks plus patch releases | [releases](https://github.com/ray-project/ray/releases) (checked 2026-11-25) |
| Main use case | Production multi-replica, multi-model, multi-node serving on a Ray cluster, often on Kubernetes via KubeRay | [Serve LLM docs](https://docs.ray.io/en/latest/serve/llm/index.html) (checked 2026-11-25) |

---

## 3. Architecture

### 3.1 Layers
Ray Serve is a stack of three layers. Only the top one is LLM-specific.

```
            Client (openai SDK / curl)
                       |
                       v   HTTP :8000
 +-------------------------------------------------------------+
 | INGRESS        HAProxy (C)  or  Uvicorn HTTP proxy actor    |  Ray Serve
 |                one per head node or one per node            |
 +-------------------------------------------------------------+
                       |
 +-------------------------------------------------------------+
 | LLM LAYER      OpenAiIngress (FastAPI deployment)           |  Ray Serve LLM
 |  (ray.serve.llm)   or LLMRouter (direct streaming mode)     |
 |                Request router: Pow2 / PrefixCacheAffinity / |
 |                KVAware / RoundRobin + Multiplex mixin       |
 |                      |  DeploymentHandle (async RPC)        |
 |                      v                                      |
 |                LLMServer replicas (1 Ray actor each,        |
 |                {CPU:1}) -- owns one engine via LLMEngine    |
 |                protocol (vLLM default, SGLang experimental) |
 +-------------------------------------------------------------+
                       |  placement group: world_size x {GPU:1}
 +-------------------------------------------------------------+
 | ENGINE         vLLM AsyncLLM + EngineCore (scheduler, paged |  vLLM / SGLang
 |                KV, CUDA graphs) -> GPU worker actors        |  (not Ray)
 +-------------------------------------------------------------+
 | RAY CORE       Controller actor (autoscaler, health,        |  Ray core
 |                deployment state, checkpoints to GCS),       |  (C++)
 |                raylet per node, object store, GCS on head   |
 +-------------------------------------------------------------+
```
Sources: [Serve architecture](https://docs.ray.io/en/latest/serve/architecture.html),
[Serve LLM architecture overview](https://docs.ray.io/en/latest/serve/llm/architecture/overview.html),
[direct streaming](https://docs.ray.io/en/latest/serve/llm/user-guides/direct-streaming.html)
(all checked 2026-11-25).

### 3.2 Main components
| Component | What it does |
|---|---|
| **Controller** | One global actor. Creates, updates, deletes replicas and proxies. Runs the autoscaler. Checkpoints config to the GCS so it survives a restart |
| **Proxy** | HTTP (Uvicorn) or gRPC actor; since Ray 2.55-2.56 HAProxy is available and is default in production images. Parses requests, maps a route to a deployment |
| **Deployment / replica** | A deployment is a class plus config; each replica is a Ray actor running it. `async def` handlers serve many requests at once |
| **DeploymentHandle + router** | The handle wraps a router on the same node. The router picks a replica and enforces `max_ongoing_requests` |
| **`OpenAiIngress`** | FastAPI deployment with `/v1/chat/completions`, `/v1/completions`, `/v1/embeddings`, `/v1/models`. Maps the `model` field to an `LLMServer` deployment |
| **`LLMServer`** | Deployment that owns one engine. Async constructor calls `start()` (600 s timeout); exposes `chat`, `completions`, `embeddings`, health |
| **`LLMEngine` protocol** | `start`, `check_health`, `chat`, `completions`, `embeddings`, `shutdown`. vLLM and SGLang implement it |
| **`LLMConfig`** | `model_loading_config`, `engine_kwargs`, `deployment_config`, `accelerator_type`, `placement_group_config`, `lora_config`, `runtime_env` |
| **Builders** | `build_openai_app`, `build_pd_openai_app`, `build_dp_openai_app` / `build_dp_deployment` turn configs into a deployment graph |

Sources: [Serve architecture](https://docs.ray.io/en/latest/serve/architecture.html),
[core components](https://docs.ray.io/en/latest/serve/llm/architecture/core.html) (checked 2026-11-25).

### 3.3 Request lifecycle, step by step (classic path)
1. The client sends `POST /v1/chat/completions` with `"model": "qwen-0.5b"` and `stream: true`.
2. The proxy (HAProxy or Uvicorn actor) receives it and maps the route prefix to the app's
   ingress deployment.
3. The proxy's router picks an `OpenAiIngress` replica (power of two choices) and forwards.
4. `OpenAiIngress` parses the OpenAI body, looks up the `LLMServer` deployment for that model id
   (and the LoRA adapter, if the id is `base:adapter`).
5. Through a `DeploymentHandle`, the request router chooses an `LLMServer` replica: default
   power-of-two-choices on ongoing-request counts, preferring the same node; or a configured
   prefix-aware / KV-aware router.
6. If every replica already has `max_ongoing_requests` in flight, the request waits in the
   handle's queue. Queue length is reported to the controller, which may add replicas.
7. The `LLMServer` replica passes the request to its vLLM engine client (`AsyncLLM`). vLLM's own
   scheduler does continuous batching, paged KV, prefix caching. GPU worker actors run the model.
8. Tokens stream back: engine -> `LLMServer` -> `OpenAiIngress` -> proxy -> client as SSE.
   Chunks are batched (`stream_batching_interval_ms`) to cut per-chunk Python overhead.
9. On disconnect, the cancellation propagates through the handles to the engine (abort).

**Direct streaming path (experimental, Ray 2.56+):** the response skips step 8's middle hop.
HAProxy asks a small `LLMRouter` deployment "which replica?", then connects straight to the
chosen `LLMServer`, which is itself the HTTP ingress. Path: client -> HAProxy -> LLMServer ->
engine. Enabled with `RAY_SERVE_ENABLE_HA_PROXY=1` and `RAY_SERVE_LLM_ENABLE_DIRECT_STREAMING=1`;
single model per app only ([direct streaming](https://docs.ray.io/en/latest/serve/llm/user-guides/direct-streaming.html), checked 2026-11-25).

---

## 4. Key techniques and how Ray implements them
Paths are in [ray-project/ray](https://github.com/ray-project/ray) `master` (listed 2026-11-25).
Ray Serve core lives in `python/ray/serve/`; the LLM layer in `python/ray/llm/_internal/serve/`
with public re-exports in `python/ray/serve/llm/`.

| Technique | How Ray does it | Where in the source |
|---|---|---|
| Deployments and replicas | Class decorated with `@serve.deployment`; each replica is an actor; state machine for start, health, rolling update (`max_surge_percent` in 2.60) | `python/ray/serve/_private/deployment_state.py`, `replica.py`, `controller.py` |
| Autoscaling | Replicas and handles push "ongoing requests" (queued + running) every `metrics_interval_s`; controller averages over `look_back_period_s`; compares to `target_ongoing_requests`; applies `upscale_delay_s` / `downscale_delay_s`; clamps to min/max. Custom policies (beta in 2.60) get an `AutoscalingContext` | `python/ray/serve/_private/autoscaling_state.py`, `autoscaling_metrics_*.py` |
| Load-balanced routing | Power of two choices: sample 2 replicas, pick the one with fewer ongoing requests, never exceed `max_ongoing_requests` | `python/ray/serve/_private/request_router/pow_2_router.py`, `request_router.py` |
| Custom routers | Subclass `RequestRouter`: `choose_replicas()`, `on_request_routed()`, `on_replica_actor_died()`; mixins `LocalityMixin`, `MultiplexMixin`, `FIFOMixin` | same dir; public in `python/ray/serve/llm/request_router.py` |
| Model multiplexing | `@serve.multiplexed(max_num_models_per_replica=N)` on an async loader; per-replica LRU; header `serve_multiplexed_model_id`; router prefers replicas with the model loaded, waits ~1-2 s (`RAY_SERVE_MULTIPLEXED_MODEL_ID_MATCHING_TIMEOUT_S`) then falls back | `python/ray/serve/multiplex.py`, `_private/multiplex_ingress_router.py` |
| Dynamic request batching | `@serve.batch(max_batch_size, batch_wait_timeout_s)` groups calls into one list (for non-LLM models; LLM batching is done inside vLLM) | `python/ray/serve/batching.py` |
| Multi-LoRA | `lora_config` with `dynamic_lora_loading_path` (S3/GCS) and `max_num_adapters_per_replica` (= vLLM `max_loras`); request `model: "base:adapter"`; router prefers replicas with the adapter; LRU per replica | LLM layer `core/` + multiplex machinery |
| Prefix-cache-affinity routing | `PrefixCacheAffinityRouter`: if load is balanced (gap < `imbalanced_threshold`), look up a **character-level prefix tree** (a detached Ray actor) of text each replica has seen; match >= 10% -> best match, else least-used cache; imbalanced -> Pow2 | `python/ray/llm/_internal/serve/routing_policies/prefix_aware/` |
| KV-aware routing (alpha) | `KVAwareRouter`: replicas publish vLLM KV events (block stored/evicted) on ports from 5557; router keeps a global block index, scores each replica by uncached prefill tokens + active prefill + weighted decode load; picks lowest. **Needs `ai-dynamo>=1.4.0`**, i.e. it reuses NVIDIA Dynamo's router | `python/ray/llm/_internal/serve/routing_policies/kv_aware/` |
| PD disaggregation | `build_pd_openai_app({prefill_config, decode_config})` makes two `LLMServer` deployments plus a `PDProxyServer`. Proxy sends the request to prefill with `max_tokens=1`, gets KV transfer metadata, then sends the original request plus metadata to decode. KV moves via vLLM's KV connector API: `NixlConnector` (NIXL over UCX/libfabric/EFA) or `LMCacheConnectorV1` (incl. Mooncake). Each side autoscales on its own | `python/ray/llm/_internal/serve/serving_patterns/prefill_decode/builder.py`, `pd_server.py` |
| Data-parallel attention / wide-EP | `build_dp_openai_app`: `DPServer` replicas register with a `DPRankAssigner` actor that hands out DP ranks and one master IP/port; vLLM forms the DP group. Group is gang-scheduled: one replica dies -> whole group restarts | `python/ray/llm/_internal/serve/serving_patterns/data_parallel/` |
| TP / PP placement | `LLMServer` actor takes `{CPU:1}`; a placement group of `TP x PP` bundles `{GPU:1}` (PACK strategy); vLLM's Ray executor starts GPU worker actors in it | `python/ray/llm/_internal/serve/engines/vllm/`, `core/server/llm_server.py` |
| Fractional GPU | `placement_group_config={"bundles":[{"GPU":0.49}]}` + low `gpu_memory_utilization` puts 2 replicas on one GPU; "not extensively tested in production" | [fractional GPU guide](https://docs.ray.io/en/latest/serve/llm/user-guides/fractional-gpu.html) |
| Streaming overhead control | Chunk batching at the `LLMServer` (`stream_batching_interval_ms`, PR #52766); HAProxy C ingress with Nagle off; direct streaming | `python/ray/serve/_private/haproxy.py`, `proxy.py` |
| Fault tolerance | App exception -> 500, replica stays; dead replica -> controller replaces it; controller dies -> Ray restarts it, traffic continues, autoscaling pauses; cluster loss needs KubeRay | `controller.py`, `deployment_state.py` |

Sources: [autoscaling guide](https://docs.ray.io/en/latest/serve/advanced-guides/advanced-autoscaling.html),
[multiplexing](https://docs.ray.io/en/latest/serve/model-multiplexing.html),
[routing policies](https://docs.ray.io/en/latest/serve/llm/architecture/routing-policies.html),
[prefix-aware routing](https://docs.ray.io/en/latest/serve/llm/user-guides/prefix-aware-routing.html),
[KV-aware routing](https://docs.ray.io/en/latest/serve/llm/user-guides/kv-aware-routing.html),
[PD guide](https://docs.ray.io/en/latest/serve/llm/user-guides/prefill-decode.html),
[DP attention](https://docs.ray.io/en/latest/serve/llm/user-guides/data-parallel-attention.html),
[multi-LoRA](https://docs.ray.io/en/latest/serve/llm/user-guides/multi-lora.html),
[Anyscale wide-EP/PD blog](https://www.anyscale.com/blog/ray-serve-llm-anyscale-apis-wide-ep-disaggregated-serving-vllm),
[Ray forum thread](https://discuss.ray.io/t/ray-serve-llm-apis-has-2-3x-higher-latency/22356)
(all checked 2026-11-25). Exact file names inside `kv_aware/`, `data_parallel/` and `engines/vllm/`
were not listed (GitHub API rate limit); directory pointers are verified, file names there are not.

### Autoscaling defaults worth memorising
| Key | Default | Meaning |
|---|---|---|
| `target_ongoing_requests` | 2.0 | Desired in-flight requests per replica |
| `max_ongoing_requests` | 5 | Hard cap per replica (raise it a lot for LLMs: vLLM batches dozens) |
| `min_replicas` / `max_replicas` | 1 / 1 | 0 allows scale-to-zero (cold start cost) |
| `upscale_delay_s` / `downscale_delay_s` | 30 / 600 | Hysteresis against flapping |
| `metrics_interval_s` / `look_back_period_s` | 10 / 30 | Push rate and averaging window |
| `upscaling_factor` / `downscaling_factor` | 1.0 / 1.0 | Damp or boost each decision |

From the [autoscaling guide](https://docs.ray.io/en/latest/serve/advanced-guides/advanced-autoscaling.html)
(checked 2026-11-25). Docs advise at least 2 ingress replicas per `LLMServer` replica because the
ingress event loop can be the bottleneck ([overview](https://docs.ray.io/en/latest/serve/llm/architecture/overview.html), checked 2026-11-25).

---

## 5. Support matrix
Ray Serve's support = Ray's scheduler support **intersected with** what the wrapped engine supports.

| Area | Support | Notes / source (checked 2026-11-25) |
|---|---|---|
| NVIDIA GPU | Thoroughly tested | [Ray accelerators](https://docs.ray.io/en/latest/ray-core/scheduling/accelerators.html) |
| Google TPU | Thoroughly tested; Serve LLM has a TPU guide | same; [TPU guide](https://docs.ray.io/en/latest/serve/llm/user-guides/tpu.html) |
| AMD GPU | Experimental in Ray core; Anyscale ran PD on MI325X with vLLM 0.18 ROCm | [accelerators](https://docs.ray.io/en/latest/ray-core/scheduling/accelerators.html), [MI325X blog](https://www.anyscale.com/blog/ray-vllm-prefill-decode-disaggregation-amd-mi325x-67-percent-savings) |
| Intel GPU, Gaudi (HPU), Neuron, Ascend, others | Experimental, community-backed resource types | [accelerators](https://docs.ray.io/en/latest/ray-core/scheduling/accelerators.html) |
| CPU | Ray Serve core runs fine on CPU. Serve LLM on CPU depends on vLLM's CPU backend; not documented as a Serve LLM path | **unverified** for Serve LLM |
| OS | Linux is the production target; Windows/macOS work for Ray core development | Windows status **unverified** this check |
| Model architectures | Whatever the engine supports (vLLM: ~200+ archs; embeddings, VLMs, reasoning, reward models via vLLM plugins) | [vLLM compatibility](https://docs.ray.io/en/latest/serve/llm/user-guides/vllm-compatibility.html), [custom vLLM models](https://docs.ray.io/en/latest/serve/llm/user-guides/custom-vllm.html) |
| Weight formats | HF safetensors from HF Hub, S3 or GCS (`model_source`); others as vLLM allows | [configuration](https://docs.ray.io/en/latest/serve/llm/user-guides/configuration.html) |
| Quantization | Passed through `engine_kwargs` to vLLM (FP8, AWQ, GPTQ ...); Ray adds nothing | vLLM docs |
| Tensor / pipeline parallel | Yes, incl. across nodes via placement groups | [cross-node parallelism](https://docs.ray.io/en/latest/serve/llm/user-guides/cross-node-parallelism.html) |
| Data-parallel attention + expert parallel | Yes (vLLM); for sparse MoE, not dense models | [DP attention](https://docs.ray.io/en/latest/serve/llm/user-guides/data-parallel-attention.html) |
| PD disaggregation | Yes with vLLM v1 + NIXL or LMCache; **not with SGLang** yet | [PD guide](https://docs.ray.io/en/latest/serve/llm/user-guides/prefill-decode.html), [SGLang guide](https://docs.ray.io/en/latest/serve/llm/user-guides/sglang.html) |
| KV offload | vLLM CPU offload, LMCache, tiered storage | [KV offloading](https://docs.ray.io/en/latest/serve/llm/user-guides/kv-cache-offloading.html) |
| Engines | vLLM (default, mature); SGLang via `SGLangServer` ("early development": no multi-replica-per-deployment, no PD, no wide-EP) | [SGLang guide](https://docs.ray.io/en/latest/serve/llm/user-guides/sglang.html) |

---

## 6. API and deployment surface
| Surface | Details |
|---|---|
| Client API | OpenAI-compatible: `/v1/chat/completions`, `/v1/completions`, `/v1/embeddings`, `/v1/models`; SSE streaming. LoRA via `model: "base:adapter"` |
| Python API | `LLMConfig`, `build_openai_app`, `build_pd_openai_app`, `build_dp_openai_app`, `LLMServer`, `OpenAiIngress`, `make_fastapi_ingress`, `serve.run(app)` |
| Generic Serve API | `@serve.deployment`, `.bind()`, `DeploymentHandle`, `@serve.batch`, `@serve.multiplexed`, gRPC proxy (reflection on by default in 2.60) |
| Config file | YAML with `applications:` -> `import_path: ray.serve.llm:build_openai_app` + `args:` |
| CLI | `serve run config.yaml` (dev), `serve deploy config.yaml` (to a running cluster), `serve status`, `serve shutdown`, `serve build` |
| Kubernetes | **KubeRay** operator with a `RayService` CRD: zero-downtime upgrades, head/worker recovery |
| Images | `rayproject/ray-llm` images with vLLM and NIXL preinstalled |
| Observability | Prometheus metrics from Ray plus vLLM engine metrics; Grafana dashboards bundled; Ray dashboard on :8265 |
| Managed | Anyscale platform (commercial); AWS and GCP publish Ray LLM containers and GKE guides |

Sources: [quickstart](https://docs.ray.io/en/latest/serve/llm/quick-start.html),
[Serve LLM index](https://docs.ray.io/en/latest/serve/llm/index.html),
[observability](https://docs.ray.io/en/latest/serve/llm/user-guides/observability.html),
[Ray 2.60.0 notes](https://github.com/ray-project/ray/releases) (all checked 2026-11-25).

Minimal Python app:
```python
from ray import serve
from ray.serve.llm import LLMConfig, build_openai_app

cfg = LLMConfig(
    model_loading_config={"model_id": "qwen", "model_source": "Qwen/Qwen2.5-0.5B-Instruct"},
    deployment_config={"autoscaling_config": {"min_replicas": 1, "max_replicas": 2}},
    engine_kwargs={"dtype": "half", "max_model_len": 4096},
)
serve.run(build_openai_app({"llm_configs": [cfg]}), blocking=True)
```

---

## 7. Performance
Ray Serve LLM's speed is vLLM's speed **minus orchestration overhead, plus routing gains**.
So the honest numbers are about overhead and about fleet-level gains.

| Claim | Conditions | Type | Source (checked 2026-11-25) |
|---|---|---|---|
| Ray 2.44 + vLLM had **2.5-3.7x higher mean TTFT** than plain vLLM (e.g. 71 vs 19 ms at concurrency 1; 199 vs 63 ms at 32) | H100, Llama-3.1-8B, TP1, 128 in / 128 out, `benchmark_serving.py`, one replica, Apr 2025 | Community report; Ray team confirmed streaming overhead and shipped chunk batching | [Ray forum](https://discuss.ray.io/t/ray-serve-llm-apis-has-2-3x-higher-latency/22356) |
| After fixes, overhead "fully removed up to concurrency 128, roughly halved at 256" | Ray team's own runs, May 2025, PR #52766 | Vendor claim | same thread |
| **Ray 2.56 matches vllm-router**: mean TTFT 355 vs 389 ms (prefill-heavy), 165 vs 190 ms (decode-heavy) at concurrency 256; **4.4x / 24.8x** throughput over the pre-fix Ray baseline | 8x H100, Qwen3-0.6B, 8 replicas; ISL 8000/OSL 50 and ISL 50/OSL 500; vLLM 0.22, Ray 2.56 nightly; HAProxy + direct streaming + RayExecutorV2 | Vendor claim (Anyscale, June 2026) | [Anyscale GKE blog](https://anyscale.com/blog/high-performance-distributed-inference-ray-serve-llm-vllm-google-kubernetes-gke) |
| 4P4D wide-EP: mean TPOT 13.6 vs 14.8 ms for vllm-router at concurrency 256 | Phi-tiny-MoE, same 8x H100 box | Vendor claim | same |
| **2.4k tokens/s per H200** for wide-EP + PD DeepSeek-style serving | Nebius, InfiniBand, Anyscale Runtime; model, ISL/OSL, concurrency **not stated** | Vendor claim, conditions incomplete | [Anyscale wide-EP blog](https://www.anyscale.com/blog/ray-serve-llm-anyscale-apis-wide-ep-disaggregated-serving-vllm) |
| PD serves **1.3-2.3x more QPS** than aggregated at same GPUs and SLA; up to 2.7x goodput; up to 67% cost cut. **But** at TTFT < 300 ms SLA PD served nothing while aggregated did 7+ QPS; TCP instead of RDMA caused up to 19x slowdown | AMD MI325X, Qwen3-235B and DeepSeek-V3, vLLM 0.18, ROCm 7.0; best P:D ratio changed per workload (2P:1D to 1P:3D) | Vendor claim (June 2026) | [MI325X blog](https://www.anyscale.com/blog/ray-vllm-prefill-decode-disaggregation-amd-mi325x-67-percent-savings) |
| Replica start-up **~3.88x faster** with model-loading and torch.compile caching | Qwen3-235B-A22B; hardware not stated | Vendor claim | [Serve LLM benchmarks](https://docs.ray.io/en/latest/serve/llm/benchmarks.html) |

**Known weaknesses**
- **Python on the token path.** Every hop (proxy, ingress, LLMServer) was a Python event loop
  until HAProxy and direct streaming. Direct streaming is still **experimental** and single-model.
- **Extra hop latency at low concurrency** is unavoidable when there is a separate ingress.
- **Heavy stack:** Ray core, GCS, dashboard, object store, actors, placement groups. A lot to run
  for one GPU. Cold start includes Ray, vLLM, weight download and CUDA graph capture.
- **Alpha APIs:** `LLMConfig` and builders are still alpha; KV-aware router alpha; names have
  changed between versions (`build_dp_deployment` vs `build_dp_openai_app` in Anyscale's own post).
- **PD is not a free win:** it hurts tight TTFT SLAs and needs RDMA-class networking (the vendor's
  own data above).
- **Gang-scheduled DP groups:** one dead replica takes down the whole group until restarted.

---

## 8. Strengths, weaknesses, when to choose it

| Strengths | Weaknesses |
|---|---|
| Best-in-class *fleet* features: autoscaling, multi-model, multi-LoRA, routing, rolling updates | Not an engine: no kernels, no KV cache of its own |
| Engine-agnostic protocol (`LLMEngine`); vLLM and SGLang plug in | Python-heavy control and (until recently) data path |
| One framework for offline batch (Ray Data LLM) and online serving | Large operational footprint; Ray cluster to learn and run |
| Composable patterns: PD + DP + prefix routing in one app | Many features alpha/experimental; fast-moving names |
| Pluggable routers and autoscaling policies in plain Python | Best results need RDMA, NIXL, big GPUs: not the owner's hardware |
| Runs on Kubernetes via KubeRay; strong cloud backing (Anyscale, GKE, AWS) | Fractional GPU and SGLang path lightly tested |

**When to choose it vs the others**
| Situation | Pick |
|---|---|
| One model, one GPU, lowest latency | Plain vLLM / SGLang / llama.cpp server; Ray adds hops |
| Laptop / CPU / edge | llama.cpp, Ollama, LM Studio; Ray is overkill |
| Many models or many LoRAs, autoscaling, Python-centric team, already on Ray | **Ray Serve LLM** |
| Multi-node PD + wide-EP for huge MoE, Kubernetes-native, Rust/C++ routing | NVIDIA Dynamo, llm-d, vllm-router, or Ray Serve LLM (all now overlap; Ray reuses Dynamo's KV router) |
| Generic multi-framework model server (vision + tabular + LLM) | Ray Serve, KServe, or Triton Inference Server |
| Maximum single-node NVIDIA throughput | TensorRT-LLM (optionally behind Triton or Dynamo) |

---

## 9. What ULIE should take
ULIE is an **engine** (C++ one binary, D9). Ray Serve is an **orchestrator**. So the main
question is: what makes ULIE a good citizen under an orchestrator like Ray, KServe or Dynamo,
and which orchestrator ideas are worth having *inside* one ULIE process?

### Reuse (as is)
| What | How | ULIE link |
|---|---|---|
| Ray Serve itself, as the multi-replica layer **outside** ULIE | Later, a ~100-line `LLMEngine`-style Python adapter (or a plain Serve deployment) that starts the `ulie` binary and proxies its OpenAI API. Gives autoscaling and routing for free | recommended-stack "TLS, quotas, multi-replica routing: reuse"; D9 (Python never needed at run time: adapter lives in `tools/`/examples, not the core); D19 |
| KubeRay `RayService` as one of the K8s examples | Only if the owner wants a Ray demo; the D19 plain K8s manifest stays first | D19 |
| Its benchmark workloads | Reuse the prefill-heavy (8000/50), decode-heavy (50/500) and agentic multi-turn shapes in ULIE's benchmark suite | D20 |

### Copy the idea
| Idea | What it means for ULIE | ULIE link |
|---|---|---|
| **Engine protocol** with `start / check_health / chat / completions / shutdown` | Same shape as ULIE's versioned engine request API (submit, stream, cancel, stats). Keep `check_health` separate from readiness | recommended-stack "Engine request API"; architecture 6.3 |
| **Load signal for autoscalers** = ongoing requests (queued + running) | Export `ulie_requests_running`, `ulie_requests_waiting`, KV usage %, and queued tokens on `/metrics`, so any external autoscaler can act | D21 (logs/metrics in v1) |
| **Bounded in-flight cap** (`max_ongoing_requests`) and queue | Matches ULIE's admission control (bounded queue, 503 + Retry-After) | recommended-stack "Admission and backpressure" |
| **Hysteresis** (30 s up, 600 s down) | Same trick for any ULIE-internal adaptive knob (e.g. batch size or CPU threads): change only when the signal persists | scheduler policy |
| **KV events** (block stored / evicted, with hashes) | Emit block-hash events from ULIE's prefix cache on an optional socket. Then Ray's `KVAwareRouter`, Dynamo or llm-d can route by real cache content | KV cache manager; extensibility goal |
| **Prefix-affinity routing with a load guard** | Inside one ULIE process this is just prefix caching; but the "only follow cache affinity when load is balanced" rule is a good policy idea for a future multi-worker ULIE | D17 (v1.0 worker split) |
| **PD via a KV connector with `kv_producer` / `kv_consumer` roles** and "prefill with `max_tokens=1`, hand KV metadata to decode" | Shape ULIE's v1 "KV export/import hook" so it could later speak NIXL or LMCache. Do not build PD in v1 | recommended-stack "Disaggregated prefill/decode: hook only" |
| **Multi-LoRA addressing `base:adapter`** in the `model` field + per-replica LRU | Use the same naming if ULIE adds LoRA, so Ray/vLLM clients work unchanged | D16 |
| **Chunk batching on the SSE path** | Coalesce tokens produced in the same step into one SSE write under load; measure with the 1/10/50/100-stream tests | recommended-stack "HTTP server" row |
| **Deployment-initialization caching** (compile caches, streamed weight load) | Cache anything expensive at start-up (kernel autotune results, CUDA graphs plans) to cut cold start | NFR start-up time |

### Do differently
| Ray's choice | ULIE's choice | Why |
|---|---|---|
| Python ingress, Python router, Python actors on the token path | C++ server and engine in one binary; SSE written by the engine process | D9; Ray spent a year (2025-26) removing Python hops from streaming |
| Separate ingress process/actor in front of each engine | v0.x one process; v1.0 front + worker only with message passing and a measured overhead budget | D17; Ray docs needed a 2:1 ingress ratio and then direct streaming to avoid the hop |
| Depends on a cluster runtime (GCS, raylet, object store) | No cluster runtime; external orchestrators are optional | D9, D19 |
| Text-level (character) prefix tree in the router | Token-block hashes inside the engine | Exact, cheaper, and the KV-aware router shows the industry moving that way |
| Alpha APIs and renamed builders | Versioned config (`version:` key) and stable flags from day one | D18 |

---

## 10. Hands-on study plan
Kaggle notebooks give 2x T4 (16 GB each, sm75). The owner's laptop (6 cores, 14 GB RAM) runs
exercises 1-2. vLLM supports T4 but must use `dtype=half` (no bf16) and has no FlashAttention-2
there. Kaggle's preinstalled CUDA/driver may not match the latest vLLM wheel; if install fails,
pin an older vLLM (**compatibility unverified** on 2026-11-25). Each exercise: write down what you
expected, then what you saw.

### Exercise 1 (CPU, 30 min): deployments, handles, replicas
```bash
python -m venv ~/venvs/ray && source ~/venvs/ray/bin/activate
pip install "ray[serve]==2.60.1" requests
cat > ex1.py <<'EOF'
import os, time
from ray import serve
from starlette.requests import Request

@serve.deployment(num_replicas=3, ray_actor_options={"num_cpus": 0.5})
class Echo:
    async def __call__(self, req: Request):
        time.sleep(0.2)  # fake model work
        return {"pid": os.getpid(), "msg": (await req.json())["msg"]}

app = Echo.bind()
EOF
serve run ex1:app &
sleep 20
for i in $(seq 10); do curl -s -XPOST localhost:8000/ -d '{"msg":"hi"}'; echo; done
serve status
```
Goal: see 3 different PIDs (power-of-two-choices spreading load). Open the dashboard on :8265.

### Exercise 2 (CPU, 45 min): autoscaling and multiplexing
```bash
cat > ex2.py <<'EOF'
import asyncio
from ray import serve

@serve.deployment(
    max_ongoing_requests=4,
    autoscaling_config={"min_replicas": 1, "max_replicas": 4,
                        "target_ongoing_requests": 2, "upscale_delay_s": 5,
                        "downscale_delay_s": 30})
class Multi:
    @serve.multiplexed(max_num_models_per_replica=2)
    async def get_model(self, model_id: str):
        await asyncio.sleep(1.0)          # pretend to load weights
        return f"model-{model_id}"
    async def __call__(self, req):
        mid = serve.get_multiplexed_model_id()
        m = await self.get_model(mid)
        await asyncio.sleep(0.5)
        return m

app = Multi.bind()
EOF
serve run ex2:app &
sleep 20
python - <<'EOF'
import concurrent.futures as cf, requests, random, time
def hit(_):
    mid = random.choice("abc")
    t=time.time(); r=requests.get("http://localhost:8000/", headers={"serve_multiplexed_model_id": mid})
    return mid, round(time.time()-t,2)
with cf.ThreadPoolExecutor(32) as ex:
    for out in ex.map(hit, range(400)): pass
print("done")
EOF
serve status   # watch replicas grow from 1 toward 4, then shrink after 30 s idle
```
Goal: watch replica count change; see first-request "load" cost (1 s) and LRU eviction when 3
models compete for 2 slots.

### Exercise 3 (Kaggle 1x T4, 45 min): Serve LLM vs plain vLLM overhead
```bash
pip install "ray[llm]==2.60.1"   # pulls a matching vLLM
cat > ex3.py <<'EOF'
from ray import serve
from ray.serve.llm import LLMConfig, build_openai_app
cfg = LLMConfig(
    model_loading_config={"model_id": "qwen", "model_source": "Qwen/Qwen3-0.6B"},
    deployment_config={"autoscaling_config": {"min_replicas": 1, "max_replicas": 1},
                       "max_ongoing_requests": 64},
    engine_kwargs={"dtype": "half", "max_model_len": 4096, "gpu_memory_utilization": 0.85},
)
app = build_openai_app({"llm_configs": [cfg]})
EOF
serve run ex3:app &
# after it is ready:
vllm bench serve --backend openai-chat --base-url http://localhost:8000 \
  --endpoint /v1/chat/completions --model qwen --tokenizer Qwen/Qwen3-0.6B \
  --dataset-name random --random-input-len 128 --random-output-len 128 \
  --num-prompts 200 --max-concurrency 16
serve shutdown -y
# baseline: same model on plain vLLM
vllm serve Qwen/Qwen3-0.6B --served-model-name qwen --dtype half --max-model-len 4096 &
vllm bench serve --backend openai-chat --base-url http://localhost:8000 \
  --endpoint /v1/chat/completions --model qwen --tokenizer Qwen/Qwen3-0.6B \
  --dataset-name random --random-input-len 128 --random-output-len 128 \
  --num-prompts 200 --max-concurrency 16
```
Goal: a table of TTFT / TPOT for concurrency 1, 4, 16, 32 for both. This is the 2025 forum
experiment, redone on a T4 with Ray 2.60. Write the result into ULIE's benchmark notes.

### Exercise 4 (Kaggle 2x T4, 60 min): prefix-aware routing across 2 replicas
Modify ex3: `min_replicas = max_replicas = 2`, add `"enable_prefix_caching": True` to
`engine_kwargs`, and add
```python
from ray.serve.llm.request_router import PrefixCacheAffinityRouter
cfg.deployment_config["request_router_config"] = {
    "request_router_class": PrefixCacheAffinityRouter,
    "request_router_kwargs": {"imbalanced_threshold": 4}}
```
Send 200 requests built from 10 long shared system prompts (2,000 tokens each) plus short
questions. Compare mean TTFT and vLLM's `vllm:prefix_cache_hits` metric (from `/metrics` on
:8080 or the dashboard) against the default Pow2 router. Expect higher hit rate and lower TTFT.

### Exercise 5 (paper + code reading, CPU, 60 min): PD proxy and KV-aware router
Read `python/ray/llm/_internal/serve/serving_patterns/prefill_decode/pd_server.py` and
`builder.py`, then the `routing_policies/kv_aware/` directory. Draw the PD request flow (prefill
`max_tokens=1` -> KV metadata -> decode). Then write a one-page sketch of the ULIE "KV export /
import hook" API that a `PDProxyServer` could call. Optional on 2x T4: try `build_pd_openai_app`
with `NixlConnector` over TCP (UCX) to see it run, not to measure (**works on T4 unverified**).

---

## 11. Quiz
1. What is the difference between Ray Serve, Ray Serve LLM and vLLM?
2. Which signal does the default Ray Serve autoscaler use, and why are there two different delays?
3. How does `PrefixCacheAffinityRouter` decide between cache affinity and load balance?
4. In Ray's PD disaggregation, what does the PD proxy send to the prefill replica, and why?
5. Why was Ray Serve LLM 2-3x slower than plain vLLM in 2025, and what fixed it?
6. Name two things ULIE should expose so an orchestrator like Ray could route and scale it well.

<details>
<summary>Answers</summary>

1. Ray Serve is a general model-serving library on Ray (deployments, replicas, routing,
   autoscaling). Ray Serve LLM adds LLM-specific pieces on top (OpenAI ingress, `LLMServer`,
   LoRA, PD, DP, cache-aware routers). vLLM is the inference engine inside each replica that
   actually runs the model, batches and manages the KV cache.
2. Ongoing requests per replica (queued + running), averaged over `look_back_period_s` and compared
   with `target_ongoing_requests`. Scale-up waits 30 s by default and scale-down 600 s, so short
   spikes do not cause flapping and replicas, which are slow to start, are not dropped too early.
3. If replica queue lengths differ by less than `imbalanced_threshold`, it looks up a text prefix
   tree: a match rate of at least 10% goes to the best match, else to the replica with the least
   cache use. If load is imbalanced, it falls back to power-of-two-choices.
4. It sends the request with `max_tokens=1`, so the prefill replica only computes the prompt's KV
   cache (and one token). It returns KV transfer metadata, and the proxy sends the original request
   plus that metadata to a decode replica, which pulls the KV over NIXL/LMCache.
5. Tokens streamed through several Python event loops (ingress deployment, LLMServer) and each chunk
   paid RPC cost, mostly visible with `stream=True` at high concurrency. Fixes: chunk batching
   (`stream_batching_interval_ms`), the C HAProxy ingress, direct streaming that skips the ingress
   on the response path, and the vLLM Ray executor V2.
6. Any two of: load metrics (running/waiting requests, KV usage, queued tokens) on `/metrics`;
   separate health and readiness endpoints; KV block events (stored/evicted hashes); a KV
   export/import hook with producer/consumer roles; LoRA addressing via the `model` field.
</details>

---

## 12. Sources
All checked 2026-11-25.

| # | Source | Type |
|---|---|---|
| 1 | [ray-project/ray repo](https://github.com/ray-project/ray), [GitHub API metadata](https://api.github.com/repos/ray-project/ray) | Source code |
| 2 | [Ray releases (2.60.1, 2.60.0 notes)](https://github.com/ray-project/ray/releases), [PyPI ray](https://pypi.org/pypi/ray/json) | Release notes |
| 3 | [Ray Serve architecture](https://docs.ray.io/en/latest/serve/architecture.html) | Official docs |
| 4 | [Advanced autoscaling](https://docs.ray.io/en/latest/serve/advanced-guides/advanced-autoscaling.html) | Official docs |
| 5 | [Model multiplexing](https://docs.ray.io/en/latest/serve/model-multiplexing.html) | Official docs |
| 6 | [Serve LLM index](https://docs.ray.io/en/latest/serve/llm/index.html), [quickstart](https://docs.ray.io/en/latest/serve/llm/quick-start.html), [user guides](https://docs.ray.io/en/latest/serve/llm/user-guides/index.html) | Official docs |
| 7 | [Serve LLM architecture overview](https://docs.ray.io/en/latest/serve/llm/architecture/overview.html), [core components](https://docs.ray.io/en/latest/serve/llm/architecture/core.html), [routing policies](https://docs.ray.io/en/latest/serve/llm/architecture/routing-policies.html) | Official docs |
| 8 | [PD disaggregation](https://docs.ray.io/en/latest/serve/llm/user-guides/prefill-decode.html), [DP attention](https://docs.ray.io/en/latest/serve/llm/user-guides/data-parallel-attention.html), [cross-node parallelism](https://docs.ray.io/en/latest/serve/llm/user-guides/cross-node-parallelism.html) | Official docs |
| 9 | [Prefix-aware routing](https://docs.ray.io/en/latest/serve/llm/user-guides/prefix-aware-routing.html), [KV-aware routing](https://docs.ray.io/en/latest/serve/llm/user-guides/kv-aware-routing.html), [direct streaming](https://docs.ray.io/en/latest/serve/llm/user-guides/direct-streaming.html) | Official docs |
| 10 | [Multi-LoRA](https://docs.ray.io/en/latest/serve/llm/user-guides/multi-lora.html), [fractional GPU](https://docs.ray.io/en/latest/serve/llm/user-guides/fractional-gpu.html), [SGLang integration](https://docs.ray.io/en/latest/serve/llm/user-guides/sglang.html), [TPU](https://docs.ray.io/en/latest/serve/llm/user-guides/tpu.html), [KV offloading](https://docs.ray.io/en/latest/serve/llm/user-guides/kv-cache-offloading.html) | Official docs |
| 11 | [Serve LLM benchmarks page](https://docs.ray.io/en/latest/serve/llm/benchmarks.html) | Official docs (vendor numbers) |
| 12 | [Ray accelerator support](https://docs.ray.io/en/latest/ray-core/scheduling/accelerators.html) | Official docs |
| 13 | [Ray 2.43 release notes](https://newreleases.io/project/github/ray-project/ray/release/ray-2.43.0), [Anyscale: LLM APIs in Ray Data and Serve (Apr 2025)](https://anyscale.com/blog/llm-apis-ray-data-serve), [ray.serve.llm source (stability alpha)](https://docs.ray.io/en/latest/_modules/ray/serve/llm.html) | Release notes / vendor blog / source |
| 14 | [Anyscale: Ray Serve LLM APIs for wide-EP and disaggregated serving (26 Nov 2025)](https://www.anyscale.com/blog/ray-serve-llm-anyscale-apis-wide-ep-disaggregated-serving-vllm) | Vendor blog |
| 15 | [Anyscale: high-performance distributed inference on GKE (18 Jun 2026)](https://anyscale.com/blog/high-performance-distributed-inference-ray-serve-llm-vllm-google-kubernetes-gke) | Vendor blog |
| 16 | [Anyscale: PD disaggregation on AMD MI325X (12 Jun 2026)](https://www.anyscale.com/blog/ray-vllm-prefill-decode-disaggregation-amd-mi325x-67-percent-savings) | Vendor blog |
| 17 | [Ray forum: "Ray Serve LLM APIs has 2~3x higher latency" (Apr-May 2025)](https://discuss.ray.io/t/ray-serve-llm-apis-has-2-3x-higher-latency/22356) | Community + maintainer replies |
| 18 | [vLLM Router release blog (Dec 2025)](https://vllm.ai/blog/2025-12-13-vllm-router-release), [vLLM wide-EP large-scale serving blog](https://vllm.ai/blog/2025-12-17-large-scale-serving) | Related project blogs |
| 19 | ULIE context: [recommended-stack](../../recommended-stack.md), [decisions](../../../decisions.md), [architecture](../../../design-history/architecture.md), [vLLM teardown](../../engines/vllm.md) | Internal |
