# Engine teardown: KServe (InferenceService and LLMInferenceService)

**Status:** researched 2026-11-26 (draft, awaiting owner review) · **Study:** InferenceService,
ServingRuntime, Hugging Face/vLLM runtime, Open Inference Protocol, LLMInferenceService and llm-d,
autoscaling (HPA, KEDA, Knative), scale to zero · **Kind of system:** Kubernetes *control plane*
for model serving, not an inference engine · **Relevant ULIE decisions:** D16, D17, D19, D21 and
the "Kubernetes: example later" and "multi-replica routing: reuse" rows of
[recommended-stack](../../recommended-stack.md).

All facts were checked 2026-11-26 unless marked otherwise. "Vendor claim" means Red Hat, IBM or
another company that sells KServe or llm-d published the number about its own stack.
"Unverified" means I read it in docs or code listings but did not run it.

---

## 1. Plain-English summary
- **KServe is a Kubernetes add-on.** You write a short YAML file that says "serve this model".
  KServe's controller (written in Go) turns it into pods, services, routes and autoscalers.
- **It does not compute tokens.** For LLMs the pods run **vLLM** (or another runtime). KServe
  decides *where*, *how many* and *how traffic reaches them*.
- It has **two front doors** for models:
  - **`InferenceService`** (API `v1beta1`): the classic one, for any model (sklearn, XGBoost,
    PyTorch, Hugging Face, LLMs). One pod type per model, plus optional transformer/explainer.
  - **`LLMInferenceService`** (API `v1alpha2`, earlier `v1alpha1`): newer, LLM-only. It builds on
    **llm-d**: a gateway, a smart **scheduler** (the "Endpoint Picker", EPP) that routes by
    prefix-cache content and load, multi-node pods, and prefill/decode split.
- **Autoscaling** comes from three sources: Kubernetes HPA, **KEDA** (event-driven, can go to
  zero), or **Knative** (request-driven, can go to zero). Scale to zero saves GPU money but the
  first request waits for a cold start (image pull + weight download + engine start).
- **Lesson for ULIE:** KServe is the *landlord*, ULIE would be a *tenant*. ULIE does not copy
  KServe. It should be **easy to host under KServe**: OpenAI API on one port, `/health` and
  `/ready` that mean the right things, Prometheus metrics that autoscalers can read, model
  loaded from a local path (`/mnt/models`), clean shutdown on SIGTERM, and later KV events for
  an llm-d-style scheduler.

**Everyday analogy:** a **shopping-mall management office**. Each shop (a vLLM or ULIE pod) does
its own business. The office writes the lease (the YAML), opens more shops when the crowd grows,
closes them at night (scale to zero), puts up signs so customers find the right shop (gateway
and routes) and, with llm-d, has a greeter who sends each customer to the shop that already
knows them (prefix-cache routing). The office never sells anything itself.

---

## 2. Facts table
| Item | Value | Source |
|---|---|---|
| Maker | Started 2019 as **KFServing** in Kubeflow by Google, IBM, Bloomberg, NVIDIA and Seldon; renamed KServe and became its own project (2021-22, sources differ) | [CNCF blog](https://www.cncf.io/blog/2025/11/11/kserve-becomes-a-cncf-incubating-project/), [cloudnativenow](https://cloudnativenow.com/features/open-source-kserve-ai-inference-platform-becomes-cncf-project/) (checked 2026-11-26) |
| Governance | **CNCF incubating** project: accepted Sep 2025, announced 11 Nov 2025 | [CNCF blog](https://www.cncf.io/blog/2025/11/11/kserve-becomes-a-cncf-incubating-project/), [CNCF presentations](https://presentations.cncf.io/projects/kserve/) (checked 2026-11-26) |
| Licence | Apache-2.0 | [repo](https://github.com/kserve/kserve) (checked 2026-11-26) |
| Languages | **Go** for controllers, webhooks, router, agent; **Python** for model servers (`kserve` SDK, `huggingfaceserver`, sklearn, xgboost...) | [repo tree](https://github.com/kserve/kserve) (checked 2026-11-26) |
| Latest version | **v0.21.0**, 25 Sep 2026 (v0.20.0 on 6 Aug 2026, v0.18 on 29 Apr 2026, v0.17 on 13 Mar 2026) | [releases](https://github.com/kserve/kserve/releases), [0.18 blog](https://kserve.github.io/website/blog/kserve-0.18-release), [0.17 blog](https://kserve.github.io/website/blog/kserve-0.17-release) (checked 2026-11-26) |
| Kubernetes needed | 1.32 or newer | [quickstart](https://kserve.github.io/website/docs/getting-started/quickstart-guide) (checked 2026-11-26) |
| Activity | ~6.3k stars, ~1.8k forks; a minor release every ~6-10 weeks with rc0/rc1 first; v0.18 had 130 PRs from 27 contributors | [repo](https://github.com/kserve/kserve), [0.18 blog](https://kserve.github.io/website/blog/kserve-0.18-release) (checked 2026-11-26) |
| Bundled engines | vLLM (v0.19.0 in KServe 0.18), llm-d (v0.6 in 0.18, v0.8 in 0.20) | [0.18 blog](https://kserve.github.io/website/blog/kserve-0.18-release), [v0.20.0 notes](https://github.com/kserve/kserve/releases/tag/v0.20.0) (checked 2026-11-26) |
| API stability | `InferenceService` is `v1beta1`; `LLMInferenceService` is `v1alpha2` (alpha), although the 0.17 blog calls it "production-ready" | [0.17 blog](https://kserve.github.io/website/blog/kserve-0.17-release) (checked 2026-11-26) |
| Main use | Standard model-serving layer on Kubernetes; the base of Red Hat OpenShift AI and other platforms | [Red Hat docs](https://docs.redhat.com/en/documentation/red_hat_openshift_ai_self-managed/3.5/html/deploy_models_using_distributed_inference_with_llm-d/deploying-models-using-distributed-inference_distributed-inference) (checked 2026-11-26) |

---

## 3. Architecture

### 3.1 Two paths in one project
```
                      kubectl apply -f model.yaml
                                 |
              +------------------+--------------------+
              |                                       |
   InferenceService (v1beta1)              LLMInferenceService (v1alpha2)
   Go: pkg/controller/v1beta1/             Go: pkg/controller/v1alpha2/llmisvc/
       inferenceservice                       (separate llmisvc-controller image)
              |                                       |
   creates (Standard mode):                creates:
   Deployment + Service + HPA/KEDA          Gateway + HTTPRoute (Gateway API)
   + HTTPRoute or Ingress                   InferencePool + EPP scheduler pod
   (Knative mode: Knative Service,          Deployment, or LeaderWorkerSet (multi-node)
    KPA, activator, queue-proxy)            optional prefill Deployment/LWS
              |                             KEDA ScaledObject
              v                                       v
 +----------------------------+        +-------------------------------------+
 | Pod                        |        | Client -> Gateway (Envoy)           |
 |  init: storage-initializer |        |            |  ext-proc call         |
 |   (downloads to /mnt/models)        |            v                        |
 |  kserve-container:         |        |      EPP: score pods by             |
 |   huggingfaceserver        |        |      prefix-cache hit + load        |
 |   (Python, FastAPI) ->     |        |            |                        |
 |   vLLM engine in-process   |        |            v                        |
 |  [queue-proxy if Knative]  |        |   vLLM pod (decode) --ZMQ KV events--> EPP
 +----------------------------+        |      | routing container            |
                                       |      v (if P/D)                     |
                                       |   vLLM prefill pod --NIXL/RDMA KV--> decode
                                       +-------------------------------------+
```
Sources: [control plane](https://kserve.github.io/website/docs/concepts/architecture/control-plane),
[LLMISvc control plane](https://kserve.github.io/website/docs/concepts/architecture/control-plane-llmisvc),
[repo tree](https://github.com/kserve/kserve/tree/master/pkg/controller) (checked 2026-11-26).

### 3.2 Main components
| Component | What it does | Where |
|---|---|---|
| Controller manager (Go) | Watches `InferenceService` objects, builds Deployments, Services, routes, autoscalers | `pkg/controller/v1beta1/inferenceservice` |
| LLMISvc controller (Go) | Same job for `LLMInferenceService`; merges presets (`LLMInferenceServiceConfig`), builds router and scaling | `pkg/controller/v1alpha2/llmisvc/` (`controller.go`, `config_merge.go`, `router.go`, `scaling.go`) |
| Admission webhooks | Validate specs, inject defaults and sidecars (storage initializer, agent) | `pkg/webhook` (path unverified) |
| ServingRuntime / ClusterServingRuntime | A template: "for model format X, use container image Y with these args" | CRDs in `config/` |
| Storage initializer | Init container that downloads the model (`hf://`, `s3://`, `gs://`, PVC, OCI) into `/mnt/models` | `python/storage`, `python/storage-initializer.Dockerfile` |
| Python model server SDK | FastAPI app: OpenAI routes, Open Inference Protocol v2, health, Prometheus metrics | `python/kserve/kserve/model_server.py`, `model.py` |
| Hugging Face runtime | Picks vLLM or plain transformers, then serves | `python/huggingfaceserver/huggingfaceserver/` |
| EPP scheduler (from llm-d) | Picks the pod for each request; keeps a `{model, block hash} -> pod` index | llm-d inference scheduler, not in the KServe repo |
| LocalModelCache | Pre-downloads weights onto nodes to cut cold start | `localmodel.Dockerfile`, [docs](https://kserve.github.io/website/docs/model-serving/generative-inference/modelcache/localmodel) |

### 3.3 Request lifecycle, step by step

**A. Classic `InferenceService` with the Hugging Face runtime (Standard mode)**
1. **Deploy time.** The controller picks the ServingRuntime whose `modelFormat` is
   `huggingface`. It creates a Deployment. The pod's init container downloads the weights to
   `/mnt/models` (or the runtime pulls by `--model_id`).
2. **Start-up.** `huggingfaceserver/__main__.py` calls `is_vllm_backend_enabled()`: vLLM is used if
   `--backend` is `auto` or `vllm`, vLLM is installed, and the model architecture is supported.
   Otherwise it falls back to `transformers`.
3. **Engine build.** `VLLMModel.start_engine()` calls
   `build_async_engine_client_from_engine_args(...)` and wraps vLLM's own
   `OpenAIServingChat` / `OpenAIServingCompletion` classes. Then `ready = True`.
4. **Request.** Client -> gateway/ingress -> Service -> pod port 8080 ->
   FastAPI route `/openai/v1/chat/completions` (prefix set by `KSERVE_OPENAI_ROUTE_PREFIX`).
5. **Generate.** `VLLMModel.create_chat_completion()` forwards to vLLM's
   `create_chat_completion()`; vLLM's scheduler batches it with other requests on the GPU.
6. **Stream back** as SSE through the same chain. Metrics are scraped from the pod.
7. **Scale.** HPA or KEDA watches metrics and changes the replica count. In Knative mode the
   activator buffers requests while a pod starts from zero.

**B. `LLMInferenceService` (llm-d path)**
1. Client sends `POST /<ns>/<name>/v1/completions` to the Gateway.
2. The HTTPRoute matches the path and points at an **InferencePool** (Gateway API Inference
   Extension).
3. The Gateway asks the **EPP** which pod to use. The EPP scores pods: prefix-cache scorer
   (weight 2.0), load-aware scorer (1.0), queue scorer; highest score wins.
4. The EPP knows the cache content because each vLLM pod publishes **`BlockStored` /
   `BlockRemoved` events over ZMQ** (`--kv-events-config`, endpoint `tcp://scheduler:5557`).
5. The Gateway forwards to the chosen decode pod. If prefill/decode is split, a routing container
   in that pod sends the prompt to a **prefill pod**, and KV blocks come back over **NIXL** (RDMA).
6. The decode pod streams tokens back through the Gateway.

Sources: [__main__.py](https://raw.githubusercontent.com/kserve/kserve/master/python/huggingfaceserver/huggingfaceserver/__main__.py),
[vllm_model.py](https://raw.githubusercontent.com/kserve/kserve/master/python/huggingfaceserver/huggingfaceserver/vllm/vllm_model.py),
[LLMISvc control plane](https://kserve.github.io/website/docs/concepts/architecture/control-plane-llmisvc) (checked 2026-11-26).

---

## 4. Key techniques and how KServe implements them
| Technique | How KServe does it | Source pointer |
|---|---|---|
| **Declarative serving** | One CRD per model. The controller reconciles desired state into child objects; deleting the CRD deletes them | `pkg/controller/v1beta1/inferenceservice`, `pkg/controller/v1alpha2/llmisvc/lifecycle_crud.go` |
| **Runtime selection** | `ServingRuntime` lists supported `modelFormat`s; the ISVC names a format, the controller picks a matching runtime | ServingRuntime CRD in `config/` |
| **Backend auto-pick** | `is_vllm_backend_enabled()` = flag allows vLLM AND vLLM installed AND architecture supported; else transformers | `python/huggingfaceserver/huggingfaceserver/__main__.py` |
| **Reuse engine's OpenAI layer** | KServe does not parse chat templates itself: it calls vLLM's `OpenAIServingChat` in-process | `python/huggingfaceserver/huggingfaceserver/vllm/vllm_model.py` |
| **Model fetch before start** | Init container downloads to `/mnt/models`; or Modelcar (OCI image with weights, shared volume); or LocalModelCache on nodes | `python/storage/`, [storage docs](https://kserve.github.io/website/docs/model-serving/storage/overview) |
| **Config presets (LLMISvc)** | `LLMInferenceServiceConfig` objects (model, workload template, router, scheduler) are merged into the user's spec | `pkg/controller/v1alpha2/llmisvc/config_merge.go`, `config_loader.go` |
| **Prefix-cache-aware routing** | llm-d EPP keeps an index from engine KV events; scores pods by expected cache hit | [LLMISvc control plane](https://kserve.github.io/website/docs/concepts/architecture/control-plane-llmisvc) |
| **Prefill/decode split** | `spec.prefill` creates a second workload; KV moves with vLLM's `NixlConnector` (`kv_role: kv_both`) | same page; `controller_int_disaggregated_test.go` |
| **Multi-node models** | `spec.worker` creates a **LeaderWorkerSet**; v0.18 adds Ray-free `mp` mode where pipeline parallel = node count, tensor parallel = GPUs per node | [0.18 blog](https://kserve.github.io/website/blog/kserve-0.18-release) |
| **Autoscaling (LLMISvc)** | Controller writes a **KEDA ScaledObject** (`-kserve-keda`, `-kserve-prefill-keda`); target is a Deployment, LWS or DisaggregatedSet role; `idleReplicaCount: 0` gives scale to zero; `fallback` keeps replicas if metrics fail | `pkg/controller/v1alpha2/llmisvc/scaling.go` ([raw](https://raw.githubusercontent.com/kserve/kserve/master/pkg/controller/v1alpha2/llmisvc/scaling.go)) |
| **Autoscaling (ISVC, Knative)** | `minReplicas: 0`, `scaleMetric: concurrency` (or rps/cpu/memory), `scaleTarget`, `containerConcurrency` hard cap; KPA + activator + queue-proxy | [KPA docs](https://kserve.github.io/website/docs/model-serving/predictive-inference/autoscaling/kpa-autoscaler) |
| **Autoscaling (ISVC, Standard)** | HPA on CPU/memory/custom metrics, or KEDA; **no scale to zero with plain HPA** | [control plane](https://kserve.github.io/website/docs/concepts/architecture/control-plane) |
| **Traffic splitting / canary** | Knative revisions; since v0.20-0.21 canary for RawDeployment HTTPRoutes and a traffic-splitting API for LLMISvc | [v0.20.0](https://github.com/kserve/kserve/releases/tag/v0.20.0), [releases](https://github.com/kserve/kserve/releases) |
| **Multi-LoRA** | LoRA adapters in `spec.model`; each adapter registered as a model name; llm-d `lora-affinity-scorer` routes to pods with the adapter loaded | `router_lora.go`, [v0.20.0](https://github.com/kserve/kserve/releases/tag/v0.20.0) |
| **KV offload tiers** | CPU and filesystem KV tiers for LLMISvc (v0.20) | [v0.20.0](https://github.com/kserve/kserve/releases/tag/v0.20.0) |

### Autoscaling: which knob does what
| Mode | Signal | Scale to zero? | Cold-start helper |
|---|---|---|---|
| ISVC Standard + HPA | CPU, memory, custom metric | No | none |
| ISVC + KEDA | Any Prometheus query (e.g. `vllm:num_requests_waiting`) | Yes (`idleReplicaCount: 0`) | LocalModelCache |
| ISVC Knative | In-flight requests (concurrency) or RPS, seen by queue-proxy | Yes (`minReplicas: 0`) | activator buffers requests |
| LLMISvc + KEDA | Prometheus triggers you supply | Yes | LocalModelCache, Modelcar |
| LLMISvc + WVA | Workload Variant Autoscaler (llm-d); v0.21 moved it to annotation discovery; current `scaling.go` marks the WVA spec field "unsupported" | Via KEDA | as above |

**Why concurrency is a poor LLM signal (my analysis, not a KServe claim):** one long-prompt
request and one short chat both count as "1 in flight", but cost very different GPU time. Queue
length, KV-cache usage and waiting tokens describe LLM load better. This is why the LLM path moved
to KEDA with engine metrics.

---

## 5. Support matrix
| Area | Support | Notes / source |
|---|---|---|
| Hardware | Whatever the runtime supports; GPU requested as `nvidia.com/gpu` etc.; DRA claims (v0.20-0.21) | [releases](https://github.com/kserve/kserve/releases) |
| CPU serving | Yes: HF runtime has a CPU image (vLLM CPU, AVX-512 off); recommended `--dtype=bfloat16`, `VLLM_CPU_KVCACHE_SPACE`, `OMP_NUM_THREADS` | [HF runtime docs](https://kserve.github.io/website/docs/model-serving/generative-inference/overview) |
| LLM runtimes | vLLM (main), HF transformers fallback, llm-d; TGI or any container via custom ServingRuntime | same |
| Predictive runtimes | sklearn, XGBoost, LightGBM, PMML, Paddle, AutoGluon, Triton, TorchServe, custom | `python/` tree |
| Model sources | `hf://`, S3, GCS, Azure, HTTP(S), PVC, OCI (Modelcar) | [storage](https://kserve.github.io/website/docs/model-serving/storage/overview) |
| Generative tasks | text generation, embeddings, rerank (vLLM); fill-mask, token/sequence classification (HF) | [HF runtime docs](https://kserve.github.io/website/docs/model-serving/generative-inference/overview) |
| Protocols | OpenAI (`/v1/completions`, `/v1/chat/completions`, `/v1/embeddings`, `/v1/rerank`), Responses API route (0.18), Anthropic `v1/messages` route (0.20), Open Inference Protocol v2 REST + gRPC | blogs above |
| Parallelism | TP, PP, DP, data-local, EP; multi-node via LWS (Ray or `mp`) | [0.18 blog](https://kserve.github.io/website/blog/kserve-0.18-release) |
| Gateways | Gateway API (Envoy Gateway, Envoy AI Gateway, agentgateway, GKE), Istio or Kourier for Knative, plain Ingress (limited) | [control plane](https://kserve.github.io/website/docs/concepts/architecture/control-plane) |
| OS | Linux Kubernetes nodes only | - |

---

## 6. API and deployment
**Install** (v0.21.0, one of three scripts; needs a cluster and Helm):
```bash
# Standard mode (Deployments + HPA/KEDA, no Knative)
curl -sL "https://github.com/kserve/kserve/releases/download/v0.21.0/kserve-standard-mode-full-install-with-manifests.sh" | bash
# LLMInferenceService stack (Gateway API, Envoy, llm-d scheduler, LWS ...)
curl -sL "https://github.com/kserve/kserve/releases/download/v0.21.0/llmisvc-full-install-with-manifests.sh" | bash
```
([quickstart](https://kserve.github.io/website/docs/getting-started/quickstart-guide), checked 2026-11-26)

**Smallest LLM InferenceService** (Hugging Face runtime):
```yaml
apiVersion: serving.kserve.io/v1beta1
kind: InferenceService
metadata: {name: huggingface-llm}
spec:
  predictor:
    model:
      modelFormat: {name: huggingface}
      storageUri: hf://meta-llama/llama-3-8b-instruct
      resources:
        limits: {cpu: "1", memory: 2Gi, nvidia.com/gpu: 1}
```

**Smallest LLMInferenceService** (from the docs; `v1alpha1` there, `v1alpha2` in newer blogs):
```yaml
apiVersion: serving.kserve.io/v1alpha1
kind: LLMInferenceService
metadata: {name: llama-3-8b}
spec:
  model: {uri: hf://meta-llama/Llama-3.1-8B-Instruct, name: meta-llama/Llama-3.1-8B-Instruct}
  replicas: 3
  template:
    containers:
      - name: main
        image: vllm/vllm-openai:latest
        resources: {limits: {nvidia.com/gpu: "1", cpu: "8", memory: 32Gi}}
  router: {gateway: {}, route: {}, scheduler: {}}   # all managed by KServe
```
([LLMISvc overview](https://kserve.github.io/website/docs/model-serving/generative-inference/llmisvc/llmisvc-overview), checked 2026-11-26)

**Endpoints a model pod exposes**
| Path | Meaning |
|---|---|
| `/openai/v1/chat/completions`, `/openai/v1/completions` | OpenAI API (HF runtime; prefix configurable) |
| `/v2/health/live`, `/v2/health/ready` | Open Inference Protocol server liveness / readiness |
| `/v2/models/<name>/ready`, `/v2/models/<name>` | Per-model readiness and metadata |
| `/v2/models/<name>/infer` | Tensor-style inference (predictive models; also Triton, MLServer, OpenVINO) |
| `/metrics` | Prometheus |

([OIP REST spec](https://raw.githubusercontent.com/kserve/open-inference-protocol/main/specification/protocol/inference_rest.md), checked 2026-11-26)

**Bring-your-own engine:** a custom `ServingRuntime` (or `spec.template.containers` in an
LLMISvc) can run **any container**. This is how ULIE would be hosted: KServe only needs a port,
probes and a model path.

---

## 7. Performance and weaknesses
KServe adds no GPU speed by itself. Speed is vLLM's. What KServe can change is **routing** (cache
hits) and **capacity** (autoscaling). Published numbers are almost all about llm-d routing.

| Result | Conditions | Kind | Source |
|---|---|---|---|
| Mean TTFT 209 ms -> 113 ms; P95 727 ms -> 238 ms; KV hit rate ~62% -> ~90%; throughput about equal (0.52 vs 0.49 req/s) | 4x L4, one node, OpenShift AI 3.0, Qwen model via vLLM, 4 replicas, 11 multi-turn conversations / 110 requests; llm-d prefix routing vs round robin | Vendor claim (Red Hat); small run; the article's two tables disagree slightly | [Red Hat, Jan 2026](https://developers.redhat.com/articles/2026/01/13/accelerate-multi-turn-workloads-llm-d) |
| "Up to ~57x faster P90 TTFT", ~2x tokens/s (4,400 -> 8,730), ~50% lower tail latency | Hardware, model and workload mostly not stated | Vendor claim; "up to" = best case; **unverified** | [Red Hat, Apr 2026](https://developers.redhat.com/articles/2026/04/21/kserve-llm-d-optimized-gen-ai-inference) |
| Scale from zero ~10 s in a load test | Small TensorFlow model, image cached; LLMs with GB of weights take far longer | KServe docs | [KPA docs](https://kserve.github.io/website/docs/model-serving/predictive-inference/autoscaling/kpa-autoscaler) |

**Weaknesses**
- **Many moving parts.** The LLM stack needs Gateway API, Envoy Gateway, LWS, KEDA, Prometheus,
  cert-manager and the llm-d scheduler. Knative mode adds Knative and Istio/Kourier. Hard to run
  on a laptop, hard to debug.
- **Cold starts for LLMs are long.** Scale to zero means pulling a multi-GB image, downloading
  weights and starting vLLM (CUDA graphs, warm-up). Minutes, not seconds, unless weights are cached
  on the node. **Unverified** as an exact number; it depends on model size and disk.
- **Extra hops.** Knative adds a queue-proxy sidecar to every pod; the HF runtime adds a Python
  FastAPI layer in front of vLLM's own API layer.
- **API churn.** LLMISvc went `v1alpha1` -> `v1alpha2`, routing CRDs moved to `llm-d.ai`, WVA
  moved from a CRD to annotations, the tokenizer sidecar was replaced (all in 2026).
- **Docs lag the code.** Several doc pages still show `v1alpha1` or older flags; the KPA page lists
  `rps` but its example uses `qps`.
- **Linux + Kubernetes only.** No single-machine story.

---

## 8. Strengths, weaknesses, when to choose it
| Strengths | Weaknesses |
|---|---|
| Standard, vendor-neutral CRD; CNCF incubating; used inside OpenShift AI | Large dependency tree; heavy for one GPU |
| Same API for classic ML and LLMs | LLM API still alpha and changing fast |
| Scale to zero (Knative or KEDA) saves idle GPU money | Cold start for big models |
| llm-d integration: KV-aware routing, P/D split, multi-node, LoRA affinity | Gains depend on workload (multi-turn, shared prefixes) |
| Runs any container as a runtime | Python model-server hop on the classic path |

**Choose KServe when** you already run Kubernetes, serve many models for many teams, need
canary rollouts, scale to zero or multi-node LLMs, and want a standard API rather than a
home-made operator. **Do not choose it** for a single box, a laptop, Windows, or when you have
one model on one GPU: plain `docker run` (or a K8s Deployment like ULIE's D19 example) is enough.

---

## 9. What ULIE should take
ULIE is an **engine** in one C++ binary ([D9](../../../decisions.md)). KServe is a **control
plane**. So the question is: what makes ULIE easy to run under KServe, and what ideas help ULIE's
own design?

### Reuse (as is)
| What | How | ULIE link |
|---|---|---|
| KServe as an **optional** host for ULIE | A `ServingRuntime` (or LLMISvc `template`) that runs the ULIE image with `--model /mnt/models`; ship as a second K8s example after the plain one | [ADR-0014](../../../adr/0014-deployment-and-hosting.md), D19 |
| Storage initializer / Modelcar | Let KServe download weights; ULIE only reads a local path. No downloader inside ULIE for K8s use | [ADR-0010](../../../adr/0010-model-formats-safetensors-then-gguf.md) |
| llm-d EPP (later) | If ULIE emits vLLM-compatible KV events and metrics, the EPP can route to ULIE pods | recommended-stack "multi-replica routing: reuse" |

### Copy the idea
| Idea | What it means for ULIE | ULIE link |
|---|---|---|
| **Liveness vs readiness split** (`/v2/health/live` vs `/ready`) | `/health` = process alive; `/ready` = weights loaded, warm-up done, not draining. Never mix them, or K8s kills a pod that is just loading | [ADR-0011](../../../adr/0011-openai-compatible-http-api.md), [ADR-0019](../../../adr/0019-observability-metrics-and-profiling-markers.md) |
| **Autoscaler-friendly metrics** | Export `ulie_requests_waiting`, `ulie_requests_running`, KV usage %, waiting tokens as plain gauges, so a KEDA trigger is a one-line Prometheus query. Consider vLLM-compatible aliases | ADR-0019, D21 |
| **Model path convention** `/mnt/models` | Default model dir in the Docker image; read-only mount | ADR-0014 |
| **KV events** (`BlockStored` / `BlockRemoved` with block hashes) | Optional event stream from ULIE's prefix index ([ADR-0016](../../../adr/0016-paged-kv-cache-and-prefix-index.md)); design hash format so it could match llm-d's | ADR-0016 |
| **Presets merged into a spec** (`LLMInferenceServiceConfig`) | ULIE's YAML config could allow named profiles ("t4-small", "cpu-dev") merged under user keys, with the same precedence rules | [ADR-0013](../../../adr/0013-configuration-flags-env-yaml.md) |
| **Prefill/decode as roles** (`kv_producer` / `kv_consumer`) | Keep ULIE's v1 KV export/import hook shaped for this; do not build P/D in v1 | recommended-stack "Disaggregated prefill/decode: hook only" |
| **Graceful drain** | On SIGTERM: set not-ready, finish or cancel in-flight streams within a timeout, exit. Rolling updates and scale-down depend on it | [ADR-0012](../../../adr/0012-staged-process-model.md) |

### Do differently
| KServe's choice | ULIE's choice | Why |
|---|---|---|
| Python FastAPI layer wrapping vLLM's Python OpenAI layer | C++ HTTP server in the engine binary | D9; fewer hops on the token path |
| Knative concurrency as the scaling signal | Expose token- and KV-based signals | LLM requests differ hugely in cost |
| Alpha CRDs that change every release | Versioned config (`version:` key), stable flags | D18 / ADR-0013 |
| Requires Kubernetes for everything | Runs alone; K8s is one deployment option | D19, goal "environment agnostic" |
| Own operator / Helm charts | No operator or Helm in v1; plain manifest example | D19 |

---

## 10. Hands-on study plan
Kaggle and Colab cannot run Docker or Kubernetes. So the **K8s parts run on the CPU laptop**
with **kind** (needs Docker usable by your user, and ~6-8 GB free RAM). The **GPU part runs on
Kaggle without K8s**, by starting KServe's Hugging Face server as a plain Python process.

### Exercise 1 (laptop, CPU, 60 min): Standard mode + a first model
```bash
kind create cluster --name kserve
kubectl version --output=json | grep gitVersion        # need 1.32+
curl -sL "https://github.com/kserve/kserve/releases/download/v0.21.0/kserve-standard-mode-full-install-with-manifests.sh" | bash
kubectl get pods -n kserve                              # controller Running
kubectl create namespace demo
kubectl apply -n demo -f - <<'EOF'
apiVersion: serving.kserve.io/v1beta1
kind: InferenceService
metadata: {name: sklearn-iris}
spec:
  predictor:
    model:
      modelFormat: {name: sklearn}
      storageUri: gs://kfserving-examples/models/sklearn/1.0/model
EOF
kubectl get isvc -n demo -w                             # wait READY=True
kubectl get deploy,svc,hpa -n demo                      # see what the controller built
kubectl get pod -n demo -o yaml | grep -A3 initContainers   # storage-initializer
```
Goal: name every child object and say which controller made it. (The iris `storageUri` is the
classic KServe sample; **unverified** for v0.21.)

### Exercise 2 (laptop, CPU, 60 min): LLMInferenceService with a tiny model
Install the LLM stack (`llmisvc-full-install-with-manifests.sh`), then apply the docs example
that runs **facebook/opt-125m on vLLM CPU** (namespace `llm-demo`, 8-10 GiB memory request; it may
not fit beside kind on 14 GB, so lower `memory` to 4Gi and expect a slow start):
```bash
kubectl get deployment,service,gateway,httproute,inferencepool -n llm-demo
kubectl logs -n llm-demo -l app.kubernetes.io/component=router-scheduler --tail=50   # label unverified
kubectl port-forward $(kubectl get svc -n envoy-gateway-system \
  -l serving.kserve.io/gateway=kserve-ingress-gateway --no-headers -o name) \
  -n envoy-gateway-system 8001:80 &
curl -sS http://localhost:8001/llm-demo/facebook-opt-125m-single/v1/completions \
  -H 'Content-Type: application/json' -d '{"model":"facebook/opt-125m","prompt":"Who are you?"}'
```
([first LLMISvc](https://kserve.github.io/website/docs/getting-started/genai-first-llmisvc),
checked 2026-11-26). If RAM is too tight, swap the image for `ghcr.io/llm-d/llm-d-inference-sim`
(a fake vLLM that needs ~0.5 CPU and no weights), as in the
[agentgateway example](https://agentgateway.dev/docs/kubernetes/latest/integrations/kserve/).
Goal: draw the request path Gateway -> HTTPRoute -> InferencePool -> EPP -> pod from what you see.

### Exercise 3 (laptop, 45 min): scale to zero with KEDA
On the Exercise 1 cluster, install KEDA (`helm install keda kedacore/keda -n keda --create-namespace`),
add a ScaledObject on the iris Deployment with `minReplicaCount: 0`, `idleReplicaCount: 0`, and a
Prometheus or cron trigger. Time the first request after scale-down. Write down every step of the
cold start (pod schedule, init container, model load, ready). This is the cost ULIE's start-up
NFR must keep small.

### Exercise 4 (Kaggle 1x T4, 45 min): the HF runtime without Kubernetes
```bash
pip install "git+https://github.com/kserve/kserve.git@v0.21.0#subdirectory=python/kserve"
pip install "git+https://github.com/kserve/kserve.git@v0.21.0#subdirectory=python/huggingfaceserver"
python -m huggingfaceserver --model_id=Qwen/Qwen3-0.6B --model_name=qwen \
  --dtype=float16 --max_model_len=4096 --http_port=8080 &      # T4 has no BF16
curl -s localhost:8080/v2/health/ready
curl -s localhost:8080/openai/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"model":"qwen","messages":[{"role":"user","content":"Hi"}],"max_tokens":32}'
```
Then start plain `vllm serve Qwen/Qwen3-0.6B --dtype float16` on port 8000 and compare TTFT and
tokens/s with `vllm bench serve` against both. The difference is the KServe Python wrapper cost.
Install path and flags are **unverified** (dependency pins may clash with Kaggle's torch).

### Exercise 5 (code reading, 60 min)
Read, in order: `huggingfaceserver/__main__.py` (backend pick), `vllm/vllm_model.py`
(`start_engine`, `healthy`), `kserve/model_server.py` (routes), then
`pkg/controller/v1alpha2/llmisvc/scaling.go` (KEDA objects) and `config_merge.go` (presets).
Write one paragraph per file: what ULIE must offer so this code could drive it.

---

## 11. Quiz
1. KServe is often called an "inference platform". Does it run attention kernels? What does it do?
2. What is the difference between `InferenceService` and `LLMInferenceService`?
3. How does the llm-d scheduler (EPP) know which pod has a prompt's prefix cached?
4. Name two ways KServe can scale a model to zero, and the main price you pay.
5. Why is "requests in flight" (Knative concurrency) a weak autoscaling signal for LLMs?
6. Name three things ULIE must provide so it can run well as a KServe runtime.

<details><summary>Answers</summary>

1. No. It is a Kubernetes control plane. It creates pods, routes, autoscalers and model downloads;
   vLLM (or another runtime) inside the pod does the GPU work.
2. `InferenceService` (v1beta1) is generic for any model, with predictor/transformer/explainer and
   runtimes. `LLMInferenceService` (v1alpha2) is LLM-only and adds a Gateway, InferencePool, the
   llm-d EPP scheduler, multi-node workers (LWS) and prefill/decode split.
3. vLLM pods publish `BlockStored` / `BlockRemoved` KV events over ZMQ; the EPP keeps an index
   `{model, block hash} -> pod` and its prefix-cache scorer favours pods with matching blocks.
4. Knative mode (`minReplicas: 0`, KPA + activator) or KEDA (`idleReplicaCount: 0`). The price is
   cold start: image pull, weight download and engine warm-up on the first request.
5. A request's cost depends on prompt and output length; one "in-flight" request can be 10 or
   10,000 tokens. Queue depth, waiting tokens and KV usage track GPU load better.
6. Any three of: separate liveness (`/health`) and readiness (`/ready`); Prometheus metrics for
   queue/KV load; model read from a local path such as `/mnt/models`; graceful drain on SIGTERM;
   OpenAI-compatible API on one port; (later) KV events for cache-aware routing.
</details>

---

## 12. Sources
All checked 2026-11-26.
- KServe repo: https://github.com/kserve/kserve
- Releases (v0.21.0, v0.20.0): https://github.com/kserve/kserve/releases , https://github.com/kserve/kserve/releases/tag/v0.20.0
- v0.18 release blog: https://kserve.github.io/website/blog/kserve-0.18-release
- v0.17 release blog: https://kserve.github.io/website/blog/kserve-0.17-release
- Quickstart: https://kserve.github.io/website/docs/getting-started/quickstart-guide
- Control plane (ISVC): https://kserve.github.io/website/docs/concepts/architecture/control-plane
- Control plane (LLMISvc): https://kserve.github.io/website/docs/concepts/architecture/control-plane-llmisvc
- LLMISvc overview: https://kserve.github.io/website/docs/model-serving/generative-inference/llmisvc/llmisvc-overview
- First LLMISvc tutorial: https://kserve.github.io/website/docs/getting-started/genai-first-llmisvc
- Hugging Face runtime: https://kserve.github.io/website/docs/model-serving/generative-inference/overview
- KPA autoscaling: https://kserve.github.io/website/docs/model-serving/predictive-inference/autoscaling/kpa-autoscaler
- Storage overview: https://kserve.github.io/website/docs/model-serving/storage/overview
- LocalModelCache: https://kserve.github.io/website/docs/model-serving/generative-inference/modelcache/localmodel
- Source: `huggingfaceserver/__main__.py`: https://raw.githubusercontent.com/kserve/kserve/master/python/huggingfaceserver/huggingfaceserver/__main__.py
- Source: `vllm_model.py`: https://raw.githubusercontent.com/kserve/kserve/master/python/huggingfaceserver/huggingfaceserver/vllm/vllm_model.py
- Source: `llmisvc/scaling.go`: https://raw.githubusercontent.com/kserve/kserve/master/pkg/controller/v1alpha2/llmisvc/scaling.go
- Source tree `llmisvc/`: https://github.com/kserve/kserve/tree/master/pkg/controller/v1alpha2/llmisvc
- Open Inference Protocol REST spec: https://raw.githubusercontent.com/kserve/open-inference-protocol/main/specification/protocol/inference_rest.md
- CNCF incubation: https://www.cncf.io/blog/2025/11/11/kserve-becomes-a-cncf-incubating-project/ , https://presentations.cncf.io/projects/kserve/
- Red Hat, llm-d multi-turn benchmark (vendor): https://developers.redhat.com/articles/2026/01/13/accelerate-multi-turn-workloads-llm-d
- Red Hat, KServe + llm-d (vendor): https://developers.redhat.com/articles/2026/04/21/kserve-llm-d-optimized-gen-ai-inference
- Red Hat OpenShift AI llm-d docs: https://docs.redhat.com/en/documentation/red_hat_openshift_ai_self-managed/3.5/html/deploy_models_using_distributed_inference_with_llm-d/deploying-models-using-distributed-inference_distributed-inference
- agentgateway KServe example (llm-d inference simulator): https://agentgateway.dev/docs/kubernetes/latest/integrations/kserve/
- Related ULIE notes: [ray-serve.md](ray-serve.md), [vllm.md](vllm.md), [triton-inference-server.md](triton-inference-server.md)
