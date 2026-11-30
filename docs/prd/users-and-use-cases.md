# 3. Users and use cases

**Status:** 🟢 v1.0 draft, 2026-11-24, accepted pending owner review · **Built from:** [owner's brief](../research/brief.md), [feasibility](../research/feasibility.md), [recommended stack](../research/recommended-stack.md), [api-and-serving](../research/domains/api-and-serving.md), [deployment-and-environments](../research/domains/deployment-and-environments.md), [testing-and-benchmarking](../research/domains/testing-and-benchmarking.md), [reliability](../research/domains/reliability.md), [architecture v1.0](../design-history/architecture.md), [NFRs](../nfr.md), ADRs [0003](../adr/0003-language-cpp-core-and-server.md), [0005](../adr/0005-backend-abstraction.md), [0008](../adr/0008-platform-support-tiers.md), [0011](../adr/0011-openai-compatible-http-api.md), [0012](../adr/0012-staged-process-model.md), [0013](../adr/0013-configuration-flags-env-yaml.md), [0014](../adr/0014-deployment-and-hosting.md), [0021](../adr/0021-testing-and-benchmarking-approach.md)

> **Amendment 2026-11-30 (Santhosh; D23-D35).** This PRD is now a detailed requirements reference under the doc freeze ([D25](../decisions.md)). Where it disagrees with the December plan, the plan wins: v0.1.0 scope and dates are in [plan/scope.md](../plan/scope.md) and [plan/timeline.md](../plan/timeline.md) ([D26](../decisions.md)); M1-M5 are now the long-term [roadmap](../plan/roadmap.md).

This section says **who** ULIE v1.0 is for, **who it is not for**, and **what each of them
does with it**, step by step. Each use case (UC-) is an end-to-end story. It is a requirement
too: v1.0 is not done until every Must use case runs as written.

Use cases do not add new behaviour. They tie together requirements that live elsewhere:
functional ones in sections 6-9, non-functional ones in [nfr.md](../nfr.md), and design rules
(AR-) in [section 5](architecture.md). This section owns only the UC- IDs.

## 3.1 Users

Six kinds of user. In v1.0 the first one is also the only developer; the others are the
people the project must convince or serve.

| User | Setting | Wants | Cares most about | Brief goal | Main use cases |
|---|---|---|---|---|---|
| **Engine developer** (the owner) | 8-core/16-thread AVX2 (Ryzen 7 7735HS) laptop, ~14 GB RAM, no GPU; free Kaggle T4; rented RTX 3090/4090/L4 and MI300X at milestones ([feasibility](../research/feasibility.md) section 5) | Build, test, profile and benchmark the engine; learn inference engineering | Fast CPU test loop; GPU work in short, cheap sessions; honest, repeatable numbers | Performance, extensibility | UC-01, UC-17, UC-18, UC-19, UC-21 |
| **Application developer** | Has an app that already uses the OpenAI API | Point the official `openai` SDK at `base_url` and have it work, streaming included | Compatibility, clear errors, predictable stop and finish behaviour ([api-and-serving](../research/domains/api-and-serving.md)) | Environment agnostic | UC-02, UC-03, UC-05, UC-06, UC-08 |
| **Self-hosting operator** | One Linux box with one NVIDIA GPU (or CPU only), serving a small team; maybe no internet, maybe no admin rights | Run one model as a service with Docker or a tarball, and keep it running | Safe defaults, health checks, metrics, clean restarts, clear start-up failures ([deployment-and-environments](../research/domains/deployment-and-environments.md)) | Production reliability, environment agnostic | UC-04, UC-07, UC-09 to UC-15 |
| **Evaluator** | Runs quality or speed tests against a local server | Score a model through the server (lm-eval needs `/v1/completions` with logprobs); compare ULIE with vLLM and llama.cpp | Logprobs, determinism at temperature 0, fair comparisons ([testing-and-benchmarking](../research/domains/testing-and-benchmarking.md)) | Performance | UC-03, UC-16, UC-17 |
| **Reviewer** (hiring manager, interviewer) | Has 15 minutes and a laptop, maybe one rented GPU | Judge the engineering quality; maybe reproduce one result | README, results tables, a CPU build whose tests just pass, published misses as well as wins ([NFR-P01](../nfr.md)) | All six, as evidence | UC-19, UC-17 |
| **Contributor** (future) | Knows C++; wants to add a model family or a backend | Add it without reading the whole engine | Small, documented seams: model registry, ops registry, backend interface ([ADR-0005](../adr/0005-backend-abstraction.md), [ADR-0009](../adr/0009-model-architecture-registry-and-scope.md)) | Hardware and model agnostic, extensibility | UC-20, UC-21 |

## 3.2 Who v1.0 is not for

Saying this early stops scope creep and keeps the docs honest.

| Not for | Why | What they should use instead | Source |
|---|---|---|---|
| Multi-tenant SaaS that needs isolation between customers | v1.0 is documented as single-tenant; the prefix cache can leak prefixes through timing | One ULIE per tenant, or a different engine | [NFR-S22](../nfr.md), [security-and-supply-chain](../research/domains/security-and-supply-chain.md) |
| Serving a 70B model across GPUs or machines | One model on one device per process; tensor parallelism has seams but no implementation in v1 | vLLM, SGLang, TensorRT-LLM | [NFR-SC01](../nfr.md), [NFR-SC03](../nfr.md), [NFR-SC06](../nfr.md) |
| Several models behind one endpoint | One model per process | Several processes behind a router | [NFR-SC07](../nfr.md) |
| Apple GPU, Intel GPU or NPU users | Designed for, not built in v1 (macOS arm64 runs on CPU, Tier 2) | llama.cpp, MLX, OpenVINO | [ADR-0008](../adr/0008-platform-support-tiers.md), [D13](../decisions.md) |
| Users of pre-Turing NVIDIA GPUs (P100, V100) | CUDA 13 cannot target them | llama.cpp with CUDA 12 | [feasibility](../research/feasibility.md) section 3 |
| Anyone who needs pickle checkpoints or `trust_remote_code` models | Never loaded; unsafe | Convert offline with `tools/convert_to_safetensors.py` | [NFR-S01](../nfr.md), [NFR-S02](../nfr.md) |
| Users of T5, pure Mamba, RWKV, vision models | Out of v1 model scope | vLLM, llama.cpp | [D14](../decisions.md), [ADR-0009](../adr/0009-model-architecture-registry-and-scope.md) |
| Anyone wanting a Python SDK or gRPC/WebSocket API from us | The official `openai` SDK over HTTP + SSE is the client | `openai` SDK | [D16](../decisions.md), [ADR-0011](../adr/0011-openai-compatible-http-api.md) |

## 3.3 How to read the use cases

- **ID** is stable. A dropped use case keeps its ID and is marked **Removed** with the reason.
- **Priority** and **First milestone** follow the [PRD README](README.md) and [nfr.md](../nfr.md):
  M1 CPU foundations, M2 GPU and API, M3 serving core, M4 models and optimisation, M5
  production and breadth (v1.0). "First milestone" is when the use case is first demonstrated
  end to end.
- **How verified** names the acceptance test. Each Must use case becomes a scripted demo or
  integration test that runs the steps as written. CPU-only use cases run in CI on every push;
  GPU ones run on Kaggle T4 or a rented GPU at the milestone.
- **Related** lists the requirements the use case depends on. NFR and AR IDs are named
  exactly. Functional IDs (FR-, BC-) are pointed to by section, because those sections own them.

## 3.4 Use-case summary

| ID | Requirement | Priority | How verified | First milestone | Source |
|---|---|---|---|---|---|
| UC-01 | The engine developer generates text from a local Qwen3-0.6B safetensors model on the CPU with one command, and the output matches Hugging Face at temperature 0 | Must | CI test: `ulie generate` on a tiny random-weight model plus a laptop run on Qwen3-0.6B; tokens equal the HF reference (CPU FP32) | M1 | [testing-and-benchmarking](../research/domains/testing-and-benchmarking.md), [D14](../decisions.md) |
| UC-02 | An application developer chats with a served model through the official `openai` SDK, with streaming, and gets the same chunks, finish reason and usage as from OpenAI | Must | SDK compatibility suite (pinned `openai` version) against `ulie serve` on CPU in CI and on a T4 | M2 | [api-and-serving](../research/domains/api-and-serving.md), [ADR-0011](../adr/0011-openai-compatible-http-api.md) |
| UC-03 | An evaluator scores a model through `/v1/completions` using lm-eval: generate-until tasks first, then loglikelihood tasks with `echo` and prompt logprobs | Must (generate-until); Should (loglikelihood, FR-A23, FR-D11) | lm-eval small task through the server; scores within tolerance of the HF run | M2 (generate-until), M4 (loglikelihood) | [testing-and-benchmarking](../research/domains/testing-and-benchmarking.md) |
| UC-04 | An operator serves many users at once; new requests join the running batch and long prompts do not stall running streams | Must | Load-test gates at 1/10/50/100 streams; chunked-prefill ITL test | M3 | [scheduling-and-batching](../research/domains/scheduling-and-batching.md), [ADR-0017](../adr/0017-token-budget-step-scheduler.md) |
| UC-05 | Requests that share a long system prompt reuse its cached KV blocks, with lower TTFT and no wrong output | Must | Shared-prefix workload with the cache on and off; hit rate from `/metrics`; output diff | M3 | [memory-and-kv-cache](../research/domains/memory-and-kv-cache.md), [ADR-0016](../adr/0016-paged-kv-cache-and-prefix-index.md) |
| UC-06 | When a client disconnects or a request passes its deadline, generation stops and its memory is freed within one step | Must | Disconnect and deadline tests; block accounting back to baseline | M2 (disconnect), M3 (deadlines) | [reliability](../research/domains/reliability.md) |
| UC-07 | Under overload, new requests get a fast 503 with Retry-After and admitted requests keep their latency | Must | Load test above the queue limit; p99 TPOT of admitted requests compared | M3 | [reliability](../research/domains/reliability.md), [scheduling-and-batching](../research/domains/scheduling-and-batching.md) |
| UC-08 | A user who asks for an unsupported setup (no GPU, old driver, BF16 on T4, unknown architecture) gets a one-line diagnostic at start-up, never a silent change of device or precision | Must | Start-up tests per case; check message and exit code | M1 (model), M2 (device) | [hardware-and-accelerators](../research/domains/hardware-and-accelerators.md), [ADR-0005](../adr/0005-backend-abstraction.md) |
| UC-09 | A broken or hostile model file is refused at load with a clear error; the process never runs code from a model repo | Must | Bad-file corpus, pickle refusal, hash-mismatch test, fuzzers in CI | M1 | [security-and-supply-chain](../research/domains/security-and-supply-chain.md), [model-formats-and-loading](../research/domains/model-formats-and-loading.md) |
| UC-10 | An operator runs ULIE from the CPU or CUDA Docker image with health and readiness checks | Must | Image smoke test in CI (CPU) and on a T4 (CUDA); `/health` and `/ready` states checked | M3 | [ADR-0014](../adr/0014-deployment-and-hosting.md), [deployment-and-environments](../research/domains/deployment-and-environments.md) |
| UC-11 | An operator installs ULIE from a tar/zip without admin rights and runs it offline from a local model | Must | Clean-machine test on Linux and Windows; run with networking off | M3 | [deployment-and-environments](../research/domains/deployment-and-environments.md) F8, [ADR-0014](../adr/0014-deployment-and-hosting.md) |
| UC-12 | An operator configures ULIE by flags, env vars or a YAML file and can see the effective value and origin of every key | Must | Config precedence tests; effective-config output checked; secrets never shown | M1 | [ADR-0013](../adr/0013-configuration-flags-env-yaml.md), [D18](../decisions.md) |
| UC-13 | An operator watches ULIE with Prometheus and Grafana and traces one bad request through the logs by its request ID | Must (metrics, request-ID logs); Should (Grafana dashboard, NFR-M20) | Compose smoke test (ULIE + Prometheus + Grafana); request-ID log test | M2 (metrics, logs), M3 (dashboard) | [observability](../research/domains/observability.md), [ADR-0019](../adr/0019-observability-metrics-and-profiling-markers.md) |
| UC-14 | An operator stops or restarts ULIE without cutting in-flight requests | Must | SIGTERM under load: drain, exit 0 within the timeout | M3 | [reliability](../research/domains/reliability.md) |
| UC-15 | After a fatal GPU error, ULIE fails fast and is back in service without a human: by an outside restart in v0.x, and by its own worker restart in v1.0 | Must (outside restart), Should (worker mode) | `illegal_address` fault injection on T4 in Docker (M3); `kill -9` of the worker (M5) | M3 (outside restart), M5 (worker) | [reliability](../research/domains/reliability.md), [ADR-0012](../adr/0012-staged-process-model.md) |
| UC-16 | A user runs a quantized GGUF model on the CPU and compares it with llama.cpp on the same file | Should | GGUF load test vs ggml reference; `llama-bench` vs `ulie bench` on the same file | M4 | [llama-cpp](../research/engines/llama-cpp.md), [D15](../decisions.md) |
| UC-17 | The engine developer runs the benchmark protocol and publishes results, misses included, against vLLM and llama.cpp | Must | Results folder check script; report lists every NFR-P target as met or missed | M1 (CPU), M3 (GPU vs engines) | [benchmarking](../design-history/benchmarking.md), [ADR-0021](../adr/0021-testing-and-benchmarking-approach.md), [D20](../decisions.md) |
| UC-18 | The engine developer profiles a slow step and sees named engine phases in Nsight Systems or a Perfetto trace | Must (Nsight ranges); Could (`--trace-file`, NFR-LG27) | `nsys profile` on T4 shows the ranges (NFR-M13); `--trace-file` opens in Perfetto when built (M3) | M2 (Nsight), M3 (`--trace-file`) | [observability](../research/domains/observability.md) |
| UC-19 | A reviewer clones the repo, builds the CPU preset and passes all tests with no GPU; on a rented GPU, one command reproduces a published result row | Must | Fresh-clone CI job (CPU); manual repro on a rented GPU at each GPU milestone | M1 (CPU), M3 (GPU row) | [testing-and-benchmarking](../research/domains/testing-and-benchmarking.md), [benchmarking](../design-history/benchmarking.md) |
| UC-20 | A contributor adds a new Llama-layout model family by registering it, without touching backends or kernels | Must | Qwen2.5 added in a change set that touches only `src/models/`, tests and docs (AR-15); re-checked for Llama 3 and Mistral; HF-match tests pass | M2 (M4) | [model-architectures](../research/domains/model-architectures.md), [ADR-0009](../adr/0009-model-architecture-registry-and-scope.md) |
| UC-21 | A contributor adds a hardware backend through the backend interface and ops registry, with no change above the backend layer | Must | HIP compile-only CI from M2; AMD MI300X run passes the GPU suite at M5; include check (AR-01) | M2 (HIP build), M5 (AMD run) | [hardware-and-accelerators](../research/domains/hardware-and-accelerators.md), [ADR-0005](../adr/0005-backend-abstraction.md), [ADR-0007](../adr/0007-gpu-backend-order-cuda-first-hip-portable.md) |
| UC-22 | An operator with several GPUs on one host runs one ULIE process per GPU behind a router | Should | Two instances on Kaggle 2x T4 serving at the same time; no memory on the other GPU | M3 | [distributed-inference](../research/domains/distributed-inference.md) |
| UC-23 | An application developer gets reasoning text from a reasoning model in `reasoning_content`, apart from the answer | Must | API test with Qwen3-0.6B, streaming and non-streaming | M2 | [model-architectures](../research/domains/model-architectures.md) |
| UC-24 | An application developer gets JSON that matches a schema, or a tool call, from the API | Later | Structured-output and tool-call tests through the SDK | after v1.0 | [api-and-serving](../research/domains/api-and-serving.md), [feasibility](../research/feasibility.md) section 2 |
| UC-25 | A team serves one large model across several GPUs with tensor parallelism | Later | TP=2 on Kaggle 2x T4 matches TP=1 output | after v1.0 | [distributed-inference](../research/domains/distributed-inference.md), [NFR-SC05](../nfr.md) |
| UC-26 | Several tenants share one ULIE with isolation and per-key quotas | Won't | Scope review (v1.0 is single-tenant; per-key quotas are after v1.0) | n/a | [security-and-supply-chain](../research/domains/security-and-supply-chain.md), [ADR-0020](../adr/0020-security-model.md), [NFR-S18](../nfr.md), [NFR-S22](../nfr.md) |

## 3.5 Use-case details

Model names, commands and flag names below are examples. The CLI and API sections own the
exact spelling.

### UC-01: First tokens on a laptop CPU
**Users:** engine developer, reviewer. **Start:** a fresh build of the CPU preset and a local
copy of `Qwen/Qwen3-0.6B` at a pinned commit.

1. `ulie generate --model ./Qwen3-0.6B --prompt "..." --temperature 0`
2. ULIE checks the CPU (AVX2), prints the memory estimate and loads the safetensors files.
3. The tokenizer (HF tokenizers through the C shim) encodes the prompt; the model runs on the
   CPU backend; text goes to stdout, logs go to stderr as JSON lines.
4. The tokens match the Hugging Face reference run in `tools/`.

**Related:** [NFR-R01](../nfr.md), [NFR-LG01](../nfr.md), [NFR-P20](../nfr.md), [NFR-SC26](../nfr.md), AR-02, AR-03; sections 7 and 8 ([model support](model-support.md), [functional requirements](functional-requirements.md)).

### UC-02: Chat through the OpenAI SDK, streaming
**Users:** application developer. **Start:** `ulie serve --model ./Qwen3-0.6B` on a T4 (or CPU),
with an API key set from an env var.

1. The app creates `OpenAI(base_url="http://127.0.0.1:8000/v1", api_key=...)` and calls
   `chat.completions.create(..., stream=True)`.
2. ULIE checks the key and request limits, applies the model's chat template and queues the
   request.
3. Tokens stream back as SSE chunks. The stream ends with a `finish_reason`, a usage chunk
   (when asked for) and `data: [DONE]`.
4. A bad request (for example `max_tokens` above the limit) raises the SDK's normal exception
   class with an OpenAI-style error body.

**Related:** [NFR-S12](../nfr.md), [NFR-S13](../nfr.md), [NFR-S19](../nfr.md), [NFR-R18](../nfr.md), [NFR-LG08](../nfr.md), [NFR-P10](../nfr.md), AR-11, AR-12; section 9 ([API](api.md)).

### UC-03: Evaluate through the server
**Users:** evaluator, engine developer.

1. Start `ulie serve` with the model under test.
2. Run lm-eval with `local-completions` pointed at `/v1/completions`. At M2, generate-until
   tasks run. Loglikelihood tasks need `echo` and prompt logprobs (FR-A23, FR-D11), which come
   at M4 ([testing-and-benchmarking](../research/domains/testing-and-benchmarking.md)).
3. Scores match the HF run within the agreed tolerance. A quantized config also reports its
   quality loss.

**Related:** [NFR-P03](../nfr.md) (accuracy gate before any speed number); sections 9 and 14.

### UC-04: Many users at once
**Users:** operator. **Start:** a served model on a T4, 32 or more clients.

1. Clients send requests of mixed length.
2. New requests join the running batch at the next step; finished ones leave
   (continuous batching under one token budget).
3. A 4,096-token prompt is prefilled in chunks, so running streams keep their pace.
4. When KV blocks run out on a GPU, the newest request is preempted and recomputed later; on the
   CPU, new work waits. Nothing crashes.

**Related:** [NFR-P12](../nfr.md), [NFR-P13](../nfr.md), [NFR-P17](../nfr.md), [NFR-R03](../nfr.md), [NFR-SC10](../nfr.md), [NFR-SC20](../nfr.md), AR-08, AR-09; section 8.

### UC-05: Shared system prompt
**Users:** application developer, operator.

1. Many requests start with the same ~1,000-token system prompt.
2. After the first, full blocks of that prompt are found in the prefix cache, checked token by
   token, and reused.
3. TTFT drops; `/metrics` shows the hit rate; outputs are the same as with the cache off.

**Related:** [NFR-P18](../nfr.md), [NFR-S23](../nfr.md), [NFR-M07](../nfr.md); section 8.

### UC-06: Client goes away or runs out of time
**Users:** application developer, operator.

1. A client closes the connection mid-stream, or a request passes its deadline.
2. On disconnect, the next write fails and the server sends `cancel` through the
   `EngineChannel`; on a deadline, the engine ends the request at the next step.
3. KV blocks are freed within one step. A deadline returns 504 if nothing was sent, or ends the
   stream cleanly if tokens were already sent.

**Related:** [NFR-R08](../nfr.md), [NFR-R09](../nfr.md), [NFR-R22](../nfr.md), [NFR-LG10](../nfr.md), AR-11.

### UC-07: Overload
**Users:** operator, application developer.

1. Traffic rises above what the engine can queue.
2. New requests get 503 with a `Retry-After` worked out from the queue; admitted requests keep
   their latency.
3. `/health` still answers fast. The docs warn that the `openai` SDK retries 5xx by default.

**Related:** [NFR-R10](../nfr.md), [NFR-R11](../nfr.md), [NFR-R12](../nfr.md), [NFR-R20](../nfr.md), [NFR-R21](../nfr.md), [NFR-M11](../nfr.md), [NFR-SC18](../nfr.md).

### UC-08: Unsupported setup fails clearly
**Users:** operator, application developer.

| Case | What the user sees |
|---|---|
| GPU build, no GPU visible | Refuses to start: found / needed / how to fix |
| Driver older than the build needs | Same, naming both versions |
| BF16 model on a T4 | Refuses to start; suggests `--dtype fp16`. With `--allow-fallback` it runs in FP16 and logs a warning |
| Unknown architecture or a config key that changes the maths | Refuses at load, naming the key |
| Op missing for this device and dtype | Fails at load, never mid-request |

The effective backend, device and dtypes are shown in the start-up log, `/v1/models` and
`/metrics`. The rule: **no silent change of device or precision** (brief domain 11).

**Related:** [NFR-R13](../nfr.md), [NFR-R14](../nfr.md), [NFR-R15](../nfr.md), [NFR-R16](../nfr.md), [NFR-LG18](../nfr.md), AR-04, AR-05; section 6 ([backends and compatibility](backends-and-compatibility.md)).

### UC-09: Bad model file
**Users:** operator.

1. The user points ULIE at a truncated safetensors file, a file with bad offsets, a pickle
   `.bin`, or a file whose SHA-256 does not match the Hub's.
2. ULIE refuses at load with a stable error code and names the file. It never crashes and never
   runs Python or code from the model repo.
3. A model named by branch (`main`) instead of a commit gets a warning with the resolved hash.

**Related:** [NFR-S01](../nfr.md) to [NFR-S05](../nfr.md), [NFR-S09](../nfr.md), [NFR-S10](../nfr.md), AR-06; section 13 ([security](security.md)).

### UC-10: Run in Docker
**Users:** operator.

1. `docker run --gpus all -v ~/models:/models ulie:cuda serve --model /models/...` (or the CPU
   image without `--gpus`).
2. The image runs as non-root and holds no weights.
3. A load balancer polls `/health` (alive) and `/ready` (model loaded and warm).
4. A fatal error makes the container exit; Docker restarts it (UC-15).

**Related:** [NFR-S30](../nfr.md), [NFR-M09](../nfr.md), [NFR-M10](../nfr.md), [NFR-P27](../nfr.md), [NFR-R24](../nfr.md); section 15 ([deployment](deployment.md)).

### UC-11: No admin rights, no internet
**Users:** operator.

1. Unpack the tar.gz (Linux) or zip (Windows). Only the GPU driver needs admin rights.
2. Fetch the model once elsewhere with `hf download` and copy the cache over, or point at a
   local folder.
3. `ulie serve` makes no network calls at run time. Hash checks use the cached results.

**Related:** [ADR-0014](../adr/0014-deployment-and-hosting.md), [NFR-SC33](../nfr.md), AR-02; section 15.

### UC-12: Configure and check the config
**Users:** operator, engine developer.

1. Set keys by CLI flag, env var or a YAML file with a `version:` key. Precedence: CLI > env >
   file > defaults. Unknown keys are errors.
2. Print the effective config with `ulie serve --print-config` (DP-52; the flag works on every
   command, [section 9](api.md)). The start-up log has the same list with each key's origin.
3. Secrets come only from env vars or files and never appear in any output.

**Related:** [NFR-LG20](../nfr.md), [NFR-S24](../nfr.md), [NFR-LG16](../nfr.md), [NFR-SC17](../nfr.md); [ADR-0013](../adr/0013-configuration-flags-env-yaml.md).

### UC-13: Monitor and debug one request
**Users:** operator.

1. Prometheus scrapes `/metrics` (Must, M2); the shipped Grafana dashboard (Should, M3,
   NFR-M20) shows TTFT, TPOT, queue time, KV usage and errors.
2. A user reports a bad reply and gives the `X-Request-Id` header value.
3. The operator finds the single `request_finished` log line for that ID, with its timestamps
   and finish reason. No prompt text is logged unless the operator opted in.

**Related:** [NFR-M01](../nfr.md), [NFR-M03](../nfr.md), [NFR-M20](../nfr.md), [NFR-LG08](../nfr.md) to [NFR-LG14](../nfr.md); section 12 ([observability](observability.md)).

### UC-14: Stop and restart cleanly
**Users:** operator.

1. Send SIGTERM (or Ctrl-C; or Kubernetes stops the pod).
2. `/ready` turns 503; new requests get 503 `draining`; running ones finish for up to 25 s.
3. ULIE exits 0. A second signal aborts at once.

**Related:** [NFR-R30](../nfr.md), [NFR-R31](../nfr.md), [NFR-R32](../nfr.md), [NFR-LG21](../nfr.md); section 11 ([reliability](reliability.md)).

### UC-15: Back in service after a GPU crash
**Users:** operator.

1. A kernel hits an illegal address (a sticky CUDA error; it cannot be recovered inside the
   process, per [reliability](../research/domains/reliability.md)).
2. `/ready` turns 503; in-flight requests end with an error; the error is logged once.
3. **v0.x:** the process exits non-zero and Docker, systemd or Kubernetes restarts it.
   **v1.0 worker mode (Should):** the front process stays up and restarts the engine worker; a
   crash loop stops after 3 restarts in 5 minutes.

**Related:** [NFR-R04](../nfr.md) to [NFR-R06](../nfr.md), [NFR-R24](../nfr.md) to [NFR-R27](../nfr.md), [NFR-R40](../nfr.md); [ADR-0012](../adr/0012-staged-process-model.md).

### UC-16: GGUF on the CPU, side by side with llama.cpp
**Users:** evaluator, engine developer.

1. Load a Q4_K_M or Q8_0 GGUF file of a supported model on the laptop.
2. Outputs and perplexity match ggml's reference within tolerance.
3. `ulie bench` and `llama-bench` run on the same file and settings; both numbers are published.

**Related:** [NFR-S05](../nfr.md), [NFR-P15](../nfr.md); section 7.

### UC-17: Publish honest benchmarks
**Users:** engine developer, evaluator, reviewer.

1. Fix the workload, SLO and settings and commit them before the run.
2. Run the pinned `vllm bench serve` client against ULIE, vLLM and llama.cpp on the same GPU,
   model, precision and prompts. A `--fake-model` run first checks the client is not the
   bottleneck.
3. Write `results/<version>/` with raw files and `environment.json`. Every NFR-P target is
   listed as met or missed, with the reason.

**Related:** [NFR-P01](../nfr.md) to [NFR-P06](../nfr.md), [NFR-P14](../nfr.md), [NFR-P15](../nfr.md), [NFR-P30](../nfr.md); [benchmark protocol](../design-history/benchmarking.md); section 14 ([testing and benchmarking](testing-and-benchmarking.md)).

### UC-18: Profile a slow step
**Users:** engine developer.

1. Run under Nsight Systems (NVIDIA) or rocprof (AMD). From M3, `--trace-file` (Could,
   NFR-LG27) also writes a Perfetto trace.
2. Engine phases (schedule, prefill, decode, sample) show as named ranges or slices.
3. The developer finds the slow phase and checks it against the roofline numbers.

**Related:** [NFR-M13](../nfr.md), [NFR-M15](../nfr.md), [NFR-LG27](../nfr.md), [NFR-P04](../nfr.md), [NFR-P28](../nfr.md).

### UC-19: Reproduce a result
**Users:** reviewer.

1. Clone; build with the CPU preset; run the tests. All pass on Linux, Windows or macOS with no
   GPU (Tier 1 and Tier 2 CPU).
2. On a rented GPU, one documented command reproduces a published benchmark row within the
   run-to-run spread reported for it.

**Related:** [NFR-SC26](../nfr.md), [NFR-SC28](../nfr.md), [NFR-SC33](../nfr.md), [NFR-P02](../nfr.md); [ADR-0018](../adr/0018-build-and-dependencies.md).

### UC-20: Add a model family
**Users:** contributor, engine developer.

1. Map the new architecture string to the shared Llama-layout builder, or add a builder.
2. Add its config handling and weight-name map, plus a tiny random-weight checkpoint for CI.
3. HF-match tests pass. Only `src/models/`, tests and docs change. First shown with Qwen2.5 at
   M2, re-checked for Llama 3 and Mistral at M4.

**Related:** AR-15, AR-01, AR-06; [ADR-0009](../adr/0009-model-architecture-registry-and-scope.md); section 7.

### UC-21: Add a hardware backend
**Users:** contributor, engine developer.

1. Implement the device interface and register ops for the new device; ops not provided fail
   at load, not silently.
2. Every new kernel is tested against the CPU reference.
3. Nothing above the backend layer changes. AMD (HIP) is the first real proof: compile-only CI
   from M2, a full run on a rented MI300X at M5.

**Related:** AR-01, AR-03, AR-04, AR-07; [NFR-SC30](../nfr.md), [NFR-P21](../nfr.md), [NFR-R41](../nfr.md); [ADR-0005](../adr/0005-backend-abstraction.md), [ADR-0007](../adr/0007-gpu-backend-order-cuda-first-hip-portable.md); section 6.

### UC-22: One host, several GPUs
**Users:** operator.

1. Start one `ulie serve --device cuda:N --port ...` per GPU.
2. Put a reverse proxy or router in front. Each process touches only its own GPU; the prefix
   cache is per process.

**Related:** [NFR-SC01](../nfr.md), [NFR-SC02](../nfr.md), [NFR-SC23](../nfr.md), [NFR-SC25](../nfr.md).

### UC-23: Reasoning output
**Users:** application developer.

1. Send a chat request to a reasoning model (Qwen3-0.6B is one).
2. Text inside `<think>` comes back in `reasoning_content`, apart from `content`, in both
   streaming and non-streaming responses.

**Related:** section 9 ([API](api.md)); [model-architectures](../research/domains/model-architectures.md).

## 3.6 Use cases against the brief's six goals

| Brief goal | Use cases that show it |
|---|---|
| Hardware agnostic | UC-01 (CPU), UC-02 (NVIDIA), UC-08, UC-21 (AMD), UC-19 (Windows, macOS, arm64 CPU) |
| Model agnostic | UC-01, UC-16 (GGUF), UC-20, UC-23 |
| Environment agnostic | UC-10, UC-11, UC-12, UC-19 |
| Performance | UC-04, UC-05, UC-17, UC-18 |
| Production reliability | UC-06, UC-07, UC-09, UC-13, UC-14, UC-15 |
| Extensibility | UC-20, UC-21 |

## 3.7 What can be shown at each milestone

This list is the demo script for each milestone review.

| Milestone | Use cases first shown end to end |
|---|---|
| M1 CPU foundations | UC-01, UC-08 (model cases), UC-09, UC-12, UC-17 (CPU), UC-19 (CPU) |
| M2 GPU and API | UC-02, UC-03 (generate-until), UC-06 (disconnect), UC-08 (device cases), UC-13 (metrics, logs), UC-18 (Nsight), UC-20 (Qwen2.5), UC-21 (HIP build), UC-23 |
| M3 Serving core | UC-04, UC-05, UC-06 (deadlines), UC-07, UC-10, UC-11, UC-13 (dashboard), UC-14, UC-15 (outside restart), UC-17 (vs engines), UC-19 (GPU row), UC-22 |
| M4 Models and optimisation | UC-03 (loglikelihood), UC-16, UC-20 (Llama 3, Mistral) |
| M5 Production and breadth (v1.0) | UC-15 (worker mode), UC-21 (AMD run) |
| after v1.0 | UC-24, UC-25 |

## 3.8 Open points for the owner's review

| Point | Why it matters |
|---|---|
| The "Reviewer" user is a portfolio audience, not an engine user | It shapes the README and results pages; drop it if the owner wants a product-only PRD |
| UC-22 is Should at M3 | It relies on Kaggle 2x T4 being available; if not, it moves to a rented two-GPU box at M5 |
