# 12. Observability

**Status:** 🟢 v1.0 draft, 2026-11-24, accepted pending owner review · **Built from:** [observability research](../research/domains/observability.md), [recommended-stack](../research/recommended-stack.md) section 10, [inference-fundamentals](../research/domains/inference-fundamentals.md) F5, [ADR-0019](../adr/0019-observability-metrics-and-profiling-markers.md), [ADR-0020](../adr/0020-security-model.md), [D21](../decisions.md), [NFRs](../nfr.md) sections 3 and 4

> **Amendment 2026-11-30 (Santhosh; D23-D35).** This PRD is now a detailed requirements reference under the doc freeze ([D25](../decisions.md)). Where it disagrees with the December plan, the plan wins: v0.1.0 scope and dates are in [plan/scope.md](../plan/scope.md) and [plan/timeline.md](../plan/timeline.md) ([D26](../decisions.md)); M1-M5 are now the long-term [roadmap](../plan/roadmap.md).

## 12.1 What this section is

Observability means we can answer "what is the engine doing, and why is it slow?" from outside the process ([observability](../research/domains/observability.md), summary). ULIE uses four tools for this:

| Tool | What it answers | Where it lives in ULIE |
|---|---|---|
| Metrics | Numbers over time: latency, throughput, queue, KV use | Prometheus text on `/metrics` |
| Logs | One line per event; one finish line per request | JSON lines on stderr |
| Profiling markers | Which engine phase a GPU or CPU timeline slice belongs to | `ULIE_RANGE` / `ULIE_MARK` macro |
| Traces | The timeline of one request across services | **Deferred** to an optional build after v1.0 |

**This section owns no requirement IDs.** Every observability requirement is defined once in [nfr.md](../nfr.md):

- Logging: NFR-LG01 to NFR-LG28, in [nfr.md section 3](../nfr.md#3-logging).
- Monitoring, metrics, health probes and profiling: NFR-M01 to NFR-M24, in [nfr.md section 4](../nfr.md#4-monitoring-and-observability).

The tables below are a short index of those IDs, grouped for a PRD reader. Priority, verification and milestone are copied from nfr.md. **If this page and nfr.md disagree, nfr.md wins.** The full metric list, the server-side metric definitions and the histogram buckets are also in [nfr.md section 4](../nfr.md#4-monitoring-and-observability) and are not repeated here.

## 12.2 In short

- **Metrics are the must-have.** vLLM, SGLang and llama.cpp all serve a Prometheus `/metrics` page with the same core set. We serve the same set ([observability](../research/domains/observability.md) F1).
- **Same names as vLLM.** Every metric except `ulie_requests_total` (see [open points](#127-open-points-for-owner-review)) is the vLLM name with `ulie_` in place of `vllm:`. Dashboards port by search-and-replace, and our numbers compare with theirs ([ADR-0019](../adr/0019-observability-metrics-and-profiling-markers.md) decision 2).
- **Own small registry, no new dependency.** Atomic counters, gauges, fixed-bucket histograms and a text writer, served by our existing HTTP server. prometheus-cpp `core` is the fallback ([ADR-0019](../adr/0019-observability-metrics-and-profiling-markers.md) decision 1; [observability](../research/domains/observability.md) F4).
- **No percentiles in the engine.** The engine records histograms. Prometheus computes P50/P95/P99. Benchmark reports use exact client-side percentiles ([observability](../research/domains/observability.md), summary; [benchmarking](../design-history/benchmarking.md)).
- **The engine reports only what it alone knows.** Requests, tokens, KV blocks, step times and its own memory split. GPU utilisation, power and temperature come from vendor exporters ([observability](../research/domains/observability.md) F5).
- **One macro for profiling markers.** It compiles to NVTX v3, ROCTx, ITT or nothing, so engine code stays vendor-neutral ([observability](../research/domains/observability.md) F6, option O-D).
- **One JSON finish line per request** holds all its timestamps. In one binary, this gives most of what tracing would, for much less cost ([observability](../research/domains/observability.md) F3).
- **No prompt text in logs, labels or error bodies by default** ([security](../research/domains/security-and-supply-chain.md) F7; [ADR-0020](../adr/0020-security-model.md)).
- **Differs from the brief:** OpenTelemetry tracing is deferred to after v1.0 ([D21](../decisions.md)). Owner to confirm (see [open points](#127-open-points-for-owner-review)).

## 12.3 How the brief's metrics are covered

The brief asks for ten metrics, "per model, backend and worker" ([brief](../research/brief.md), domain 12).

| Brief metric | How ULIE provides it | Requirement |
|---|---|---|
| TTFT | `ulie_time_to_first_token_seconds` histogram | NFR-M03, NFR-M04 |
| TPOT | `ulie_request_time_per_output_token_seconds` histogram; TPOT = (e2e − TTFT) ÷ (output tokens − 1) | NFR-M03, NFR-M04 |
| Tokens/sec | `rate()` over `ulie_generation_tokens_total` and `ulie_prompt_tokens_total` in PromQL | NFR-M03 |
| Requests/sec | `rate()` over `ulie_requests_total` | NFR-M03 |
| P50/P95/P99 | Computed by Prometheus from histograms; exact values from the benchmark client | NFR-M06 |
| GPU utilisation | Vendor exporters (DCGM exporter, AMD Device Metrics Exporter), shown on the dashboard | NFR-M17, NFR-M18, NFR-M19 |
| VRAM utilisation | `ulie_device_memory_bytes{kind}` from `Backend::memory_stats()`, plus vendor exporters | NFR-M08, NFR-M17 |
| KV cache utilisation | `ulie_kv_cache_usage_ratio`, `ulie_kv_cache_blocks{state}` | NFR-M03, NFR-M07 |
| Queue time | `ulie_request_queue_time_seconds`; `queue_ms` on the finish line | NFR-M04, NFR-LG11 |
| Error rate | `ulie_requests_total{status}` and `ulie_request_rejections_total{reason}` | NFR-M03 |
| "Per model, backend and worker" | Labels `model_name`, `backend`, `device`, `worker` on every series and every request log line | NFR-M03, NFR-LG09 |
| "Prometheus + OpenTelemetry" | Prometheus in v1.0. OpenTelemetry after v1.0, as an optional build | NFR-M01, NFR-M22 |

## 12.4 Build, reuse or defer

From [recommended-stack](../research/recommended-stack.md) section 10 and [ADR-0019](../adr/0019-observability-metrics-and-profiling-markers.md).

| Part | Choice | Why |
|---|---|---|
| Metrics registry and text writer | Build (behind a `Metrics` interface) | No dependency; hot path under our control; a few hundred lines (estimate) |
| Metric names and definitions | Reuse vLLM / Prometheus / OTel GenAI conventions | Numbers stay comparable |
| Engine memory accounting | Build (`Backend::memory_stats()`) | Works where DCGM cannot run (Kaggle, Windows, CPU) |
| Logging library | Reuse spdlog, pinned ([ADR-0018](../adr/0018-build-and-dependencies.md)) | MIT; async mode keeps the hot path free |
| Profiling markers | Abstract (one macro over NVTX v3 / ROCTx / ITT / no-op) | Engine code stays vendor-neutral |
| Profilers | Reuse Nsight Systems / Compute, rocprofv3, VTune, perf | Never worth building |
| Device telemetry | Reuse DCGM exporter, AMD Device Metrics Exporter, node_exporter | No engine collects this itself |
| Storage and dashboards | Reuse Prometheus 3.x + Grafana in separate containers | Free, standard, good demo |
| Step trace (Chrome/Perfetto JSON) | Build, opt-in | Debugs the scheduler on the laptop |
| OpenTelemetry tracing | Defer to after v1.0 | opentelemetry-cpp pulls in protobuf plus gRPC or curl ([observability](../research/domains/observability.md) F3) |

## 12.5 Requirements index

Columns: ID | Requirement (summary) | Priority | How verified | First milestone | Source. Milestones M1 to M5 are defined in [nfr.md](../nfr.md#milestones) and [milestones](milestones.md). A later milestone in brackets is when the full target is checked.

### Metrics endpoint, registry and names

| ID | Requirement (summary) | Priority | How verified | First milestone | Source |
|---|---|---|---|---|---|
| NFR-M01 | `/metrics` serves Prometheus text through our own HTTP server; no second HTTP stack; access follows NFR-S13 | Must | `promtool check metrics` on a scrape in CPU CI | M2 | [ADR-0019](../adr/0019-observability-metrics-and-profiling-markers.md); [observability](../research/domains/observability.md) F4 |
| NFR-M02 | Own registry behind a `Metrics` interface; prometheus-cpp `core` as fallback | Must | Unit tests: exact concurrent increments, consistent histogram series, `promtool` passes | M1 | [ADR-0019](../adr/0019-observability-metrics-and-profiling-markers.md) |
| NFR-M03 | Names, types and units exactly as the nfr.md metric list; labels `model_name`, `backend`, `device`, `worker` on every series | Must | Golden test against a checked-in name/type/label list | M2 (list grows at M3) | [observability](../research/domains/observability.md) F1, F2 |
| NFR-M04 | TTFT, TPOT, ITL, E2E, queue, prefill and decode follow the definitions table; TPOT skips requests with 1 token or fewer | Must | Fake-clock unit tests; cross-check with `vllm bench serve`, medians within one bucket width | M2 (unit), M3 (cross-check) | [inference-fundamentals](../research/domains/inference-fundamentals.md) F5; [ADR-0019](../adr/0019-observability-metrics-and-profiling-markers.md) |
| NFR-M05 | Low-cardinality labels with no user content (no request ids, keys, prompt text or paths) | Must | Series count unchanged after 1,000 distinct requests; canary run | M2 | [security](../research/domains/security-and-supply-chain.md) F7 |
| NFR-M06 | No percentiles and no Prometheus summaries in the engine | Must | Code review; `promtool` shows no `summary` type | M2 | [observability](../research/domains/observability.md), summary |
| NFR-M07 | KV block accounting holds: free + used + cached = total, after every step, drain, cancel, timeout and disconnect | Must | Fuzzed trace-replay test; same assertion in cancel/timeout/disconnect and load tests | M3 | [reliability](../research/domains/reliability.md) |
| NFR-M08 | Every backend implements `Backend::memory_stats()` feeding `ulie_device_memory_bytes` | Must | T4: sum within 5 % of NVML total; CPU: weights within 5 % of file size | M2 | [observability](../research/domains/observability.md) F5 |
| NFR-M12 | Metrics cost < 1 % of step time; `observe()` takes no lock, allocates nothing, is never per kernel; a scrape never blocks the engine | Must | On/off benchmark on REF-T, 3 runs each; `observe()` microbenchmark | M3 | [observability](../research/domains/observability.md); [benchmarking](../design-history/benchmarking.md) |
| NFR-M21 | Metric list is versioned; renames follow deprecate → hide → remove over three releases | Should | Golden test fails on undocumented change; release-notes check | M3 | [observability](../research/domains/observability.md) F1 (vLLM policy) |

### Health and readiness

| ID | Requirement (summary) | Priority | How verified | First milestone | Source |
|---|---|---|---|---|---|
| NFR-M09 | `/health` is liveness: 200 while the front end is alive, including during load; no GPU work; stays 200 while a worker restarts | Must | Integration test per state; M5 `kill -9` the worker | M2 (one-process), M5 (worker mode) | [reliability](../research/domains/reliability.md) F4; [ADR-0012](../adr/0012-staged-process-model.md) |
| NFR-M10 | `/ready` is readiness: 200 only when loaded, warmed up, alive, not draining, not crash-looping; else 503 with the state name | Must | Integration tests during load, drain and after an injected fatal error | M2 | [reliability](../research/domains/reliability.md) |
| NFR-M11 | `/health` and `/ready` need no API key; p99 ≤ 100 ms with 100 concurrent streams (our own target) | Must | Probe loop during a saturation run | M3 | Own proposal; confirm at M3 |

### Profiling markers

| ID | Requirement (summary) | Priority | How verified | First milestone | Source |
|---|---|---|---|---|---|
| NFR-M13 | One `ULIE_RANGE` / `ULIE_MARK` macro → NVTX v3, ROCTx or no-op; covers `schedule`, `prepare_inputs`, `prefill`, `decode`, `sample`, `detokenize`; can be compiled out | Must | `nsys profile` on a Kaggle T4 shows the ranges | M2 | [observability](../research/domains/observability.md) F6, O-D; [ADR-0019](../adr/0019-observability-metrics-and-profiling-markers.md) decision 5 |
| NFR-M14 | Vendor marker and telemetry headers only under `src/backends/` and `src/kernels/` (rule AR-01) | Must | CI include check | M1 | [ADR-0019](../adr/0019-observability-metrics-and-profiling-markers.md); [architecture](architecture.md) |
| NFR-M15 | ROCTx markers appear in AMD profiler output | Should | HIP compile-only CI (M2); `rocprofv3` on a rented MI300X (M5) | M2 (build), M5 (run) | [observability](../research/domains/observability.md) F6 |
| NFR-M16 | ITT (VTune) implementation of the macro for CPU profiling | Could | VTune timeline on the laptop shows the ranges | M4 | [observability](../research/domains/observability.md) F6 |

### Device telemetry and dashboards

| ID | Requirement (summary) | Priority | How verified | First milestone | Source |
|---|---|---|---|---|---|
| NFR-M17 | GPU utilisation, power, temperature and ECC/XID from pinned vendor exporters (DCGM, AMD, node_exporter), not the engine | Should | Compose on a rented NVIDIA GPU; device panels show data | M3 | [observability](../research/domains/observability.md) F5 |
| NFR-M18 | AMD Device Metrics Exporter in the same compose and dashboard; names checked when AMD work starts | Should | Run on a rented MI300X | M5 | [observability](../research/domains/observability.md) F5 |
| NFR-M19 | Docs say NVML "GPU utilisation" means "a kernel was running"; dashboard prefers DCGM profiling fields | Should | Doc review; panel titles | M3 | [observability](../research/domains/observability.md) F5 |
| NFR-M20 | `deploy/monitoring/`: compose (ULIE + Prometheus 3.x + Grafana) and one dashboard JSON; runs on the laptop CPU | Should | CI smoke test queries every panel's expression | M3 | [observability](../research/domains/observability.md) F7; [ADR-0019](../adr/0019-observability-metrics-and-profiling-markers.md) decision 8 |

### Logging: format, levels and cost

| ID | Requirement (summary) | Priority | How verified | First milestone | Source |
|---|---|---|---|---|---|
| NFR-LG01 | Every log line is one JSON object on stderr; stdout is left for CLI output | Must | Parse every line as JSON; CLI stdout holds only text | M1 | [ADR-0019](../adr/0019-observability-metrics-and-profiling-markers.md) decision 6 |
| NFR-LG02 | Fields `ts`, `level`, `event`, `msg`, `component` on every line | Must | Schema test on lines from every component | M1 | [ADR-0019](../adr/0019-observability-metrics-and-profiling-markers.md) |
| NFR-LG03 | Five levels, default `info`, set through `log.level` with the usual config precedence | Must | Level filter and precedence tests | M1 | [D18](../decisions.md); [ADR-0013](../adr/0013-configuration-flags-env-yaml.md) |
| NFR-LG04 | `log.format: text` for terminals, same fields as JSON | Should | Same event in both formats has the same values | M1 | Own design choice |
| NFR-LG05 | Log schema versioned and documented; same deprecation policy as metrics | Should | Docs review; schema snapshot test | M3 | [licensing](../research/domains/licensing-and-maintainability.md) |
| NFR-LG06 | Logging never blocks the decode loop; bounded async queue drops and counts when full | Should | Slow-sink test; `ulie_log_dropped_total` rises | M3 | [ADR-0018](../adr/0018-build-and-dependencies.md) (spdlog) |
| NFR-LG07 | `info` logging costs < 1 % of throughput versus `error` only | Should | On/off benchmark at 64 users per the protocol | M3 | [observability](../research/domains/observability.md), impact on the PRD |

### Logging: request fields and the finish line

| ID | Requirement (summary) | Priority | How verified | First milestone | Source |
|---|---|---|---|---|---|
| NFR-LG08 | Every request gets a `request_id`, returned in `X-Request-Id` and as the response `id`; safe client ids reused | Must | Integration test: header, body and logs match | M2 | [api-and-serving](../research/domains/api-and-serving.md) |
| NFR-LG09 | Request log lines carry `request_id`, `model_name`, `backend`, `device`, `worker` (same names as metric labels) | Must | Integration test on all lines for one request | M2 | [ADR-0019](../adr/0019-observability-metrics-and-profiling-markers.md) decision 3 |
| NFR-LG10 | Exactly one `request_finished` line per request, for any finish reason, with tokens, status and finish reason | Must | Test per finish reason (stop, length, timeout, abort, error) | M2 (`cached_tokens`, `preemptions` from M3) | [ADR-0019](../adr/0019-observability-metrics-and-profiling-markers.md) decision 6 |
| NFR-LG11 | Finish line holds raw timestamps and derived `queue_ms`, `ttft_ms`, `tpot_ms`, `e2e_ms`; the input for future spans | Must | Derived values match timestamps; medians agree with `/metrics` within one bucket | M2 (match with metrics from M3) | [observability](../research/domains/observability.md) F3, B1 |
| NFR-LG12 | A failed request logs its cause once at `error`; the client error body has no request content | Must | Fault-injection test | M2 | [reliability](../research/domains/reliability.md); [security](../research/domains/security-and-supply-chain.md) F5 |
| NFR-LG13 | Unknown request fields logged at `debug` by name only | Should | Integration test at `debug` and `info` | M2 | [api-and-serving](../research/domains/api-and-serving.md) |

### Logging: privacy and secrets

| ID | Requirement (summary) | Priority | How verified | First milestone | Source |
|---|---|---|---|---|---|
| NFR-LG14 | By default no prompt text, output text, prompt token ids, or tool/schema content anywhere: logs, traces, error bodies, crash output, labels | Must | Canary marker at `trace` level, grep everything | M2 | [security](../research/domains/security-and-supply-chain.md) F7; [ADR-0020](../adr/0020-security-model.md) decision 8 |
| NFR-LG15 | `--log-prompts` opt-in, text cut to `log.prompts_max_chars`, start-up `warn` while on | Should | Opt-in, cut and warning tests | M2 | [security](../research/domains/security-and-supply-chain.md) F7 |
| NFR-LG16 | API keys, HF token and other secrets never logged; `Authorization` header always stripped | Must | Canary secrets from env and file, grep all logs | M1 (HF token); M2 (API keys) | [security](../research/domains/security-and-supply-chain.md) F5, F8; [ADR-0020](../adr/0020-security-model.md) |

### Logging: start-up, lifecycle and volume

| ID | Requirement (summary) | Priority | How verified | First milestone | Source |
|---|---|---|---|---|---|
| NFR-LG17 | One `startup` line: version, commit, build, backends, CPU features, devices | Must | CPU CI; manual T4 check at M2 | M1 (devices from M2) | [observability](../research/domains/observability.md) |
| NFR-LG18 | One `model_loaded` line with the **effective** backend, device, dtypes, quant, load time, memory split; any change from the request is a `warn` | Must | BF16-on-T4 test with and without `--allow-fallback` | M1 (memory split and fallback from M2) | [reliability](../research/domains/reliability.md); [recommended-stack](../research/recommended-stack.md) |
| NFR-LG19 | `model_loaded` includes the model licence when found; logged, not enforced | Should | Qwen3 model and a model with no licence | M4 | [security](../research/domains/security-and-supply-chain.md), proposal 10 |
| NFR-LG20 | One `effective_config` line: every key, value and source; secrets shown as `"***"` | Must | Precedence test; canary secret absent | M1 | [deployment](../research/domains/deployment-and-environments.md); [D18](../decisions.md) |
| NFR-LG21 | `ready`, `shutdown` (with reason) and fatal `error` lines | Must | SIGTERM-during-load test; fault injection | M2 | [ADR-0012](../adr/0012-staged-process-model.md) |
| NFR-LG22 | Deprecated keys, flags and env vars log one `warn` at start naming the replacement | Should | Test with a key marked deprecated | M5 | [licensing](../research/domains/licensing-and-maintainability.md) |
| NFR-LG23 | At `info`: one line per good request, at most two per failed request, fixed start-up block | Must | 1,000-request load test | M2 | Own design choice |
| NFR-LG24 | Repeated `warn`/`error` events rate-limited to 1 per second with a `suppressed` count; finish lines never limited | Should | Burst unit test | M3 | Own design choice |
| NFR-LG25 | `debug` and `trace` work while serving; `trace` step lines ≤ ~200 bytes, counts only | Should | Line-size test; canary at `trace` | M3 | Own design choice |
| NFR-LG26 | The engine does not rotate or ship log files; Docker, systemd or Kubernetes do | Won't | Deployment guide shows Docker `json-file` options | M2 | [D19](../decisions.md) |

### Step trace, tracing and out of scope

| ID | Requirement (summary) | Priority | How verified | First milestone | Source |
|---|---|---|---|---|---|
| NFR-LG27 | `--trace-file` writes an opt-in Chrome/Perfetto JSON trace of engine steps; works on CPU; no request content | Could | Loads in Perfetto's trace processor; canary grep | M3 | [observability](../research/domains/observability.md) B2; [ADR-0019](../adr/0019-observability-metrics-and-profiling-markers.md) decision 7 |
| NFR-LG28 | Step trace capped by `trace.max_steps` / `trace.max_mb`; closed cleanly with a `warn` | Could | Long-run cap test | M3 | Own design choice |
| NFR-M22 | OpenTelemetry tracing (OTLP, W3C `traceparent`) as an optional CMake flag, off by default. **Differs from the brief** | Later | Spans in Jaeger in the compose example | after v1.0 | [D21](../decisions.md); [observability](../research/domains/observability.md) F3 |
| NFR-M23 | Direct NVML / AMD SMI polling by the engine where no exporter runs (Windows, Colab) | Later | Gauges match `nvidia-smi` within 5 % | after v1.0 | [observability](../research/domains/observability.md) F5 |
| NFR-M24 | Engine computes GPU utilisation, power or temperature itself in v1 | Won't | n/a (covered by NFR-M17) | n/a | [observability](../research/domains/observability.md) F5 |

### Related requirements owned elsewhere

| ID | Topic | Owner |
|---|---|---|
| NFR-S13 | Who may read `/metrics` (API key when keys are set) | [nfr.md section 2](../nfr.md#2-security-and-auth); [security](security.md) |
| NFR-R15 | Effective backend, device and dtypes in the log, `/v1/models` and `ulie_engine_info` | [nfr.md section 5](../nfr.md#5-error-handling-and-reliability); [reliability](reliability.md) |
| NFR-R33 | Watchdog reads the `ulie_engine_last_step_timestamp_seconds` heartbeat | [nfr.md section 5](../nfr.md#5-error-handling-and-reliability) |
| AR-01 | No vendor headers outside `src/backends/` and `src/kernels/` | [architecture](architecture.md) |
| Client-side TTFT/TPOT, goodput, published numbers | Benchmark metrics, not engine metrics | [nfr.md section 1](../nfr.md#1-performance); [performance](performance.md); [benchmarking](../design-history/benchmarking.md) |

## 12.6 What is observable at each milestone

| Milestone | What a user can see |
|---|---|
| M1 (CPU foundations) | JSON logs with `startup`, `model_loaded` and `effective_config` lines; metrics registry unit-tested; secrets never logged; vendor-header rule in CI |
| M2 (GPU and API) | `/metrics` with TTFT, TPOT, ITL, E2E, tokens, requests, memory split, build and engine info; `/health` and `/ready`; one finish line per request; canary privacy test; NVTX ranges in Nsight Systems on a Kaggle T4 |
| M3 (serving core) | Queue, prefill, decode, KV, prefix cache, preemption, step and batch metrics; KV accounting invariant; < 1 % overhead checked; cross-check against `vllm bench serve`; Prometheus + Grafana compose and dashboard; optional step trace |
| M4 (models and optimisation) | Licence in `model_loaded`; optional ITT markers for VTune |
| M5 (production, v1.0) | Worker-mode health and `ulie_worker_restarts_total`; ROCTx and AMD exporter on a rented MI300X; deprecation warnings |
| after v1.0 | OpenTelemetry tracing (optional build); direct NVML / AMD SMI polling |

## 12.7 Open points for owner review

| Item | Note | Source |
|---|---|---|
| OpenTelemetry deferred | Differs from the brief's "Prometheus + OpenTelemetry". Finish-line timestamps (NFR-LG11) keep the door open; Prometheus 3's OTLP receiver gives a push path later | [D21](../decisions.md); [ADR-0019](../adr/0019-observability-metrics-and-profiling-markers.md) |
| TPOT for single-token requests | We skip them; vLLM records 0. Documented difference | [ADR-0019](../adr/0019-observability-metrics-and-profiling-markers.md) |
| `ulie_requests_total{status}` | The one deliberate rename from vLLM (`request_success_total{finished_reason}`), apart from `_ratio`. It also counts failures | [observability](../research/domains/observability.md), recommendation |
| Profiler access on Kaggle | Nsight Systems likely works; Nsight Compute counters may be blocked. Kernel deep-dives may need a rented VM with root. Unverified | [observability](../research/domains/observability.md) F6 |
| Our own numbers | Health p99 ≤ 100 ms, extra bucket edges, `ulie_device_oom_total`, log volume limits, 2,000-character prompt cut, 1 line/s rate limit, trace caps. No research source; confirm at M3 | [nfr.md](../nfr.md) sections 3 and 4 |

## 12.8 Links

- [nfr.md section 3, logging](../nfr.md#3-logging) and [section 4, monitoring and observability](../nfr.md#4-monitoring-and-observability): the source of truth for every ID above
- [ADR-0019](../adr/0019-observability-metrics-and-profiling-markers.md): metrics registry, names, markers, logs, tracing decision
- [observability research](../research/domains/observability.md): findings F1-F7, options, metric list
- [recommended-stack](../research/recommended-stack.md) section 10
- [vLLM](../research/engines/vllm.md) and [SGLang](../research/engines/sglang.md) teardowns: their metrics and tracing
