# Domain 12: Observability and performance monitoring

**Priority:** High · **Status:** ✅ researched 2026-11-24 (draft, awaiting owner review) · **Feeds PRD sections:** Observability; Non-functional

Scope as given: [brief.md, domain 12](../brief.md). This note holds the analysis.

## Plain-English summary
- **Observability = being able to answer "what is the engine doing, and why is it slow?" from outside.** Three tools do this: *metrics* (numbers over time), *logs* (one line per event) and *traces* (the timeline of one request). A fourth, *profilers*, looks inside the GPU kernels during development.
- **Metrics are the must-have.** Every serious engine (vLLM, SGLang, llama.cpp) serves a Prometheus `/metrics` page with TTFT, time per output token, end-to-end latency, queue time, running/waiting requests and KV cache use. We should serve the same set, with the same definitions, so our numbers can be compared with theirs.
- **Percentiles (P50/P95/P99) are not computed in the engine.** The engine records *histograms*; Prometheus/Grafana compute percentiles from them. The benchmark client computes exact percentiles for reports.
- **GPU utilisation, VRAM, power and temperature come from vendor exporters** (NVIDIA DCGM exporter, AMD Device Metrics Exporter, Intel XPU Manager), not from our code. Our engine reports only what it alone knows: KV blocks, its own memory split (weights / KV / workspace), batch sizes and step times.
- **Tracing (OpenTelemetry) is useful but heavy in C++.** Plan for it (record timestamps per request now), add the exporter later as an optional build.
- **Profiling markers are cheap and high-value.** One macro in our code (`TS_RANGE("decode")`) maps to NVTX on NVIDIA, ROCTx on AMD, ITT on Intel, nothing otherwise. Then Nsight Systems / rocprofv3 / VTune show our engine phases on the timeline.
- **Build the small metrics core ourselves** (counters, gauges, histograms, text output: a few hundred lines), keep it behind an interface, and reuse everything else (Prometheus, Grafana, vendor exporters, NVTX, profilers). Confidence: medium-high.

## Questions to answer
- Metric set and exact definitions (brief's table); labels per model, backend, worker
- Prometheus + OpenTelemetry: what goes where
- GPU metrics: DCGM on NVIDIA, ROCm SMI / AMD tools on AMD
- Profiling workflow: Nsight Systems, Nsight Compute, rocprof; markers in our code

## Sources to start from
Primary sources used (all checked 2026-11-24):

| Area | Source |
|---|---|
| vLLM metrics (user list) | <https://docs.vllm.ai/en/latest/usage/metrics.html> |
| vLLM metrics (design doc) | <https://docs.vllm.ai/en/latest/design/metrics.html> |
| SGLang metrics | <https://docs.sglang.io/references/production_metrics.html> |
| SGLang tracing | <https://docs.sglang.io/docs/references/production_request_trace> |
| llama.cpp server metrics | <https://github.com/ggml-org/llama.cpp/blob/master/tools/server/README.md> |
| Prometheus naming | <https://prometheus.io/docs/practices/naming/> |
| Prometheus data model | <https://prometheus.io/docs/concepts/data_model/> |
| Prometheus histograms vs summaries | <https://prometheus.io/docs/practices/histograms/> |
| Prometheus releases | <https://github.com/prometheus/prometheus/releases> |
| OpenTelemetry GenAI metrics | <https://github.com/open-telemetry/semantic-conventions-genai/blob/main/docs/gen-ai/gen-ai-metrics.md> |
| opentelemetry-cpp | <https://github.com/open-telemetry/opentelemetry-cpp> and its releases page |
| prometheus-cpp | <https://github.com/jupp0r/prometheus-cpp> |
| DCGM | <https://docs.nvidia.com/datacenter/dcgm/latest/user-guide/getting-started.html> |
| DCGM exporter | <https://github.com/NVIDIA/dcgm-exporter>, `etc/default-counters.csv` |
| NVML utilisation definition | <https://docs.nvidia.com/deploy/nvml-api/api/structnvmlUtilization__t.html> |
| AMD Device Metrics Exporter | <https://instinct.docs.amd.com/projects/device-metrics-exporter/en/latest/> |
| AMD SMI | <https://rocm.docs.amd.com/projects/amdsmi/en/latest/> |
| ROCprofiler-SDK / rocprofv3 | <https://rocm.docs.amd.com/projects/rocprofiler-sdk/en/latest/> |
| ROCm Systems Profiler (ex-omnitrace) | <https://github.com/ROCm/rocprofiler-systems> |
| NVTX | <https://github.com/NVIDIA/NVTX> |
| Nsight Systems / Compute release notes | <https://docs.nvidia.com/nsight-systems/ReleaseNotes/index.html>, <https://docs.nvidia.com/nsight-compute/ReleaseNotes/index.html> |
| ERR_NVGPUCTRPERM | <https://developer.nvidia.com/ERR_NVGPUCTRPERM> |
| Intel PTI-GPU (unitrace) | <https://github.com/intel/pti-gpu> |
| Intel ITT API | <https://github.com/intel/ittapi> |
| Intel VTune | <https://www.intel.com/content/www/us/en/developer/tools/oneapi/vtune-profiler.html> |
| Intel XPU Manager | <https://github.com/intel/xpumanager> |
| Grafana | <https://github.com/grafana/grafana> |

## Findings

### F1. The metric set used by the mature engines
The brief's table maps almost one-to-one onto what vLLM and SGLang already expose. All names below come from the official docs (checked 2026-11-24).

| Brief metric | vLLM name ([docs](https://docs.vllm.ai/en/latest/usage/metrics.html)) | SGLang name ([docs](https://docs.sglang.io/references/production_metrics.html)) | llama.cpp ([README](https://github.com/ggml-org/llama.cpp/blob/master/tools/server/README.md)) |
|---|---|---|---|
| TTFT | `vllm:time_to_first_token_seconds` (histogram) | `sglang:time_to_first_token_seconds` (histogram) | none (only totals) |
| TPOT | `vllm:request_time_per_output_token_seconds` (histogram, per request) | `sglang:request_time_per_output_token_seconds` (histogram) | none |
| Inter-token latency | `vllm:inter_token_latency_seconds` (histogram, per token event) | `sglang:inter_token_latency_seconds` | none |
| End-to-end latency | `vllm:e2e_request_latency_seconds` | `sglang:e2e_request_latency_seconds` | none |
| Queue time | `vllm:request_queue_time_seconds` (histogram) | none; only `sglang:num_queue_reqs` gauge | `llamacpp:requests_deferred` (gauge) |
| Prefill / decode time | `vllm:request_prefill_time_seconds`, `vllm:request_decode_time_seconds` | not listed | `llamacpp:prompt_seconds_total`, `llamacpp:tokens_predicted_seconds_total` |
| Tokens/sec | derived: `rate(vllm:generation_tokens_total[1m])` | `sglang:gen_throughput` gauge + `sglang:generation_tokens_total` | `llamacpp:predicted_tokens_seconds` |
| Requests/sec | derived: `rate(vllm:request_success_total[1m])` (label `finished_reason`) | derived from e2e histogram `_count` | not listed |
| P50/P95/P99 | computed in PromQL from histograms | same | n/a |
| KV cache use | `vllm:kv_cache_usage_perc` (gauge, 0 to 1) | `sglang:token_usage`, `sglang:num_used_tokens` | `llamacpp:n_tokens_max` |
| Running / waiting | `vllm:num_requests_running`, `vllm:num_requests_waiting` | `sglang:num_running_reqs`, `sglang:num_queue_reqs` | `llamacpp:requests_processing`, `llamacpp:requests_deferred` |
| Preemptions | `vllm:num_preemptions` (counter) | not listed | none |
| Prefix cache | `vllm:prefix_cache_queries`, `vllm:prefix_cache_hits` (counters) | `sglang:cache_hit_rate` (gauge) | none |
| Errors / overload | `vllm:request_success_total{finished_reason}`, `vllm:admission_rejections` | `sglang:frontend_queue_full_total` (Rust frontend) | none |
| GPU util, VRAM | **not exposed** by the engine | not exposed (MFU estimate counters with `--enable-mfu-metrics`) | not exposed |

Observations:
- **Exact definitions matter.** vLLM defines TPOT per request as `(e2e − TTFT) / (output_tokens − 1)` and records 0 for requests with one token or less ([design doc](https://docs.vllm.ai/en/latest/design/metrics.html), checked 2026-11-24). The OpenTelemetry GenAI convention uses the same formula ([gen-ai-metrics.md](https://github.com/open-telemetry/semantic-conventions-genai/blob/main/docs/gen-ai/gen-ai-metrics.md), checked 2026-11-24). Inter-token latency (ITL) is a different thing: one sample per streamed token gap. TPOT and ITL are often confused in blog posts; we should expose both and name them clearly.
- **TTFT starts at the frontend arrival time** in vLLM (design doc above). Queue time, prefill time and decode time partition the request life. We should use the same clock points.
- **No engine exposes GPU utilisation.** All three leave it to vendor tools. vLLM and SGLang add only *model-level* efficiency estimates (MFU counters, opt-in).
- **vLLM keeps changing its list.** It has a deprecation policy: metrics deprecated in X.Y are hidden in X.Y+1 (re-enable with `--show-hidden-metrics-for-version`) and removed in X.Y+2 ([docs](https://docs.vllm.ai/en/latest/usage/metrics.html), checked 2026-11-24). Several old names (`vllm:num_requests_swapped`, `vllm:cpu_cache_usage_perc`, `vllm:avg_prompt_throughput_toks_per_s`) are gone. Lesson: publish a stable, versioned metric list from day one.
- **Labels:** vLLM adds `model_name` to every metric, and the docs refer to an engine index label for multi-engine setups (exact label name `engine`: unverified). SGLang uses `model_name`, plus `is_streaming` on TPOT. Neither has a `backend` label, because each supports one main backend per process.
- **vLLM uses Prometheus' multi-process mode** because its API server and engine cores are separate processes; the design doc notes it uses gauges with value 1 instead of Info metrics "for multiprocess compatibility" (checked 2026-11-24). This is a cost that a one-process design avoids (see R9).

### F2. Prometheus conventions that apply to us
From the [naming guide](https://prometheus.io/docs/practices/naming/) and [data model](https://prometheus.io/docs/concepts/data_model/) (checked 2026-11-24):

| Rule | What it means for us |
|---|---|
| One application prefix | `tinyserve_` (or the final name; see R12) |
| Base units in the name | `_seconds`, `_bytes`; never milliseconds |
| Counters end in `_total` | `tinyserve_generation_tokens_total` |
| Ratios are 0 to 1 with `_ratio` | `tinyserve_kv_cache_usage_ratio` (vLLM's `_perc` breaks this rule) |
| Metadata as `_info` gauge = 1 | `tinyserve_build_info{version,commit,backend}` |
| **Colons are reserved for recording rules**; exporters "SHOULD NOT" use them | vLLM's and SGLang's `vllm:` / `sglang:` prefixes break this. We should use `_`, not copy the colon. |
| Low cardinality labels only | Never put request ids, user ids or prompts in labels |
| UTF-8 names are allowed since Prometheus 3.0 | Still use the classic character set for compatibility (the data model page advises this) |

**Histograms, not summaries.** Summaries compute quantiles inside each process and cannot be aggregated across replicas; averaging them is "statistically meaningless". Classic histograms can be aggregated, but quantile error is bounded by bucket width. The page now says to prefer *native histograms* where available ([histograms practice](https://prometheus.io/docs/practices/histograms/), checked 2026-11-24). Native histograms need the protobuf exposition format; the classic text format only carries classic histograms (from Prometheus docs; exact client-library support in C++: unverified, prometheus-cpp says it removed protobuf support, see F4).

**Bucket boundaries:** the OpenTelemetry GenAI convention gives ready-made ones (checked 2026-11-24):
- `gen_ai.server.time_to_first_token`: 0.001, 0.005, 0.01, 0.02, 0.04, 0.06, 0.08, 0.1, 0.25, 0.5, 0.75, 1, 2.5, 5, 7.5, 10 s
- `gen_ai.server.time_per_output_token`: 0.01, 0.025, 0.05, 0.075, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5, 0.75, 1, 2.5 s
- `gen_ai.server.request.duration`: 0.01 doubling to 81.92 s

These are a sensible default and save us arguing about buckets. CPU decode on a small machine can exceed 2.5 s per token for large models, so we may add a few larger buckets. All GenAI metrics are still **"Development" stability** (not stable) in that repo, so names may change.

**Current Prometheus version:** 3.16.0, released 2026-11-04 ([releases](https://github.com/prometheus/prometheus/releases), checked 2026-11-24). It also has an OTLP receiver, so an OTel-only engine could still feed Prometheus.

### F3. OpenTelemetry: what it offers and what it costs in C++
- **opentelemetry-cpp v1.30.0**, released 2026-10-22, Apache-2.0 ([releases](https://github.com/open-telemetry/opentelemetry-cpp/releases), GitHub API, checked 2026-11-24).
- **Traces, metrics and logs are all marked stable** in the README (checked 2026-11-24).
- **CI-tested platforms:** Ubuntu 22.04/24.04, macOS 14/15, Windows Server 2022/2025 (README, checked 2026-11-24). Supports C++14 to C++23.
- **Exporters in the repo:** `otlp`, `prometheus`, `ostream`, `zipkin`, `etw`, `elasticsearch`, `memory` ([exporters dir](https://github.com/open-telemetry/opentelemetry-cpp/tree/main/exporters), checked 2026-11-24).
- **Cost:** the OTLP exporters pull in protobuf and either gRPC or libcurl (dependency list in `docs/dependencies.md`; exact list not re-read here: unverified). For a one-developer C++ project, gRPC + protobuf is a large build-time and Windows-packaging burden.
- **What the others do with tracing:**
  - vLLM: `--otlp-traces-endpoint` and `--collect-detailed-traces`; spans carry `gen_ai.latency.*` attributes (time in scheduler, model forward, model execute). Detailed traces "may affect performance" ([design doc](https://docs.vllm.ai/en/latest/design/metrics.html), checked 2026-11-24).
  - SGLang: `--enable-trace --otlp-traces-endpoint host:4317`; one request span, a span per thread, slice spans (e.g. "prefill"); trace levels 0–3 changeable at run time; synchronous span creation "can reduce inference throughput at large batch sizes", so it offers an async exporter process ([trace docs](https://docs.sglang.io/docs/references/production_request_trace), checked 2026-11-24).
- **Lesson:** tracing is opt-in in both, has measurable overhead at high batch, and is mostly used across services (router → engine). In a single-binary engine, per-request timestamps in the final log line give most of the value for a fraction of the cost.

### F4. C++ metrics libraries
| Library | Version (checked 2026-11-24) | Licence | Notes |
|---|---|---|---|
| [prometheus-cpp](https://github.com/jupp0r/prometheus-cpp) | v1.3.0, 2024-11-03 (GitHub API) | MIT | C++17. Counter, gauge, histogram, summary. Text format only (protobuf removed). `core` is always built; `pull` (civetweb HTTP server) and `push` (libcurl) are optional CMake options `ENABLE_PULL` / `ENABLE_PUSH` ([CMakeLists.txt](https://raw.githubusercontent.com/jupp0r/prometheus-cpp/master/CMakeLists.txt)). Old benchmark: ~12–13 ns per counter increment, ~120–140 ns per histogram observe (2018 numbers). No release for two years, though the repo still gets commits (last push 2026-09-26). |
| [opentelemetry-cpp](https://github.com/open-telemetry/opentelemetry-cpp) metrics SDK + Prometheus exporter | v1.30.0, 2026-10-22 | Apache-2.0 | Standards-based, one API for metrics and traces. Heavier: SDK views/aggregation layers, more dependencies. |
| Own code | n/a | ours | A registry of atomic counters/gauges and fixed-bucket histograms plus a text serializer. Prometheus' text format is simple and documented. Estimated 300–500 lines with tests (our estimate, not measured). |

Our HTTP server is cpp-httplib (D6), so prometheus-cpp's civetweb `pull` server would be a second HTTP stack. Using prometheus-cpp `core` only, and serving its text output from our own `/metrics` route, avoids that.

### F5. GPU, VRAM and host metrics: vendor tools
**What "GPU utilisation" means.** NVML's `gpu` utilisation is the percent of the sample period (1 s to 1/6 s, product-dependent) in which *one or more kernels* was running ([NVML docs](https://docs.nvidia.com/deploy/nvml-api/api/structnvmlUtilization__t.html), checked 2026-11-24). A GPU running one tiny kernel all the time shows 100 %. It says nothing about how much of the chip is busy. DCGM's profiling fields (SM activity, tensor pipe activity, DRAM activity) are the better signals. This is worth stating in our docs and dashboards: "100 % util" is not "fully used".

| Vendor | Tool | Status (checked 2026-11-24) | Notes |
|---|---|---|---|
| NVIDIA | [DCGM](https://docs.nvidia.com/datacenter/dcgm/latest/user-guide/getting-started.html) + [dcgm-exporter](https://github.com/NVIDIA/dcgm-exporter) | DCGM 4 packaging; Linux only (x86_64, aarch64); all data-center GPUs Kepler+ supported, "limited functionality" on GeForce/Quadro (Maxwell+). Exporter: Apache-2.0, Prometheus text, default port :9400 ([CLI ref](https://docs.nvidia.com/datacenter/dcgm/latest/reference/command-line-reference/dcgm-exporter.html)), Helm chart and Grafana dashboard included. | Default counters on `main` include `DCGM_FI_DEV_GPU_UTIL_RATIO`, `DCGM_FI_DEV_FB_USED_BYTES`, `DCGM_FI_DEV_FB_FREE_BYTES`, `DCGM_FI_DEV_BOARD_POWER_WATTS`, `DCGM_FI_PROF_TENSOR_UTIL_RATIO`, `DCGM_FI_PROF_DRAM_UTIL_RATIO`, `DCGM_FI_DEV_XID_ERROR` ([default-counters.csv](https://raw.githubusercontent.com/NVIDIA/dcgm-exporter/main/etc/default-counters.csv)). Older released versions and most tutorials use names like `DCGM_FI_DEV_GPU_UTIL` and `DCGM_FI_DEV_FB_USED`; which release introduced the new `_RATIO`/`_BYTES` names is unverified. T4 is a data-center GPU so it should be covered, but T4 is not named on the page (unverified). |
| NVIDIA (no DCGM) | NVML (in the driver) / `nvidia-smi` | Always present with the driver | Enough for VRAM used/total, util %, power, temp on Kaggle/Colab where we cannot run DCGM (assumption: no root or host access there; unverified). |
| AMD | [AMD Device Metrics Exporter](https://instinct.docs.amd.com/projects/device-metrics-exporter/en/latest/) | v1.5.4; Apache-2.0; MI2xx/MI3xx need ROCm 6.2+; MI350P and "Radeon AI platform" need ROCm 7.13+; Ubuntu 22.04/24.04; Helm chart | Temperature, utilisation, power, VRAM total/used/free; exact metric names and default port not on the page (unverified). |
| AMD | [AMD SMI](https://rocm.docs.amd.com/projects/amdsmi/en/latest/) | 27.2.0; "successor to ROCm SMI"; C++, Python, Go APIs; Linux bare metal and VM guests, WSL2 experimental | The library an engine would call directly for VRAM/util on AMD. |
| Intel GPU | [XPU Manager](https://github.com/intel/xpumanager) (`xpu-smi`, `xpumd` exporter daemon) | MIT; README lists Arc Pro; examples show Arc B580; active repo | Whether `xpumd` emits Prometheus format directly: unverified. |
| CPU / host | node_exporter (Prometheus project) | not re-checked today | Standard for host CPU/RAM. |

### F6. Profilers and markers
| Vendor | Timeline (whole program) | Kernel deep-dive | Markers API |
|---|---|---|---|
| NVIDIA | **Nsight Systems** 2026.6.1 (page updated 2026-11-04). Pascal and Volta dropped from 2025.4; Turing (T4) not mentioned as dropped ([release notes](https://docs.nvidia.com/nsight-systems/ReleaseNotes/index.html), checked 2026-11-24). Works in Docker (host kernel ≥ 4.3); NVTX trace may fail under seccomp restrictions. | **Nsight Compute** 2026.4.0, adds CUDA 13.5 support ([release notes](https://docs.nvidia.com/nsight-compute/ReleaseNotes/index.html), checked 2026-11-24). Needs GPU performance counter access: root/`CAP_SYS_ADMIN` or driver option `NVreg_RestrictProfilingToAdminUsers=0` ([ERR_NVGPUCTRPERM](https://developer.nvidia.com/ERR_NVGPUCTRPERM)). | **NVTX v3**: header-only, no dependencies, works without the CUDA Toolkit, Windows/Linux, Apache-2.0 with LLVM exceptions. When no tool is attached, calls cost "a few instructions"; `NVTX_DISABLE` compiles them out ([NVTX](https://github.com/NVIDIA/NVTX), checked 2026-11-24). |
| AMD | **rocprofv3** (ROCprofiler-SDK 1.4.2) for traces; **ROCm Systems Profiler** (ex-omnitrace, MIT) for CPU+GPU timeline with sampling and binary instrumentation, Perfetto output. The standalone rocprofiler-sdk and rocprofiler-systems repos are retired; code now lives in [ROCm/rocm-systems](https://github.com/ROCm/rocm-systems) (checked 2026-11-24). | rocprofv3 counter collection, PC sampling, thread trace. Lower overhead than legacy rocprof/rocprofv2 ([comparison](https://rocm.docs.amd.com/projects/rocprofiler-sdk/en/latest/conceptual/comparing-with-legacy-tools.html)). Output: rocpd (SQLite, default), CSV, Perfetto `.pftrace`, OTF2. | **ROCTx** via `rocprofiler-sdk-roctx` (API reference linked from the SDK docs; signatures not re-read: unverified). |
| Intel | **VTune Profiler** 2026: free download, stand-alone or in oneAPI Base Toolkit ([VTune page](https://www.intel.com/content/www/us/en/developer/tools/oneapi/vtune-profiler.html); "free without a licence" is from an Intel forum answer). **unitrace** in [PTI-GPU](https://github.com/intel/pti-gpu) (MIT): Level Zero, OpenCL, SYCL tracing and hardware metrics, Linux and Windows. | VTune GPU offload / hotspots | **ITT API** ([ittapi](https://github.com/intel/ittapi)): dual BSD-3-Clause or GPL-2.0-only; VTune 2026 notes cross-platform ITT reference collector. Whether unitrace reads ITT ranges: unverified. |
| CPU (any) | Linux `perf`, VTune (Intel CPUs; AMD CPU support limited: unverified), Perfetto/Chrome trace viewer for our own trace files | n/a | ITT, or our own trace writer |

**Free-GPU caveat.** On Kaggle and Colab we do not control the driver and probably lack root. Nsight Systems timelines (no counters) are likely to work; Nsight Compute counters are likely to hit `ERR_NVGPUCTRPERM`. Neither was tested for this note: **unverified**. Kernel deep-dives may need a rented VM with root (most GPU clouds give root on a VM; to confirm per provider in domain 1/10).

### F7. Grafana and the local stack
- Grafana is **AGPL-3.0-only** (some parts Apache-2.0) ([repo](https://github.com/grafana/grafana), checked 2026-11-24). Fine for us: we only ship a dashboard JSON file and run Grafana as a separate container; we do not link or modify it.
- SGLang ships `examples/monitoring` with a `docker compose` Prometheus + Grafana stack, and a tracing compose with an OTel Collector + Jaeger ([SGLang docs](https://docs.sglang.io/references/production_metrics.html), checked 2026-11-24). vLLM ships a Grafana dashboard too (referenced in its design doc). Copying this pattern (one compose file, one dashboard) is cheap and demos well in a portfolio.
- The whole stack (engine on CPU + Prometheus + Grafana) runs on the 14 GB laptop, so observability can be developed without a GPU.

## Options

### O-A. How the engine produces metrics
| Option | Effort | Performance | Portability | Learning value | Notes |
|---|---|---|---|---|---|
| A1. Own minimal registry + text exposition | Low–medium (300–500 lines, our estimate) | Best control: atomics on the hot path, no locks, no allocations | Pure C++, no deps, Windows fine | Medium: histogram design, lock-free counters, exposition format | Must write tests against `promtool check metrics` |
| A2. prometheus-cpp `core` only, served by our cpp-httplib | Low | Good (tens to ~100+ ns per observe, 2018 numbers) | vcpkg tested on Linux/macOS/Windows | Low | Slow release cadence (last v1.3.0 in 2024-11); text format only |
| A3. opentelemetry-cpp metrics SDK + Prometheus exporter | Medium–high (build, deps) | Fine, more layers | Tested on Windows/Linux/macOS | Medium (OTel model) | One API for metrics and traces; GenAI names are "Development" stability |
| A4. Python sidecar scrapes engine stats | Medium | Extra hop | Adds Python | Low | Conflicts with D6 for no gain |

### O-B. Tracing
| Option | Effort | Value now | Notes |
|---|---|---|---|
| B1. No tracing; per-request timestamps in a structured finish log line + request id | Very low | Covers single-binary debugging | Can later be turned into spans |
| B2. Own Chrome-trace / Perfetto JSON writer for engine steps (opt-in) | Low | High on CPU/laptop and for teaching; viewable at ui.perfetto.dev | Not distributed tracing; dev tool only |
| B3. opentelemetry-cpp OTLP traces, optional compile flag, W3C `traceparent` from HTTP headers | Medium–high | Needed once there is a router or multiple services | Same model as vLLM and SGLang |

### O-C. Device metrics
| Option | Notes |
|---|---|
| C1. Only vendor exporters | Zero code. But no DCGM on Kaggle/Colab or Windows, and no single dashboard on laptops. |
| C2. Engine reports its own memory accounting (weights / KV / workspace / free) through the backend interface, plus vendor exporters for util/power/temp | Engine knows its allocator; this is portable and exact. Recommended. |
| C3. Engine also polls NVML / AMD SMI / Level Zero Sysman for util and power | Duplicates exporters; adds per-vendor code. Useful only where no exporter can run (Windows, Colab). Optional, later. |

### O-D. Profiling markers
| Option | Notes |
|---|---|
| D1. Call NVTX directly | Simple, but NVIDIA-only names spread through the code. |
| D2. One `TS_RANGE(name)` / `TS_MARK(name)` macro, compiled to NVTX, ROCTx, ITT or no-op per backend build | Tiny, keeps engine code vendor-neutral; matches the backend-abstraction goal. |
| D3. Rely on profilers' automatic API tracing only | Shows kernels but not our phases (schedule, prefill, decode, sample). Weak. |

## Recommendation

**Overall:** metrics first, built small and in-house behind an interface; reuse the ecosystem for storage, dashboards, device telemetry and profiling; defer OpenTelemetry tracing to an optional build. **Confidence: medium-high.** The main uncertainty is A1 vs A2 (both are fine; A1 wins on learning value and zero dependencies, A2 on effort).

### What to measure (v1 metric list)
Names follow Prometheus rules (underscore, units, `_total`), and the part after the prefix copies vLLM where possible, so dashboards port by search-and-replace. Prefix shown as `tinyserve_` until R12 is settled.

| Metric | Type | Definition (clock points) |
|---|---|---|
| `tinyserve_time_to_first_token_seconds` | histogram | HTTP arrival → first output token sent |
| `tinyserve_request_time_per_output_token_seconds` | histogram | (e2e − TTFT) / (output tokens − 1); skip when ≤ 1 token (vLLM records 0; we should skip, and document it) |
| `tinyserve_inter_token_latency_seconds` | histogram | gap between consecutive streamed tokens |
| `tinyserve_e2e_request_latency_seconds` | histogram | arrival → last token / error |
| `tinyserve_request_queue_time_seconds` | histogram | arrival → first scheduled |
| `tinyserve_request_prefill_time_seconds`, `..._decode_time_seconds` | histogram | first scheduled → first token; first token → last |
| `tinyserve_prompt_tokens_total`, `tinyserve_generation_tokens_total` | counter | tokens in / out (tokens/sec = `rate()`) |
| `tinyserve_requests_total{status}` | counter | `ok`, `length`, `cancelled`, `error`, `rejected`, `timeout` (requests/sec and error rate via `rate()`) |
| `tinyserve_num_requests_running`, `tinyserve_num_requests_waiting` | gauge | scheduler state |
| `tinyserve_kv_cache_usage_ratio` | gauge | used blocks / total blocks (0–1) |
| `tinyserve_kv_cache_blocks{state}` | gauge | free / used / cached |
| `tinyserve_num_preemptions_total` | counter | preempted sequences |
| `tinyserve_prefix_cache_queries_total`, `..._hits_total` | counter | when prefix caching lands |
| `tinyserve_engine_step_seconds{phase}` | histogram | one engine iteration: prefill / decode / mixed |
| `tinyserve_batch_size` | histogram | sequences per step |
| `tinyserve_device_memory_bytes{kind}` | gauge | weights / kv / workspace / free, from the backend |
| `tinyserve_build_info{version,commit,backend,device}` | gauge = 1 | what is running |

**Labels on every series:** `model_name`, `backend` (cuda / hip / cpu / …), `device` (index), `worker` (replica or process id; constant `0` in the one-process design). This meets the brief's "per model, backend and worker" at low cardinality. **Buckets:** start from the OTel GenAI boundaries (F2), extended upwards for CPU.

**Percentiles:** from histograms in PromQL (`histogram_quantile(0.99, sum by (le, model_name) (rate(..._bucket[5m])))`). Benchmark reports use exact percentiles from the client (domain 14), not the histograms.

**Overhead budget:** keep the draft PRD's "< 1 % of step time" target; observe() calls happen once per request event or once per step, never per kernel. Verify with metrics on/off in the benchmark harness.

### Reuse / abstract / build
| Component | Approach | Choice | Why |
|---|---|---|---|
| Metrics registry + exposition | **Build** (behind a `Metrics` interface) | Own atomic counters/gauges/histograms + Prometheus text writer; fallback: prometheus-cpp `core` | Small, zero deps, hot-path control, learning value; interface keeps an OTel swap open |
| `/metrics` HTTP route | Reuse | cpp-httplib (already chosen, D6) | No second HTTP stack |
| Metric names / definitions | Reuse (conventions) | Prometheus naming + vLLM suffixes + OTel GenAI formulas/buckets | Comparability with vLLM/SGLang numbers (R13) |
| Time-series storage, alerting | Reuse | Prometheus 3.x | Standard; free |
| Dashboards | Reuse + build a JSON | Grafana, one dashboard file in `deploy/` | Portfolio demo; AGPL not an issue as a separate container |
| Device telemetry (util, power, temp) | Reuse | DCGM exporter (NVIDIA), AMD Device Metrics Exporter, Intel XPU Manager, node_exporter | Vendors maintain them; engines don't do this |
| Engine memory accounting | Build (abstract in backend) | `Backend::memory_stats()` → `device_memory_bytes{kind}` | Only the engine knows weights/KV/workspace split |
| Direct NVML / AMD SMI polling | Defer | Optional backend hook for places with no exporter (Windows, Colab) | Duplicates exporters |
| Structured logs with request id | Build | JSON lines, one finish line per request with all timings | Cheap; gives most of tracing's value |
| Distributed tracing | Defer (abstract now) | opentelemetry-cpp OTLP as an optional CMake flag; propagate `traceparent` | Heavy deps; needed only with a router/multi-service |
| Engine-step trace file | Build (Could) | Chrome/Perfetto JSON writer, opt-in | Works on CPU/laptop; great for learning and debugging the scheduler |
| Profiling markers | Abstract | `TS_RANGE` macro → NVTX v3 / ROCTx / ITT / no-op; the vendor implementations live under `src/backends/` so NFR-X6 (no vendor headers elsewhere) holds | Vendor-neutral engine code |
| Profilers | Reuse | Nsight Systems + Compute, rocprofv3 + ROCm Systems Profiler, VTune / unitrace, Linux perf | Free, mature; never build |
| Local demo stack | Reuse | docker compose: engine + Prometheus + Grafana (+ Jaeger later) | Same pattern as SGLang's `examples/monitoring` |

### Profiling workflow (development, not production)
1. Laptop (CPU): `perf` / VTune hotspots; our Perfetto step trace for scheduler behaviour.
2. Kaggle/Colab T4: `nsys profile` timeline with our NVTX ranges (check counter access early; unverified).
3. Rented VM with root, when a kernel needs a deep-dive: `ncu` on chosen kernels (`--kernel-name`, few launches; it replays kernels and is slow).
4. AMD (rented, later): `rocprofv3 --kernel-trace --marker-trace` (flag names unverified), view `.pftrace` in Perfetto.

## Impact on the PRD
**Change** (draft [prd/observability.md](../../prd/observability.md)):
- Rename metrics to the table above: keep the `tinyserve_` prefix, add vLLM-style suffixes (`time_to_first_token_seconds`, `request_queue_time_seconds`, `kv_cache_usage_ratio`), add units in names. Split TPOT and ITL explicitly and write the formulas into the PRD.
- Labels: replace "`model` and `device`" with `model_name`, `backend`, `device`, `worker`, matching the brief.
- Add `tinyserve_requests_total{status}` values `timeout` and `length`; add `request_prefill_time_seconds` / `request_decode_time_seconds`.
- Fix bucket boundaries in the PRD (OTel GenAI defaults + CPU extension) so dashboards and tests agree.

**Add:**
- FR: the metric list is versioned and documented; renames follow a deprecation policy (vLLM's X.Y → hidden → removed is a good model).
- FR: `Backend::memory_stats()` in the backend interface (feeds domain 1 / architecture).
- FR: `TS_RANGE` marker macro with NVTX / ROCTx / ITT / no-op implementations (replaces the NVTX/roctx wording in FR-O4).
- FR (Could): `--trace-file` writes a Perfetto/Chrome trace of engine steps.
- FR (Should): `deploy/monitoring/` docker compose with Prometheus + Grafana + dashboard JSON (move FR-O7 from Could to Should: cheap and high portfolio value).
- NFR: metrics overhead < 1 % of step time, measured on/off.
- Docs: a short "what GPU utilisation does and doesn't mean" note.

**Keep:** FR-O3/O5/O6 (structured logs, finish line, prompts off by default). FR-O8 OTel traces stays "Later", now specified as an optional build with W3C `traceparent` propagation.

**Drop:** nothing.

**Risks:**
- Nsight Compute counter access on Kaggle/Colab may be blocked (unverified) → budget a small amount of rented-VM time for kernel work.
- DCGM metric names changed between exporter versions (`_RATIO`/`_BYTES` on `main`); dashboards must pin an exporter version.
- OTel GenAI conventions are "Development" stability; copy formulas, not a promise of stable names.
- AMD and Intel exporter details (metric names, ports) not verified; check when those backends start.

**Open questions:**
- Final prefix depends on R12 (name).
- A1 (own registry) vs A2 (prometheus-cpp core): owner preference on learning vs effort.
- Do we want an OTLP push path (Prometheus 3 OTLP receiver) instead of pull for Kubernetes later? Decide in domain 10.
