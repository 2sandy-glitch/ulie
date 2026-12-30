# Module: observability

**Owner:** Santhosh · **Status:** in progress (T18 built) · **Last updated:** 2026-12-07 · **Applies to:** v0.1.0 (December 2026)

Folder: `src/observability/`. Part of [architecture v2](../README.md).

## Purpose

Let Santhosh and operators see what ULIE is doing: logs, metrics, health, and markers for
profilers. Nothing here may slow the engine thread noticeably.

## Responsibilities

| Area | What it does |
|---|---|
| Logs | JSON lines through core logging; one finish line per request with timestamps (arrival, first token, finish), token counts, finish reason. No prompt text by default |
| Metrics registry | Atomic counters, gauges and fixed-bucket histograms; Prometheus text on `/metrics` |
| Metric names | `ulie_` prefix; vLLM-style names where they exist (TTFT, inter-token latency, running and waiting requests, KV usage) so dashboards carry over |
| Labels | From a closed enum only (model, backend, device); never from request input |
| Fallback counters | One counter per op fallback chosen at load (see [ops-registry](ops-registry.md)) |
| Memory accounting | Weights, KV, workspace and free bytes from `Device::memory_stats()` |
| Health | `/health` and `/ready` state |
| Profiling markers | `ULIE_RANGE("name")` maps to NVTX or ROCTx in GPU builds, nothing otherwise |

## Interface sketch

```cpp
class Metrics {
 public:
  Counter& counter(MetricId);
  Gauge& gauge(MetricId);
  Histogram& histogram(MetricId);          // fixed buckets, lock-free observe()
  void write_prometheus(std::string& out) const;
};

#define ULIE_RANGE(name) ::ulie::obs::Range ulie_range_##__LINE__{name}
```

Vendor marker headers are included only from `src/backends/`; `src/observability/` calls through a
function pointer set by the backend.

## Depends on

[core](core.md). Used by [server-api](server-api.md), [engine-loop](engine-loop.md),
[ops-registry](ops-registry.md), [test-kit](test-kit.md).

## Build days

Spread over days 9-15 (2026-12-08 to 2026-12-14), next to the modules that report.

| Day | Date | Work |
|---|---|---|
| 9-10 | 2026-12-08 to 2026-12-09 | Registry, `/metrics`, request finish logs |
| 11-13 | 2026-12-10 to 2026-12-12 | Engine and KV metrics, fallback counters, memory accounting |
| 14-15 | 2026-12-13 to 2026-12-14 | NVTX / ROCTx markers, metric name review |

## Tests

- `/metrics` output passes a Prometheus text-format parser.
- Histograms: concurrent observes from many threads give the right totals (TSan clean).
- No metric label value comes from a request (grep test on label sources).

## Not in v0.1.0

OpenTelemetry export, Grafana dashboard JSON, alert rules, watchdog.

## As built (T18, 2026-12-07)

| Part | Where | What |
|---|---|---|
| Registry | `src/observability/metrics.{h,cpp}` | Counter, Gauge, Histogram (fixed buckets, relaxed atomics, no lock on update); `Registry` with constant labels; Prometheus text 0.0.4 writer with escaping |
| Serving metrics | `src/server/server_metrics.{h,cpp}` | The metric set below; engine gauges are read at scrape time, request metrics are recorded once when a request ends |
| Engine times | `engine::RequestTimes`, `server::EngineTimes` | The engine stamps queued (submit), first scheduled and first token; every output carries them |
| Finish line | `ApiServer::log_finish` | One `request finished` line per request with `queue_ms`, `prefill_ms`, `ttft_ms`, `decode_ms`, `itl_ms` (mean), `e2e_ms`; -1 where the request never got that far |

Labels on every series: `model_name`, `backend`, `device`, `worker` (`0`). `finished_reason` and
`reason` are the only other labels, from closed sets.

| Metric | Type | Meaning |
|---|---|---|
| `ulie_num_requests_running`, `ulie_num_requests_waiting` | gauge | Engine queue state |
| `ulie_kv_cache_usage_perc` | gauge | KV blocks in use, 0 to 1 |
| `ulie_num_preemptions_total` | counter | Scheduler preemptions since start |
| `ulie_prefix_cache_queries_total` | counter | Prompt tokens looked up in the prefix cache (T31) |
| `ulie_prefix_cache_hits_total` | counter | Prompt tokens served from the prefix cache (T31); hit rate = hits / queries |
| `ulie_prompt_tokens_total`, `ulie_generation_tokens_total` | counter | Tokens of ended requests |
| `ulie_request_success_total{finished_reason}` | counter | stop, length, abort |
| `ulie_request_failure_total` | counter | Requests that ended with an error |
| `ulie_request_rejected_total{reason}` | counter | Requests refused with 503 at the door (T40): `queue` (wait queue full) or `kv` (KV budget full) |
| `ulie_request_queue_time_seconds` | histogram | Engine queued to first scheduled |
| `ulie_request_prefill_time_seconds` | histogram | First scheduled to first token (all prefill chunks) |
| `ulie_time_to_first_token_seconds` | histogram | HTTP request received to first token seen by the server |
| `ulie_inter_token_latency_seconds` | histogram | Gap between tokens, one sample per token |
| `ulie_request_decode_time_seconds` | histogram | First to last token |
| `ulie_e2e_request_latency_seconds` | histogram | HTTP request received to request end |

TTFT = server time before submit + queue time + prefill time. On the laptop load check (Qwen3-0.6B
FP32, 8 requests, 2 running slots) TTFT equalled queue + prefill within 5 ms for every request.

Tests: a strict Prometheus text checker (`tests/unit/observability/prometheus_text_check.h`,
promtool's structural rules) runs on every output, including the real `/metrics` page of that
load check; concurrent observes from 8 threads give exact totals under ThreadSanitizer.

Not yet: fallback counters, memory accounting, profiling markers (`ULIE_RANGE`), `promtool` in CI.

## Decisions

[ADR-0019](../../adr/0019-observability-metrics-and-profiling-markers.md).
