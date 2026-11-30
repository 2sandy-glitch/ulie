# Module: observability

**Owner:** Santhosh · **Status:** planned · **Last updated:** 2026-11-30 · **Applies to:** v0.1.0 (December 2026)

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

## Decisions

[ADR-0019](../../adr/0019-observability-metrics-and-profiling-markers.md).
