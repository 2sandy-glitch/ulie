# ADR-0019: Observability: own metrics registry, vLLM-compatible names, profiling markers

| Field | Value |
|---|---|
| Status | Accepted, pending owner review |
| Date | 2026-11-24 |
| Decision record | D21 (OpenTelemetry row) in [../decisions.md](../decisions.md); follows D8 (name), D9 (one C++ binary), D16 (HTTP server) |
| Supersedes / Amends | None. **Differs from the brief**, which lists "Prometheus + OpenTelemetry" ([brief](../research/brief.md)). Owner to confirm |

## Context
- The brief asks for TTFT, TPOT, tokens/s, requests/s, P50/P95/P99, GPU and VRAM use, KV cache use, queue time and error rate, "per model, backend and worker" ([brief](../research/brief.md)).
- vLLM, SGLang and llama.cpp all serve a Prometheus `/metrics` page with the same core set ([observability](../research/domains/observability.md) F1).
- Percentiles come from histograms in Prometheus, not from the engine ([observability](../research/domains/observability.md) summary).
- opentelemetry-cpp is stable, but its OTLP exporters pull in protobuf plus gRPC or libcurl. That is a large build and Windows-packaging cost for one developer ([observability](../research/domains/observability.md) F3).
- We already have an HTTP server (cpp-httplib). prometheus-cpp's own HTTP server would be a second one ([observability](../research/domains/observability.md) F4).

## Decision drivers
- Our numbers must be comparable with vLLM and SGLang (D20 benchmarks).
- No new heavy dependencies; one binary (D9).
- Engine code stays vendor-neutral (goal 1, hardware agnostic).
- Overhead below 1 % of step time.
- Learning value, stated openly.

## Options considered
| Option | Pros | Cons |
|---|---|---|
| A1. Own registry (atomic counters, gauges, fixed-bucket histograms) + Prometheus text writer | No dependencies; hot path under our control; 300-500 lines (estimate); good learning | We own the tests; must pass `promtool check metrics` |
| A2. prometheus-cpp `core`, served by our route | Little work; MIT | No release since 2024-11; less control of the hot path |
| A3. opentelemetry-cpp metrics SDK + Prometheus exporter | One API for metrics and traces; standard | Heavy build; GenAI names still "Development" stability |
| B3. OpenTelemetry traces in v1 | Same model as vLLM and SGLang | protobuf + gRPC/curl; mostly useful across services, and we have one binary |
| D1. Call NVTX directly | Simplest | NVIDIA names spread through engine code |

## Decision
1. **Metrics:** build A1 behind a `Metrics` interface. prometheus-cpp `core` is the fallback if A1 slips. Served on our `/metrics` route.
2. **Names:** Prometheus naming rules, prefix `ulie_`, and the part after the prefix copies vLLM (for example `ulie_time_to_first_token_seconds`). TPOT = (e2e − TTFT) / (output tokens − 1); skipped when the request has 1 token or fewer (vLLM records 0; we document the difference).
3. **Labels on every series:** `model_name`, `backend`, `device`, `worker` (constant `0` in one-process mode). Buckets start from the OTel GenAI boundaries, extended upwards for CPU.
4. **Engine-only data:** `Backend::memory_stats()` reports weights / KV / workspace / free bytes. GPU utilisation, power and temperature come from vendor exporters (DCGM exporter, AMD Device Metrics Exporter, node_exporter).
5. **Profiling markers:** one `ULIE_RANGE(name)` / `ULIE_MARK(name)` macro (called `TS_RANGE` in the research) that compiles to NVTX v3, ROCTx, ITT or nothing. Vendor headers stay under `src/backends/` and `src/kernels/` (repo rule NFR-X6).
6. **Logs:** JSON lines; one finish line per request with request id and all timestamps. No prompt text by default.
7. **Tracing:** OpenTelemetry deferred to an optional CMake flag after v1. An opt-in Chrome/Perfetto step-trace writer is a Could.
8. **Stack:** Prometheus 3.x + Grafana in separate containers, one dashboard JSON in `deploy/`.

## Consequences
- **Good:** dashboards from vLLM port by search-and-replace; zero new dependencies; profiler timelines show our phases (schedule, prefill, decode, sample) on every vendor.
- **Bad:** no distributed traces in v1; we maintain a small registry and its tests.
- **Risks:** the owner may want OpenTelemetry in v1 (brief). Mitigation: request timestamps are recorded now, so adding spans later needs no redesign. A hot-path lock or allocation in `observe()` could cost throughput; checked by the on/off benchmark below.

## How we check it
| Check | Method | First milestone |
|---|---|---|
| `/metrics` output is valid | `promtool check metrics` in CPU CI | Phase 3 (production serving) |
| Definitions match vLLM | Same run measured by `vllm bench serve` and by our histograms; TTFT/TPOT medians agree within bucket width | Phase 3 |
| Overhead < 1 % of step time | Benchmark with metrics on vs off | Phase 3 |
| Markers appear | Nsight Systems trace on T4 shows `ULIE_RANGE` phases | Phase 2 (performance engine) |
| No vendor headers outside backends | CI grep / include check | Phase 1 (basic runtime) |
| Memory split reported | `ulie_device_memory_bytes{kind}` sums to device total within 5 % | Phase 2 |

## Links
- [observability](../research/domains/observability.md): F1-F7, metric list, reuse/build table
- [recommended-stack](../research/recommended-stack.md) section 10
- [inference-fundamentals](../research/domains/inference-fundamentals.md): TTFT/TPOT definitions
- [vllm](../research/engines/vllm.md), [sglang](../research/engines/sglang.md): their metrics and tracing
