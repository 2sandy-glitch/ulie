# ulie::observability (T18): the metrics registry (counters, gauges, fixed-bucket histograms) and
# its Prometheus text writer (ADR-0019). Design: docs/design/modules/observability.md.
ulie_add_module(observability SOURCES
  metrics.cpp
  DEPENDS ulie::core)
# Other modules include these headers as "observability/<name>.h".
target_include_directories(ulie_observability PUBLIC "${PROJECT_SOURCE_DIR}/src")
