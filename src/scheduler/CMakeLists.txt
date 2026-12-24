# ulie::scheduler: the token-budget step scheduler (T13), ported from spike S3 (vLLM V1 style):
# request state, StepPlan with its JSON form, recompute preemption, no-evict admission, the
# Executor seam and a FakeExecutor for tests. Pure CPU logic. Design: docs/design/modules/scheduler.md.
ulie_add_module(scheduler SOURCES
  request.cpp
  scheduler_config.cpp
  step_plan.cpp
  scheduler.cpp
  crc32.cpp
  fake_executor.cpp
  DEPENDS ulie::kv_cache ulie::sampler)
# Other modules include these headers as "scheduler/<name>.h".
target_include_directories(ulie_scheduler PUBLIC "${PROJECT_SOURCE_DIR}/src")
