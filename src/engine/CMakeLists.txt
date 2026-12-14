# ulie::engine: the T11 greedy generation over the CPU reference model (contiguous or paged KV,
# T14), the T14 batched greedy driver and the T16 sampled generation. The engine loop (T15) lands
# here too. Design: docs/design/modules/engine-loop.md.
ulie_add_module(engine SOURCES
  generate/greedy_generate.cpp
  generate/batch_generate.cpp
  generate/sample_generate.cpp
  sequence_runner.cpp
  state_rows.cpp
  model_runner.cpp
  engine.cpp
  DEPENDS ulie::models_cpu ulie::kv_cache ulie::sampler ulie::scheduler)
# Other modules include these headers as "engine/<name>.h".
target_include_directories(ulie_engine PUBLIC "${PROJECT_SOURCE_DIR}/src")
