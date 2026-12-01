# ulie::engine: for now the T11 greedy generation over the CPU reference model. The engine loop
# (T15) lands here too. Design: docs/design/modules/engine-loop.md.
ulie_add_module(engine SOURCES
  greedy_generate.cpp
  DEPENDS ulie::models_cpu)
# Other modules include these headers as "engine/<name>.h".
target_include_directories(ulie_engine PUBLIC "${PROJECT_SOURCE_DIR}/src")
