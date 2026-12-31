# ulie::models: config normaliser, architecture registry and weight-name map for the Llama-layout
# family (T08). Design: docs/design/modules/models.md.
ulie_add_module(models SOURCES
  config_fields.cpp
  rope_config.cpp
  llama_layout_normaliser.cpp
  model_config.cpp
  generation_config.cpp
  config_loader.cpp
  arch_registry.cpp
  weight_map.cpp
  weight_validator.cpp
  weight_dtype.cpp
  gguf_model.cpp
  quantize_q8.cpp
  int4_config_reader.cpp
  int4_weights.cpp
  pack_q4.cpp
  int4_checkpoint.cpp
  memory_plan.cpp
  memory_plan_int4.cpp
  memory_fit.cpp
  gguf_text.cpp
  model_files.cpp
  DEPENDS ulie::core ulie::loader)
# nlohmann/json reads config.json; the strict parse (size, depth, duplicate keys) and the file
# reader are the loader's private helpers, reached through a private include path, as is
# checked_math.h of src/core.
target_link_libraries(ulie_models PRIVATE nlohmann_json::nlohmann_json)
target_include_directories(ulie_models PRIVATE "${PROJECT_SOURCE_DIR}/src/loader"
                                               "${PROJECT_SOURCE_DIR}/src/core")

# ulie::models_cpu: the FP32 CPU forward pass of the Llama-layout family (T11): weights widened to
# FP32 once, a contiguous per-sequence KV cache, decoder layers on the CPU dispatch table.
add_library(ulie_models_cpu STATIC
  cpu/aligned_floats.cpp
  cpu/weight_store.cpp
  cpu/host_memory_fit.cpp
  cpu/contiguous_kv_cache.cpp
  cpu/linear.cpp
  cpu/decoder_layer.cpp
  cpu/llama_cpu_model.cpp
  cpu/open_model.cpp)
add_library(ulie::models_cpu ALIAS ulie_models_cpu)
# Other modules include these headers as "models/cpu/<name>.h".
target_include_directories(ulie_models_cpu PUBLIC "${PROJECT_SOURCE_DIR}/include"
                                                  "${PROJECT_SOURCE_DIR}/src")
target_link_libraries(ulie_models_cpu PUBLIC ulie::models ulie::loader ulie::backend_cpu)
ulie_set_warnings(ulie_models_cpu)
ulie_enable_sanitizers(ulie_models_cpu)
