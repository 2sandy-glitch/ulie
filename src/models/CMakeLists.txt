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
  DEPENDS ulie::core ulie::loader)
# nlohmann/json reads config.json; the strict parse (size, depth, duplicate keys) and the file
# reader are the loader's private helpers, reached through a private include path.
target_link_libraries(ulie_models PRIVATE nlohmann_json::nlohmann_json)
target_include_directories(ulie_models PRIVATE "${PROJECT_SOURCE_DIR}/src/loader")
