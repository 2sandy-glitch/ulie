# ulie::core: base types and plumbing: version (T01); Status/Result, dtypes, TensorView (T03);
# logger, ULIE_CHECK, environment snapshot, config key table and loader (T04).
configure_file("${PROJECT_SOURCE_DIR}/cmake/version_config.h.in"
       "${PROJECT_BINARY_DIR}/generated/include/ulie/version_config.h" @ONLY)

ulie_add_module(core SOURCES
  version.cpp
  status.cpp
  dtype.cpp
  tensor_view.cpp
  log_level.cpp
  log_line.cpp
  logger.cpp
  printable.cpp
  check.cpp
  env.cpp
  config_keys.cpp
  config_file.cpp
  config.cpp)
target_include_directories(ulie_core PUBLIC "${PROJECT_BINARY_DIR}/generated/include")
# CLI11 reads the TOML config file; nlohmann/json writes log lines and --print-config.
target_link_libraries(ulie_core PRIVATE CLI11::CLI11 nlohmann_json::nlohmann_json)
