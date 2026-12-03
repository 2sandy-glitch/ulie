# ulie::core: base types and plumbing: version (T01); Status/Result, dtypes, TensorView (T03).
configure_file("${PROJECT_SOURCE_DIR}/cmake/version_config.h.in"
       "${PROJECT_BINARY_DIR}/generated/include/ulie/version_config.h" @ONLY)

ulie_add_module(core SOURCES
  version.cpp
  status.cpp
  dtype.cpp
  tensor_view.cpp)
target_include_directories(ulie_core PUBLIC "${PROJECT_BINARY_DIR}/generated/include")
