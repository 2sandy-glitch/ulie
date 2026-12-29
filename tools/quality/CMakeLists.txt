# The quality report tool (T50, tools/quality/README.md): ulie-quality compares a quantised model
# with its original. A development tool: nothing in src/ or apps/ links it.
add_library(ulie_quality STATIC divergence.cpp reference_file.cpp report.cpp rounded_weights.cpp
  device_model.cpp quality.cpp)
add_library(ulie::quality ALIAS ulie_quality)
# The SHA-256 of the loader is one of its private helpers, reached through a private include path.
target_include_directories(ulie_quality PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}"
  "${PROJECT_SOURCE_DIR}/src" "${PROJECT_SOURCE_DIR}/src/loader")
target_link_libraries(ulie_quality PUBLIC ulie::testkit ulie::models_cpu ulie::loader
  nlohmann_json::nlohmann_json)
if(TARGET ulie_models_gpu)
  target_link_libraries(ulie_quality PUBLIC ulie::models_gpu)
endif()
ulie_set_warnings(ulie_quality)
ulie_enable_sanitizers(ulie_quality)

add_executable(ulie-quality main.cpp)
target_link_libraries(ulie-quality PRIVATE ulie::quality ulie::tokenizer CLI11::CLI11)
ulie_set_warnings(ulie-quality)
ulie_enable_sanitizers(ulie-quality)
