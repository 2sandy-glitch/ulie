# The quality report tool (T50, tools/quality/README.md): ulie-quality compares a quantised model
# with its original. A development tool: nothing in src/ or apps/ links it.
add_library(ulie_quality STATIC divergence.cpp report.cpp)
add_library(ulie::quality ALIAS ulie_quality)
target_include_directories(ulie_quality PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}"
  "${PROJECT_SOURCE_DIR}/src")
target_link_libraries(ulie_quality PUBLIC ulie::testkit nlohmann_json::nlohmann_json)
ulie_set_warnings(ulie_quality)
ulie_enable_sanitizers(ulie_quality)
