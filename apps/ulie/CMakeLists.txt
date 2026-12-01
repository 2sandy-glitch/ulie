# The ulie program (T04): CLI11 command line, config loading, sub-commands (generate: T11; serve:
# T17; the others are placeholders). ulie_cli holds everything except main(), so tests can link it later.
add_library(ulie_cli STATIC cli.cpp commands.cpp generate_command.cpp serve_command.cpp)
target_include_directories(ulie_cli PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}")
target_link_libraries(ulie_cli PUBLIC ulie::core
  PRIVATE CLI11::CLI11 nlohmann_json::nlohmann_json ulie::engine ulie::models_cpu ulie::server ulie::tokenizer)
if(ULIE_BACKEND_CUDA)
  target_link_libraries(ulie_cli PRIVATE ulie::backend_cuda)
endif()
if(ULIE_BACKEND_HIP)
  target_link_libraries(ulie_cli PRIVATE ulie::backend_hip)
endif()
ulie_set_warnings(ulie_cli)
ulie_enable_sanitizers(ulie_cli)

add_executable(ulie main.cpp)
target_link_libraries(ulie PRIVATE ulie_cli)
ulie_set_warnings(ulie)
ulie_enable_sanitizers(ulie)
