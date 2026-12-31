# The ulie program (T04): CLI11 command line, config loading, sub-commands (generate: T11; serve:
# T17; doctor: T19, its results file T28; selftest: T28; bench: T29). ulie_cli holds
# everything except main(), so tests link it.
add_library(ulie_cli STATIC cli.cpp commands.cpp model_start.cpp generate_command.cpp
  serve_command.cpp doctor_command.cpp selftest_command.cpp bench_command.cpp)
target_include_directories(ulie_cli PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}")
target_link_libraries(ulie_cli PUBLIC ulie::core
  PRIVATE CLI11::CLI11 nlohmann_json::nlohmann_json ulie::engine ulie::models_cpu ulie::server
  ulie::tokenizer ulie::ops ulie::backend_cpu ulie::testkit)
if(ULIE_BACKEND_CUDA)
  target_link_libraries(ulie_cli PRIVATE ulie::backend_cuda)
endif()
if(TARGET ulie_engine_gpu)  # --device cuda:N / hip:N (T25)
  target_link_libraries(ulie_cli PRIVATE ulie::engine_gpu)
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
