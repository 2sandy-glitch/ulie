# The ulie program (T04): CLI11 command line, config loading, placeholder sub-commands.
# ulie_cli holds everything except main(), so tests can link it later.
add_library(ulie_cli STATIC cli.cpp commands.cpp)
target_include_directories(ulie_cli PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}")
target_link_libraries(ulie_cli PUBLIC ulie::core PRIVATE CLI11::CLI11)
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
