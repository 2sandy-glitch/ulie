# The portable test kit (T28-T29): results file, selftest checks, bench. GPU checks only in GPU builds.
set(ulie_testkit_sources machine_info.cpp results.cpp checks.cpp cpu_checks.cpp golden_check.cpp
    golden_model.cpp schema_check.cpp
    selftest.cpp roofline.cpp bench.cpp bench_cpu.cpp bench_engine.cpp)
set(ulie_testkit_deps ulie::models_cpu ulie::backend_cpu ulie::ops ulie::loader ulie::engine
    nlohmann_json::nlohmann_json)
if(TARGET ulie_models_gpu)
  list(APPEND ulie_testkit_sources gpu_checks.cpp bench_gpu.cpp)
  list(APPEND ulie_testkit_deps ulie::models_gpu ulie::engine_gpu)
endif()
ulie_add_module(testkit SOURCES ${ulie_testkit_sources} DEPENDS ${ulie_testkit_deps})
target_include_directories(ulie_testkit PUBLIC "${PROJECT_SOURCE_DIR}/src")

# Build facts for the results file, fixed at configure time. No git checkout (a copied tree):
# "unknown"; -DULIE_GIT_COMMIT=<hash> overrides.
if(NOT ULIE_GIT_COMMIT)
  find_package(Git QUIET)
  if(GIT_FOUND)
    execute_process(COMMAND "${GIT_EXECUTABLE}" rev-parse HEAD
      WORKING_DIRECTORY "${PROJECT_SOURCE_DIR}" OUTPUT_VARIABLE ULIE_GIT_COMMIT
      OUTPUT_STRIP_TRAILING_WHITESPACE ERROR_QUIET RESULT_VARIABLE ulie_git_rc)
    if(NOT ulie_git_rc EQUAL 0)
      set(ULIE_GIT_COMMIT "")
    endif()
  endif()
endif()
if(NOT ULIE_GIT_COMMIT)
  set(ULIE_GIT_COMMIT "unknown")
endif()
set(ulie_gpu_targets "")
if(ULIE_BACKEND_CUDA)
  string(REPLACE ";" "\;" ulie_gpu_targets "${CMAKE_CUDA_ARCHITECTURES}")
elseif(ULIE_BACKEND_HIP)
  string(REPLACE ";" "\;" ulie_gpu_targets "${CMAKE_HIP_ARCHITECTURES}")
endif()
set_source_files_properties(machine_info.cpp PROPERTIES COMPILE_DEFINITIONS
  "ULIE_GIT_COMMIT=\"${ULIE_GIT_COMMIT}\";ULIE_BUILD_TYPE=\"${CMAKE_BUILD_TYPE}\";ULIE_GPU_TARGETS=\"${ulie_gpu_targets}\"")
