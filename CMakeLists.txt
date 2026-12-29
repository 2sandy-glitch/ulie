# Root build file for ULIE. Presets: CMakePresets.json. Guide: docs/developer-guide/building.md.
# CMake 4.x is the documented target; 3.28 is the floor so distro CMake packages still work.
cmake_minimum_required(VERSION 3.28)

project(ulie VERSION 0.1.0 LANGUAGES CXX)

option(ULIE_BACKEND_CUDA "Build the CUDA backend (needs nvcc)" OFF)
option(ULIE_BACKEND_HIP "Build the HIP backend (needs ROCm clang)" OFF)
option(ULIE_BUILD_TESTS "Build the tests" ON)
option(ULIE_WERROR "Treat compiler warnings as errors (CI turns this on)" OFF)
option(ULIE_GPU_RESOURCE_REMARKS
  "Print per-kernel register, spill and shared-memory use while compiling the GPU backend (T26)" OFF)
option(ULIE_BUILD_FUZZERS "Build libFuzzer targets (Clang only; adds ASan + UBSan)" OFF)
option(ULIE_USE_BLAS "Use a BLAS library (OpenBLAS, Accelerate) for CPU GEMM when one is found" ON)
option(ULIE_GGUF_RUST "Parse GGUF headers with the safe-Rust parser (RFC-0004); OFF = the C++ parser" OFF)
set(ULIE_SANITIZE "" CACHE STRING "Sanitizers: empty, \"address;undefined\" or \"thread\"")

if(ULIE_BACKEND_CUDA AND ULIE_BACKEND_HIP)
  message(FATAL_ERROR "ULIE_BACKEND_CUDA and ULIE_BACKEND_HIP compile the same GPU sources; "
                      "turn on one of them per build directory.")
endif()

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
# No C++20 modules: skip the module scan (faster builds, clean compile_commands for clang-tidy).
set(CMAKE_CXX_SCAN_FOR_MODULES OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

list(APPEND CMAKE_MODULE_PATH "${PROJECT_SOURCE_DIR}/cmake")
include(UlieWarnings)
include(UlieSanitizers)
include(UlieTargets)
include(UlieFuzzing)
# Pinned third-party libraries (T02). GoogleTest only when ULIE_BUILD_TESTS is ON.
include(UlieDependencies)
# The Rust tokenizer shim (T09, ADR-0006): needs cargo at build time only.
include(UlieTokShim)

# GPU languages are enabled only on request, so a CPU build never needs a GPU toolchain.
if(ULIE_BACKEND_CUDA OR ULIE_BACKEND_HIP)
  include(UlieGpuTargets)
endif()
if(ULIE_BACKEND_CUDA)
  ulie_enable_cuda()
endif()
if(ULIE_BACKEND_HIP)
  ulie_enable_hip()
endif()

add_subdirectory(src/core)
add_subdirectory(src/observability)
add_subdirectory(src/kv_cache)
add_subdirectory(src/scheduler)
add_subdirectory(src/loader)
add_subdirectory(src/models)
add_subdirectory(src/tokenizer)
add_subdirectory(src/ops)
add_subdirectory(src/backends/cpu)
add_subdirectory(src/sampler)
add_subdirectory(src/engine)
add_subdirectory(src/server)
if(ULIE_BACKEND_CUDA)
  add_subdirectory(src/backends/cuda)
endif()
if(ULIE_BACKEND_HIP)
  add_subdirectory(src/backends/hip)
endif()
# The GPU model and runner (T25) link whichever GPU backend was built.
if(ULIE_BACKEND_CUDA)
  set(ULIE_GPU_BACKEND ulie::backend_cuda)
elseif(ULIE_BACKEND_HIP)
  set(ULIE_GPU_BACKEND ulie::backend_hip)
endif()
if(ULIE_GPU_BACKEND)
  add_subdirectory(src/models/gpu)
  add_subdirectory(src/engine/gpu)
endif()
add_subdirectory(src/testkit)
add_subdirectory(apps/ulie)
add_subdirectory(tools/quality)

if(ULIE_BUILD_TESTS)
  enable_testing()
  add_subdirectory(tests)
endif()
if(ULIE_BUILD_FUZZERS)
  add_subdirectory(tests/fuzz)
endif()
