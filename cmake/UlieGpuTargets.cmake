# GPU target lists and language setup for the CUDA and HIP backends (D23, D31).
# Defaults apply only when the user has not chosen targets (-D... or the CUDAARCHS/HIPARCHS
# environment variables). Faster local builds: -DCMAKE_CUDA_ARCHITECTURES=86.

set(ULIE_DEFAULT_CUDA_ARCHITECTURES
  "75-real;80-real;86-real;89-real;90-real;100-real;120-real;120-virtual")
set(ULIE_DEFAULT_HIP_ARCHITECTURES "gfx90a;gfx942;gfx1030;gfx1100;gfx1151")

# Keep only the entries of ULIE_DEFAULT_CUDA_ARCHITECTURES that this nvcc knows. CUDA 12.x before
# 12.8, for example, has no sm_100 or sm_120. Dropped entries are reported, not fatal.
function(_ulie_filter_cuda_architectures nvcc out_var)
  execute_process(
    COMMAND "${nvcc}" --list-gpu-arch
    OUTPUT_VARIABLE known
    ERROR_QUIET
    RESULT_VARIABLE rc)
  if(NOT rc EQUAL 0 OR known STREQUAL "")
    message(STATUS "ULIE: '${nvcc} --list-gpu-arch' failed; using the default CUDA targets")
    set(${out_var} "${ULIE_DEFAULT_CUDA_ARCHITECTURES}" PARENT_SCOPE)
    return()
  endif()
  set(kept "")
  set(dropped "")
  foreach(arch IN LISTS ULIE_DEFAULT_CUDA_ARCHITECTURES)
    string(REGEX MATCH "^[0-9]+[af]?" number "${arch}")
    if(known MATCHES "compute_${number}([^0-9a-z]|$)")
      list(APPEND kept "${arch}")
    else()
      list(APPEND dropped "${arch}")
    endif()
  endforeach()
  if(dropped)
    message(STATUS "ULIE: this nvcc does not support ${dropped}; building for ${kept}. "
                   "CUDA 12.8 or newer covers the full list.")
  endif()
  if(NOT kept)
    message(FATAL_ERROR "ULIE: nvcc '${nvcc}' supports none of ${ULIE_DEFAULT_CUDA_ARCHITECTURES}")
  endif()
  set(${out_var} "${kept}" PARENT_SCOPE)
endfunction()

macro(ulie_enable_cuda)
  include(CheckLanguage)
  check_language(CUDA)
  if(NOT CMAKE_CUDA_COMPILER)
    message(FATAL_ERROR "ULIE_BACKEND_CUDA is ON but no CUDA compiler was found. Put nvcc on "
                        "PATH or pass -DCMAKE_CUDA_COMPILER=/path/to/nvcc.")
  endif()
  if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES AND NOT DEFINED ENV{CUDAARCHS})
    _ulie_filter_cuda_architectures("${CMAKE_CUDA_COMPILER}" _ulie_cuda_archs)
    set(CMAKE_CUDA_ARCHITECTURES "${_ulie_cuda_archs}" CACHE STRING "CUDA targets")
  endif()
  # Use the same host compiler as the C++ code unless told otherwise.
  if(NOT DEFINED CMAKE_CUDA_HOST_COMPILER AND NOT DEFINED ENV{CUDAHOSTCXX} AND NOT MSVC)
    set(CMAKE_CUDA_HOST_COMPILER "${CMAKE_CXX_COMPILER}" CACHE FILEPATH "nvcc host compiler")
  endif()
  set(CMAKE_CUDA_STANDARD 20)
  set(CMAKE_CUDA_STANDARD_REQUIRED ON)
  set(CMAKE_CUDA_EXTENSIONS OFF)
  # The CUDA runtime is linked by CMake itself (CMAKE_CUDA_RUNTIME_LIBRARY, static by default).
  # find_package(CUDAToolkit) joins when cuBLAS arrives (T20).
  enable_language(CUDA)
  message(STATUS "ULIE: CUDA ${CMAKE_CUDA_COMPILER_VERSION}, targets ${CMAKE_CUDA_ARCHITECTURES}")
endmacro()

macro(ulie_enable_hip)
  # CMake picks the ROCm clang itself (CMAKE_HIP_COMPILER / HIPCXX override it).
  include(CheckLanguage)
  check_language(HIP)
  if(NOT CMAKE_HIP_COMPILER)
    message(FATAL_ERROR "ULIE_BACKEND_HIP is ON but no HIP compiler was found. Install ROCm or "
                        "pass -DCMAKE_HIP_COMPILER=/opt/rocm/llvm/bin/clang++.")
  endif()
  if(NOT DEFINED CMAKE_HIP_ARCHITECTURES AND NOT DEFINED ENV{HIPARCHS})
    set(CMAKE_HIP_ARCHITECTURES "${ULIE_DEFAULT_HIP_ARCHITECTURES}" CACHE STRING "HIP targets")
  endif()
  set(CMAKE_HIP_STANDARD 20)
  set(CMAKE_HIP_STANDARD_REQUIRED ON)
  set(CMAKE_HIP_EXTENSIONS OFF)
  enable_language(HIP)
  # hip::host gives the runtime library to the C++ link of the ulie program.
  list(APPEND CMAKE_PREFIX_PATH "${CMAKE_HIP_COMPILER_ROCM_ROOT}")
  find_package(hip REQUIRED CONFIG)
  message(STATUS "ULIE: HIP ${CMAKE_HIP_COMPILER_VERSION}, targets ${CMAKE_HIP_ARCHITECTURES}")
endmacro()
