# Spike S1 build with CMake (same result as the Makefile). Needs CMake >= 3.24 and nvcc.
#   cmake -S . -B build -DCMAKE_CUDA_ARCHITECTURES=75 && cmake --build build -j
cmake_minimum_required(VERSION 3.24)
project(s1_flashinfer LANGUAGES CXX CUDA)

if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
  set(CMAKE_CUDA_ARCHITECTURES 75)  # T4
endif()
set(FI_DIR "${CMAKE_CURRENT_SOURCE_DIR}/third_party/flashinfer" CACHE PATH "FlashInfer checkout")
if(NOT EXISTS "${FI_DIR}/include/flashinfer/attention/decode.cuh")
  message(FATAL_ERROR "FlashInfer headers not found at ${FI_DIR}. Run ./fetch_flashinfer.sh")
endif()

add_executable(s1_flashinfer s1_flashinfer.cu)
target_include_directories(s1_flashinfer PRIVATE "${FI_DIR}/include")
target_compile_features(s1_flashinfer PRIVATE cxx_std_17 cuda_std_17)
target_compile_options(s1_flashinfer PRIVATE
  $<$<COMPILE_LANGUAGE:CUDA>:-O2 -lineinfo --expt-relaxed-constexpr -Xcompiler=-Wno-switch-bool>)
