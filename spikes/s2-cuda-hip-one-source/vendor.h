// vendor.h: the ONLY file that knows whether we build for CUDA or HIP.
// Pattern copied from llama.cpp's ggml-cuda/vendors/hip.h (see docs/research/engines/llama-cpp.md, S6).
// Kernel files use cuda* names and ULIE_* macros; under HIP this header renames them.
#pragma once

#if defined(__HIPCC__) || defined(__HIP_PLATFORM_AMD__)
  #define ULIE_HIP 1
  #include <hip/hip_runtime.h>
  #include <hip/hip_fp16.h>
  #define ULIE_BACKEND_NAME "HIP"

  // Runtime API renames (only the ones this spike uses).
  #define cudaError_t               hipError_t
  #define cudaSuccess               hipSuccess
  #define cudaGetErrorString        hipGetErrorString
  #define cudaGetLastError          hipGetLastError
  #define cudaMalloc                hipMalloc
  #define cudaFree                  hipFree
  #define cudaMemcpy                hipMemcpy
  #define cudaMemcpyHostToDevice    hipMemcpyHostToDevice
  #define cudaMemcpyDeviceToHost    hipMemcpyDeviceToHost
  #define cudaDeviceSynchronize     hipDeviceSynchronize
  #define cudaGetDeviceCount        hipGetDeviceCount
  #define cudaSetDevice             hipSetDevice
  #define cudaDeviceProp            hipDeviceProp_t
  #define cudaGetDeviceProperties   hipGetDeviceProperties
  #define cudaDriverGetVersion      hipDriverGetVersion
  #define cudaRuntimeGetVersion     hipRuntimeGetVersion

  // Cross-lane shuffle. HIP's non-_sync form works on wave32 and wave64.
  #define ULIE_SHFL_XOR(v, lane_mask, width) __shfl_xor((v), (lane_mask), (width))
#else
  #define ULIE_CUDA 1
  #include <cuda_runtime.h>
  #include <cuda_fp16.h>
  #define ULIE_BACKEND_NAME "CUDA"

  // NVIDIA warps are always 32 lanes; full mask.
  #define ULIE_SHFL_XOR(v, lane_mask, width) __shfl_xor_sync(0xffffffffu, (v), (lane_mask), (width))
#endif

// Largest warp/wavefront this build can meet. Kernels are templated on the real
// warp size, which the host reads from the device (capability struct), never hard-coded.
#if defined(ULIE_HIP)
  #define ULIE_MAX_WARP 64
#else
  #define ULIE_MAX_WARP 32
#endif

#define ULIE_CHECK(call)                                                          \
  do {                                                                            \
    cudaError_t err_ = (call);                                                    \
    if (err_ != cudaSuccess) {                                                    \
      fprintf(stderr, "%s error %s at %s:%d\n", ULIE_BACKEND_NAME,               \
              cudaGetErrorString(err_), __FILE__, __LINE__);                      \
      exit(2);                                                                    \
    }                                                                             \
  } while (0)
