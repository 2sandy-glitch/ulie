// SPDX-License-Identifier: Apache-2.0
// vendor.h: the one header that knows CUDA from HIP; GPU sources use CUDA names (D31).
// Same pattern as llama.cpp's ggml-cuda/vendors/hip.h. Include it only from src/backends/.
#pragma once

#include <cstdint>

// NOLINTBEGIN(cppcoreguidelines-macro-usage,readability-identifier-naming)
#if defined(ULIE_USE_HIP) || defined(__HIP__) || defined(__HIP_PLATFORM_AMD__)
#define ULIE_HIP 1
#include <hip/hip_runtime.h>

#define ULIE_BACKEND_NAME "HIP"
#define ULIE_VENDOR_NAME "AMD"

// CUDA runtime names used by ULIE GPU sources, mapped to HIP. Add names as code needs them.
#define cudaError_t hipError_t
#define cudaSuccess hipSuccess
#define cudaGetLastError hipGetLastError
#define cudaGetErrorString hipGetErrorString
#define cudaMalloc hipMalloc
#define cudaFree hipFree
#define cudaMemcpy hipMemcpy
#define cudaMemcpyKind hipMemcpyKind
#define cudaMemcpyDeviceToDevice hipMemcpyDeviceToDevice
#define cudaMemcpyDeviceToHost hipMemcpyDeviceToHost
#define cudaMemcpyHostToDevice hipMemcpyHostToDevice
// Device API v2 (RFC-0002): pinned host memory, async copies, stream waits.
#define cudaMallocHost hipHostMalloc
#define cudaFreeHost hipHostFree
#define cudaMemcpyAsync hipMemcpyAsync
#define cudaStreamWaitEvent hipStreamWaitEvent
#define cudaDeviceSynchronize hipDeviceSynchronize
// Device layer (T19): discovery, memory, streams, events, versions, error names.
#define cudaDeviceProp hipDeviceProp_t
#define cudaGetDeviceCount hipGetDeviceCount
#define cudaGetDeviceProperties hipGetDeviceProperties
#define cudaSetDevice hipSetDevice
#define cudaMemGetInfo hipMemGetInfo
#define cudaDeviceGetPCIBusId hipDeviceGetPCIBusId
#define cudaDriverGetVersion hipDriverGetVersion
#define cudaRuntimeGetVersion hipRuntimeGetVersion
#define cudaGetErrorName hipGetErrorName
#define cudaFuncAttributes hipFuncAttributes
#define cudaFuncGetAttributes hipFuncGetAttributes
#define cudaStream_t hipStream_t
#define cudaStreamCreateWithFlags hipStreamCreateWithFlags
#define cudaStreamNonBlocking hipStreamNonBlocking
#define cudaStreamDestroy hipStreamDestroy
#define cudaStreamSynchronize hipStreamSynchronize
#define cudaEvent_t hipEvent_t
#define cudaEventCreateWithFlags hipEventCreateWithFlags
#define cudaEventDisableTiming hipEventDisableTiming
#define cudaEventDestroy hipEventDestroy
#define cudaEventRecord hipEventRecord
#define cudaEventSynchronize hipEventSynchronize
#define cudaEventQuery hipEventQuery
#define cudaErrorNotReady hipErrorNotReady
#define cudaErrorNoDevice hipErrorNoDevice
#define cudaErrorInsufficientDriver hipErrorInsufficientDriver
#define cudaErrorMemoryAllocation hipErrorOutOfMemory
#define cudaErrorIllegalAddress hipErrorIllegalAddress
#define cudaErrorLaunchFailure hipErrorLaunchFailure
#define cudaErrorECCUncorrectable hipErrorECCNotCorrectable
// Graphs (ST1, gpu_graph.cu).
#define cudaGraph_t hipGraph_t
#define cudaGraphExec_t hipGraphExec_t
#define cudaStreamBeginCapture hipStreamBeginCapture
#define cudaStreamEndCapture hipStreamEndCapture
#define cudaStreamCaptureModeThreadLocal hipStreamCaptureModeThreadLocal
#define cudaGraphInstantiateWithFlags hipGraphInstantiateWithFlags
#define cudaGraphLaunch hipGraphLaunch
#define cudaGraphGetNodes hipGraphGetNodes
#define cudaGraphExecDestroy hipGraphExecDestroy
#define cudaGraphDestroy hipGraphDestroy
// Error classes (T20, gpu_errors.h).
#define cudaErrorInvalidDevice hipErrorInvalidDevice
#define cudaErrorNoKernelImageForDevice hipErrorNoBinaryForGpu
#define cudaErrorInvalidDeviceFunction hipErrorInvalidDeviceFunction
#define cudaErrorInvalidValue hipErrorInvalidValue
#define cudaErrorInvalidConfiguration hipErrorInvalidConfiguration
#define cudaErrorLaunchOutOfResources hipErrorLaunchOutOfResources

// Warp (wavefront) size is a compile-time constant per target, never warpSize at run time.
// CDNA (gfx9: gfx90a, gfx942) runs wave64; RDNA (gfx10+) runs wave32. The host pass of a HIP
// build has no gfx macro and sees 32; device code is compiled once per target and sees the
// right value.
#if defined(__GFX9__)
#define ULIE_WARP 64
#else
#define ULIE_WARP 32
#endif

namespace ulie {
using lane_mask_t = std::uint64_t;  // ballot masks are 64-bit on HIP, even on wave32 targets
}  // namespace ulie

#else
#define ULIE_CUDA 1
#include <cuda_runtime.h>

#define ULIE_BACKEND_NAME "CUDA"
#define ULIE_VENDOR_NAME "NVIDIA"
#define ULIE_WARP 32  // every NVIDIA target has 32-lane warps

namespace ulie {
using lane_mask_t = std::uint32_t;
}  // namespace ulie

#endif
// NOLINTEND(cppcoreguidelines-macro-usage,readability-identifier-naming)

static_assert(ULIE_WARP == 32 || ULIE_WARP == 64, "ULIE_WARP must be 32 or 64");
static_assert(sizeof(ulie::lane_mask_t) * 8 >= ULIE_WARP, "lane_mask_t must cover every lane");
