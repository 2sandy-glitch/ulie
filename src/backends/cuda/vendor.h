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

// CUDA runtime names used by ULIE GPU sources, mapped to HIP. Add names as code needs them.
#define cudaError_t hipError_t
#define cudaSuccess hipSuccess
#define cudaGetLastError hipGetLastError
#define cudaGetErrorString hipGetErrorString
#define cudaMalloc hipMalloc
#define cudaFree hipFree
#define cudaMemcpy hipMemcpy
#define cudaMemcpyDeviceToHost hipMemcpyDeviceToHost
#define cudaMemcpyHostToDevice hipMemcpyHostToDevice
#define cudaDeviceSynchronize hipDeviceSynchronize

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
#define ULIE_WARP 32  // every NVIDIA target has 32-lane warps

namespace ulie {
using lane_mask_t = std::uint32_t;
}  // namespace ulie

#endif
// NOLINTEND(cppcoreguidelines-macro-usage,readability-identifier-naming)

static_assert(ULIE_WARP == 32 || ULIE_WARP == 64, "ULIE_WARP must be 32 or 64");
static_assert(sizeof(ulie::lane_mask_t) * 8 >= ULIE_WARP, "lane_mask_t must cover every lane");
