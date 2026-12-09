// SPDX-License-Identifier: Apache-2.0
// gpu_compat.h: device-side helpers every ULIE kernel shares, written once for CUDA and HIP
// (from spike S2, D31). Warp shuffles, ballots and block reductions go through here, so no kernel
// spells a vendor intrinsic, a literal warp size or a 32-bit lane mask. Include it only from
// src/backends/ and from GPU test sources.
#pragma once

#include <cmath>
#include <cstdint>

#include "vendor.h"

// The largest warp any ULIE target uses: shared-memory scratch for block reductions is sized
// with it, so one kernel source fits both wave32 and wave64.
#define ULIE_MAX_WARP 64  // NOLINT(cppcoreguidelines-macro-usage)

namespace ulie::gpu {

// Every lane of the warp: the member mask for *_sync intrinsics on CUDA; HIP has no masks.
__device__ __forceinline__ lane_mask_t full_lane_mask() {
    return static_cast<lane_mask_t>(~lane_mask_t{0});
}

// v from lane (this lane XOR mask), within groups of `width` lanes. Every lane of the warp must
// take part (the block size must be a multiple of ULIE_WARP).
template <typename T>
__device__ __forceinline__ T shfl_xor(T v, int mask, int width = ULIE_WARP) {
#if defined(ULIE_HIP)
    return __shfl_xor(v, mask, width);
#else
    return __shfl_xor_sync(full_lane_mask(), v, mask, width);
#endif
}

// One bit per lane, set where `pred` is true. 64-bit on HIP even on wave32 targets.
__device__ __forceinline__ lane_mask_t ballot(bool pred) {
#if defined(ULIE_HIP)
    return static_cast<lane_mask_t>(__ballot(pred));
#else
    return __ballot_sync(full_lane_mask(), pred);
#endif
}

// This thread's lane inside its warp.
__device__ __forceinline__ int lane_id() {
    return static_cast<int>(threadIdx.x % ULIE_WARP);
}

// Sum over the W lanes of a warp; every lane gets the result.
template <int W = ULIE_WARP>
__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int o = W / 2; o > 0; o >>= 1) {
        v += shfl_xor(v, o, W);
    }
    return v;
}

// Maximum over the W lanes of a warp; every lane gets the result.
template <int W = ULIE_WARP>
__device__ __forceinline__ float warp_max(float v) {
#pragma unroll
    for (int o = W / 2; o > 0; o >>= 1) {
        v = fmaxf(v, shfl_xor(v, o, W));
    }
    return v;
}

// Sum (or max) over a 1-D block; every thread gets the result. `scratch` is shared memory of at
// least ULIE_MAX_WARP floats. blockDim.x must be a multiple of W and at most W * W. Every thread
// of the block must call it (it has __syncthreads()).
template <bool kIsMax, int W = ULIE_WARP>
__device__ float block_reduce(float v, float* scratch) {
    const int lane = static_cast<int>(threadIdx.x % W);
    const int warp = static_cast<int>(threadIdx.x / W);
    const int warps = static_cast<int>(blockDim.x / W);
    v = kIsMax ? warp_max<W>(v) : warp_sum<W>(v);
    if (lane == 0) {
        scratch[warp] = v;
    }
    __syncthreads();
    if (warp == 0) {
        const float identity = kIsMax ? -INFINITY : 0.0F;
        v = lane < warps ? scratch[lane] : identity;
        v = kIsMax ? warp_max<W>(v) : warp_sum<W>(v);
        if (lane == 0) {
            scratch[0] = v;
        }
    }
    __syncthreads();
    const float result = scratch[0];
    __syncthreads();  // scratch may be reused by the caller right after
    return result;
}

}  // namespace ulie::gpu
