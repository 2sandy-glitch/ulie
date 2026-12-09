// SPDX-License-Identifier: Apache-2.0
// gpu_compat_test.cu: the shared device helpers (gpu_compat.h) run in real kernels. Needs a GPU;
// skips without one. Built as CUDA in the cuda preset and as HIP in the hip preset.

#include <cstdint>
#include <vector>

#include <gtest/gtest.h>

#include "gpu_compat.h"

namespace {

using ulie::lane_mask_t;

bool have_gpu() {
    int count = 0;
    const bool ok = cudaGetDeviceCount(&count) == cudaSuccess && count > 0;
    static_cast<void>(cudaGetLastError());
    return ok;
}

// Per lane: warp_sum(lane + 1), warp_max(lane * 7 % W), the ballot of lane % 3 == 0, and an int
// shuffle with lane ^ 1.
__global__ void warp_kernel(float* sums, float* maxes, lane_mask_t* ballots, int* swaps) {
    const int lane = ulie::gpu::lane_id();
    const int t = static_cast<int>(threadIdx.x);
    sums[t] = ulie::gpu::warp_sum(static_cast<float>(lane + 1));
    maxes[t] = ulie::gpu::warp_max(static_cast<float>((lane * 7) % ULIE_WARP));
    ballots[t] = ulie::gpu::ballot(lane % 3 == 0);
    swaps[t] = ulie::gpu::shfl_xor(lane, 1);
}

// One block of n threads: the sum of 0..n-1 and the max of (t * 7919) % n.
__global__ void block_kernel(float* out) {
    __shared__ float scratch[ULIE_MAX_WARP];
    const int t = static_cast<int>(threadIdx.x);
    const int n = static_cast<int>(blockDim.x);
    const float s = ulie::gpu::block_reduce<false>(static_cast<float>(t), scratch);
    const float m = ulie::gpu::block_reduce<true>(static_cast<float>((t * 7919) % n), scratch);
    if (t == 0) {
        out[0] = s;
        out[1] = m;
    }
}

template <typename T>
std::vector<T> run_and_copy(T* dev, size_t n) {
    std::vector<T> host(n);
    EXPECT_EQ(cudaMemcpy(host.data(), dev, n * sizeof(T), cudaMemcpyDeviceToHost), cudaSuccess);
    return host;
}

TEST(GpuCompat, WarpHelpersMatchTheirDefinition) {
    if (!have_gpu()) {
        GTEST_SKIP() << "no GPU";
    }
    constexpr int kThreads = 4 * ULIE_WARP;
    float* sums = nullptr;
    float* maxes = nullptr;
    lane_mask_t* ballots = nullptr;
    int* swaps = nullptr;
    ASSERT_EQ(cudaMalloc(&sums, kThreads * sizeof(float)), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&maxes, kThreads * sizeof(float)), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&ballots, kThreads * sizeof(lane_mask_t)), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&swaps, kThreads * sizeof(int)), cudaSuccess);
    warp_kernel<<<1, kThreads>>>(sums, maxes, ballots, swaps);
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    const auto s = run_and_copy(sums, kThreads);
    const auto m = run_and_copy(maxes, kThreads);
    const auto b = run_and_copy(ballots, kThreads);
    const auto w = run_and_copy(swaps, kThreads);

    lane_mask_t want_ballot = 0;
    for (int lane = 0; lane < ULIE_WARP; lane += 3) {
        want_ballot |= lane_mask_t{1} << lane;
    }
    for (int t = 0; t < kThreads; ++t) {
        const int lane = t % ULIE_WARP;
        EXPECT_EQ(s[t], static_cast<float>(ULIE_WARP * (ULIE_WARP + 1) / 2)) << "thread " << t;
        EXPECT_EQ(m[t], static_cast<float>(ULIE_WARP - 1)) << "thread " << t;
        EXPECT_EQ(b[t], want_ballot) << "thread " << t;
        EXPECT_EQ(w[t], lane ^ 1) << "thread " << t;
    }
    for (void* p : {static_cast<void*>(sums), static_cast<void*>(maxes),
                    static_cast<void*>(ballots), static_cast<void*>(swaps)}) {
        EXPECT_EQ(cudaFree(p), cudaSuccess);
    }
}

TEST(GpuCompat, BlockReduceForEveryWarpMultipleUpTo1024) {
    if (!have_gpu()) {
        GTEST_SKIP() << "no GPU";
    }
    float* out = nullptr;
    ASSERT_EQ(cudaMalloc(&out, 2 * sizeof(float)), cudaSuccess);
    for (int n = ULIE_WARP; n <= 1024; n += ULIE_WARP) {
        block_kernel<<<1, n>>>(out);
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess) << "block " << n;
        const auto r = run_and_copy(out, 2);
        // n * (n - 1) / 2 is below 2^24 for n <= 1024, so the float sum is exact.
        EXPECT_EQ(r[0], static_cast<float>(n * (n - 1) / 2)) << "block " << n;
        EXPECT_EQ(r[1], static_cast<float>(n - 1)) << "block " << n;
    }
    EXPECT_EQ(cudaFree(out), cudaSuccess);
}

}  // namespace
