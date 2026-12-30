// SPDX-License-Identifier: Apache-2.0
// weights_q4_tensor_core.cu: large batches times the packed INT4 weights of GPTQ and AWQ
// checkpoints on NVIDIA tensor cores (T48, RFC-0008): A in BF16, codes unpacked in registers, a
// FP32 sum per group that is multiplied by the group's scale.
//
// The design follows Marlin, Copyright (C) Marlin.2024 Elias Frantar, Apache-2.0,
// github.com/IST-DASLab/marlin at 1f25790 (Frantar, Castro, Chen, Hoefler, Alistarh, 2024, arXiv
// 2408.11743), and its version in vLLM, modified by Neural Magic: tiles of 16 x 16 x 16, 64 rows
// per pass, a code turned into a float with one OR. This code is written new, with these changes:
// the row layout of ops/gemm_q4_args.h, nvcuda::wmma instead of inline PTX, sums and scales in
// FP32, and a warp that computes its outputs alone, so there are no stripes and no locks.
// PROVENANCE.md has the details.
//
// NVIDIA only: the HIP build gets a function that refuses every device, and AMD GPUs use q4_widen.

#include <cstddef>
#include <cstdint>
#include <span>
#include <string>

#include "gpu_ops.h"
#include "ops/device.h"
#include "ops/ops_registry.h"
#include "ops/q4_pick.h"
#include "ulie/status.h"
#include "vendor.h"

#if defined(ULIE_CUDA)
#include <algorithm>
#include <cmath>

#include <cuda_bf16.h>

#include <mma.h>

#include "gpu_compat.h"
#include "gpu_errors.h"
#include "kernels/q4_weights.cuh"
#endif

namespace ulie::gpu {

namespace {

constexpr const char* kOp = "gemm_q4_tensor_core";

#if defined(ULIE_CUDA)

constexpr int kSide = 16;         // rows, outputs and columns of one tensor-core product
constexpr int kStep = 2 * kSide;  // columns that a warp takes at a time, in two products
constexpr int kWarps = 4;         // per block; each has kSide outputs of its own
constexpr int kBlock = kWarps * ULIE_WARP;
constexpr int kMostTiles = 4;  // tiles of kSide rows that a warp computes at once: 64 rows

// 256 values per product of 16 columns: the caller's scratch memory holds the tiles below.
static_assert(q4_tile_values(kSide, kStep) == size_t{2} * kSide * kSide);

// Tensor cores take BF16 from compute capability 8.0. The build for sm_75 keeps the kernels, with
// nothing in them, because the host code names them; no such device gets past the check below.
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800
#define ULIE_BF16_MMA 1  // NOLINT(cppcoreguidelines-macro-usage)

namespace wmma = nvcuda::wmma;
using RowsTile =
    wmma::fragment<wmma::matrix_a, kSide, kSide, kSide, __nv_bfloat16, wmma::row_major>;
using WeightsTile =
    wmma::fragment<wmma::matrix_b, kSide, kSide, kSide, __nv_bfloat16, wmma::col_major>;
using SumsTile = wmma::fragment<wmma::accumulator, kSide, kSide, kSide, float>;

constexpr int kLaneValues = SumsTile::num_elements;  // of the 256 values of a tile in each lane: 8
static_assert(kLaneValues == kSide * kSide / ULIE_WARP);

// The same bits as another type; std::bit_cast is not a device function. The argument is a copy: a
// reference to device memory would become 16 loads of one byte.
template <typename To, typename From>
__device__ __forceinline__ To same_bits(const From from) {
    static_assert(sizeof(To) == sizeof(From));
    To to;
    memcpy(&to, &from, sizeof(To));
    return to;
}

// Four pairs of code - zero in BF16 from the 8 codes of a word: (0, 4), (1, 5), (2, 6), (3, 7),
// because one shift and one mask bring two codes into place. The bits of 128 + x are those of 128
// with x in the low bits, so an OR makes a code a float and one subtraction takes off 128 and the
// zero point, exactly.
__device__ __forceinline__ uint4 unpack(uint32_t word, uint32_t zero) {
    constexpr uint32_t k128 = 0x43004300U;  // 128.0F twice in BF16
    const uint32_t bias = k128 | (zero * 0x00010001U);
    const auto pair = [&](int i) {
        const uint32_t codes = k128 | ((word >> (4 * i)) & 0x000F000FU);
        return same_bits<uint32_t>(
            __hsub2(same_bits<__nv_bfloat162>(codes), same_bits<__nv_bfloat162>(bias)));
    };
    return make_uint4(pair(0), pair(1), pair(2), pair(3));
}
#endif

// Rounds A to BF16 and stores it in tiles of 16 rows and 16 columns, one warp per tile. Product s
// of a row of tiles has 16 of the 32 columns that start at s / 2 * 32: word s % 2 (8 columns) of
// the first half and of the second, in the order that unpack() gives the codes.
//
// tiles[(row of tiles * products + s) * 32 + lane] is what load_matrix_sync put into the registers
// of that lane, so the product below gets a tile back with one 16-byte load per lane. How a tile
// maps to registers is undocumented and differs between architectures: nothing here depends on it,
// because the same lane of the same GPU reads the values back into the same type.
//
// Memory: a lane reads 8 neighbouring floats of one row; nothing past row m or column k is read.
__global__ void round_to_tiles_kernel(const float* a, size_t lda, int m, int k, int products,
                                      uint4* tiles) {
#if defined(ULIE_BF16_MMA)
    __shared__ alignas(32) uint4 shared[kWarps][ULIE_WARP];
    const int lane = lane_id();
    const int warp = static_cast<int>(threadIdx.x / ULIE_WARP);
    const int s = (static_cast<int>(blockIdx.x) * kWarps) + warp;
    if (s >= products) {
        return;
    }
    const int row = (static_cast<int>(blockIdx.y) * kSide) + (lane / 2);
    const int col = (s / 2 * kStep) + (lane % 2 * kSide) + (s % 2 * (kSide / 2));
    const auto at = [&](int c) {
        return row < m && c < k ? a[(static_cast<size_t>(row) * lda) + c] : 0.0F;
    };
    const auto pair = [&](int i) {
        return same_bits<uint32_t>(__floats2bfloat162_rn(at(col + i), at(col + i + 4)));
    };
    shared[warp][lane] = make_uint4(pair(0), pair(1), pair(2), pair(3));
    __syncwarp();
    RowsTile tile;
    wmma::load_matrix_sync(tile, reinterpret_cast<const __nv_bfloat16*>(shared[warp]), kSide);
    const size_t index = (static_cast<size_t>(blockIdx.y) * products) + s;
    tiles[(index * ULIE_WARP) + lane] = same_bits<uint4>(tile);
#endif
}

// C[r][o] = sum over c of A[r][c] * W[o][c], + beta * C. A warp computes 16 outputs for kTiles
// tiles of rows on its own, so no thread waits for another warp.
//
// Memory: for 32 columns, a lane reads 8 bytes of codes from its weight row and 32 bytes of A per
// tile of rows. The blocks that follow each other in x share the weights, the warps of a block
// share the rows of A. The launch bounds leave 128 registers, so that four blocks fit on a
// multiprocessor.
template <int kTiles>
__global__ __launch_bounds__(kBlock,
                             4) void gemm_q4_tensor_core_kernel(Q4View w, int m, int products,
                                                                const uint4* tiles, float beta,
                                                                float* c, size_t ldc) {
#if defined(ULIE_BF16_MMA)
    // One tile per warp, for the weights of a step (two products in BF16), then for C.
    __shared__ alignas(32) float shared[kWarps][kSide * kSide];
    __shared__ float shared_scales[kWarps][kSide];
    const int lane = lane_id();
    const int warp = static_cast<int>(threadIdx.x / ULIE_WARP);
    const int out0 = ((static_cast<int>(blockIdx.y) * kWarps) + warp) * kSide;
    if (out0 >= w.n) {
        return;
    }
    float* tile = shared[warp];
    float* scales = shared_scales[warp];
    const int row0 = static_cast<int>(blockIdx.x) * kTiles * kSide;

    // The output that each value of a tile of sums belongs to. The mapping is undocumented, so it
    // is read off a tile that holds its own column numbers.
#pragma unroll
    for (int i = 0; i < kLaneValues; ++i) {
        tile[(lane * kLaneValues) + i] = static_cast<float>(i + (lane % 2 * kLaneValues));
    }
    __syncwarp();
    SumsTile sums[kTiles];
    wmma::load_matrix_sync(sums[0], tile, kSide, wmma::mem_row_major);
    int output[kLaneValues];
#pragma unroll
    for (int i = 0; i < kLaneValues; ++i) {
        output[i] = static_cast<int>(sums[0].x[i]);
    }

    SumsTile group[kTiles];
#pragma unroll
    for (int t = 0; t < kTiles; ++t) {
        wmma::fill_fragment(sums[t], 0.0F);
        wmma::fill_fragment(group[t], 0.0F);
    }
    const auto tile0 = static_cast<size_t>(blockIdx.x) * kTiles;
    const uint4* rows = tiles + (tile0 * products * ULIE_WARP) + lane;
    const size_t next_tile = static_cast<size_t>(products) * ULIE_WARP;
    // Past the last output the last one is computed again and not written, so that no loop needs a
    // condition.
    const auto row = static_cast<size_t>(out0 + lane / 2 < w.n ? out0 + lane / 2 : w.n - 1);
    const auto* codes = reinterpret_cast<const uint2*>(w.codes + (row * w.row_bytes)) + lane % 2;

    // One warp adds all of K for its outputs, front to back, in products of the same depth (16) for
    // every tile of rows. So the last bits of a row depend on the layer alone, never on how many
    // rows, or which, share its batch (test: ARowDoesNotDependOnItsNeighbours). Keep it so: no part
    // of K may go to another warp or block, and no tile size along K may follow the number of rows,
    // as it does in Marlin (128 columns for up to 16 rows, 64 for more).
    const int steps = (w.k + kStep - 1) / kStep;
    const int group_steps = w.group_shift == 31 ? steps : (1 << w.group_shift) / kStep;
    for (int first = 0; first < steps; first += group_steps) {
        const Q4Group g = read_group(w, row, first * kStep);
        __syncwarp();  // every lane is done with the scales of the last group
        if (lane % 2 == 0) {
            scales[lane / 2] = g.scale;
        }
        const int end = first + group_steps < steps ? first + group_steps : steps;
        for (int j = first; j < end; ++j) {
            const uint2 words = codes[2 * j];
            __syncwarp();  // every lane is done with the weights of the last step
            auto* weights = reinterpret_cast<uint4*>(tile);
            weights[lane] = unpack(words.x, g.zero);
            weights[ULIE_WARP + lane] = unpack(words.y, g.zero);
            __syncwarp();
#pragma unroll
            for (int i = 0; i < 2; ++i) {
                WeightsTile b;
                wmma::load_matrix_sync(
                    b, reinterpret_cast<const __nv_bfloat16*>(weights + (i * ULIE_WARP)), kSide);
#pragma unroll
                for (int t = 0; t < kTiles; ++t) {
                    const auto a =
                        same_bits<RowsTile>(rows[(t * next_tile) + (((2 * j) + i) * ULIE_WARP)]);
                    wmma::mma_sync(group[t], a, b, group[t]);
                }
            }
        }
        // fmaf and not a product and a sum, so that no compiler setting changes the rounding.
#pragma unroll
        for (int i = 0; i < kLaneValues; ++i) {
            const float scale = scales[output[i]];
#pragma unroll
            for (int t = 0; t < kTiles; ++t) {
                sums[t].x[i] = fmaf(scale, group[t].x[i], sums[t].x[i]);
                group[t].x[i] = 0.0F;
            }
        }
    }

#pragma unroll
    for (int t = 0; t < kTiles; ++t) {
        __syncwarp();  // every lane is done with the tile
        wmma::store_matrix_sync(tile, sums[t], kSide, wmma::mem_row_major);
        __syncwarp();
#pragma unroll
        for (int i = 0; i < kLaneValues; ++i) {
            const int r = (2 * i) + (lane / kSide);
            const int o = lane % kSide;
            const int row_of_c = row0 + (t * kSide) + r;
            if (row_of_c < m && out0 + o < w.n) {
                float* out = c + (static_cast<size_t>(row_of_c) * ldc) + out0 + o;
                const float sum = tile[(r * kSide) + o];
                *out = beta == 0.0F ? sum : fmaf(beta, *out, sum);  // beta 0: C is not read
            }
        }
    }
#endif
}

// Queues the product for `count` tiles of rows from tile `first` on, kTiles per block.
template <int kTiles>
Status launch(const ops::Device& device, const GemmQ4Args& g, int products, const uint4* tiles,
              size_t first, size_t count, ops::Stream& stream) {
    const size_t row0 = first * kSide;
    const size_t rows = std::min(g.m - row0, count * kSide);
    constexpr size_t kOutputs = size_t{kWarps} * kSide;
    const dim3 grid(static_cast<unsigned>(count / kTiles),
                    static_cast<unsigned>((g.w.n + kOutputs - 1) / kOutputs));
    gemm_q4_tensor_core_kernel<kTiles>
        <<<grid, kBlock, 0, static_cast<cudaStream_t>(stream.native_handle())>>>(
            view_of(g.w), static_cast<int>(rows), products, tiles + (first * products * ULIE_WARP),
            g.beta, g.c + (row0 * g.ldc), g.ldc);
    return to_status(cudaGetLastError(), device.id() + ": gemm_q4_tensor_core launch");
}

Status multiply(ops::Device& device, const GemmQ4Args& g, std::span<uint16_t> tiles,
                ops::Stream& stream) {
    if (g.m == 0 || g.w.n == 0) {
        return {};
    }
    ULIE_RETURN_IF_ERROR(check_gemm(device, kOp, g));
    if (g.w.stride % kStep != 0 || reinterpret_cast<uintptr_t>(g.w.codes) % sizeof(uint2) != 0) {
        return refuse(device, kOp, "needs rows of whole steps of 32 codes, aligned to 8 bytes");
    }
    if (tiles.size() < q4_tile_values(g.m, g.w.k) ||
        reinterpret_cast<uintptr_t>(tiles.data()) % sizeof(uint4) != 0) {
        return refuse(device, kOp, "the scratch memory is too small or not aligned to 16 bytes");
    }
    const size_t row_tiles = (g.m + kSide - 1) / kSide;
    constexpr size_t kMaxGridY = 65535;  // the CUDA limit
    if (row_tiles > kMaxGridY || g.w.n > kMaxGridY * kWarps * kSide) {
        return refuse(device, kOp, "too many rows or outputs");
    }
    ULIE_RETURN_IF_ERROR(make_current(device, kOp));

    auto* const rounded = reinterpret_cast<uint4*>(tiles.data());
    const int products = 2 * ((static_cast<int>(g.w.k) + kStep - 1) / kStep);
    const dim3 grid(static_cast<unsigned>((products + kWarps - 1) / kWarps),
                    static_cast<unsigned>(row_tiles));
    round_to_tiles_kernel<<<grid, kBlock, 0, static_cast<cudaStream_t>(stream.native_handle())>>>(
        g.a, g.lda, static_cast<int>(g.m), static_cast<int>(g.w.k), products, rounded);
    ULIE_RETURN_IF_ERROR(
        to_status(cudaGetLastError(), device.id() + ": gemm_q4_tensor_core rounding launch"));

    // Four tiles of rows per block, then one row of blocks for the one to three that are left.
    const size_t rest = row_tiles % kMostTiles;
    const size_t whole = row_tiles - rest;
    if (whole > 0) {
        ULIE_RETURN_IF_ERROR(launch<4>(device, g, products, rounded, 0, whole, stream));
    }
    switch (rest) {
        case 1:
            return launch<1>(device, g, products, rounded, whole, 1, stream);
        case 2:
            return launch<2>(device, g, products, rounded, whole, 2, stream);
        case 3:
            return launch<3>(device, g, products, rounded, whole, 3, stream);
        default:
            return {};
    }
}

#else

// Never reached: no AMD GPU has a compute capability, so the check below refuses it.
Status multiply(ops::Device& device, const GemmQ4Args& /*g*/, std::span<uint16_t> /*tiles*/,
                ops::Stream& /*stream*/) {
    return Status::unsupported(device.id() + ": " + kOp + ": needs an NVIDIA GPU");
}

#endif

}  // namespace

Status gemm_q4_tensor_core(ops::Device& device, const GemmQ4Args& g, std::span<uint16_t> tiles,
                           ops::Stream& stream) {
    const std::string why = ops::missing_caps(ops::kQ4TensorCoreNeeds, device.caps());
    if (!why.empty()) {
        return Status::unsupported(device.id() + ": " + kOp + ": " + why);
    }
    return multiply(device, g, tiles, stream);
}

}  // namespace ulie::gpu
