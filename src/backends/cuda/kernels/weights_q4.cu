// SPDX-License-Identifier: Apache-2.0
// weights_q4.cu: linear layers with the packed INT4 weights of GPTQ and AWQ checkpoints (T47,
// RFC-0008): a 4-bit code per weight, a 16-bit scale and a zero point per group of a row.
// gemm_q4_direct multiplies straight from the packed weights, for decode and small batches;
// gemm_q4_widen widens rows to FP32 for the FP32 GEMM, for prefill. No tensor cores, so both run on
// every device. gemm_q4_widen_bf16 widens to BF16 for the 16-bit GEMM (T48). One source, two
// builds.

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <string>

#include "gpu_compat.h"
#include "gpu_errors.h"
#include "gpu_ops.h"
#include "kernels/half_bits.cuh"
#include "kernels/q4_weights.cuh"
#include "ops/device.h"
#include "ops/gemm_args.h"
#include "ops/gemm_q4_args.h"
#include "ulie/dtype.h"
#include "ulie/status.h"
#include "vendor.h"

namespace ulie::gpu {

namespace {

constexpr int kBlock = 128;  // a multiple of every warp size (32, 64)
constexpr int kTiles = 4;    // tiles per block, whatever the warp size: the host sizes the grid
constexpr int kWord = static_cast<int>(ops::kQ4CodesPerWord);  // codes per 32-bit load

// Four neighbouring values of a row of A. One 16-byte load where the row is aligned for it.
template <bool kAligned>
__device__ __forceinline__ float4 load4(const float* p) {
    if constexpr (kAligned) {
        return *reinterpret_cast<const float4*>(p);
    } else {
        return make_float4(p[0], p[1], p[2], p[3]);
    }
}

// The part of the product that a warp computes at a time: kRows rows of A, kOutputs rows of W.
template <int kRows, int kOutputs>
struct Tile {
    const float* a[kRows];
    size_t output[kOutputs];
    float acc[kRows][kOutputs];
};

// Adds word j of each weight row (columns 8 j to 8 j + 7) to the sums. The codes are unpacked once
// for all rows of A, and each part of A is loaded once for all outputs: from a few rows of A on,
// loading A is what costs time.
template <bool kAligned, bool kPartial, int kRows, int kOutputs>
__device__ __forceinline__ void add_word(const Q4View& w, int j, Tile<kRows, kOutputs>& t) {
    // The bits of 2^23 + x are those of 2^23 with x in the low bits. So a code becomes a float with
    // one OR, and one subtraction takes off 2^23 and the zero point, exactly.
    constexpr uint32_t kTwo23 = 0x4B000000U;
    const int col = j * kWord;
    float step[kOutputs][kWord];  // code - zero
    float scale[kOutputs];
#pragma unroll
    for (int o = 0; o < kOutputs; ++o) {
        const auto* row = reinterpret_cast<const uint32_t*>(w.codes + t.output[o] * w.row_bytes);
        const uint32_t codes = row[j];
        const Q4Group g = read_group(w, t.output[o], col);
        const float bias = __uint_as_float(kTwo23 | g.zero);
        scale[o] = g.scale;
#pragma unroll
        for (int i = 0; i < kWord; ++i) {
            step[o][i] = __uint_as_float(kTwo23 | ((codes >> (4 * i)) & 0xFU)) - bias;
        }
    }
#pragma unroll
    for (int r = 0; r < kRows; ++r) {
        float part[kOutputs];
#pragma unroll
        for (int o = 0; o < kOutputs; ++o) {
            part[o] = 0.0F;
        }
        if constexpr (kPartial) {  // the row of A ends inside this word
#pragma unroll
            for (int i = 0; i < kWord; ++i) {
                const float x = col + i < w.k ? t.a[r][col + i] : 0.0F;
#pragma unroll
                for (int o = 0; o < kOutputs; ++o) {
                    part[o] += step[o][i] * x;
                }
            }
        } else {
#pragma unroll
            for (int i = 0; i < kWord; i += 4) {
                const float4 x = load4<kAligned>(t.a[r] + col + i);
#pragma unroll
                for (int o = 0; o < kOutputs; ++o) {
                    part[o] += step[o][i] * x.x;
                    part[o] += step[o][i + 1] * x.y;
                    part[o] += step[o][i + 2] * x.z;
                    part[o] += step[o][i + 3] * x.w;
                }
            }
        }
#pragma unroll
        for (int o = 0; o < kOutputs; ++o) {
            t.acc[r][o] += scale[o] * part[o];
        }
    }
}

// C[r][o] = sum over c of A[r][c] * W[o][c], + beta * C. A warp computes whole tiles on its own, so
// no thread waits for another warp. Lane l takes the words l, l + warp size, ... of a weight row
// and keeps one FP32 sum per row and output.
//
// With 64-lane warps (AMD CDNA) the 8 x 4 and 4 x 4 tiles need more registers than a warp has and
// spill (T47), so there a warp takes them in parts of 2 x 2. That does not change the bits of a
// sum: each row and output has its own, in the same order. With 32 lanes a tile is one part.
template <int kTileRows, int kTileOutputs, bool kAligned>
__global__ void gemm_q4_kernel(Q4View w, int m, const float* a, size_t lda, float beta, float* c,
                               size_t ldc) {
    constexpr int kRows = ULIE_WARP == 64 && kTileRows > 2 ? 2 : kTileRows;
    constexpr int kOutputs = ULIE_WARP == 64 && kTileOutputs > 2 ? 2 : kTileOutputs;
    constexpr int kDown = kTileRows / kRows;  // parts of a block: kDown x kAcross
    constexpr int kAcross = kTiles * (kTileOutputs / kOutputs);
    const int lane = lane_id();
    const int words = w.k / kWord;
    for (int i = static_cast<int>(threadIdx.x / ULIE_WARP); i < kDown * kAcross;
         i += kBlock / ULIE_WARP) {
        const int row0 = static_cast<int>(blockIdx.y) * kTileRows + i % kDown * kRows;
        const int out0 = (static_cast<int>(blockIdx.x) * kAcross + i / kDown) * kOutputs;
        if (out0 >= w.n) {
            return;
        }
        // Past the last row or output the last one is computed again and not written, so that no
        // loop needs a condition.
        Tile<kRows, kOutputs> t;
#pragma unroll
        for (int r = 0; r < kRows; ++r) {
            t.a[r] = a + static_cast<size_t>(row0 + r < m ? row0 + r : m - 1) * lda;
#pragma unroll
            for (int o = 0; o < kOutputs; ++o) {
                t.acc[r][o] = 0.0F;
            }
        }
#pragma unroll
        for (int o = 0; o < kOutputs; ++o) {
            t.output[o] = static_cast<size_t>(out0 + o < w.n ? out0 + o : w.n - 1);
        }
        for (int j = lane; j < words; j += ULIE_WARP) {
            add_word<kAligned, false>(w, j, t);
        }
        if (w.k % kWord != 0 && lane == 0) {
            add_word<kAligned, true>(w, words, t);
        }
#pragma unroll
        for (int r = 0; r < kRows; ++r) {
#pragma unroll
            for (int o = 0; o < kOutputs; ++o) {
                const float sum = warp_sum(t.acc[r][o]);
                if (lane == 0 && row0 + r < m && out0 + o < w.n) {
                    float* out = c + static_cast<size_t>(row0 + r) * ldc + out0 + o;
                    *out = beta == 0.0F ? sum : sum + beta * *out;  // beta 0: C is not read
                }
            }
        }
    }
}

// out[r, c] = scale * (code - zero), in FP32 or rounded to BF16 (uint16_t), one block per weight
// row. A thread takes one column at a time, so that a warp writes neighbouring values.
template <typename Out>
__global__ void dequant_q4_kernel(Q4View w, size_t first_row, Out* out) {
    const size_t r = blockIdx.x;
    const uint8_t* codes = w.codes + (first_row + r) * w.row_bytes;
    Out* row = out + r * static_cast<size_t>(w.k);
    for (int c = static_cast<int>(threadIdx.x); c < w.k; c += static_cast<int>(blockDim.x)) {
        const uint32_t code = (codes[c / 2] >> (4 * (c % 2))) & 0xFU;
        const Q4Group g = read_group(w, first_row + r, c);
        const float value =
            g.scale * static_cast<float>(static_cast<int>(code) - static_cast<int>(g.zero));
        if constexpr (sizeof(Out) == sizeof(uint16_t)) {
            row[c] = f32_to_bf16_bits_dev(value);
        } else {
            row[c] = value;
        }
    }
}

// Queues the product for the rows [first, first + rows) of A in tiles of kRows x kOutputs.
template <int kRows, int kOutputs>
Status launch(const ops::Device& device, const GemmQ4Args& g, size_t first, size_t rows,
              ops::Stream& stream) {
    constexpr size_t kPerBlock = size_t{kTiles} * kOutputs;
    const float* a = g.a + first * g.lda;
    float* c = g.c + first * g.ldc;
    const dim3 grid(static_cast<unsigned>((g.w.n + kPerBlock - 1) / kPerBlock),
                    static_cast<unsigned>((rows + kRows - 1) / kRows));
    const auto queue = static_cast<cudaStream_t>(stream.native_handle());
    const bool aligned = reinterpret_cast<uintptr_t>(a) % sizeof(float4) == 0 &&
                         (rows == 1 || g.lda % (sizeof(float4) / sizeof(float)) == 0);
    if (aligned) {
        gemm_q4_kernel<kRows, kOutputs, true><<<grid, kBlock, 0, queue>>>(
            view_of(g.w), static_cast<int>(rows), a, g.lda, g.beta, c, g.ldc);
    } else {
        gemm_q4_kernel<kRows, kOutputs, false><<<grid, kBlock, 0, queue>>>(
            view_of(g.w), static_cast<int>(rows), a, g.lda, g.beta, c, g.ldc);
    }
    return to_status(cudaGetLastError(), device.id() + ": gemm_q4_direct launch");
}

template <typename Out>
Status dequant(ops::Device& device, const char* op, const Q4Weights& w, size_t first_row,
               size_t rows, Out* out, ops::Stream& stream) {
    if (rows == 0) {
        return {};
    }
    if (out == nullptr || first_row >= w.n || rows > w.n - first_row) {
        return refuse(device, op, "null output or rows outside the weights");
    }
    ULIE_RETURN_IF_ERROR(check_weights(device, op, w));
    ULIE_RETURN_IF_ERROR(make_current(device, op));
    dequant_q4_kernel<Out>
        <<<static_cast<unsigned>(rows), kBlock, 0,
           static_cast<cudaStream_t>(stream.native_handle())>>>(view_of(w), first_row, out);
    return to_status(cudaGetLastError(), device.id() + ": " + op + " launch");
}

}  // namespace

Status gemm_q4_direct(ops::Device& device, const GemmQ4Args& g, ops::Stream& stream) {
    constexpr const char* kOp = "gemm_q4_direct";
    if (g.m == 0 || g.w.n == 0) {
        return {};
    }
    ULIE_RETURN_IF_ERROR(check_gemm(device, kOp, g));
    constexpr size_t kTallest = 8;       // rows of the largest tile
    constexpr size_t kMaxGridY = 65535;  // the CUDA and HIP limit
    if (g.m > kTallest * kMaxGridY) {
        return refuse(device, kOp, "too many rows");
    }
    ULIE_RETURN_IF_ERROR(make_current(device, kOp));
    // Tiles of eight rows, then one shorter tile for the rest.
    const size_t whole = g.m / kTallest * kTallest;
    if (whole > 0) {
        ULIE_RETURN_IF_ERROR((launch<8, 4>(device, g, 0, whole, stream)));
    }
    switch (g.m - whole) {
        case 0:
            return {};
        case 1:
            return launch<1, 1>(device, g, whole, 1, stream);
        case 2:
            return launch<2, 2>(device, g, whole, 2, stream);
        case 3:
        case 4:
            return launch<4, 4>(device, g, whole, g.m - whole, stream);
        default:
            return launch<8, 4>(device, g, whole, g.m - whole, stream);
    }
}

Status dequant_q4(ops::Device& device, const Q4Weights& w, size_t first_row, size_t rows,
                  float* out, ops::Stream& stream) {
    return dequant(device, "dequant_q4", w, first_row, rows, out, stream);
}

Status dequant_q4_bf16(ops::Device& device, const Q4Weights& w, size_t first_row, size_t rows,
                       uint16_t* out, ops::Stream& stream) {
    return dequant(device, "dequant_q4_bf16", w, first_row, rows, out, stream);
}

Status gemm_q4_widen(ops::Device& device, const GemmQ4Args& g, const Q4WidenWork& work,
                     ops::Stream& stream) {
    constexpr const char* kOp = "gemm_q4_widen";
    if (g.m == 0 || g.w.n == 0) {
        return {};
    }
    ULIE_RETURN_IF_ERROR(check_gemm(device, kOp, g));
    const size_t step = work.rows == nullptr ? 0 : work.floats / g.w.k;
    if (step == 0) {
        return refuse(device, kOp, "the scratch memory holds less than one row");
    }
    for (size_t at = 0; at < g.w.n; at += step) {
        const size_t rows = std::min(step, g.w.n - at);
        ULIE_RETURN_IF_ERROR(dequant_q4(device, g.w, at, rows, work.rows, stream));
        const ops::GemmArgs part{.trans_b = true,
                                 .m = g.m,
                                 .n = rows,
                                 .k = g.w.k,
                                 .a = g.a,
                                 .lda = g.lda,
                                 .b = work.rows,
                                 .ldb = g.w.k,
                                 .beta = g.beta,
                                 .c = g.c + at,
                                 .ldc = g.ldc};
        ULIE_RETURN_IF_ERROR(work.vendor ? gemm_vendor(device, part, stream)
                                         : gemm_generic(device, part, stream));
    }
    return {};
}

Status gemm_q4_widen_bf16(ops::Device& device, const GemmQ4Args& g, const Q4WidenBf16Work& work,
                          ops::Stream& stream) {
    constexpr const char* kOp = "gemm_q4_widen_bf16";
    if (g.m == 0 || g.w.n == 0) {
        return {};
    }
    ULIE_RETURN_IF_ERROR(check_gemm(device, kOp, g));
    const size_t step = work.rows == nullptr ? 0 : work.values / g.w.k;
    if (step == 0) {
        return refuse(device, kOp, "the scratch memory holds less than one row");
    }
    for (size_t at = 0; at < g.w.n; at += step) {
        const size_t rows = std::min(step, g.w.n - at);
        ULIE_RETURN_IF_ERROR(dequant_q4_bf16(device, g.w, at, rows, work.rows, stream));
        // The vendor path rounds A again for every part. That is little work next to the product.
        const GemmW16Args part{.m = g.m,
                               .n = rows,
                               .k = g.w.k,
                               .a = g.a,
                               .lda = g.lda,
                               .w = work.rows,
                               .ldw = g.w.k,
                               .w_dtype = DType::kBF16,
                               .beta = g.beta,
                               .c = g.c + at,
                               .ldc = g.ldc,
                               .a16 = work.a16};
        ULIE_RETURN_IF_ERROR(work.vendor ? gemm_w16_vendor(device, part, stream)
                                         : gemm_w16_generic(device, part, stream));
    }
    return {};
}

}  // namespace ulie::gpu
