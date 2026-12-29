// SPDX-License-Identifier: Apache-2.0
// ops/gemm_q4_args.h: INT4 weights and the arguments of their GEMM (RFC-0008), shared by the GPU
// kernels and their CPU references. The pointers are in the memory of the device that runs it.
#pragma once

#include <cstddef>
#include <cstdint>
#include <string_view>

#include "ulie/dtype.h"

namespace ulie::ops {

inline constexpr int kQ4SymmetricZero = 8;    // the zero point of symmetric weights
inline constexpr size_t kQ4CodesPerWord = 8;  // 4-bit codes in the 32-bit word a kernel loads

// The weight matrix W [n, k] of a linear layer, one row per output, as models/pack_q4.h packs it:
// W[r][c] = scale * (code - zero), with the scale and the zero point of row r and group c / group.
struct Q4Weights {
    const uint8_t* codes = nullptr;    // [n, stride / 2]: two codes per byte, the even column low
    const uint16_t* scales = nullptr;  // [n, groups()]: FP16 or BF16 bit patterns
    const uint8_t* zeros = nullptr;    // [n, groups()], 0 .. 15; null: every zero point is 8
    DType scale_type = DType::kF16;    // kF16 or kBF16
    size_t n = 0;
    size_t k = 0;
    size_t stride = 0;  // codes stored per row: k and padding, a multiple of kQ4CodesPerWord
    size_t group = 0;   // columns per scale: 32, 64 or 128; k or more: the row is one group

    [[nodiscard]] constexpr size_t groups() const noexcept {
        return group == 0 ? 0 : (k + group - 1) / group;
    }
};

// C [m, n] = A [m, k] * W^T + beta * C, row-major, A and C in FP32.
struct GemmQ4Args {
    size_t m = 0;
    const float* a = nullptr;
    size_t lda = 0;  // >= w.k
    Q4Weights w;
    float beta = 0.0F;  // 0: C is only written; 1: C holds the bias already
    float* c = nullptr;
    size_t ldc = 0;  // >= w.n
};

// Why `w` cannot be used, or "" when it can. Reads the description, not the buffers.
constexpr std::string_view q4_problem(const Q4Weights& w) noexcept {
    if (w.codes == nullptr || w.scales == nullptr) {
        return "null buffer";
    }
    if (w.scale_type != DType::kF16 && w.scale_type != DType::kBF16) {
        return "scales must be f16 or bf16";
    }
    if (w.k == 0 || w.stride < w.k || w.stride % kQ4CodesPerWord != 0) {
        return "a row must hold k codes in whole 32-bit words";
    }
    if (w.group < w.k && w.group != 32 && w.group != 64 && w.group != 128) {
        return "a group must be 32, 64 or 128 columns or the whole row";
    }
    return {};
}

}  // namespace ulie::ops
