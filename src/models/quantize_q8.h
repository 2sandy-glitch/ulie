// SPDX-License-Identifier: Apache-2.0
// models/quantize_q8.h: INT8 weights made at load time (#50, T39, RFC-0007). Each weight row is cut
// into groups of 32 values; a group stores 32 int8 values and one FP16 scale, the rounding rule of
// GGUF's Q8_0. Values and scales sit in two arrays, so the GPU reads each with aligned loads.
#pragma once

#include <cstddef>
#include <cstdint>
#include <span>

#include "ulie/status.h"

namespace ulie::models {

inline constexpr std::size_t kQ8GroupSize = 32;

// Values stored per row: `cols` rounded up to whole groups (the rest is zero).
constexpr std::size_t q8_stride(std::size_t cols) noexcept {
    return (cols + kQ8GroupSize - 1) / kQ8GroupSize * kQ8GroupSize;
}

// Quantises [rows, cols] row-major FP32 values: per group, scale = max|x| / 127 rounded to FP16 and
// q = round(x / scale) in [-127, 127]. q holds rows * q8_stride(cols) values, scales one FP16 bit
// pattern per group. kInvalidArgument for wrong sizes, kOutOfRange for a value that is not finite
// or too large for an FP16 scale.
Status quantize_q8(std::span<const float> x, std::size_t rows, std::size_t cols,
                   std::span<int8_t> q, std::span<uint16_t> scales);

}  // namespace ulie::models
