// SPDX-License-Identifier: Apache-2.0
// q4_test_util.h: random INT4 weights in the packed layout of ops/gemm_q4_args.h, for the tests of
// the CPU references and of the GPU kernels (T47).
#pragma once

#include <cstddef>
#include <cstdint>
#include <random>
#include <string>
#include <vector>

#include "ops/gemm_q4_args.h"
#include "ulie/dtype.h"

namespace ulie_test {

struct Q4Shape {
    size_t n = 0;
    size_t k = 0;
    size_t group = 0;  // k or more: one group for the row
    ulie::DType scale_type = ulie::DType::kF16;
    bool symmetric = false;

    [[nodiscard]] std::string text() const {
        return "n " + std::to_string(n) + " k " + std::to_string(k) + " group " +
               std::to_string(group) + " " + std::string(ulie::dtype_name(scale_type)) +
               (symmetric ? " symmetric" : " with zero points");
    }
};

// Every code, zero point and sign, scales near the 0.001 to 0.02 of real models, and random codes
// in the padding of a row, which must never count.
struct Q4 {
    Q4Shape shape;
    size_t stride = 0;
    std::vector<uint8_t> codes;
    std::vector<uint16_t> scales;
    std::vector<uint8_t> zeros;  // empty: symmetric

    Q4(const Q4Shape& s, uint32_t seed) : shape(s) {
        const size_t unit = s.group < s.k ? s.group : 32;
        stride = (s.k + unit - 1) / unit * unit;
        std::mt19937 rng(seed);
        std::uniform_int_distribution<int> byte(0, 255);
        std::uniform_int_distribution<int> zero(0, 15);
        std::uniform_real_distribution<float> scale(0.001F, 0.02F);
        for (size_t i = 0; i < s.n * stride / 2; ++i) {
            codes.push_back(static_cast<uint8_t>(byte(rng)));
        }
        for (size_t i = 0; i < s.n * view().groups(); ++i) {
            const float f = scale(rng);
            scales.push_back(s.scale_type == ulie::DType::kBF16 ? ulie::f32_to_bf16_bits(f)
                                                                : ulie::f32_to_f16_bits(f));
            if (!s.symmetric) {
                zeros.push_back(static_cast<uint8_t>(zero(rng)));
            }
        }
    }

    // Pointers to host memory; a GPU test replaces them.
    [[nodiscard]] ulie::ops::Q4Weights view() const {
        return {.codes = codes.data(),
                .scales = scales.data(),
                .zeros = zeros.empty() ? nullptr : zeros.data(),
                .scale_type = shape.scale_type,
                .n = shape.n,
                .k = shape.k,
                .stride = stride,
                .group = shape.group};
    }

    // The weight by the formula of the layout.
    [[nodiscard]] float at(size_t row, size_t col) const {
        const uint32_t pair = codes[(row * stride + col) / 2];
        const auto code = static_cast<float>(col % 2 == 0 ? pair % 16U : pair / 16U);
        const size_t g = row * view().groups() + col / shape.group;
        const float zero = shape.symmetric ? 8.0F : static_cast<float>(zeros[g]);
        const float scale = shape.scale_type == ulie::DType::kBF16
                                ? ulie::bf16_bits_to_f32(scales[g])
                                : ulie::f16_bits_to_f32(scales[g]);
        return scale * (code - zero);
    }
};

}  // namespace ulie_test
