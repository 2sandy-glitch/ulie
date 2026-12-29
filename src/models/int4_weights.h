// SPDX-License-Identifier: Apache-2.0
// int4_weights.h: Int4Weights, one INT4 weight matrix in a layout that no file format or kernel
// owns, read from GPTQ and AWQ tensors, and its exact FP32 form.
#pragma once

#include <cstddef>
#include <cstdint>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "int4_config.h"
#include "ulie/dtype.h"
#include "ulie/loader.h"
#include "ulie/status.h"

namespace ulie::models {

inline constexpr uint8_t kInt4SymmetricZero = 8;  // the zero point of symmetric weights

// weight[r][c] = scale[r][g] * (code[r][c] - zero[r][g]), with g the group of column c.
//
// Rows are output features, columns are input features, both in the model's own order, as in the
// Hugging Face "[out, in]" weight. Everything is row-major.
struct Int4Weights {
    std::string name;  // the module, e.g. "model.layers.0.self_attn.q_proj"
    std::size_t rows = 0;
    std::size_t cols = 0;
    std::size_t group_size = 0;  // 1 .. cols; the last group may hold fewer columns

    // Two codes per byte, the even column in the low four bits; row_stride() bytes per row.
    std::vector<uint8_t> codes;
    std::vector<float> scales;       // [rows, groups()], widened exactly
    DType scale_type = DType::kF32;  // the scales' type in the file, which holds them exactly
    std::vector<uint8_t> zeros;      // [rows, groups()], 0 .. 15

    // Activation order (GPTQ desc_act): order[k] is the column at place k, and places
    // [g * group_size, (g + 1) * group_size) form group g. Empty: columns are in natural order,
    // so column c is in group c / group_size.
    std::vector<int32_t> order;

    [[nodiscard]] std::size_t groups() const noexcept {
        return cols == 0 ? 0 : ((cols - 1) / group_size) + 1;
    }

    [[nodiscard]] std::size_t row_stride() const noexcept { return (cols + 1) / 2; }

    [[nodiscard]] uint8_t code(std::size_t row, std::size_t col) const noexcept {
        const uint8_t pair = codes[(row * row_stride()) + (col / 2)];
        return col % 2 == 0 ? pair & 0xFU : pair >> 4U;
    }
};

// A tensor that a packed weight is stored in.
struct Int4TensorShape {
    std::string name;
    std::vector<int64_t> shape;
    bool integer = false;  // i32; otherwise f32, f16 or bf16
    bool required = true;
};

// The tensors that hold the packed [rows, cols] weight of `module` in this format: qweight, qzeros,
// scales and, for GPTQ, g_idx. kInvalidArgument when the format cannot hold such a weight.
Result<std::vector<Int4TensorShape>> int4_tensor_shapes(const Int4Config& config,
                                                        std::string_view module, std::size_t rows,
                                                        std::size_t cols);

// Reads the packed [rows, cols] weight of `module`. Shapes and dtypes are checked before anything
// is allocated. Errors name the tensor: kInvalidArgument for a missing tensor, a wrong shape or
// dtype, a scale that is not finite, a zero point other than 8 in a symmetric file, or a group
// index that does not fill every group; kUnsupported for a GPTQ v1 zero point stored as 15, which
// existing tools read in two ways.
Result<Int4Weights> unpack_int4(const Int4Config& config, const loader::WeightSource& source,
                                std::string_view module, std::size_t rows, std::size_t cols);

// Writes the FP32 weight, [rows, cols] row-major. The code minus the zero point is exact, and so
// is its product with a scale stored as FP16 or BF16. kInvalidArgument when out.size() is wrong.
Status dequantize_int4(const Int4Weights& weights, std::span<float> out);

}  // namespace ulie::models
