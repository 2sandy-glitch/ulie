// SPDX-License-Identifier: Apache-2.0
// pack_q4.cpp: INT4 weights of a checkpoint to the packed layout of the GPU kernels (RFC-0008).

#include "pack_q4.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "int4_config.h"
#include "int4_weights.h"
#include "ulie/dtype.h"
#include "ulie/loader.h"
#include "ulie/status.h"

namespace ulie::models {

namespace {

constexpr std::size_t kRowCodes = 32;  // rows are whole units of this many codes: 16 bytes

std::size_t round_up(std::size_t n, std::size_t unit) {
    return (n + unit - 1) / unit * unit;
}

// The scales as bit patterns of `type`, or nothing when one of them would change its value.
std::optional<std::vector<uint16_t>> exact_scales(std::span<const float> scales, DType type) {
    const bool bf16 = type == DType::kBF16;
    std::vector<uint16_t> bits;
    bits.reserve(scales.size());
    for (const float s : scales) {
        const uint16_t b = bf16 ? f32_to_bf16_bits(s) : f32_to_f16_bits(s);
        if ((bf16 ? bf16_bits_to_f32(b) : f16_bits_to_f32(b)) != s) {
            return std::nullopt;
        }
        bits.push_back(b);
    }
    return bits;
}

// Rows of w.row_stride() bytes to rows of `stride` codes; padding gets the zero point of the last
// group of its row, which stands for the weight 0.
std::vector<uint8_t> padded_codes(const Int4Weights& w, std::size_t stride) {
    std::vector<uint8_t> out(w.rows * (stride / 2));
    for (std::size_t r = 0; r < w.rows; ++r) {
        uint8_t* row = out.data() + (r * (stride / 2));
        const unsigned zero = w.zeros[((r + 1) * w.groups()) - 1];
        std::fill_n(row, stride / 2, static_cast<uint8_t>(zero * 0x11U));
        std::memcpy(row, w.codes.data() + (r * w.row_stride()), w.row_stride());
        if (w.cols % 2 != 0) {  // the last code shares its byte with padding
            uint8_t& last = row[w.cols / 2];
            last = static_cast<uint8_t>((last & 0x0FU) | (zero << 4U));
        }
    }
    return out;
}

}  // namespace

Result<PackedQ4> pack_q4(Int4Weights w) {
    const std::size_t groups = w.group_size == 0 ? 0 : w.groups();
    if (groups == 0 || w.codes.size() != w.rows * w.row_stride() ||
        w.scales.size() != w.rows * groups || w.zeros.size() != w.rows * groups) {
        return Status::invalid_argument(w.name + ": the INT4 arrays do not match " +
                                        std::to_string(w.rows) + " x " + std::to_string(w.cols));
    }
    if (!w.order.empty()) {
        return Status::unsupported(
            w.name +
            ": the columns are grouped in activation order (desc_act), which the GPU kernels do "
            "not read yet; run this checkpoint with --device cpu, or use one made with desc_act "
            "false");
    }
    const std::size_t group = w.group_size;
    if (group < w.cols && group != 32 && group != 64 && group != 128) {
        return Status::unsupported(w.name + ": a scale for every " + std::to_string(group) +
                                   " columns; the GPU kernels read groups of 32, 64, 128 or a "
                                   "whole row. Run this checkpoint with --device cpu");
    }

    PackedQ4 p;
    p.rows = w.rows;
    p.cols = w.cols;
    p.group = std::min(group, w.cols);
    p.stride = round_up(w.cols, group < w.cols ? group : kRowCodes);
    std::optional<std::vector<uint16_t>> scales = exact_scales(w.scales, DType::kF16);
    if (!scales) {
        p.scale_type = DType::kBF16;
        scales = exact_scales(w.scales, DType::kBF16);
    }
    if (!scales) {
        return Status::unsupported(
            w.name +
            ": a scale needs more bits than f16 or bf16 have, and the GPU "
            "kernels read only those. Run this checkpoint with --device cpu");
    }
    p.scales = std::move(*scales);
    // The loader stores codes in the same order, so only short rows are written again.
    p.codes = p.stride == w.cols ? std::move(w.codes) : padded_codes(w, p.stride);
    if (!std::ranges::all_of(w.zeros, [](uint8_t z) { return z == kInt4SymmetricZero; })) {
        p.zeros = std::move(w.zeros);
    }
    return p;
}

Result<PackedQ4> load_packed_q4(const Int4Config& config, const loader::WeightSource& source,
                                std::string_view module, std::size_t rows, std::size_t cols) {
    ULIE_ASSIGN_OR_RETURN(Int4Weights weights, unpack_int4(config, source, module, rows, cols));
    ULIE_ASSIGN_OR_RETURN(const std::vector<Int4TensorShape> stored,
                          int4_tensor_shapes(config, module, rows, cols));
    for (const Int4TensorShape& t : stored) {
        if (const loader::TensorInfo* info = source.find(t.name); info != nullptr) {
            source.release(*info);
        }
    }
    return pack_q4(std::move(weights));
}

}  // namespace ulie::models
