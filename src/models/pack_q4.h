// SPDX-License-Identifier: Apache-2.0
// models/pack_q4.h: INT4 weights of a GPTQ or AWQ checkpoint in the one layout that every GPU
// kernel reads (RFC-0008, T47). The formats differ in the file, not on the GPU.
#pragma once

#include <cstddef>
#include <cstdint>
#include <string_view>
#include <vector>

#include "int4_config.h"
#include "int4_weights.h"
#include "ulie/dtype.h"
#include "ulie/loader.h"
#include "ulie/status.h"

namespace ulie::models {

// The arrays that ops::Q4Weights (ops/gemm_q4_args.h) points at, in host memory.
struct PackedQ4 {
    std::size_t rows = 0;            // outputs
    std::size_t cols = 0;            // inputs
    std::size_t stride = 0;          // codes stored per row, a multiple of 32
    std::size_t group = 0;           // columns per scale: 32, 64, 128 or cols
    DType scale_type = DType::kF16;  // kF16 or kBF16
    std::vector<uint8_t> codes;      // [rows, stride / 2]: two per byte, the even column low
    std::vector<uint16_t> scales;    // [rows, groups], bit patterns
    std::vector<uint8_t> zeros;      // [rows, groups]; empty when every zero point is 8
};

// Packs one weight without changing any value. Rows are padded to whole groups (a row that is one
// group: to 32 codes) with the zero point of the last group, so padding stands for 0.
//
// kUnsupported, naming the weight, for what no GPU kernel reads: groups of another size than 32,
// 64, 128 or the whole row, columns in activation order (desc_act), and scales that neither FP16
// nor BF16 holds exactly. kInvalidArgument when the arrays do not match the sizes.
Result<PackedQ4> pack_q4(Int4Weights weights);

// Reads the INT4 weight of `module` from an open checkpoint and packs it; the file pages it came
// from may then leave host memory. Errors: those of unpack_int4 and pack_q4.
Result<PackedQ4> load_packed_q4(const Int4Config& config, const loader::WeightSource& source,
                                std::string_view module, std::size_t rows, std::size_t cols);

}  // namespace ulie::models
