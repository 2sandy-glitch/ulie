// SPDX-License-Identifier: Apache-2.0
// models/memory_plan_int4.h: the size of an INT4 weight on a GPU, after RFC-0008 section 2 (in
// review).
#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace ulie::models {

// What decides the size of a GPTQ or AWQ checkpoint besides its config (int4_layout() in
// models/int4_checkpoint.h reads it).
struct Int4Layout {
    std::size_t group_size = 0;  // input columns that share a scale; 0, or over a row: the row
    // Every zero point is 8, so none are stored. The packer also leaves them out of a single weight
    // whose zero points happen to be 8, so for other files the plan is an upper bound.
    bool symmetric = false;
    // Projections that the file left as floats, by tensor name; stored in 16 bits.
    // NOLINTNEXTLINE(readability-redundant-member-init): for GCC's -Wmissing-field-initializers
    std::vector<std::string> floats{};
};

// The parts of the device buffer of one [rows, cols] weight.
struct Int4WeightBytes {
    uint64_t codes = 0;   // two per byte; rows are padded to whole groups, or to 32 codes when
                          // the row is one group
    uint64_t scales = 0;  // 16 bits per group and row
    uint64_t zeros = 0;   // one byte per group and row; 0 when symmetric

    [[nodiscard]] uint64_t total() const noexcept { return codes + scales + zeros; }
};

Int4WeightBytes int4_weight_bytes(uint64_t rows, uint64_t cols, const Int4Layout& layout);

// The 16-bit values that q4_tensor_core needs for m rows of activations with k columns: whole tiles
// of 16 x 32. The same number as gpu::q4_tile_values, which gpu_llama_model.cpp checks when it is
// compiled.
constexpr uint64_t int4_tile_values(uint64_t m, uint64_t k) noexcept {
    return ((m + 15) / 16 * 16) * ((k + 31) / 32 * 32);
}

}  // namespace ulie::models
