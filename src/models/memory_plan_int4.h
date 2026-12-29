// SPDX-License-Identifier: Apache-2.0
// models/memory_plan_int4.h: the size of an INT4 weight on a GPU, after RFC-0008 section 2. The RFC
// is in review and nothing loads such weights yet: T47 switches this on by setting
// MemorySettings::int4.
#pragma once

#include <cstddef>
#include <cstdint>

namespace ulie::models {

// The two facts of a GPTQ or AWQ checkpoint that decide its size.
struct Int4Layout {
    std::size_t group_size = 0;  // input columns that share a scale; 0, or over a row: the row
    bool symmetric = false;      // every zero point is 8, so none are stored
};

// The device buffers of one [rows, cols] weight.
struct Int4WeightBytes {
    uint64_t codes = 0;   // two per byte; rows are padded to whole groups, or to 32 codes when
                          // the row is one group
    uint64_t scales = 0;  // 16 bits per group and row
    uint64_t zeros = 0;   // one byte per group and row; 0 when symmetric
};

Int4WeightBytes int4_weight_bytes(uint64_t rows, uint64_t cols, const Int4Layout& layout);

}  // namespace ulie::models
