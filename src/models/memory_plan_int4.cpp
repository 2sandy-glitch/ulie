// SPDX-License-Identifier: Apache-2.0
// memory_plan_int4.cpp: int4_weight_bytes, the three arrays of RFC-0008 section 2.

#include "memory_plan_int4.h"

#include <cstdint>

namespace ulie::models {

Int4WeightBytes int4_weight_bytes(uint64_t rows, uint64_t cols, const Int4Layout& layout) {
    const bool one_group = layout.group_size == 0 || layout.group_size >= cols;
    const uint64_t unit = one_group ? 32 : layout.group_size;
    const uint64_t units = (cols + unit - 1) / unit;
    const uint64_t groups = one_group ? 1 : units;
    return {.codes = rows * (units * unit / 2),
            .scales = rows * groups * sizeof(uint16_t),
            .zeros = layout.symmetric ? 0 : rows * groups};
}

}  // namespace ulie::models
