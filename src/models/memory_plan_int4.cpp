// SPDX-License-Identifier: Apache-2.0
// memory_plan_int4.cpp: int4_weight_bytes (stub: the tests come first).

#include "memory_plan_int4.h"

#include <cstdint>

namespace ulie::models {

Int4WeightBytes int4_weight_bytes(uint64_t /*rows*/, uint64_t /*cols*/,
                                  const Int4Layout& /*layout*/) {
    return {};
}

}  // namespace ulie::models
