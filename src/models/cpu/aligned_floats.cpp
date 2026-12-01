// SPDX-License-Identifier: Apache-2.0
// aligned_floats.cpp: allocation of AlignedFloats.

#include "models/cpu/aligned_floats.h"

#include <algorithm>
#include <cstddef>
#include <new>

namespace ulie::models::cpu {

AlignedFloats::AlignedFloats(std::size_t n) : size_(n) {
    if (n == 0) {
        return;
    }
    if (n > (static_cast<std::size_t>(-1) - kAlignment) / sizeof(float)) {
        throw std::bad_alloc();
    }
    // Round the byte size up to whole cache lines, so SIMD tails never cross into another object.
    const std::size_t bytes = ((n * sizeof(float)) + kAlignment - 1) / kAlignment * kAlignment;
    void* raw = ::operator new(bytes, std::align_val_t{kAlignment});
    data_.reset(static_cast<float*>(raw));
    std::fill_n(data_.get(), bytes / sizeof(float), 0.0F);
}

}  // namespace ulie::models::cpu
