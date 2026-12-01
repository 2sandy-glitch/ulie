// SPDX-License-Identifier: Apache-2.0
// models/cpu/contiguous_kv_cache.h: ContiguousKvCache, one sequence's keys and values per layer in
// one contiguous FP32 buffer. The simple reference cache of the T11 forward pass; the paged cache
// (T12, T14) must give the same output.
#pragma once

#include <cstddef>
#include <vector>

#include "models/cpu/aligned_floats.h"
#include "ulie/status.h"

namespace ulie::models::cpu {

// Layout per layer: keys and values each [capacity, kv_heads, head_dim], row t = position t.
// A forward step writes rows [length(), length() + n) of every layer, then advance(n) makes them
// part of the past. Not thread-safe; one cache per sequence.
class ContiguousKvCache {
public:
    // Allocates layers x 2 x capacity x kv_heads x head_dim floats up front.
    ContiguousKvCache(std::size_t layers, std::size_t capacity, std::size_t kv_heads,
                      std::size_t head_dim);

    [[nodiscard]] std::size_t layers() const noexcept { return keys_.size(); }

    [[nodiscard]] std::size_t capacity() const noexcept { return capacity_; }

    [[nodiscard]] std::size_t length() const noexcept { return length_; }

    // Floats per token row: kv_heads * head_dim.
    [[nodiscard]] std::size_t row_size() const noexcept { return row_size_; }

    // Copies n rows of k and v ([n, kv_heads, head_dim]) to positions [pos, pos + n) of `layer`.
    // kOutOfRange when the rows do not fit in capacity, or layer >= layers().
    Status write(std::size_t layer, std::size_t pos, const float* k, const float* v, std::size_t n);
    // Moves length() forward by n. kOutOfRange past capacity.
    Status advance(std::size_t n);

    // Forgets every row (length 0); keeps the memory.
    void clear() noexcept { length_ = 0; }

    // Start of the layer's key or value rows (row 0). Rows past length() are scratch.
    [[nodiscard]] const float* keys(std::size_t layer) const { return keys_.at(layer).data(); }

    [[nodiscard]] const float* values(std::size_t layer) const { return values_.at(layer).data(); }

private:
    std::size_t capacity_ = 0;
    std::size_t row_size_ = 0;
    std::size_t length_ = 0;
    std::vector<AlignedFloats> keys_;
    std::vector<AlignedFloats> values_;
};

}  // namespace ulie::models::cpu
