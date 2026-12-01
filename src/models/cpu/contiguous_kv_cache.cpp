// SPDX-License-Identifier: Apache-2.0
// contiguous_kv_cache.cpp: the per-sequence contiguous KV cache.

#include "models/cpu/contiguous_kv_cache.h"

#include <algorithm>
#include <cstddef>
#include <string>

#include "ulie/check.h"
#include "ulie/status.h"

namespace ulie::models::cpu {

ContiguousKvCache::ContiguousKvCache(std::size_t layers, std::size_t capacity, std::size_t kv_heads,
                                     std::size_t head_dim)
    : capacity_(capacity), row_size_(kv_heads * head_dim) {
    keys_.reserve(layers);
    values_.reserve(layers);
    for (std::size_t i = 0; i < layers; ++i) {
        keys_.emplace_back(capacity * row_size_);
        values_.emplace_back(capacity * row_size_);
    }
}

Status ContiguousKvCache::write(std::size_t layer, std::size_t pos, const float* k, const float* v,
                                std::size_t n) {
    if (layer >= keys_.size()) {
        return Status::out_of_range("kv cache: layer " + std::to_string(layer) + " of " +
                                    std::to_string(keys_.size()));
    }
    if (pos > capacity_ || n > capacity_ - pos) {
        return Status::out_of_range("kv cache: positions " + std::to_string(pos) + ".." +
                                    std::to_string(pos + n) + " do not fit in capacity " +
                                    std::to_string(capacity_));
    }
    if (n == 0) {
        return {};
    }
    ULIE_CHECK(k != nullptr && v != nullptr, "kv cache: null rows");
    std::copy_n(k, n * row_size_, keys_[layer].data() + (pos * row_size_));
    std::copy_n(v, n * row_size_, values_[layer].data() + (pos * row_size_));
    return {};
}

Status ContiguousKvCache::advance(std::size_t n) {
    if (n > capacity_ - length_) {
        return Status::out_of_range("kv cache: length " + std::to_string(length_) + " + " +
                                    std::to_string(n) + " exceeds capacity " +
                                    std::to_string(capacity_));
    }
    length_ += n;
    return {};
}

}  // namespace ulie::models::cpu
