// SPDX-License-Identifier: Apache-2.0
// int8_kv_twin.h: one int8 KV layer of the CPU twin (ST2) that owns its memory, for the GPU grids.
#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

#include "backends/cpu/attention/paged_kv_int8.h"

namespace ulie_test {

// No quantised number (they are in [-127, 127]): a byte still holding it was never written.
inline constexpr int8_t kUnwrittenInt8 = -128;
// An FP16 NaN pattern that no conversion of a number gives.
inline constexpr uint16_t kUnwrittenF16 = 0x7DEAU;

struct Int8KvTwin {
    std::vector<uint16_t> k;
    std::vector<int8_t> v;
    std::vector<float> v_scale;

    // Storage for `slots` tokens: every number unwritten, every scale `unwritten_scale`.
    void resize(std::size_t slots, std::size_t kv_heads, std::size_t head_dim,
                float unwritten_scale) {
        k.assign(slots * kv_heads * head_dim, kUnwrittenF16);
        v.assign(k.size(), kUnwrittenInt8);
        v_scale.assign(slots * kv_heads, unwritten_scale);
    }

    [[nodiscard]] ulie::cpu::PagedKvInt8Layer layer(std::size_t num_blocks, std::size_t block_size,
                                                    std::size_t kv_heads, std::size_t head_dim) {
        return {.k = k.data(),
                .v = v.data(),
                .v_scale = v_scale.data(),
                .num_blocks = num_blocks,
                .block_size = block_size,
                .kv_heads = kv_heads,
                .head_dim = head_dim};
    }
};

}  // namespace ulie_test
