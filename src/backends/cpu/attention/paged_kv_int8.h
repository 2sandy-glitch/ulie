// SPDX-License-Identifier: Apache-2.0
// backends/cpu/attention/paged_kv_int8.h: the int8 KV format and the CPU twin of its GPU kernels
// (ST2, #70). Values are signed 8-bit integers with one FP32 scale per (token, KV head) row of
// head_dim numbers:
//
//     scale = max|x| / 127        q_i = round(x_i / scale)        x_i ~ q_i * scale
//
// Keys are FP16: a few key channels are much larger than the rest in every token, so one scale per
// row loses the small ones (docs/design/modules/kv-cache.md has the comparison).
//
// A row is converted when it is written and never touched again, so a token's bytes depend on
// that token alone: not on the batch, the chunk size or the block it lands in. 3 * head_dim + 4
// bytes per key and value row instead of 8 * head_dim.
#pragma once

#include <cstddef>
#include <cstdint>

#include "ulie/status.h"

namespace ulie::cpu {

// One layer of int8 paged KV. Keys (FP16 bits) and values have the FP32 layout (D30, paged_kv.h):
// [num_blocks][block_size][kv_heads][head_dim]; the scales are [num_blocks][block_size][kv_heads].
struct PagedKvInt8Layer {
    uint16_t* k = nullptr;
    int8_t* v = nullptr;
    float* v_scale = nullptr;
    std::size_t num_blocks = 0;
    std::size_t block_size = 0;
    std::size_t kv_heads = 0;
    std::size_t head_dim = 0;

    // Bytes of one token's keys and values in one layer.
    [[nodiscard]] static constexpr std::size_t token_bytes(std::size_t kv_heads,
                                                           std::size_t head_dim) noexcept {
        return kv_heads * (head_dim * (sizeof(uint16_t) + sizeof(int8_t)) + sizeof(float));
    }
};

// Quantises one row of n values into q and returns its scale. An all-zero row (or one too small
// for a scale) gives scale 0 and zeros. A row holding a NaN or an infinity gives an infinite
// scale and zeros, which read back as NaN: the error stays visible instead of becoming a number.
float quantize_kv_row(const float* x, std::size_t n, int8_t* q);

// paged_kv_write (paged_kv.h) into int8 storage: row t of k and v ([n, kv_heads, head_dim]) goes
// to slot slots[t]. kOutOfRange for a slot outside the layer.
Status paged_kv_write_int8(const PagedKvInt8Layer& layer, const int64_t* slots, std::size_t n,
                           const float* k, const float* v);

// Reads the whole layer back as FP32 into k and v, each num_blocks * block_size * kv_heads *
// head_dim floats. Attention over int8 KV is paged_attention over these numbers, so
// paged_attention_ref on them is the oracle of the GPU kernels.
void dequantize_kv(const PagedKvInt8Layer& layer, float* k, float* v);

}  // namespace ulie::cpu
