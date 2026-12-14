// SPDX-License-Identifier: Apache-2.0
// gguf_dequant.h: GGUF (ggml) tensor blocks to float32 on the CPU (T42, T43). The results equal
// llama.cpp's reference dequantisation bit for bit (tests/golden/gguf-dequant/).
#pragma once

#include <cstddef>
#include <cstdint>
#include <span>

#include "ulie/status.h"

namespace ulie::cpu {

// Elements and bytes per block of a ggml type id the CPU can dequantise; {0, 0} for any other.
// T42: F32 (0), F16 (1), Q8_0 (8), BF16 (30). T43: Q4_K (12), Q5_K (13), Q6_K (14).
struct QuantBlock {
    uint32_t elements = 0;
    uint32_t bytes = 0;
};

[[nodiscard]] QuantBlock dequant_block(uint32_t ggml_type) noexcept;

// Dequantises out.size() elements of type `ggml_type` from `src`, which must hold exactly
// out.size() / elements whole blocks. `src` needs no alignment (it may point into a mapped file).
// kUnsupported for a type the CPU cannot dequantise; kInvalidArgument when out.size() is not a
// whole number of blocks or src has another size.
//
// Q8_0 block (34 bytes, 32 values): an f16 scale d, then 32 int8 q; value = q * d in float32,
// which is exact (an 11-bit mantissa times an 8-bit integer fits in float32).
// Q4_K (144 bytes, 256 values): f16 d and dmin, 8 packed 6-bit scale/min pairs, 4-bit q;
// value = (d * sc) * q - (dmin * m). Q5_K (176 bytes) adds a fifth bit per value. Q6_K (210
// bytes): 6-bit q - 32 from low and high bit planes, 16 int8 scales and an f16 d; value =
// (d * scale) * q. Every product is rounded to float32 on its own, as llama.cpp's reference does.
Status dequantize(uint32_t ggml_type, std::span<const std::byte> src, std::span<float> out);

}  // namespace ulie::cpu
