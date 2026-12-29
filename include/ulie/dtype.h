// SPDX-License-Identifier: Apache-2.0
// ulie/dtype.h: element types (DType), their sizes and names, and host FP16/BF16 conversions.
#pragma once

#include <bit>
#include <cstddef>
#include <cstdint>
#include <string_view>

#include "ulie/status.h"

namespace ulie {

// Element type of a tensor. Values are stable. FP8 comes later as a new value after kI4 (the
// module design keeps room for it); code that switches on DType must handle unknown values.
enum class DType : uint8_t {
    kF32 = 0,   // IEEE 754 binary32
    kF16 = 1,   // IEEE 754 binary16
    kBF16 = 2,  // bfloat16: the top 16 bits of a binary32
    kI32 = 3,   // signed 32-bit integer
    kI8 = 4,    // signed 8-bit integer
    kI4 = 5,    // packed INT4 weights (RFC-0008): two 4-bit codes per byte, never a tensor element
};

// Bits per element; 0 for a value outside the enum.
constexpr size_t dtype_bits(DType dtype) noexcept {
    switch (dtype) {
        case DType::kF32:
        case DType::kI32:
            return 32;
        case DType::kF16:
        case DType::kBF16:
            return 16;
        case DType::kI8:
            return 8;
        case DType::kI4:
            return 0;  // not written yet
    }
    return 0;
}

// Bytes per element; 0 for kI4, where two elements share a byte, and for a value outside the enum.
constexpr size_t dtype_size(DType dtype) noexcept {
    return dtype_bits(dtype) / 8;
}

// True for a type that a tensor can hold, so not for kI4.
constexpr bool is_valid_dtype(DType dtype) noexcept {
    return dtype_size(dtype) != 0;
}

// Short lower-case name: "f32", "f16", "bf16", "i32", "i8", "i4"; "unknown" for other values.
std::string_view dtype_name(DType dtype) noexcept;

// Parses the name of a type that a tensor can hold, ignoring ASCII case. Accepts the short names
// above without "i4" (so safetensors' "F16", "BF16" work) and the long names float32, float16,
// bfloat16, int32, int8. Anything else is a kParseError.
Result<DType> parse_dtype(std::string_view text);

// ---- Host conversions -------------------------------------------------------------------------
// Pure bit manipulation, so the results are identical on every compiler, OS and CPU, need no
// _Float16 or F16C support, and work in constant expressions. Narrowing rounds to nearest, ties
// to even (the IEEE 754 default). Infinities keep their sign; NaN stays NaN (made quiet) and keeps
// its sign; values too large for the target become infinity; values too small become signed zero.
// FP16 and BF16 values are passed as their raw uint16_t bit patterns.

// binary16 bits -> float. Exact (every binary16 value is a binary32 value).
constexpr float f16_bits_to_f32(uint16_t h) noexcept {
    const uint32_t sign = static_cast<uint32_t>(h & 0x8000U) << 16;
    const uint32_t exp = (h >> 10) & 0x1FU;
    uint32_t mant = h & 0x3FFU;
    if (exp == 0x1FU) {  // infinity or NaN: payload moves to the top of the f32 mantissa
        return std::bit_cast<float>(sign | 0x7F800000U | (mant << 13));
    }
    if (exp != 0) {  // normal: re-bias the exponent from 15 to 127
        return std::bit_cast<float>(sign | ((exp + 112U) << 23) | (mant << 13));
    }
    if (mant == 0) {  // signed zero
        return std::bit_cast<float>(sign);
    }
    // Subnormal (mant * 2^-24): shift the leading 1 up to bit 10 and lower the exponent to match.
    uint32_t f32_exp = 113;  // 2^-14 is f32 exponent 127 - 14 = 113
    while ((mant & 0x400U) == 0) {
        mant <<= 1;
        --f32_exp;
    }
    return std::bit_cast<float>(sign | (f32_exp << 23) | ((mant & 0x3FFU) << 13));
}

// float -> binary16 bits, round to nearest even.
constexpr uint16_t f32_to_f16_bits(float f) noexcept {
    const auto x = std::bit_cast<uint32_t>(f);
    const auto sign = static_cast<uint16_t>((x >> 16) & 0x8000U);
    const uint32_t abs = x & 0x7FFFFFFFU;
    if (abs > 0x7F800000U) {  // NaN: keep the top payload bits and set the quiet bit
        return static_cast<uint16_t>(sign | 0x7E00U | ((abs >> 13) & 0x3FFU));
    }
    if (abs >= 0x477FF000U) {  // >= 65520 (halfway past 65504) or infinity -> infinity
        return static_cast<uint16_t>(sign | 0x7C00U);
    }
    if (abs >= 0x38800000U) {  // >= 2^-14: normal binary16
        // Re-bias the exponent (subtract 112 << 23, written as + 0xC8000000 modulo 2^32) and add
        // 0xFFF plus the kept lowest bit, so the 13 dropped bits round to nearest even. A carry
        // out of the mantissa correctly bumps the exponent.
        const uint32_t odd = (abs >> 13) & 1U;
        return static_cast<uint16_t>(sign | ((abs + 0xC8000FFFU + odd) >> 13));
    }
    if (abs <= 0x33000000U) {  // <= 2^-25 (half the smallest subnormal): ties to even -> zero
        return sign;
    }
    // Subnormal binary16: value = m * 2^-24, with m = full f32 significand >> (126 - exp).
    const uint32_t exp = abs >> 23;  // 102..112 here
    const uint32_t significand = (abs & 0x7FFFFFU) | 0x800000U;
    const uint32_t shift = 126U - exp;  // 14..24
    uint32_t m = significand >> shift;
    const uint32_t rem = significand & ((1U << shift) - 1U);
    const uint32_t half = 1U << (shift - 1U);
    if (rem > half || (rem == half && (m & 1U) != 0)) {
        ++m;  // m may become 0x400, which is exactly the smallest normal: still correct
    }
    return static_cast<uint16_t>(sign | m);
}

// bfloat16 bits -> float. Exact.
constexpr float bf16_bits_to_f32(uint16_t b) noexcept {
    return std::bit_cast<float>(static_cast<uint32_t>(b) << 16);
}

// float -> bfloat16 bits, round to nearest even.
constexpr uint16_t f32_to_bf16_bits(float f) noexcept {
    const auto x = std::bit_cast<uint32_t>(f);
    if ((x & 0x7FFFFFFFU) > 0x7F800000U) {  // NaN: truncate and set the quiet bit
        return static_cast<uint16_t>((x >> 16) | 0x0040U);
    }
    // Add 0x7FFF plus the kept lowest bit: rounds to nearest even; overflow carries to infinity.
    const uint32_t odd = (x >> 16) & 1U;
    return static_cast<uint16_t>((x + 0x7FFFU + odd) >> 16);
}

}  // namespace ulie
