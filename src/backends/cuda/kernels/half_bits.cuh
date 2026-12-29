// SPDX-License-Identifier: Apache-2.0
// half_bits.cuh: FP16 and BF16 <-> FP32 conversions on raw uint16_t bit patterns, for device code.
// The same rules as the host versions in ulie/dtype.h (round to nearest even, NaN stays NaN,
// FP16 overflow goes to infinity), written with bit operations only, so CUDA and HIP build the
// same code and no vendor half type is needed (D31).
#pragma once

#include <cstdint>

#include "ulie/dtype.h"
#include "vendor.h"

namespace ulie::gpu {

// bfloat16 bits -> float. Exact.
__device__ __forceinline__ float bf16_bits_to_f32_dev(uint16_t b) {
    return __uint_as_float(static_cast<uint32_t>(b) << 16);
}

// binary16 bits -> float. Exact (normal, subnormal, zero, infinity, NaN).
__device__ __forceinline__ float f16_bits_to_f32_dev(uint16_t h) {
    const uint32_t sign = static_cast<uint32_t>(h & 0x8000U) << 16;
    const uint32_t exp = (h >> 10) & 0x1FU;
    uint32_t mant = h & 0x3FFU;
    if (exp == 0x1FU) {
        return __uint_as_float(sign | 0x7F800000U | (mant << 13));
    }
    if (exp != 0) {
        return __uint_as_float(sign | ((exp + 112U) << 23) | (mant << 13));
    }
    if (mant == 0) {
        return __uint_as_float(sign);
    }
    uint32_t f32_exp = 113;
    while ((mant & 0x400U) == 0) {
        mant <<= 1;
        --f32_exp;
    }
    return __uint_as_float(sign | (f32_exp << 23) | ((mant & 0x3FFU) << 13));
}

// binary16 bits -> float for a finite value: exact, without the loop above. No FP32 subnormal takes
// part, so the result does not depend on whether the device flushes them.
__device__ __forceinline__ float f16_finite_to_f32_dev(uint16_t h) {
    const uint32_t bits = static_cast<uint32_t>(h & 0x7FFFU) << 13;
    // A normal value needs only the other exponent bias. A subnormal one is read as 2^-14 too much.
    const float v = bits >= (1U << 23) ? __uint_as_float(bits + (112U << 23))
                                       : __uint_as_float(bits + (113U << 23)) - 0x1p-14F;
    return __uint_as_float(__float_as_uint(v) | (static_cast<uint32_t>(h & 0x8000U) << 16));
}

// float -> bfloat16 bits, round to nearest even.
__device__ __forceinline__ uint16_t f32_to_bf16_bits_dev(float f) {
    const uint32_t x = __float_as_uint(f);
    if ((x & 0x7FFFFFFFU) > 0x7F800000U) {
        return static_cast<uint16_t>((x >> 16) | 0x0040U);
    }
    const uint32_t odd = (x >> 16) & 1U;
    return static_cast<uint16_t>((x + 0x7FFFU + odd) >> 16);
}

// float -> binary16 bits, round to nearest even; values past the FP16 range become infinity.
__device__ __forceinline__ uint16_t f32_to_f16_bits_dev(float f) {
    const uint32_t x = __float_as_uint(f);
    const auto sign = static_cast<uint16_t>((x >> 16) & 0x8000U);
    const uint32_t abs = x & 0x7FFFFFFFU;
    if (abs > 0x7F800000U) {
        return static_cast<uint16_t>(sign | 0x7E00U | ((abs >> 13) & 0x3FFU));
    }
    if (abs >= 0x477FF000U) {
        return static_cast<uint16_t>(sign | 0x7C00U);
    }
    if (abs >= 0x38800000U) {
        const uint32_t odd = (abs >> 13) & 1U;
        return static_cast<uint16_t>(sign | ((abs + 0xC8000FFFU + odd) >> 13));
    }
    if (abs <= 0x33000000U) {
        return sign;
    }
    const uint32_t exp = abs >> 23;
    const uint32_t significand = (abs & 0x7FFFFFU) | 0x800000U;
    const uint32_t shift = 126U - exp;
    uint32_t m = significand >> shift;
    const uint32_t rem = significand & ((1U << shift) - 1U);
    const uint32_t half = 1U << (shift - 1U);
    if (rem > half || (rem == half && (m & 1U) != 0)) {
        ++m;
    }
    return static_cast<uint16_t>(sign | m);
}

// One template switch for kernels that read either 16-bit format.
template <bool kBf16>
__device__ __forceinline__ float w16_to_f32(uint16_t bits) {
    if constexpr (kBf16) {
        return bf16_bits_to_f32_dev(bits);
    } else {
        return f16_bits_to_f32_dev(bits);
    }
}

template <bool kBf16>
__device__ __forceinline__ uint16_t f32_to_w16(float v) {
    if constexpr (kBf16) {
        return f32_to_bf16_bits_dev(v);
    } else {
        return f32_to_f16_bits_dev(v);
    }
}

}  // namespace ulie::gpu
