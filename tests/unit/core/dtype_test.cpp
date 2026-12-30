// SPDX-License-Identifier: Apache-2.0
// dtype_test.cpp: DType sizes and names, parse_dtype, and the FP16/BF16 <-> F32 host conversions.

#include "ulie/dtype.h"

#include <bit>
#include <cmath>
#include <cstdint>
#include <limits>

#include <gtest/gtest.h>

namespace {

using ulie::DType;
using ulie::ErrorCode;

constexpr DType kAll[] = {DType::kF32, DType::kF16, DType::kBF16, DType::kI32, DType::kI8};

TEST(DType, Sizes) {
    EXPECT_EQ(ulie::dtype_size(DType::kF32), 4U);
    EXPECT_EQ(ulie::dtype_size(DType::kF16), 2U);
    EXPECT_EQ(ulie::dtype_size(DType::kBF16), 2U);
    EXPECT_EQ(ulie::dtype_size(DType::kI32), 4U);
    EXPECT_EQ(ulie::dtype_size(DType::kI8), 1U);
    static_assert(ulie::dtype_size(DType::kF16) == 2, "dtype_size is constexpr");
}

TEST(DType, UnknownValueHasSizeZeroAndIsInvalid) {
    // A value outside the enum on purpose.
    // NOLINTNEXTLINE(clang-analyzer-optin.core.EnumCastOutOfRange)
    const auto bad = static_cast<DType>(99);
    EXPECT_EQ(ulie::dtype_size(bad), 0U);
    EXPECT_FALSE(ulie::is_valid_dtype(bad));
    EXPECT_EQ(ulie::dtype_name(bad), "unknown");
    for (const DType d : kAll) {
        EXPECT_TRUE(ulie::is_valid_dtype(d));
    }
}

TEST(DType, Bits) {
    EXPECT_EQ(ulie::dtype_bits(DType::kI4), 4U);
    for (const DType d : kAll) {
        EXPECT_EQ(ulie::dtype_bits(d), 8 * ulie::dtype_size(d)) << ulie::dtype_name(d);
    }
    // NOLINTNEXTLINE(clang-analyzer-optin.core.EnumCastOutOfRange): outside the enum on purpose
    EXPECT_EQ(ulie::dtype_bits(static_cast<DType>(99)), 0U);
}

// INT4 weights share bytes, so an element has no address and no tensor, file or setting can name
// the type.
TEST(DType, I4IsNotATensorType) {
    EXPECT_EQ(ulie::dtype_name(DType::kI4), "i4");
    EXPECT_EQ(ulie::dtype_size(DType::kI4), 0U);
    EXPECT_FALSE(ulie::is_valid_dtype(DType::kI4));
    EXPECT_FALSE(ulie::parse_dtype("i4").ok());
}

TEST(DType, Names) {
    EXPECT_EQ(ulie::dtype_name(DType::kF32), "f32");
    EXPECT_EQ(ulie::dtype_name(DType::kF16), "f16");
    EXPECT_EQ(ulie::dtype_name(DType::kBF16), "bf16");
    EXPECT_EQ(ulie::dtype_name(DType::kI32), "i32");
    EXPECT_EQ(ulie::dtype_name(DType::kI8), "i8");
}

TEST(DType, NamesRoundTrip) {
    for (const DType d : kAll) {
        const auto parsed = ulie::parse_dtype(ulie::dtype_name(d));
        ASSERT_TRUE(parsed.ok()) << ulie::dtype_name(d);
        EXPECT_EQ(parsed.value(), d);
    }
}

TEST(DType, ParseAcceptsUpperCaseAndLongNames) {
    // Safetensors headers use "F16", "BF16"; configs often say "float16", "bfloat16".
    EXPECT_EQ(ulie::parse_dtype("BF16").value(), DType::kBF16);
    EXPECT_EQ(ulie::parse_dtype("F32").value(), DType::kF32);
    EXPECT_EQ(ulie::parse_dtype("float32").value(), DType::kF32);
    EXPECT_EQ(ulie::parse_dtype("float16").value(), DType::kF16);
    EXPECT_EQ(ulie::parse_dtype("bfloat16").value(), DType::kBF16);
    EXPECT_EQ(ulie::parse_dtype("int32").value(), DType::kI32);
    EXPECT_EQ(ulie::parse_dtype("Int8").value(), DType::kI8);
}

TEST(DType, ParseErrors) {
    for (const char* text : {"", "f64", "fp8", "int4", "f 16", "f16 ", "bf16x"}) {
        const auto r = ulie::parse_dtype(text);
        ASSERT_FALSE(r.ok()) << '"' << text << '"';
        EXPECT_EQ(r.status().code(), ErrorCode::kParseError);
        EXPECT_FALSE(r.status().message().empty());
    }
}

// ---- FP16 -------------------------------------------------------------------------------------

bool f16_is_nan(uint16_t h) {
    return (h & 0x7C00U) == 0x7C00U && (h & 0x03FFU) != 0;
}

TEST(Fp16, EveryBitPatternRoundTrips) {
    int nans = 0;
    for (uint32_t i = 0; i <= 0xFFFFU; ++i) {
        const auto h = static_cast<uint16_t>(i);
        const float f = ulie::f16_bits_to_f32(h);
        const uint16_t back = ulie::f32_to_f16_bits(f);
        if (f16_is_nan(h)) {
            ++nans;
            EXPECT_TRUE(std::isnan(f)) << std::hex << i;
            EXPECT_TRUE(f16_is_nan(back)) << std::hex << i;
            EXPECT_EQ(back & 0x8000U, h & 0x8000U) << "NaN sign kept, " << std::hex << i;
        } else {
            EXPECT_EQ(back, h) << std::hex << i;
        }
    }
    EXPECT_EQ(nans, 2 * 1023);
}

TEST(Fp16, KnownValues) {
    EXPECT_EQ(ulie::f32_to_f16_bits(1.0F), 0x3C00U);
    EXPECT_EQ(ulie::f32_to_f16_bits(-2.0F), 0xC000U);
    EXPECT_EQ(ulie::f32_to_f16_bits(65504.0F), 0x7BFFU);
    EXPECT_EQ(ulie::f32_to_f16_bits(0.0F), 0x0000U);
    EXPECT_EQ(ulie::f32_to_f16_bits(-0.0F), 0x8000U);
    EXPECT_EQ(ulie::f32_to_f16_bits(std::ldexp(1.0F, -24)), 0x0001U);  // smallest subnormal
    EXPECT_EQ(ulie::f32_to_f16_bits(std::ldexp(1.0F, -14)), 0x0400U);  // smallest normal
    EXPECT_EQ(ulie::f16_bits_to_f32(0x3C00U), 1.0F);
    EXPECT_EQ(ulie::f16_bits_to_f32(0xC000U), -2.0F);
    EXPECT_EQ(ulie::f16_bits_to_f32(0x7BFFU), 65504.0F);
    EXPECT_EQ(ulie::f16_bits_to_f32(0x0001U), std::ldexp(1.0F, -24));
    EXPECT_EQ(ulie::f16_bits_to_f32(0x3555U), 0.333251953125F);
    static_assert(ulie::f32_to_f16_bits(1.0F) == 0x3C00U, "constexpr");
    static_assert(ulie::f16_bits_to_f32(0x3C00U) == 1.0F, "constexpr");
}

TEST(Fp16, InfinityAndOverflow) {
    constexpr float kInf = std::numeric_limits<float>::infinity();
    EXPECT_EQ(ulie::f32_to_f16_bits(kInf), 0x7C00U);
    EXPECT_EQ(ulie::f32_to_f16_bits(-kInf), 0xFC00U);
    EXPECT_EQ(ulie::f32_to_f16_bits(1.0e6F), 0x7C00U);
    EXPECT_EQ(ulie::f32_to_f16_bits(-1.0e6F), 0xFC00U);
    EXPECT_EQ(ulie::f32_to_f16_bits(std::numeric_limits<float>::max()), 0x7C00U);
    // 65520 is halfway between 65504 (odd mantissa) and 65536: ties to even -> infinity.
    EXPECT_EQ(ulie::f32_to_f16_bits(65520.0F), 0x7C00U);
    EXPECT_EQ(ulie::f32_to_f16_bits(65519.996F), 0x7BFFU);
    EXPECT_EQ(ulie::f16_bits_to_f32(0x7C00U), kInf);
    EXPECT_EQ(ulie::f16_bits_to_f32(0xFC00U), -kInf);
}

TEST(Fp16, NanFromF32StaysNan) {
    const float qnan = std::numeric_limits<float>::quiet_NaN();
    EXPECT_TRUE(f16_is_nan(ulie::f32_to_f16_bits(qnan)));
    EXPECT_TRUE(f16_is_nan(ulie::f32_to_f16_bits(-qnan)));
    // A NaN whose payload sits only in the low 13 bits must not turn into infinity.
    EXPECT_TRUE(f16_is_nan(ulie::f32_to_f16_bits(std::bit_cast<float>(0x7F800001U))));
}

TEST(Fp16, RoundsToNearestEven) {
    // 1 + 2^-11 is halfway between 1.0 (even) and 1 + 2^-10 (odd): rounds down to 1.0.
    EXPECT_EQ(ulie::f32_to_f16_bits(1.0F + std::ldexp(1.0F, -11)), 0x3C00U);
    // 1 + 3 * 2^-11 is halfway between 1 + 2^-10 (odd) and 1 + 2^-9 (even): rounds up.
    EXPECT_EQ(ulie::f32_to_f16_bits(1.0F + (3.0F * std::ldexp(1.0F, -11))), 0x3C02U);
    // Just above the halfway point rounds up.
    EXPECT_EQ(ulie::f32_to_f16_bits(std::bit_cast<float>(0x3F801001U)), 0x3C01U);
    // Subnormal range: 2^-25 is halfway between 0 and 2^-24: ties to even -> 0.
    EXPECT_EQ(ulie::f32_to_f16_bits(std::ldexp(1.0F, -25)), 0x0000U);
    EXPECT_EQ(ulie::f32_to_f16_bits(std::bit_cast<float>(0x33000001U)), 0x0001U);
    // 3 * 2^-25 is halfway between 2^-24 (odd) and 2^-23 (even): rounds up to 2^-23.
    EXPECT_EQ(ulie::f32_to_f16_bits(3.0F * std::ldexp(1.0F, -25)), 0x0002U);
    // Largest subnormal rounding up into the smallest normal.
    EXPECT_EQ(ulie::f32_to_f16_bits(std::bit_cast<float>(0x387FF000U)), 0x0400U);
}

TEST(Fp16, TinyValuesFlushToSignedZero) {
    EXPECT_EQ(ulie::f32_to_f16_bits(1.0e-10F), 0x0000U);
    EXPECT_EQ(ulie::f32_to_f16_bits(-1.0e-10F), 0x8000U);
    EXPECT_EQ(ulie::f32_to_f16_bits(std::numeric_limits<float>::denorm_min()), 0x0000U);
}

// ---- BF16 -------------------------------------------------------------------------------------

bool bf16_is_nan(uint16_t b) {
    return (b & 0x7F80U) == 0x7F80U && (b & 0x007FU) != 0;
}

TEST(Bf16, EveryBitPatternRoundTrips) {
    int nans = 0;
    for (uint32_t i = 0; i <= 0xFFFFU; ++i) {
        const auto b = static_cast<uint16_t>(i);
        const float f = ulie::bf16_bits_to_f32(b);
        const uint16_t back = ulie::f32_to_bf16_bits(f);
        if (bf16_is_nan(b)) {
            ++nans;
            EXPECT_TRUE(std::isnan(f)) << std::hex << i;
            EXPECT_TRUE(bf16_is_nan(back)) << std::hex << i;
            EXPECT_EQ(back & 0x8000U, b & 0x8000U) << std::hex << i;
        } else {
            EXPECT_EQ(back, b) << std::hex << i;
        }
    }
    EXPECT_EQ(nans, 2 * 127);
}

TEST(Bf16, KnownValues) {
    EXPECT_EQ(ulie::f32_to_bf16_bits(1.0F), 0x3F80U);
    EXPECT_EQ(ulie::f32_to_bf16_bits(-2.0F), 0xC000U);
    EXPECT_EQ(ulie::bf16_bits_to_f32(0x3F80U), 1.0F);
    EXPECT_EQ(ulie::bf16_bits_to_f32(0x7F7FU), 3.3895313892515355e38F);  // largest finite
    static_assert(ulie::f32_to_bf16_bits(1.0F) == 0x3F80U, "constexpr");
}

TEST(Bf16, RoundsToNearestEven) {
    // Halfway, lower neighbour even (0x3F80): stays.
    EXPECT_EQ(ulie::f32_to_bf16_bits(std::bit_cast<float>(0x3F808000U)), 0x3F80U);
    // Halfway, lower neighbour odd (0x3F81): rounds up to even 0x3F82.
    EXPECT_EQ(ulie::f32_to_bf16_bits(std::bit_cast<float>(0x3F818000U)), 0x3F82U);
    // Below and above halfway.
    EXPECT_EQ(ulie::f32_to_bf16_bits(std::bit_cast<float>(0x3F807FFFU)), 0x3F80U);
    EXPECT_EQ(ulie::f32_to_bf16_bits(std::bit_cast<float>(0x3F808001U)), 0x3F81U);
    // Negative halfway case, odd lower neighbour.
    EXPECT_EQ(ulie::f32_to_bf16_bits(std::bit_cast<float>(0xBF818000U)), 0xBF82U);
}

TEST(Bf16, InfinityOverflowAndNan) {
    constexpr float kInf = std::numeric_limits<float>::infinity();
    EXPECT_EQ(ulie::f32_to_bf16_bits(kInf), 0x7F80U);
    EXPECT_EQ(ulie::f32_to_bf16_bits(-kInf), 0xFF80U);
    // FLT_MAX rounds up past the largest finite bf16 into infinity.
    EXPECT_EQ(ulie::f32_to_bf16_bits(std::numeric_limits<float>::max()), 0x7F80U);
    EXPECT_TRUE(bf16_is_nan(ulie::f32_to_bf16_bits(std::numeric_limits<float>::quiet_NaN())));
    // Payload only in the low 16 bits: must stay NaN, not become infinity.
    EXPECT_TRUE(bf16_is_nan(ulie::f32_to_bf16_bits(std::bit_cast<float>(0x7F800001U))));
    EXPECT_TRUE(bf16_is_nan(ulie::f32_to_bf16_bits(std::bit_cast<float>(0xFF800001U))));
}

}  // namespace
