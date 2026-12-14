// SPDX-License-Identifier: Apache-2.0
// gguf_dequant_test.cpp: CPU dequantisation of ggml blocks (T42): hand-checked values, unaligned
// sources and refused sizes and types. Bit equality with llama.cpp is gguf_dequant_golden_test.

#include "backends/cpu/quant/gguf_dequant.h"

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <vector>

#include <gtest/gtest.h>

#include "ulie/status.h"

namespace {

using ulie::ErrorCode;
using ulie::cpu::dequantize;

constexpr uint32_t kF32 = 0;
constexpr uint32_t kF16 = 1;
constexpr uint32_t kQ8_0 = 8;
constexpr uint32_t kBF16 = 30;

// One Q8_0 block: d = 0.5 (f16 0x3800), q[i] = i - 16.
std::vector<std::byte> q8_block() {
    std::vector<std::byte> b(34);
    b[0] = std::byte{0x00};
    b[1] = std::byte{0x38};
    for (int i = 0; i < 32; ++i) {
        b[2 + static_cast<size_t>(i)] = static_cast<std::byte>(static_cast<int8_t>(i - 16));
    }
    return b;
}

TEST(GgufDequant, Q8_0ScalesEveryValue) {
    const auto block = q8_block();
    std::vector<float> out(32);
    ASSERT_TRUE(dequantize(kQ8_0, block, out).ok());
    for (int i = 0; i < 32; ++i) {
        EXPECT_EQ(out[static_cast<size_t>(i)], 0.5F * static_cast<float>(i - 16)) << i;
    }
}

TEST(GgufDequant, PlainTypesAndUnalignedSources) {
    // One spare byte in front, so every source below is misaligned.
    std::vector<std::byte> buf(1 + 12);
    const float f[3] = {1.5F, -2.0F, 3.25F};
    std::memcpy(buf.data() + 1, f, sizeof(f));
    std::vector<float> out(3);
    ASSERT_TRUE(dequantize(kF32, std::span(buf).subspan(1, 12), out).ok());
    EXPECT_EQ(out, std::vector<float>({1.5F, -2.0F, 3.25F}));

    const uint16_t h[2] = {0x3C00, 0xC000};  // f16 1.0, -2.0
    std::memcpy(buf.data() + 1, h, sizeof(h));
    out.resize(2);
    ASSERT_TRUE(dequantize(kF16, std::span(buf).subspan(1, 4), out).ok());
    EXPECT_EQ(out, std::vector<float>({1.0F, -2.0F}));

    const uint16_t bf[2] = {0x3F80, 0x4040};  // bf16 1.0, 3.0
    std::memcpy(buf.data() + 1, bf, sizeof(bf));
    ASSERT_TRUE(dequantize(kBF16, std::span(buf).subspan(1, 4), out).ok());
    EXPECT_EQ(out, std::vector<float>({1.0F, 3.0F}));

    const auto block = q8_block();
    std::vector<std::byte> shifted(1 + block.size());
    std::memcpy(shifted.data() + 1, block.data(), block.size());
    out.resize(32);
    ASSERT_TRUE(dequantize(kQ8_0, std::span(shifted).subspan(1), out).ok());
    EXPECT_EQ(out[31], 7.5F);
}

TEST(GgufDequant, RefusesBadSizesAndTypes) {
    const auto block = q8_block();
    std::vector<float> out(32);
    std::vector<float> partial(31);
    std::vector<float> two(64);
    EXPECT_EQ(dequantize(kQ8_0, block, partial).code(), ErrorCode::kInvalidArgument);
    EXPECT_EQ(dequantize(kQ8_0, block, two).code(), ErrorCode::kInvalidArgument);
    EXPECT_EQ(dequantize(kQ8_0, std::span(block).first(33), out).code(),
              ErrorCode::kInvalidArgument);
    EXPECT_EQ(dequantize(kF32, std::span(block).first(5), std::span(out).first(1)).code(),
              ErrorCode::kInvalidArgument);
    for (const uint32_t t : {2U, 3U, 10U, 11U, 15U, 99U}) {
        EXPECT_EQ(dequantize(t, block, out).code(), ErrorCode::kUnsupported) << t;
        EXPECT_EQ(ulie::cpu::dequant_block(t).elements, 0U) << t;
    }
    // A K-quant super-block is 256 values; a truncated one is refused.
    std::vector<std::byte> k(144);
    std::vector<float> k_out(256);
    EXPECT_TRUE(dequantize(12, k, k_out).ok());
    EXPECT_EQ(dequantize(12, std::span(k).first(143), k_out).code(), ErrorCode::kInvalidArgument);
    EXPECT_EQ(dequantize(14, k, k_out).code(), ErrorCode::kInvalidArgument);  // Q6_K is 210 bytes
    EXPECT_EQ(ulie::cpu::dequant_block(13).bytes, 176U);
    EXPECT_TRUE(dequantize(kQ8_0, {}, {}).ok());
    EXPECT_EQ(ulie::cpu::dequant_block(kQ8_0).bytes, 34U);
}

}  // namespace
