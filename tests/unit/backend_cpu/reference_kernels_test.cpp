// SPDX-License-Identifier: Apache-2.0
// reference_kernels_test.cpp: known values for the scalar references, worked out by hand or from
// the formulas in Hugging Face transformers (Llama/Qwen RMSNorm, RoPE, SiLU, Llama 3 rope scaling).

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <numeric>
#include <vector>

#include <gtest/gtest.h>

#include "backends/cpu/cpu_kernels.h"
#include "kernel_test_util.h"
#include "ulie/status.h"

namespace {

using ulie_test::all_near;

TEST(RmsNormRef, KnownVector) {
    // mean(x^2) = (1 + 4 + 9 + 16) / 4 = 7.5, rms = sqrt(7.5) = 2.7386127875
    const std::vector<float> x = {1.0F, 2.0F, 3.0F, 4.0F};
    const std::vector<float> w = {1.0F, 0.5F, 2.0F, -1.0F};
    std::vector<float> y(4);
    ulie::cpu::rms_norm_ref(x.data(), w.data(), y.data(), 1, 4, 0.0F);
    const double rms = std::sqrt(7.5);
    const std::vector<float> want = {static_cast<float>(1.0 / rms), static_cast<float>(1.0 / rms),
                                     static_cast<float>(6.0 / rms), static_cast<float>(-4.0 / rms)};
    EXPECT_TRUE(all_near(y, want, 1e-6, 0.0));
}

TEST(RmsNormRef, EpsKeepsZeroRowFinite) {
    const std::vector<float> x(8, 0.0F);
    const std::vector<float> w(8, 1.0F);
    std::vector<float> y(8, 1.0F);
    ulie::cpu::rms_norm_ref(x.data(), w.data(), y.data(), 1, 8, 1e-6F);
    EXPECT_EQ(y, std::vector<float>(8, 0.0F));
}

TEST(SiluMulRef, KnownValues) {
    // silu(g) = g * sigmoid(g)
    const std::vector<float> gate = {0.0F, 1.0F, -1.0F, 2.0F, 10.0F};
    const std::vector<float> up = {5.0F, 1.0F, 1.0F, 2.0F, 1.0F};
    std::vector<float> out(5);
    ulie::cpu::silu_mul_ref(gate.data(), up.data(), out.data(), 5);
    const std::vector<float> want = {0.0F, 0.7310585786F, -0.2689414214F, 2.0F * 1.7615941560F,
                                     9.9995460007F};
    EXPECT_TRUE(all_near(out, want, 1e-6, 1e-7));
}

TEST(SoftmaxRef, KnownRowSumsToOne) {
    std::vector<float> x = {1.0F, 2.0F, 3.0F};
    ulie::cpu::softmax_ref(x.data(), 3, 3, nullptr);
    EXPECT_TRUE(all_near(x, {0.0900305732F, 0.2447284711F, 0.6652409558F}, 1e-6, 0.0));
    const std::vector<float> big = ulie_test::random_vector(4096, 21, -50.0F, 50.0F);
    std::vector<float> row = big;
    ulie::cpu::softmax_ref(row.data(), row.size(), row.size(), nullptr);
    EXPECT_NEAR(std::accumulate(row.begin(), row.end(), 0.0), 1.0, 1e-5);
}

TEST(SoftmaxRef, CausalPrefixAndMask) {
    std::vector<float> x = {1.0F, 2.0F, 3.0F, 100.0F, 100.0F};
    ulie::cpu::softmax_ref(x.data(), 5, 2, nullptr);  // only the first two are visible
    EXPECT_TRUE(all_near(x, {0.2689414214F, 0.7310585786F, 0.0F, 0.0F, 0.0F}, 1e-6, 0.0));

    const float inf = std::numeric_limits<float>::infinity();
    std::vector<float> y = {1.0F, 2.0F, 3.0F};
    const std::vector<float> mask = {0.0F, -inf, 0.0F};
    ulie::cpu::softmax_ref(y.data(), 3, 3, mask.data());
    EXPECT_TRUE(all_near(y, {0.1192029220F, 0.0F, 0.8807970780F}, 1e-6, 0.0));
}

TEST(RopeInvFreq, DefaultFrequencies) {
    std::vector<float> inv(4);
    ASSERT_TRUE(ulie::cpu::rope_inv_freq(8, 10000.0, nullptr, inv.data()).ok());
    // 1 / 10000^(2i/8) for i = 0..3
    EXPECT_TRUE(all_near(inv, {1.0F, 0.1F, 0.01F, 0.001F}, 1e-7, 0.0));
}

TEST(RopeInvFreq, Llama3ScalingTable) {
    // theta 500000, head_dim 8, factor 8, low 1, high 4, original 8192 (Llama 3.1 settings).
    // Wavelengths 2*pi/f: 6.28 and 167 (< 2048: kept), 4443 (between: blended),
    // 118142 (> 8192: divided by 8). Blend for i = 2: s = (8192 / 4442.88 - 1) / 3 = 0.28128,
    // f = 0.00141421 * ((1 - s) / 8 + s) = 5.2484616e-4. Worked out by hand, checked in Python.
    const ulie::cpu::Llama3RopeScaling scaling{.factor = 8.0,
                                               .low_freq_factor = 1.0,
                                               .high_freq_factor = 4.0,
                                               .original_max_position_embeddings = 8192.0};
    std::vector<float> inv(4);
    ASSERT_TRUE(ulie::cpu::rope_inv_freq(8, 500000.0, &scaling, inv.data()).ok());
    EXPECT_TRUE(
        all_near(inv, {1.0F, 3.760603093e-02F, 5.248461610e-04F, 6.647869871e-06F}, 1e-6, 0.0));
}

TEST(RopeInvFreq, BitExactWithHuggingFaceFloat32) {
    // Values printed by transformers' _compute_default_rope_parameters and
    // _compute_llama3_parameters (torch 2.15.0, float32), as hex floats.
    std::vector<float> inv(8);
    ASSERT_TRUE(ulie::cpu::rope_inv_freq(16, 1000000.0, nullptr, inv.data()).ok());
    const std::vector<float> want_default = {0x1.0p+0F,       0x1.6c310ep-3F,  0x1.030dc6p-5F,
                                             0x1.708938p-8F,  0x1.0624dep-10F, 0x1.74eea6p-13F,
                                             0x1.094564p-15F, 0x1.796182p-18F};
    EXPECT_EQ(inv, want_default);
    // Tiny Llama 3.2: theta 500000, head_dim 8, factor 32, low 1, high 4, original 8192.
    const ulie::cpu::Llama3RopeScaling scaling{.factor = 32.0,
                                               .low_freq_factor = 1.0,
                                               .high_freq_factor = 4.0,
                                               .original_max_position_embeddings = 8192.0};
    std::vector<float> inv4(4);
    ASSERT_TRUE(ulie::cpu::rope_inv_freq(8, 500000.0, &scaling, inv4.data()).ok());
    const std::vector<float> want_llama3 = {0x1.0p+0F, 0x1.341190p-5F, 0x1.c26c40p-12F,
                                            0x1.be2188p-20F};
    EXPECT_EQ(inv4, want_llama3);
}

TEST(RopeInvFreq, RejectsBadParameters) {
    std::vector<float> inv(4);
    EXPECT_EQ(ulie::cpu::rope_inv_freq(7, 10000.0, nullptr, inv.data()).code(),
              ulie::ErrorCode::kInvalidArgument);
    EXPECT_EQ(ulie::cpu::rope_inv_freq(0, 10000.0, nullptr, inv.data()).code(),
              ulie::ErrorCode::kInvalidArgument);
    EXPECT_EQ(ulie::cpu::rope_inv_freq(8, 0.0, nullptr, inv.data()).code(),
              ulie::ErrorCode::kInvalidArgument);
    const ulie::cpu::Llama3RopeScaling equal_bands{.low_freq_factor = 4.0, .high_freq_factor = 4.0};
    EXPECT_EQ(ulie::cpu::rope_inv_freq(8, 10000.0, &equal_bands, inv.data()).code(),
              ulie::ErrorCode::kInvalidArgument);
}

TEST(RopeRef, RotatesUnitVectorsByCosSin) {
    // head_dim 4: pairs (0, 2) and (1, 3); inv_freq {1, 0.01}.
    std::vector<float> inv(2);
    ASSERT_TRUE(ulie::cpu::rope_inv_freq(4, 10000.0, nullptr, inv.data()).ok());
    const std::vector<int32_t> positions = {0, 1, 7};
    // Two heads per token: head 0 = e0 (pair 0), head 1 = e1 (pair 1).
    std::vector<float> x;
    for (size_t t = 0; t < positions.size(); ++t) {
        x.insert(x.end(), {1.0F, 0.0F, 0.0F, 0.0F, 0.0F, 1.0F, 0.0F, 0.0F});
    }
    ulie::cpu::rope_ref(x.data(), positions.size(), 2, 4, positions.data(), inv.data());
    for (size_t t = 0; t < positions.size(); ++t) {
        const double p = positions[t];
        const float* h0 = x.data() + (t * 8);
        const float* h1 = h0 + 4;
        EXPECT_NEAR(h0[0], std::cos(p), 1e-6) << "t=" << t;
        EXPECT_NEAR(h0[2], std::sin(p), 1e-6) << "t=" << t;
        EXPECT_EQ(h0[1], 0.0F);
        EXPECT_EQ(h0[3], 0.0F);
        EXPECT_NEAR(h1[1], std::cos(0.01 * p), 1e-6) << "t=" << t;
        EXPECT_NEAR(h1[3], std::sin(0.01 * p), 1e-6) << "t=" << t;
        EXPECT_EQ(h1[0], 0.0F);
        EXPECT_EQ(h1[2], 0.0F);
    }
}

TEST(RopeRef, KeepsNormAndMatchesRotateHalfFormula) {
    // HF: q * cos + rotate_half(q) * sin, with rotate_half(q) = cat(-q2, q1).
    const size_t head_dim = 64;
    std::vector<float> inv(head_dim / 2);
    ASSERT_TRUE(ulie::cpu::rope_inv_freq(head_dim, 1000000.0, nullptr, inv.data()).ok());
    const std::vector<float> q = ulie_test::random_vector(head_dim, 31);
    std::vector<float> got = q;
    const int32_t pos = 1234;
    ulie::cpu::rope_ref(got.data(), 1, 1, head_dim, &pos, inv.data());
    std::vector<float> want(head_dim);
    const size_t half = head_dim / 2;
    double norm_in = 0.0;
    double norm_out = 0.0;
    for (size_t i = 0; i < head_dim; ++i) {
        const size_t f = i % half;
        const auto angle = static_cast<double>(static_cast<float>(pos) * inv[f]);
        const double rotated =
            i < half ? -static_cast<double>(q[i + half]) : static_cast<double>(q[i - half]);
        want[i] = static_cast<float>((static_cast<double>(q[i]) * std::cos(angle)) +
                                     (rotated * std::sin(angle)));
        norm_in += static_cast<double>(q[i]) * static_cast<double>(q[i]);
        norm_out += static_cast<double>(got[i]) * static_cast<double>(got[i]);
    }
    EXPECT_TRUE(all_near(got, want, 1e-5, 1e-6));
    EXPECT_NEAR(norm_out, norm_in, 1e-5 * norm_in);
}

TEST(EmbeddingRef, GathersRowsAndRejectsBadIds) {
    const size_t vocab = 5;
    const size_t dim = 3;
    std::vector<float> table(vocab * dim);
    std::iota(table.begin(), table.end(), 0.0F);
    const std::vector<int32_t> ids = {4, 0, 4, 2};
    std::vector<float> out(ids.size() * dim);
    ASSERT_TRUE(
        ulie::cpu::embedding_ref(table.data(), vocab, dim, ids.data(), ids.size(), out.data())
            .ok());
    EXPECT_EQ(out, (std::vector<float>{12, 13, 14, 0, 1, 2, 12, 13, 14, 6, 7, 8}));

    for (const int32_t bad : {-1, 5}) {
        const ulie::Status s =
            ulie::cpu::embedding_ref(table.data(), vocab, dim, &bad, 1, out.data());
        EXPECT_EQ(s.code(), ulie::ErrorCode::kOutOfRange) << bad;
    }
}

TEST(ArgmaxRef, FirstMaxWinsAndNanIsIgnored) {
    const float nan = std::numeric_limits<float>::quiet_NaN();
    const std::vector<float> ties = {1.0F, 5.0F, 3.0F, 5.0F};
    EXPECT_EQ(ulie::cpu::argmax_ref(ties.data(), ties.size()), 1U);
    const std::vector<float> with_nan = {nan, -2.0F, nan, -1.0F, -3.0F};
    EXPECT_EQ(ulie::cpu::argmax_ref(with_nan.data(), with_nan.size()), 3U);
    const std::vector<float> all_nan = {nan, nan};
    EXPECT_EQ(ulie::cpu::argmax_ref(all_nan.data(), all_nan.size()), 0U);
    EXPECT_EQ(ulie::cpu::argmax_ref(nullptr, 0), 0U);
}

TEST(ConvertRef, Bf16AndF16RowsToF32) {
    const std::vector<uint16_t> bf16 = {0x3F80, 0xC000, 0x0000, 0x7F80, 0x3EAB};
    std::vector<float> out(bf16.size());
    ulie::cpu::convert_bf16_to_f32(bf16.data(), out.data(), bf16.size());
    EXPECT_EQ(out[0], 1.0F);
    EXPECT_EQ(out[1], -2.0F);
    EXPECT_EQ(out[2], 0.0F);
    EXPECT_EQ(out[3], std::numeric_limits<float>::infinity());
    EXPECT_FLOAT_EQ(out[4], 0.333984375F);

    const std::vector<uint16_t> f16 = {0x3C00, 0xC000, 0x3555, 0x0001, 0x7C00};
    std::vector<float> out16(f16.size());
    ulie::cpu::convert_f16_to_f32(f16.data(), out16.data(), f16.size());
    EXPECT_EQ(out16[0], 1.0F);
    EXPECT_EQ(out16[1], -2.0F);
    EXPECT_EQ(out16[2], 0.333251953125F);
    EXPECT_EQ(out16[3], std::ldexp(1.0F, -24));  // smallest subnormal
    EXPECT_EQ(out16[4], std::numeric_limits<float>::infinity());
}

}  // namespace
