// SPDX-License-Identifier: Apache-2.0
// roofline_test.cpp: the byte and FLOP counts behind `ulie bench` roofline % (T29), worked by
// hand on a small shape, and the median/min/max and percentile summaries.

#include "testkit/roofline.h"

#include <vector>

#include <gtest/gtest.h>

#include "ulie/model_config.h"

namespace {

using ulie::testkit::ModelShape;

ModelShape small_shape() {
    ulie::models::ModelConfig c;
    c.vocab_size = 10;
    c.hidden_size = 4;
    c.intermediate_size = 8;
    c.num_hidden_layers = 2;
    c.num_attention_heads = 2;
    c.num_key_value_heads = 1;
    c.head_dim = 2;
    return ulie::testkit::model_shape(c);
}

TEST(Roofline, LayerLinearParamsCountEveryProjection) {
    // q 4x(2x2) + k,v 2x4x(1x2) + o (2x2)x4 + gate/up/down 3x4x8 = 16 + 16 + 16 + 96.
    EXPECT_DOUBLE_EQ(ulie::testkit::layer_linear_params(small_shape()), 144.0);
}

TEST(Roofline, DecodeBytesAreWeightsPlusTheKvCache) {
    // Weights: (2 x 144 + LM head 10x4) + norms (2x2+1)x4 + one embedding row 4 = 352, x 4 bytes.
    // KV: 2 (K,V) x 2 layers x 1 head x 2 dims = 8 floats per token, 3 cached + 1 new, x 4 bytes.
    EXPECT_DOUBLE_EQ(ulie::testkit::decode_bytes_per_token(small_shape(), 3.0, {4.0, 4.0}),
                     (352.0 * 4.0) + (8.0 * 4.0 * 4.0));
    EXPECT_DOUBLE_EQ(ulie::testkit::decode_bytes_per_token(small_shape(), 0.0, {2.0, 2.0}),
                     (352.0 * 2.0) + (8.0 * 4.0));
    // int8 KV (ST2) with head_dim 2: keys 2 bytes, values 1 plus 4 / 2 for the row's scale.
    EXPECT_DOUBLE_EQ(ulie::testkit::decode_bytes_per_token(small_shape(), 3.0, {4.0, 4.0}, 2.5),
                     (352.0 * 4.0) + (8.0 * 4.0 * 2.5));
    // INT4 projections (T47), everything else in 16 bits: 288 projection weights, 64 others.
    EXPECT_DOUBLE_EQ(ulie::testkit::decode_bytes_per_token(small_shape(), 0.0, {0.5, 2.0}),
                     (288.0 * 0.5) + (64.0 * 2.0) + (8.0 * 4.0));
}

TEST(Roofline, Int4WeightBytesCountTheScaleAndTheZeroPoint) {
    // Groups of 128: 64 bytes of codes, 2 of the scale, 1 of the zero point.
    EXPECT_DOUBLE_EQ(ulie::testkit::int4_weight_bytes(128.0, false), 67.0 / 128.0);
    EXPECT_DOUBLE_EQ(ulie::testkit::int4_weight_bytes(32.0, true), 18.0 / 32.0);
}

TEST(Roofline, PrefillFlopsAreLinearAttentionAndOneLmHead) {
    // Linear 2 x 4 tokens x 2 layers x 144 = 2304; attention 4 x 2 layers x 2 heads x 2 dims x
    // (1+2+3+4) = 320; LM head for the last token 2 x 10 x 4 = 80.
    EXPECT_DOUBLE_EQ(ulie::testkit::prefill_flops(small_shape(), 4.0), 2304.0 + 320.0 + 80.0);
}

TEST(Roofline, SummaryAndPercentiles) {
    const std::vector<double> odd{3.0, 1.0, 2.0};
    const auto s = ulie::testkit::summarize(odd);
    EXPECT_DOUBLE_EQ(s.median, 2.0);
    EXPECT_DOUBLE_EQ(s.min, 1.0);
    EXPECT_DOUBLE_EQ(s.max, 3.0);
    const std::vector<double> even{4.0, 1.0, 2.0, 3.0};
    EXPECT_DOUBLE_EQ(ulie::testkit::summarize(even).median, 2.5);
    EXPECT_DOUBLE_EQ(ulie::testkit::summarize(std::vector<double>{}).median, 0.0);

    const std::vector<double> ten{10, 9, 8, 7, 6, 5, 4, 3, 2, 1};
    EXPECT_DOUBLE_EQ(ulie::testkit::percentile(ten, 50), 5.0);
    EXPECT_DOUBLE_EQ(ulie::testkit::percentile(ten, 95), 10.0);
    EXPECT_DOUBLE_EQ(ulie::testkit::percentile(ten, 0), 1.0);
    EXPECT_DOUBLE_EQ(ulie::testkit::percentile(ten, 100), 10.0);
    EXPECT_DOUBLE_EQ(ulie::testkit::percentile(std::vector<double>{}, 50), 0.0);
}

}  // namespace
