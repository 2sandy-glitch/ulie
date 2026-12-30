// SPDX-License-Identifier: Apache-2.0
// pack_q4_test.cpp: GPTQ and AWQ weights in the layout of the GPU kernels (T47, RFC-0008): bytes
// written by hand, random files read back by the rule of the layout, and what is refused.

#include "models/pack_q4.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include <gtest/gtest.h>

#include "int4_test_util.h"
#include "loader_test_util.h"
#include "models/int4_config.h"
#include "models/int4_weights.h"
#include "ulie/dtype.h"
#include "ulie/loader.h"
#include "ulie/status.h"

namespace {

using ulie::DType;
using ulie::ErrorCode;
using ulie::Result;
using ulie::models::Int4Config;
using ulie::models::Int4Format;
using ulie::models::Int4Weights;
using ulie::models::pack_q4;
using ulie::models::PackedQ4;
using ulie::models::testing::PlainInt4;
using ulie::models::testing::random_int4;

// Writes `tensors` to a file, reads the weight "m" back and packs it.
Result<PackedQ4> pack_file(const std::vector<ulie::models::testing::StTensor>& tensors,
                           Int4Format format, const PlainInt4& p) {
    const ulie::loader::testing::TempDir dir;
    ulie::models::testing::write_st(dir / "model.safetensors", tensors);
    ULIE_ASSIGN_OR_RETURN(const auto source,
                          ulie::loader::WeightSource::open_safetensors(dir / "model.safetensors"));
    const Int4Config config{.format = format, .group_size = static_cast<int64_t>(p.group_size)};
    ULIE_ASSIGN_OR_RETURN(Int4Weights w,
                          ulie::models::unpack_int4(config, *source, "m", p.rows, p.cols));
    return pack_q4(std::move(w));
}

// Every weight, and every padding code, by the rule of the layout.
void expect_packed(const Result<PackedQ4>& packed, const PlainInt4& p, bool symmetric) {
    ASSERT_TRUE(packed.ok()) << packed.status().to_string();
    const std::size_t groups = p.groups();
    EXPECT_EQ(packed->rows, p.rows);
    EXPECT_EQ(packed->cols, p.cols);
    EXPECT_EQ(packed->stride % 32, 0U);
    EXPECT_GE(packed->stride, p.cols);
    EXPECT_LT(packed->stride, p.cols + p.group_size + 32);
    ASSERT_EQ(packed->codes.size(), p.rows * packed->stride / 2);
    ASSERT_EQ(packed->scales.size(), p.rows * groups);
    EXPECT_EQ(packed->scale_type, DType::kF16);
    ASSERT_EQ(packed->zeros.size(), symmetric ? 0U : p.rows * groups);
    const std::vector<float> want = p.weight();
    for (std::size_t r = 0; r < p.rows; ++r) {
        for (std::size_t c = 0; c < packed->stride; ++c) {
            const uint8_t pair = packed->codes[((r * packed->stride) + c) / 2];
            const int code = c % 2 == 0 ? pair & 0xF : pair >> 4;
            const std::size_t g = (r * groups) + (std::min(c, p.cols - 1) / packed->group);
            const int zero = symmetric ? 8 : packed->zeros[g];
            const float got =
                ulie::f16_bits_to_f32(packed->scales[g]) * static_cast<float>(code - zero);
            ASSERT_EQ(got, c < p.cols ? want[(r * p.cols) + c] : 0.0F) << r << "," << c;
        }
    }
}

TEST(PackQ4, BytesByHand) {
    // One output, 35 inputs in groups of 32: the last group holds three columns.
    Int4Weights w;
    w.name = "m";
    w.rows = 1;
    w.cols = 35;
    w.group_size = 32;
    w.codes.assign(17, 0x21);
    w.codes.push_back(0x0F);  // column 34; the loader leaves the other half of the byte at 0
    w.scales = {0.5F, 0.25F};
    w.zeros = {3, 5};
    const auto p = pack_q4(w);
    ASSERT_TRUE(p.ok()) << p.status().to_string();
    EXPECT_EQ(p->stride, 64U);
    EXPECT_EQ(p->group, 32U);
    std::vector<uint8_t> codes(17, 0x21);
    codes.push_back(0x5F);  // column 34, then padding with the zero point 5
    codes.resize(32, uint8_t{0x55});
    EXPECT_EQ(p->codes, codes);
    EXPECT_EQ(p->scale_type, DType::kF16);
    EXPECT_EQ(p->scales, (std::vector<uint16_t>{0x3800, 0x3400}));
    EXPECT_EQ(p->zeros, (std::vector<uint8_t>{3, 5}));
}

struct Dims {
    std::size_t rows;
    std::size_t cols;
    std::size_t group;
};

TEST(PackQ4, GptqFilesKeepEveryWeight) {
    uint32_t seed = 47;
    // Whole groups, a short last group, and one group for the row (also when it is shorter than
    // the group size of the file).
    for (const Dims d : {Dims{16, 128, 32}, Dims{8, 136, 64}, Dims{8, 256, 128}, Dims{8, 72, 72},
                         Dims{8, 48, 128}}) {
        for (const uint32_t offset : {1U, 0U}) {
            SCOPED_TRACE(std::to_string(d.cols) + " columns, group " + std::to_string(d.group));
            const PlainInt4 p = random_int4(d.rows, d.cols, d.group, seed++, offset, false);
            const auto format = offset == 1 ? Int4Format::kGptqV1 : Int4Format::kGptqV2;
            expect_packed(pack_file(gptq_tensors("m", p, offset), format, p), p, false);
        }
    }
}

TEST(PackQ4, AwqFilesKeepEveryWeight) {
    uint32_t seed = 470;
    for (const Dims d : {Dims{16, 128, 64}, Dims{8, 256, 128}, Dims{8, 33, 33}}) {
        SCOPED_TRACE(std::to_string(d.cols) + " columns, group " + std::to_string(d.group));
        const PlainInt4 p = random_int4(d.rows, d.cols, d.group, seed++, 0, false);
        expect_packed(pack_file(awq_tensors("m", p), Int4Format::kAwqGemm, p), p, false);
    }
}

TEST(PackQ4, SymmetricWeightsHaveNoZeroPoints) {
    PlainInt4 p = random_int4(8, 160, 64, 4, 0, false);
    p.zeros.assign(p.zeros.size(), 8);
    expect_packed(pack_file(gptq_tensors("m", p, 1), Int4Format::kGptqV1, p), p, true);
}

// A plain weight of one group, for the cases below.
Int4Weights small(std::size_t cols, std::size_t group, std::vector<float> scales) {
    Int4Weights w;
    w.name = "layers.0.up_proj";
    w.rows = 1;
    w.cols = cols;
    w.group_size = group;
    w.codes.resize(w.row_stride(), 0x88);
    w.scales = std::move(scales);
    w.zeros.resize(w.groups(), 7);
    return w;
}

TEST(PackQ4, ScalesAreStoredWithoutRounding) {
    const float fine = 1.0F + 0x1p-10F;  // needs the 11 bits of FP16, BF16 has 8
    const float tiny = 0x1p-30F;         // below the range of FP16
    const auto fp16 = pack_q4(small(64, 32, {fine, 0.5F}));
    ASSERT_TRUE(fp16.ok()) << fp16.status().to_string();
    EXPECT_EQ(fp16->scale_type, DType::kF16);
    EXPECT_EQ(ulie::f16_bits_to_f32(fp16->scales[0]), fine);
    const auto bf16 = pack_q4(small(64, 32, {0.5F, tiny}));
    ASSERT_TRUE(bf16.ok()) << bf16.status().to_string();
    EXPECT_EQ(bf16->scale_type, DType::kBF16);
    EXPECT_EQ(ulie::bf16_bits_to_f32(bf16->scales[1]), tiny);
}

void expect_refused(const Int4Weights& w, ErrorCode code, const std::vector<std::string>& needles) {
    const auto p = pack_q4(w);
    ASSERT_FALSE(p.ok()) << "accepted";
    EXPECT_EQ(p.status().code(), code) << p.status().to_string();
    for (const std::string& n : needles) {
        EXPECT_NE(p.status().message().find(n), std::string_view::npos)
            << "missing \"" << n << "\" in: " << p.status().to_string();
    }
}

TEST(PackQ4, RefusesWhatNoKernelReads) {
    expect_refused(small(64, 16, std::vector<float>(4, 0.5F)), ErrorCode::kUnsupported,
                   {"layers.0.up_proj", "16", "32, 64, 128"});
    expect_refused(small(300, 256, std::vector<float>(2, 0.5F)), ErrorCode::kUnsupported, {"256"});
    // One scale only FP32 holds, and two that need different 16-bit types.
    expect_refused(small(32, 32, {1.0F / 3.0F}), ErrorCode::kUnsupported,
                   {"layers.0.up_proj", "scale"});
    expect_refused(small(64, 32, {1.0F + 0x1p-10F, 0x1p-30F}), ErrorCode::kUnsupported, {"scale"});
    Int4Weights act_order = small(64, 32, {0.5F, 0.5F});
    for (int32_t c = 63; c >= 0; --c) {
        act_order.order.push_back(c);
    }
    expect_refused(act_order, ErrorCode::kUnsupported, {"layers.0.up_proj", "desc_act", "cpu"});
}

TEST(PackQ4, RefusesArraysOfAnotherSize) {
    Int4Weights w = small(64, 32, {0.5F, 0.5F});
    w.codes.pop_back();
    expect_refused(w, ErrorCode::kInvalidArgument, {"layers.0.up_proj"});
    w = small(64, 32, {0.5F});
    expect_refused(w, ErrorCode::kInvalidArgument, {"layers.0.up_proj"});
    w = small(64, 32, {0.5F, 0.5F});
    w.zeros.clear();
    expect_refused(w, ErrorCode::kInvalidArgument, {"layers.0.up_proj"});
}

}  // namespace
