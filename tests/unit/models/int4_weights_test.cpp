// SPDX-License-Identifier: Apache-2.0
// int4_weights_test.cpp: unpacking GPTQ and AWQ INT4 tensors: hand-packed words, random weights
// against the plain formula, activation order, and broken tensors (T46).

#include "models/int4_weights.h"

#include <bit>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include <gtest/gtest.h>

#include "int4_test_util.h"
#include "loader_test_util.h"
#include "ulie/loader.h"
#include "ulie/status.h"

namespace {

using ulie::ErrorCode;
using ulie::Result;
using ulie::loader::WeightSource;
using ulie::loader::testing::TempDir;
using ulie::models::dequantize_int4;
using ulie::models::Int4Config;
using ulie::models::Int4Format;
using ulie::models::Int4Weights;
using ulie::models::unpack_int4;
using ulie::models::testing::awq_tensors;
using ulie::models::testing::f16;
using ulie::models::testing::gptq_tensors;
using ulie::models::testing::i32;
using ulie::models::testing::PlainInt4;
using ulie::models::testing::random_int4;
using ulie::models::testing::StTensor;
using ulie::models::testing::write_st;

using Tensors = std::vector<StTensor>;

Int4Config config(Int4Format format, int64_t group_size) {
    return {.format = format, .group_size = group_size};
}

Result<Int4Weights> unpack(const Tensors& tensors, const Int4Config& c, std::size_t rows,
                           std::size_t cols) {
    const TempDir dir;
    write_st(dir / "model.safetensors", tensors);
    auto source = WeightSource::open_safetensors(dir / "model.safetensors");
    if (!source.ok()) {
        ADD_FAILURE() << source.status().to_string();
        return source.status();
    }
    return unpack_int4(c, **source, "m", rows, cols);
}

std::vector<float> dequantized(const Int4Weights& w) {
    std::vector<float> out(w.rows * w.cols, -1.0F);
    const ulie::Status s = dequantize_int4(w, out);
    EXPECT_TRUE(s.ok()) << s.to_string();
    return out;
}

void expect_error(const Tensors& tensors, const Int4Config& c, std::size_t rows, std::size_t cols,
                  ErrorCode code, const std::vector<std::string>& needles) {
    const auto w = unpack(tensors, c, rows, cols);
    ASSERT_FALSE(w.ok()) << "accepted";
    EXPECT_EQ(w.status().code(), code) << w.status().to_string();
    for (const std::string& n : needles) {
        EXPECT_NE(w.status().message().find(n), std::string_view::npos)
            << "missing \"" << n << "\" in: " << w.status().to_string();
    }
}

// Words written by hand from the format rules, not by the packers of the test helper.
TEST(Int4Unpack, GptqWordsByHand) {
    const Int4Config c = config(Int4Format::kGptqV1, 4);
    // 8 outputs, 8 inputs. Output r has the codes r, r+1, ... from input 0 up, modulo 16.
    std::vector<uint32_t> words;
    for (uint32_t r = 0; r < 8; ++r) {
        words.push_back(0x76543210U + (r * 0x11111111U));
    }
    // Group 0: outputs 0..7 have the zero points 1..8 (stored 0..7); group 1: all 8 (stored 7).
    const auto w = unpack(
        {i32("m.qweight", {1, 8}, words), i32("m.qzeros", {2, 1}, {0x76543210U, 0x77777777U}),
         f16("m.scales", {2, 8}, std::vector<float>(16, 0.5F)),
         i32("m.g_idx", {8}, {0, 0, 0, 0, 1, 1, 1, 1})},
        c, 8, 8);
    ASSERT_TRUE(w.ok()) << w.status().to_string();
    EXPECT_EQ(w->groups(), 2U);
    EXPECT_TRUE(w->order.empty());
    for (std::size_t r = 0; r < 8; ++r) {
        for (std::size_t col = 0; col < 8; ++col) {
            EXPECT_EQ(w->code(r, col), r + col) << r << "," << col;
        }
        EXPECT_EQ(w->zeros[r * 2], r + 1);
        EXPECT_EQ(w->zeros[(r * 2) + 1], 8);
    }
    const std::vector<float> f = dequantized(*w);
    EXPECT_EQ(f[0], 0.5F * (0 - 1));
    EXPECT_EQ(f[(8 * 7) + 3], 0.5F * (10 - 8));
    EXPECT_EQ(f[(8 * 2) + 7], 0.5F * (9 - 8));
}

TEST(Int4Unpack, AwqWordsByHand) {
    // 8 outputs, 2 inputs, one group. Output r of input 0 has code r: the word's nibbles, lowest
    // first, hold the outputs 0, 2, 4, 6, 1, 3, 5, 7. Input 1 has code 15 for output 1 only.
    const auto w = unpack(
        {i32("m.qweight", {2, 1}, {0x75316420U, 0x000F0000U}),
         i32("m.qzeros", {1, 1}, {0x75316420U}), f16("m.scales", {1, 8}, {1, 2, 3, 4, 5, 6, 7, 8})},
        config(Int4Format::kAwqGemm, 2), 8, 2);
    ASSERT_TRUE(w.ok()) << w.status().to_string();
    for (std::size_t r = 0; r < 8; ++r) {
        EXPECT_EQ(w->code(r, 0), r);
        EXPECT_EQ(w->code(r, 1), r == 1 ? 15 : 0);
        EXPECT_EQ(w->zeros[r], r);  // no offset in AWQ
        EXPECT_EQ(w->scales[r], static_cast<float>(r + 1));
    }
    const std::vector<float> f = dequantized(*w);
    EXPECT_EQ(f[2], 0.0F);
    EXPECT_EQ(f[3], 2.0F * (15 - 1));
    EXPECT_EQ(f[15], 8.0F * (0 - 7));
}

struct Dims {
    std::size_t rows;
    std::size_t cols;
    std::size_t group;
};

TEST(Int4Unpack, RandomGptqEqualsThePlainFormula) {
    uint32_t seed = 1;
    // Whole groups, a short last group, one group for the row, a group larger than the row.
    for (const Dims d :
         {Dims{16, 64, 16}, Dims{200, 72, 32}, Dims{8, 40, 40}, Dims{24, 16, 128}, Dims{8, 8, 1}}) {
        for (const bool act_order : {false, true}) {
            for (const uint32_t offset : {1U, 0U}) {
                SCOPED_TRACE(std::to_string(d.rows) + "x" + std::to_string(d.cols) + " group " +
                             std::to_string(d.group) + (act_order ? " act order" : "") +
                             (offset == 1 ? " v1" : " v2"));
                const PlainInt4 p = random_int4(d.rows, d.cols, d.group, seed++, offset, act_order);
                const auto format = offset == 1 ? Int4Format::kGptqV1 : Int4Format::kGptqV2;
                const auto w =
                    unpack(gptq_tensors("m", p, offset),
                           config(format, static_cast<int64_t>(d.group)), d.rows, d.cols);
                ASSERT_TRUE(w.ok()) << w.status().to_string();
                EXPECT_EQ(dequantized(*w), p.weight());
                EXPECT_LE(w->group_size, d.cols);
                EXPECT_EQ(w->groups(), p.groups());
            }
        }
    }
}

TEST(Int4Unpack, RandomAwqEqualsThePlainFormula) {
    uint32_t seed = 100;
    for (const Dims d : {Dims{16, 64, 16}, Dims{136, 96, 32}, Dims{8, 6, 3}, Dims{8, 5, 5}}) {
        const PlainInt4 p = random_int4(d.rows, d.cols, d.group, seed++, 0, false);
        const auto w =
            unpack(awq_tensors("m", p), config(Int4Format::kAwqGemm, static_cast<int64_t>(d.group)),
                   d.rows, d.cols);
        ASSERT_TRUE(w.ok()) << w.status().to_string();
        EXPECT_EQ(dequantized(*w), p.weight());
        EXPECT_TRUE(w->order.empty());
    }
}

TEST(Int4Unpack, WholeRowGroups) {
    const PlainInt4 p = random_int4(8, 24, 24, 7, 1, false);
    const auto gptq = unpack(gptq_tensors("m", p, 1), config(Int4Format::kGptqV1, 0), 8, 24);
    ASSERT_TRUE(gptq.ok()) << gptq.status().to_string();
    EXPECT_EQ(gptq->group_size, 24U);
    EXPECT_EQ(dequantized(*gptq), p.weight());
    const auto awq = unpack(awq_tensors("m", p), config(Int4Format::kAwqGemm, 0), 8, 24);
    ASSERT_TRUE(awq.ok()) << awq.status().to_string();
    EXPECT_EQ(dequantized(*awq), p.weight());
}

// The order lists the columns group by group, and by column inside a group.
TEST(Int4Unpack, ActOrderBecomesAPermutation) {
    PlainInt4 p = random_int4(8, 8, 3, 9, 1, false);
    p.group_of = {2, 0, 1, 1, 0, 2, 0, 1};
    const auto w = unpack(gptq_tensors("m", p, 1), config(Int4Format::kGptqV1, 3), 8, 8);
    ASSERT_TRUE(w.ok()) << w.status().to_string();
    EXPECT_EQ(w->order, (std::vector<int32_t>{1, 4, 6, 2, 3, 7, 0, 5}));
    EXPECT_EQ(dequantized(*w), p.weight());
}

TEST(Int4Unpack, RefusesAGroupIndexThatIsNotAPermutation) {
    const Int4Config c = config(Int4Format::kGptqV1, 3);
    PlainInt4 p = random_int4(8, 8, 3, 9, 1, false);
    const std::vector<std::vector<uint32_t>> bad = {
        {0, 0, 0, 0, 1, 1, 2, 2},            // four columns in group 0
        {0, 0, 0, 1, 1, 1, 2, 3},            // group 3 does not exist
        {0, 0, 0, 1, 1, 1, 2, 0xFFFFFFFFU},  // -1
        {0, 0, 1, 1, 1, 2, 2, 2},            // the short group is not the last one
        {0, 0, 0, 0, 0, 0, 0, 0},
    };
    for (const auto& g_idx : bad) {
        p.group_of = g_idx;
        expect_error(gptq_tensors("m", p, 1), c, 8, 8, ErrorCode::kInvalidArgument, {"m.g_idx"});
    }
}

TEST(Int4Unpack, MissingGroupIndexNeedsNaturalOrder) {
    const PlainInt4 p = random_int4(8, 16, 8, 3, 1, false);
    Tensors t = gptq_tensors("m", p, 1);
    t.pop_back();
    Int4Config c = config(Int4Format::kGptqV1, 8);
    expect_error(t, c, 8, 16, ErrorCode::kInvalidArgument, {"m.g_idx", "missing"});
    c.natural_order = true;
    const auto w = unpack(t, c, 8, 16);
    ASSERT_TRUE(w.ok()) << w.status().to_string();
    EXPECT_EQ(dequantized(*w), p.weight());
}

TEST(Int4Unpack, RefusesMissingTensorsAndWrongShapes) {
    const PlainInt4 p = random_int4(16, 32, 8, 4, 1, false);
    const Int4Config gptq = config(Int4Format::kGptqV1, 8);
    const Int4Config awq = config(Int4Format::kAwqGemm, 8);
    for (const auto& [tensors, c] :
         {std::pair{gptq_tensors("m", p, 1), gptq}, std::pair{awq_tensors("m", p), awq}}) {
        for (std::size_t i = 0; i < tensors.size(); ++i) {
            Tensors t = tensors;
            const std::string name = t[i].name;
            t.erase(t.begin() + static_cast<std::ptrdiff_t>(i));
            expect_error(t, c, 16, 32, ErrorCode::kInvalidArgument, {name, "missing"});
            // The same bytes under a different shape.
            t = tensors;
            std::vector<int64_t> deeper = {1};
            deeper.insert(deeper.end(), t[i].shape.begin(), t[i].shape.end());
            t[i].shape = deeper;
            expect_error(t, c, 16, 32, ErrorCode::kInvalidArgument, {name, "shape"});
        }
        // The config's group size does not match the stored groups.
        Int4Config other = c;
        other.group_size = 16;
        expect_error(tensors, other, 16, 32, ErrorCode::kInvalidArgument,
                     {"m.qzeros", "[4, 2]", "[2, 2]"});
        // The model wants another matrix.
        expect_error(tensors, c, 32, 16, ErrorCode::kInvalidArgument, {"m.qweight", "shape"});
        // Integers where floats belong, and the other way round.
        Tensors t = tensors;
        t[0].dtype = "F32";
        expect_error(t, c, 16, 32, ErrorCode::kInvalidArgument, {"m.qweight", "f32", "i32"});
        t = tensors;
        t[2] = i32("m.scales", {4, 16}, std::vector<uint32_t>(64, 1U));
        expect_error(t, c, 16, 32, ErrorCode::kInvalidArgument, {"m.scales", "i32"});
    }
    // One format read as the other.
    expect_error(gptq_tensors("m", p, 1), awq, 16, 32, ErrorCode::kInvalidArgument, {"m.qweight"});
    expect_error(awq_tensors("m", p), gptq, 16, 32, ErrorCode::kInvalidArgument, {"m.qweight"});
}

TEST(Int4Unpack, RefusesSizesTheFormatCannotHold) {
    const Tensors any = gptq_tensors("m", random_int4(8, 8, 8, 5, 1, false), 1);
    for (const Int4Format format : {Int4Format::kGptqV1, Int4Format::kAwqGemm}) {
        expect_error(any, config(format, 8), 12, 8, ErrorCode::kInvalidArgument, {"m", "12", "8"});
        expect_error(any, config(format, 8), 0, 8, ErrorCode::kInvalidArgument, {"m"});
        expect_error(any, config(format, 8), 8, 0, ErrorCode::kInvalidArgument, {"m"});
    }
    expect_error(any, config(Int4Format::kGptqV1, 8), 8, 12, ErrorCode::kInvalidArgument,
                 {"m", "12"});
    // AWQ has no short last group.
    expect_error(any, config(Int4Format::kAwqGemm, 16), 8, 24, ErrorCode::kInvalidArgument,
                 {"m", "24", "16"});
    constexpr auto kHuge = std::numeric_limits<std::size_t>::max() / 8 * 8;
    expect_error(any, config(Int4Format::kGptqV1, 8), kHuge, kHuge, ErrorCode::kInvalidArgument,
                 {"m"});
}

TEST(Int4Unpack, RefusesBadScales) {
    for (const float bad :
         {std::numeric_limits<float>::infinity(), std::numeric_limits<float>::quiet_NaN()}) {
        PlainInt4 p = random_int4(8, 16, 8, 6, 1, false);
        p.scales[5] = bad;
        expect_error(gptq_tensors("m", p, 1), config(Int4Format::kGptqV1, 8), 8, 16,
                     ErrorCode::kInvalidArgument, {"m.scales", "finite"});
        expect_error(awq_tensors("m", p), config(Int4Format::kAwqGemm, 8), 8, 16,
                     ErrorCode::kInvalidArgument, {"m.scales", "finite"});
    }
}

// Stored 15 in a v1 file: one tool reads zero point 16, another reads 0.
TEST(Int4Unpack, RefusesAnAmbiguousV1ZeroPoint) {
    PlainInt4 p = random_int4(8, 16, 8, 8, 1, false);
    p.zeros[3] = 0;
    expect_error(gptq_tensors("m", p, 1), config(Int4Format::kGptqV1, 8), 8, 16,
                 ErrorCode::kUnsupported, {"m.qzeros", "15", "gptq_v2"});
    const auto v2 = unpack(gptq_tensors("m", p, 0), config(Int4Format::kGptqV2, 8), 8, 16);
    ASSERT_TRUE(v2.ok()) << v2.status().to_string();
    EXPECT_EQ(dequantized(*v2), p.weight());
}

// AutoGPTQ stores 0 - 1 with all of its 32 bits, so the zero points after a 0 in the same word are
// lost: 8, 7, 0, 5, 9, 8, 6, 8 becomes 0xFFFFFF67. No reading of the 15 can bring them back.
TEST(Int4Unpack, SaysThatAFileWithAStored15IsProbablyDamaged) {
    Tensors t = gptq_tensors("m", random_int4(8, 16, 8, 8, 1, false), 1);
    t[1] = i32("m.qzeros", {2, 1}, {0x77777777U, 0xFFFFFF67U});
    expect_error(t, config(Int4Format::kGptqV1, 8), 8, 16, ErrorCode::kUnsupported,
                 {"m.qzeros: output 2, group 1 stores 15", "probably damaged", "a symmetric file",
                  "gptq_v2", "AWQ"});
}

TEST(Int4Unpack, SymmetricFilesNeedZeroPointEight) {
    PlainInt4 p = random_int4(8, 16, 8, 8, 1, false);
    p.zeros.assign(p.zeros.size(), 8U);
    Int4Config c = config(Int4Format::kGptqV1, 8);
    c.symmetric = true;
    const auto w = unpack(gptq_tensors("m", p, 1), c, 8, 16);
    ASSERT_TRUE(w.ok()) << w.status().to_string();
    EXPECT_EQ(dequantized(*w), p.weight());
    // v2 words under a v1 label would shift every weight by one step.
    expect_error(gptq_tensors("m", p, 0), c, 8, 16, ErrorCode::kInvalidArgument,
                 {"m.qzeros", "9", "8"});
}

// v1 stores the zero point minus 1 and v2 the zero point, so words under the other label are off by
// one. vLLM read v2 files as v1 and answered with "!!!" (its issue 26343).
TEST(Int4Unpack, ASymmetricFileWithOtherZeroPointsNamesTheLikelyCause) {
    PlainInt4 p = random_int4(8, 16, 8, 8, 1, false);
    p.zeros.assign(p.zeros.size(), 8U);
    Int4Config v1 = config(Int4Format::kGptqV1, 8);
    v1.symmetric = true;
    Int4Config v2 = config(Int4Format::kGptqV2, 8);
    v2.symmetric = true;
    expect_error(gptq_tensors("m", p, 0), v1, 8, 16, ErrorCode::kInvalidArgument,
                 {"m.qzeros", "zero point 9", "must have 8", "no checkpoint_format gptq_v2"});
    expect_error(gptq_tensors("m", p, 1), v2, 8, 16, ErrorCode::kInvalidArgument,
                 {"m.qzeros", "zero point 7", "must have 8", "v1 words"});
    // Anything else is no matter of the label. Outputs 0 to 7 of group 0, then those of group 1.
    for (const uint32_t zero : {1U, 7U, 10U, 14U}) {
        p.zeros.assign(p.zeros.size(), 8U);
        p.zeros[(3 * 2) + 1] = zero;
        expect_error(gptq_tensors("m", p, 1), v1, 8, 16, ErrorCode::kInvalidArgument,
                     {"m.qzeros: output 3, group 1 has zero point " + std::to_string(zero),
                      "must have 8", "sym: true is probably wrong"});
    }
}

TEST(Int4Unpack, ReadsOtherFloatScalesAndUnalignedData) {
    const PlainInt4 p = random_int4(8, 16, 8, 11, 0, false);
    Tensors t = awq_tensors("m", p);
    std::vector<uint32_t> bits;
    for (std::size_t g = 0; g < 2; ++g) {
        for (std::size_t r = 0; r < 8; ++r) {
            bits.push_back(std::bit_cast<uint32_t>(p.scales[(r * 2) + g]));
        }
    }
    t[2] = i32("m.scales", {2, 8}, bits);
    t[2].dtype = "F32";
    // One byte in front moves every tensor to an odd address.
    t.insert(t.begin(), StTensor{"pad", "I8", {1}, ulie::models::testing::Bytes(1)});
    const auto w = unpack(t, config(Int4Format::kAwqGemm, 8), 8, 16);
    ASSERT_TRUE(w.ok()) << w.status().to_string();
    EXPECT_EQ(dequantized(*w), p.weight());
}

TEST(Int4Dequantize, RefusesAWrongOutputSize) {
    const PlainInt4 p = random_int4(8, 16, 8, 12, 0, false);
    const auto w = unpack(awq_tensors("m", p), config(Int4Format::kAwqGemm, 8), 8, 16);
    ASSERT_TRUE(w.ok()) << w.status().to_string();
    std::vector<float> out(127);
    EXPECT_EQ(dequantize_int4(*w, out).code(), ErrorCode::kInvalidArgument);
}

}  // namespace
