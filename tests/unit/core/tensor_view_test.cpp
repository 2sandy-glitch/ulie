// SPDX-License-Identifier: Apache-2.0
// tensor_view_test.cpp: TensorView strides, sizes, overflow checks and view operations.

#include "ulie/tensor_view.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <numeric>
#include <string_view>
#include <vector>

#include <gtest/gtest.h>

namespace {

using ulie::DType;
using ulie::ErrorCode;
using ulie::TensorView;

std::vector<int64_t> to_vec(std::span<const int64_t> s) {
    return {s.begin(), s.end()};
}

// A 2x3x4 f32 buffer holding 0..23, viewed row-major.
class TensorViewTest : public ::testing::Test {
protected:
    std::array<float, 24> buf_{};

    void SetUp() override { std::iota(buf_.begin(), buf_.end(), 0.0F); }

    TensorView make234() {
        auto r = TensorView::make_contiguous(buf_.data(), DType::kF32, {2, 3, 4});
        EXPECT_TRUE(r.ok()) << r.status().to_string();
        return r.value();
    }

    // Reads element `idx` of an f32 view through its strides.
    static float at(const TensorView& v, std::initializer_list<int64_t> idx) {
        int64_t off = 0;
        int d = 0;
        for (const int64_t i : idx) {
            off += i * v.strides()[static_cast<size_t>(d)];
            ++d;
        }
        return static_cast<const float*>(v.data())[off];
    }
};

TEST_F(TensorViewTest, ContiguousStridesAndSizes) {
    const TensorView v = make234();
    EXPECT_EQ(v.rank(), 3);
    EXPECT_EQ(to_vec(v.shape()), (std::vector<int64_t>{2, 3, 4}));
    EXPECT_EQ(to_vec(v.strides()), (std::vector<int64_t>{12, 4, 1}));
    EXPECT_EQ(v.numel(), 24);
    EXPECT_EQ(v.nbytes(), 96U);
    EXPECT_EQ(v.dtype(), DType::kF32);
    EXPECT_EQ(v.device(), ulie::kHostDevice);
    EXPECT_EQ(v.data(), buf_.data());
    EXPECT_TRUE(v.is_contiguous());
    EXPECT_FLOAT_EQ(at(v, {1, 2, 3}), 23.0F);
}

TEST_F(TensorViewTest, NbytesUsesDtypeSize) {
    std::array<uint16_t, 6> h{};
    auto r = TensorView::make_contiguous(h.data(), DType::kBF16, {2, 3}, 0);
    ASSERT_TRUE(r.ok());
    EXPECT_EQ(r->nbytes(), 12U);
    EXPECT_EQ(r->device(), 0);
}

TEST(TensorView, ScalarHasRankZeroAndOneElement) {
    float x = 1.0F;
    auto r = TensorView::make_contiguous(&x, DType::kF32, std::span<const int64_t>{});
    ASSERT_TRUE(r.ok());
    EXPECT_EQ(r->rank(), 0);
    EXPECT_EQ(r->numel(), 1);
    EXPECT_EQ(r->nbytes(), 4U);
    EXPECT_TRUE(r->is_contiguous());
}

TEST(TensorView, DefaultIsEmptyScalarWithoutData) {
    const TensorView v;
    EXPECT_EQ(v.data(), nullptr);
    EXPECT_EQ(v.rank(), 0);
    EXPECT_EQ(v.numel(), 1);
}

TEST(TensorView, ZeroSizeDims) {
    auto r = TensorView::make_contiguous(nullptr, DType::kF32, {3, 0, 5});
    ASSERT_TRUE(r.ok()) << r.status().to_string();
    EXPECT_EQ(r->numel(), 0);
    EXPECT_EQ(r->nbytes(), 0U);
    EXPECT_EQ(to_vec(r->strides()), (std::vector<int64_t>{5, 5, 1}));
    EXPECT_TRUE(r->is_contiguous());
    auto s = r->slice(2, 1, 3);
    ASSERT_TRUE(s.ok());
    EXPECT_EQ(to_vec(s->shape()), (std::vector<int64_t>{3, 0, 2}));
    EXPECT_EQ(s->numel(), 0);
    auto t = r->reshape({0, 7});
    ASSERT_TRUE(t.ok());
    EXPECT_EQ(t->numel(), 0);
}

TEST(TensorView, RankAboveEightRejected) {
    float x = 0.0F;
    const std::array<int64_t, 8> eight{1, 1, 1, 1, 1, 1, 1, 1};
    EXPECT_TRUE(TensorView::make_contiguous(&x, DType::kF32, eight).ok());
    const std::array<int64_t, 9> nine{1, 1, 1, 1, 1, 1, 1, 1, 1};
    auto r = TensorView::make_contiguous(&x, DType::kF32, nine);
    ASSERT_FALSE(r.ok());
    EXPECT_EQ(r.status().code(), ErrorCode::kInvalidArgument);
}

TEST(TensorView, BadArgumentsRejected) {
    float x = 0.0F;
    EXPECT_EQ(TensorView::make_contiguous(&x, DType::kF32, {2, -1}).status().code(),
              ErrorCode::kInvalidArgument);
    // A value outside the enum on purpose.
    // NOLINTNEXTLINE(clang-analyzer-optin.core.EnumCastOutOfRange)
    const auto bad_dtype = static_cast<DType>(77);
    EXPECT_EQ(TensorView::make_contiguous(&x, bad_dtype, {1}).status().code(),
              ErrorCode::kInvalidArgument);
    EXPECT_EQ(TensorView::make_contiguous(&x, DType::kF32, {1}, -2).status().code(),
              ErrorCode::kInvalidArgument);
    // Elements but no data pointer.
    EXPECT_EQ(TensorView::make_contiguous(nullptr, DType::kF32, {1}).status().code(),
              ErrorCode::kInvalidArgument);
}

TEST(TensorView, OverflowDetected) {
    float x = 0.0F;
    constexpr int64_t kBig = int64_t{1} << 32;
    // numel = 2^64: overflows int64.
    auto r = TensorView::make_contiguous(&x, DType::kF32, {kBig, kBig});
    ASSERT_FALSE(r.ok());
    EXPECT_EQ(r.status().code(), ErrorCode::kOutOfRange);
    // numel = 2^62 fits, but nbytes = 2^64 does not.
    auto b = TensorView::make_contiguous(&x, DType::kF32, {int64_t{1} << 31, int64_t{1} << 31});
    ASSERT_FALSE(b.ok());
    EXPECT_EQ(b.status().code(), ErrorCode::kOutOfRange);
    // Strides overflow even when a zero dim makes numel 0.
    auto z = TensorView::make_contiguous(nullptr, DType::kF32, {0, kBig, kBig});
    ASSERT_FALSE(z.ok());
    EXPECT_EQ(z.status().code(), ErrorCode::kOutOfRange);
    // numel = 2^60 with i8: 2^60 bytes is a valid description (nothing is allocated).
    auto ok = TensorView::make_contiguous(&x, DType::kI8, {int64_t{1} << 30, int64_t{1} << 30});
    EXPECT_TRUE(ok.ok());
}

TEST(TensorView, RefusesPackedInt4) {
    uint8_t x = 0;
    const auto r = TensorView::make_contiguous(&x, DType::kI4, {2});
    ASSERT_FALSE(r.ok());
    EXPECT_EQ(r.status().code(), ErrorCode::kInvalidArgument);
    EXPECT_NE(r.status().message().find("i4"), std::string_view::npos) << r.status().to_string();
}

TEST(TensorView, StridedFactoryValidates) {
    std::array<float, 6> buf{};
    const std::array<int64_t, 2> shape{3, 2};
    const std::array<int64_t, 2> strides{1, 3};  // a transposed 2x3
    auto r = TensorView::make_strided(buf.data(), DType::kF32, shape, strides);
    ASSERT_TRUE(r.ok());
    EXPECT_FALSE(r->is_contiguous());
    const std::array<int64_t, 1> one{1};
    EXPECT_EQ(TensorView::make_strided(buf.data(), DType::kF32, shape, one).status().code(),
              ErrorCode::kInvalidArgument);
    const std::array<int64_t, 2> negative{-1, 1};
    EXPECT_EQ(TensorView::make_strided(buf.data(), DType::kF32, shape, negative).status().code(),
              ErrorCode::kInvalidArgument);
    const std::array<int64_t, 2> huge{int64_t{1} << 62, 1};
    EXPECT_EQ(TensorView::make_strided(buf.data(), DType::kF32, shape, huge).status().code(),
              ErrorCode::kOutOfRange);
}

TEST_F(TensorViewTest, Slice) {
    const TensorView v = make234();
    auto s = v.slice(1, 1, 3);  // shape 2x2x4, starts at [0,1,0]
    ASSERT_TRUE(s.ok());
    EXPECT_EQ(to_vec(s->shape()), (std::vector<int64_t>{2, 2, 4}));
    EXPECT_EQ(to_vec(s->strides()), (std::vector<int64_t>{12, 4, 1}));
    EXPECT_EQ(s->data(), buf_.data() + 4);
    EXPECT_FALSE(s->is_contiguous());
    EXPECT_FLOAT_EQ(at(*s, {1, 1, 2}), 22.0F);  // [1,2,2] of the base
    auto last = v.slice(2, 3, 4);
    ASSERT_TRUE(last.ok());
    EXPECT_FLOAT_EQ(at(*last, {1, 2, 0}), 23.0F);
    auto empty = v.slice(0, 2, 2);
    ASSERT_TRUE(empty.ok());
    EXPECT_EQ(empty->numel(), 0);
    // Slicing the outermost dim keeps the view contiguous.
    auto outer = v.slice(0, 1, 2);
    ASSERT_TRUE(outer.ok());
    EXPECT_TRUE(outer->is_contiguous());
}

TEST_F(TensorViewTest, SliceErrors) {
    const TensorView v = make234();
    EXPECT_EQ(v.slice(3, 0, 1).status().code(), ErrorCode::kOutOfRange);
    EXPECT_EQ(v.slice(-1, 0, 1).status().code(), ErrorCode::kOutOfRange);
    EXPECT_EQ(v.slice(1, 0, 4).status().code(), ErrorCode::kOutOfRange);
    EXPECT_EQ(v.slice(1, 2, 1).status().code(), ErrorCode::kOutOfRange);
    EXPECT_EQ(v.slice(1, -1, 2).status().code(), ErrorCode::kOutOfRange);
}

TEST_F(TensorViewTest, Select) {
    const TensorView v = make234();
    auto s = v.select(1, 2);  // shape 2x4
    ASSERT_TRUE(s.ok());
    EXPECT_EQ(s->rank(), 2);
    EXPECT_EQ(to_vec(s->shape()), (std::vector<int64_t>{2, 4}));
    EXPECT_EQ(to_vec(s->strides()), (std::vector<int64_t>{12, 1}));
    EXPECT_FLOAT_EQ(at(*s, {1, 3}), 23.0F);
    EXPECT_FLOAT_EQ(at(*s, {0, 0}), 8.0F);
    auto row = v.select(0, 1);
    ASSERT_TRUE(row.ok());
    EXPECT_TRUE(row->is_contiguous());
    EXPECT_EQ(row->data(), buf_.data() + 12);
    // Down to a scalar.
    auto x = row->select(0, 2);
    ASSERT_TRUE(x.ok());
    auto y = x->select(0, 3);
    ASSERT_TRUE(y.ok());
    EXPECT_EQ(y->rank(), 0);
    EXPECT_FLOAT_EQ(*static_cast<const float*>(y->data()), 23.0F);
    EXPECT_EQ(y->select(0, 0).status().code(), ErrorCode::kOutOfRange);
}

TEST_F(TensorViewTest, SelectErrors) {
    const TensorView v = make234();
    EXPECT_EQ(v.select(0, 2).status().code(), ErrorCode::kOutOfRange);
    EXPECT_EQ(v.select(0, -1).status().code(), ErrorCode::kOutOfRange);
    EXPECT_EQ(v.select(5, 0).status().code(), ErrorCode::kOutOfRange);
}

TEST_F(TensorViewTest, Transpose) {
    const TensorView v = make234();
    auto t = v.transpose(0, 2);  // shape 4x3x2
    ASSERT_TRUE(t.ok());
    EXPECT_EQ(to_vec(t->shape()), (std::vector<int64_t>{4, 3, 2}));
    EXPECT_EQ(to_vec(t->strides()), (std::vector<int64_t>{1, 4, 12}));
    EXPECT_FALSE(t->is_contiguous());
    EXPECT_EQ(t->numel(), 24);
    for (int64_t i = 0; i < 2; ++i) {
        for (int64_t j = 0; j < 3; ++j) {
            for (int64_t k = 0; k < 4; ++k) {
                EXPECT_FLOAT_EQ(at(*t, {k, j, i}), at(v, {i, j, k}));
            }
        }
    }
    auto same = v.transpose(1, 1);
    ASSERT_TRUE(same.ok());
    EXPECT_TRUE(same->is_contiguous());
    auto back = t->transpose(2, 0);
    ASSERT_TRUE(back.ok());
    EXPECT_TRUE(back->is_contiguous());
    EXPECT_EQ(v.transpose(0, 3).status().code(), ErrorCode::kOutOfRange);
    EXPECT_EQ(v.transpose(-1, 0).status().code(), ErrorCode::kOutOfRange);
}

TEST_F(TensorViewTest, Reshape) {
    const TensorView v = make234();
    auto r = v.reshape({6, 4});
    ASSERT_TRUE(r.ok());
    EXPECT_EQ(to_vec(r->strides()), (std::vector<int64_t>{4, 1}));
    EXPECT_FLOAT_EQ(at(*r, {5, 3}), 23.0F);
    auto flat = v.reshape({24});
    ASSERT_TRUE(flat.ok());
    EXPECT_EQ(flat->rank(), 1);
    // A contiguous slice of the outer dim can be reshaped too.
    auto outer = v.select(0, 1);
    ASSERT_TRUE(outer.ok());
    auto r2 = outer->reshape({4, 3});
    ASSERT_TRUE(r2.ok());
    EXPECT_FLOAT_EQ(at(*r2, {0, 0}), 12.0F);
}

TEST_F(TensorViewTest, ReshapeErrors) {
    const TensorView v = make234();
    EXPECT_EQ(v.reshape({5, 5}).status().code(), ErrorCode::kInvalidArgument);
    EXPECT_EQ(v.reshape({-24}).status().code(), ErrorCode::kInvalidArgument);
    EXPECT_EQ(v.reshape({1, 1, 1, 1, 1, 1, 1, 1, 24}).status().code(), ErrorCode::kInvalidArgument);
    auto t = v.transpose(0, 1);
    ASSERT_TRUE(t.ok());
    EXPECT_EQ(t->reshape({24}).status().code(), ErrorCode::kUnsupported);
}

TEST(TensorView, ContiguityIgnoresSizeOneDims) {
    std::array<float, 4> buf{};
    const std::array<int64_t, 3> shape{1, 4, 1};
    const std::array<int64_t, 3> strides{99, 1, 7};
    auto r = TensorView::make_strided(buf.data(), DType::kF32, shape, strides);
    ASSERT_TRUE(r.ok());
    EXPECT_TRUE(r->is_contiguous());
}

}  // namespace
