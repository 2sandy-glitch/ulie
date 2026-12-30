// SPDX-License-Identifier: Apache-2.0
// gpu_q8_test.cpp: the INT8-weight ops (#50, T39) against their CPU twins. dequant_q8 must equal
// q * scale bit for bit; gemm_q8 must stay within the FP32 summation bound of a double-precision
// product, over a grid of shapes with short last groups, padded A and C and beta 0 / 1, in
// poison-filled buffers (twin_harness.h). Skips without a GPU.

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <random>
#include <string>
#include <utility>
#include <vector>

#include <gtest/gtest.h>

#include "gpu_device.h"
#include "gpu_ops.h"
#include "ops/device.h"
#include "twin_harness.h"
#include "ulie/dtype.h"

namespace {

std::unique_ptr<ulie::ops::Device> first_gpu() {
    auto r = ulie::gpu::device_probe().probe();
    if (!r.ok() || r->devices.empty()) {
        return nullptr;
    }
    return std::move(r->devices.front());
}

template <typename T>
ulie::ops::Buffer to_device(ulie::ops::Device& dev, const std::vector<T>& v) {
    auto b = dev.alloc(std::max<size_t>(v.size(), 1) * sizeof(T));
    EXPECT_TRUE(b.ok());
    EXPECT_TRUE(dev.copy_to_device(*b, 0, v.data(), v.size() * sizeof(T), nullptr).ok());
    return std::move(*b);
}

// Random packed weights: every int8 value, scales near 1/127, and wild values in the padding of
// the last group, which must never count.
struct Q8 {
    size_t stride = 0;
    std::vector<int8_t> q;
    std::vector<uint16_t> scale;

    Q8(size_t rows, size_t cols, std::mt19937& rng)
        : stride((cols + ulie::gpu::kQ8Group - 1) / ulie::gpu::kQ8Group * ulie::gpu::kQ8Group) {
        std::uniform_int_distribution<int> v(-127, 127);
        std::uniform_real_distribution<float> s(0.001F, 0.02F);
        for (size_t i = 0; i < rows * stride; ++i) {
            q.push_back(static_cast<int8_t>(v(rng)));
        }
        for (size_t i = 0; i < rows * stride / ulie::gpu::kQ8Group; ++i) {
            scale.push_back(ulie::f32_to_f16_bits(s(rng)));
        }
    }

    [[nodiscard]] float at(size_t row, size_t col) const {
        const size_t i = row * stride + col;
        return static_cast<float>(q[i]) * ulie::f16_bits_to_f32(scale[i / ulie::gpu::kQ8Group]);
    }
};

TEST(GpuQ8, DequantEqualsTheCpuTwinBitForBit) {
    auto dev = first_gpu();
    if (!dev) {
        GTEST_SKIP() << "no GPU";
    }
    auto stream = dev->create_stream();
    ASSERT_TRUE(stream.ok());
    std::mt19937 rng(39);
    for (const size_t k : {size_t{1}, size_t{31}, size_t{32}, size_t{33}, size_t{300}}) {
        constexpr size_t kRows = 7;
        const Q8 w(kRows, k, rng);
        const auto q = to_device(*dev, w.q);
        const auto scale = to_device(*dev, w.scale);
        auto out = ulie_test::alloc_poisoned(*dev, kRows * k);
        ASSERT_TRUE(out.ok());
        ASSERT_TRUE(ulie::gpu::dequant_q8(*dev, static_cast<const int8_t*>(q.data()),
                                          static_cast<const uint16_t*>(scale.data()), kRows, k,
                                          out->data(), **stream)
                        .ok());
        ASSERT_TRUE((*stream)->synchronize().ok());
        const auto got = ulie_test::download_checked(*dev, *out);
        ASSERT_TRUE(got.ok()) << got.status().message();
        for (size_t i = 0; i < got->size(); ++i) {
            ASSERT_EQ((*got)[i], w.at(i / k, i % k)) << "k " << k << " element " << i;
        }
    }
}

TEST(GpuQ8, GemmMatchesTheDoubleProduct) {
    auto dev = first_gpu();
    if (!dev) {
        GTEST_SKIP() << "no GPU";
    }
    auto stream = dev->create_stream();
    ASSERT_TRUE(stream.ok());
    std::mt19937 rng(3900);
    std::uniform_real_distribution<float> u(-1.0F, 1.0F);
    const size_t ks[] = {1, 5, 31, 32, 33, 64, 511, 512, 1000};
    for (const size_t m : {size_t{1}, size_t{3}, size_t{8}, size_t{9}, size_t{20}}) {
        for (const size_t n : {size_t{1}, size_t{5}, size_t{70}}) {
            for (const size_t k : ks) {
                for (const float beta : {0.0F, 1.0F}) {
                    SCOPED_TRACE("m " + std::to_string(m) + " n " + std::to_string(n) + " k " +
                                 std::to_string(k) + " beta " + std::to_string(beta));
                    const size_t lda = k + 3;
                    const size_t ldc = n + 2;
                    std::vector<float> a(m * lda, ulie_test::poison());
                    std::vector<float> c0(m * ldc, ulie_test::poison());
                    for (size_t r = 0; r < m; ++r) {
                        std::generate_n(a.begin() + static_cast<long>(r * lda), k,
                                        [&] { return u(rng); });
                        if (beta != 0.0F) {
                            std::generate_n(c0.begin() + static_cast<long>(r * ldc), n,
                                            [&] { return u(rng); });
                        }
                    }
                    const Q8 w(n, k, rng);
                    auto da = ulie_test::alloc_poisoned(*dev, a.size());
                    auto dc = ulie_test::alloc_poisoned(*dev, c0.size());
                    ASSERT_TRUE(da.ok() && dc.ok());
                    ASSERT_TRUE(ulie_test::upload(*dev, *da, a).ok());
                    ASSERT_TRUE(ulie_test::upload(*dev, *dc, c0).ok());
                    const auto q = to_device(*dev, w.q);
                    const auto scale = to_device(*dev, w.scale);
                    const ulie::Status s =
                        ulie::gpu::gemm_q8(*dev,
                                           {.m = m,
                                            .n = n,
                                            .k = k,
                                            .a = da->data(),
                                            .lda = lda,
                                            .w = static_cast<const int8_t*>(q.data()),
                                            .scale = static_cast<const uint16_t*>(scale.data()),
                                            .beta = beta,
                                            .c = dc->data(),
                                            .ldc = ldc},
                                           **stream);
                    ASSERT_TRUE(s.ok()) << s.to_string();
                    ASSERT_TRUE((*stream)->synchronize().ok());
                    const auto got = ulie_test::download_checked(*dev, *dc);
                    ASSERT_TRUE(got.ok()) << got.status().message();
                    for (size_t r = 0; r < m; ++r) {
                        for (size_t j = 0; j < n; ++j) {
                            double want =
                                static_cast<double>(beta) * static_cast<double>(c0[r * ldc + j]);
                            double mag = 0.0;
                            if (beta == 0.0F) {
                                want = 0.0;
                            } else {
                                mag = std::fabs(want);
                            }
                            for (size_t l = 0; l < k; ++l) {
                                const double p = static_cast<double>(a[r * lda + l]) *
                                                 static_cast<double>(w.at(j, l));
                                want += p;
                                mag += std::fabs(p);
                            }
                            // Three roundings per term and at most k + 2 additions, u = 2^-24.
                            const double bound =
                                (static_cast<double>(k + 5) * 0x1p-24 * mag) + 1e-30;
                            ASSERT_NEAR((*got)[r * ldc + j], want, bound)
                                << "row " << r << " col " << j;
                        }
                        for (size_t j = n; j < ldc; ++j) {
                            ASSERT_TRUE(ulie_test::is_poison((*got)[r * ldc + j])) << "padding";
                        }
                    }
                }
            }
        }
    }
}

TEST(GpuQ8, RefusesBadArguments) {
    auto dev = first_gpu();
    if (!dev) {
        GTEST_SKIP() << "no GPU";
    }
    auto stream = dev->create_stream();
    ASSERT_TRUE(stream.ok());
    float f = 0.0F;
    const int8_t q = 0;
    const uint16_t s = 0;
    ulie::gpu::GemmQ8Args g{.m = 1,
                            .n = 1,
                            .k = 4,
                            .a = &f,
                            .lda = 3,  // under k
                            .w = &q,
                            .scale = &s,
                            .beta = 0.0F,
                            .c = &f,
                            .ldc = 1};
    EXPECT_EQ(ulie::gpu::gemm_q8(*dev, g, **stream).code(), ulie::ErrorCode::kInvalidArgument);
    g.lda = 4;
    g.scale = nullptr;
    EXPECT_EQ(ulie::gpu::gemm_q8(*dev, g, **stream).code(), ulie::ErrorCode::kInvalidArgument);
    EXPECT_EQ(ulie::gpu::dequant_q8(*dev, &q, nullptr, 1, 4, &f, **stream).code(),
              ulie::ErrorCode::kInvalidArgument);
}

}  // namespace
