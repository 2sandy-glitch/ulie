// SPDX-License-Identifier: Apache-2.0
// gpu_q4_test.cpp: the INT4 kernels (T47, RFC-0008) against their CPU references. dequant_q4 must
// equal dequant_q4_ref bit for bit; both forms of the product must stay within the FP32 summation
// bound of the double-precision product. Shapes, group sizes, scale types and zero points follow
// the grid of the RFC, in poison-filled buffers (twin_harness.h). Skips without a GPU.

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <random>
#include <string>
#include <utility>
#include <vector>

#include <gtest/gtest.h>

#include "backends/cpu/cpu_kernels.h"
#include "blas/blas_loader.h"
#include "gpu_device.h"
#include "gpu_ops.h"
#include "ops/device.h"
#include "ops/gemm_q4_args.h"
#include "ops/ops_registry.h"
#include "q4_test_util.h"
#include "twin_harness.h"
#include "ulie/dtype.h"

namespace {

using ulie::DType;
using ulie::ops::GemmQ4Args;
using ulie::ops::Q4Weights;
using ulie_test::Q4;
using ulie_test::Q4Shape;

constexpr size_t kWholeRow = size_t{1} << 20;

// Packed weights in device memory; view() points at them.
struct DeviceQ4 {
    std::vector<ulie::ops::Buffer> buffers;
    Q4Weights view;

    DeviceQ4(ulie::ops::Device& dev, const Q4& host) : view(host.view()) {
        view.codes = copy(dev, host.codes);
        view.scales = copy(dev, host.scales);
        view.zeros = host.zeros.empty() ? nullptr : copy(dev, host.zeros);
    }

    template <typename T>
    const T* copy(ulie::ops::Device& dev, const std::vector<T>& v) {
        auto b = dev.alloc(v.size() * sizeof(T));
        EXPECT_TRUE(b.ok()) << b.status().to_string();
        EXPECT_TRUE(dev.copy_to_device(*b, 0, v.data(), v.size() * sizeof(T), nullptr).ok());
        buffers.push_back(std::move(*b));
        return static_cast<const T*>(buffers.back().data());
    }
};

using RunGemm = std::function<ulie::Status(const GemmQ4Args&)>;

class GpuQ4 : public ::testing::Test {
protected:
    void SetUp() override {
        auto r = ulie::gpu::device_probe().probe();
        if (!r.ok() || r->devices.empty()) {
            GTEST_SKIP() << "no GPU";
        }
        dev_ = std::move(r->devices.front());
        auto stream = dev_->create_stream();
        ASSERT_TRUE(stream.ok());
        stream_ = std::move(*stream);
    }

    std::unique_ptr<ulie::ops::Device> dev_;
    std::unique_ptr<ulie::ops::Stream> stream_;
    const RunGemm direct_ = [this](const GemmQ4Args& g) {
        return ulie::gpu::gemm_q4_direct(*dev_, g, *stream_);
    };
};

using GpuQ4Widen = GpuQ4;
using GpuQ4Direct = GpuQ4;

// Every group size, scale type, and zero points or none.
std::vector<Q4Shape> variants(size_t n, size_t k) {
    std::vector<Q4Shape> out;
    for (const size_t group : {size_t{32}, size_t{64}, size_t{128}, kWholeRow}) {
        for (const DType type : {DType::kF16, DType::kBF16}) {
            for (const bool symmetric : {false, true}) {
                out.push_back(
                    {.n = n, .k = k, .group = group, .scale_type = type, .symmetric = symmetric});
            }
        }
    }
    return out;
}

TEST_F(GpuQ4Widen, EqualsTheCpuTwinBitForBit) {
    uint32_t seed = 47;
    for (const size_t k : {1U, 7U, 127U, 128U, 129U, 2560U}) {
        for (const Q4Shape& s : variants(7, k)) {
            SCOPED_TRACE(s.text());
            const Q4 host(s, seed++);
            const DeviceQ4 w(*dev_, host);
            for (const auto& [first, rows] : {std::pair<size_t, size_t>{0, 7}, {2, 3}}) {
                auto out = ulie_test::alloc_poisoned(*dev_, rows * k);
                ASSERT_TRUE(out.ok());
                const ulie::Status st =
                    ulie::gpu::dequant_q4(*dev_, w.view, first, rows, out->data(), *stream_);
                ASSERT_TRUE(st.ok()) << st.to_string();
                ASSERT_TRUE(stream_->synchronize().ok());
                const auto got = ulie_test::download_checked(*dev_, *out);
                ASSERT_TRUE(got.ok()) << got.status().message();
                std::vector<float> want(rows * k);
                ulie::cpu::dequant_q4_ref(host.view(), first, rows, want.data());
                for (size_t i = 0; i < want.size(); ++i) {
                    ASSERT_EQ(std::bit_cast<uint32_t>((*got)[i]), std::bit_cast<uint32_t>(want[i]))
                        << "element " << i << ": " << (*got)[i] << " and " << want[i];
                }
            }
        }
    }
}

// Scales outside the usual range: subnormal, the largest and negative ones, for both types.
TEST_F(GpuQ4Widen, ConvertsEveryFiniteScale) {
    for (const DType type : {DType::kF16, DType::kBF16}) {
        SCOPED_TRACE(ulie::dtype_name(type));
        const uint32_t infinity = type == DType::kF16 ? 0x7C00U : 0x7F80U;
        Q4 host({.n = 2 * infinity, .k = 1, .group = 32, .scale_type = type}, 9);
        for (uint32_t i = 0; i < infinity; ++i) {
            host.scales[2 * i] = static_cast<uint16_t>(i);
            host.scales[(2 * i) + 1] = static_cast<uint16_t>(0x8000U | i);
        }
        const DeviceQ4 w(*dev_, host);
        auto out = ulie_test::alloc_poisoned(*dev_, host.shape.n);
        ASSERT_TRUE(out.ok());
        ASSERT_TRUE(
            ulie::gpu::dequant_q4(*dev_, w.view, 0, host.shape.n, out->data(), *stream_).ok());
        ASSERT_TRUE(stream_->synchronize().ok());
        const auto got = ulie_test::download_checked(*dev_, *out);
        ASSERT_TRUE(got.ok()) << got.status().message();
        for (size_t i = 0; i < got->size(); ++i) {
            ASSERT_EQ((*got)[i], host.at(i, 0)) << "scale bits " << host.scales[i];
        }
    }
}

struct GemmCase {
    size_t m = 0;
    float beta = 0.0F;
    size_t pad = 0;  // of A and C, in columns
};

// Compares the product that `run` queues with the double-precision one.
//
// gamma(k + groups + 3) * S is the bound of the RFC: a term passes its product, the product with
// the scale, and at most k + groups additions. S counts |beta * C| too, which the RFC leaves out.
void check_gemm(ulie::ops::Device& dev, ulie::ops::Stream& stream, const RunGemm& run,
                const Q4Shape& s, const GemmCase& t, uint32_t seed) {
    SCOPED_TRACE(s.text() + " m " + std::to_string(t.m) + " beta " + std::to_string(t.beta) +
                 " pad " + std::to_string(t.pad));
    const Q4 host(s, seed);
    const DeviceQ4 w(dev, host);
    std::mt19937 rng(seed + 1);
    std::uniform_real_distribution<float> u(-1.0F, 1.0F);
    const size_t lda = s.k + t.pad;
    const size_t ldc = s.n + t.pad;
    std::vector<float> a(t.m * lda, ulie_test::poison());
    std::vector<float> c0(t.m * ldc, ulie_test::poison());
    for (size_t r = 0; r < t.m; ++r) {
        std::generate_n(a.begin() + static_cast<long>(r * lda), s.k, [&] { return u(rng); });
        if (t.beta != 0.0F) {
            std::generate_n(c0.begin() + static_cast<long>(r * ldc), s.n, [&] { return u(rng); });
        }
    }
    auto da = ulie_test::alloc_poisoned(dev, a.size());
    auto dc = ulie_test::alloc_poisoned(dev, c0.size());
    ASSERT_TRUE(da.ok() && dc.ok());
    ASSERT_TRUE(ulie_test::upload(dev, *da, a).ok());
    ASSERT_TRUE(ulie_test::upload(dev, *dc, c0).ok());
    const ulie::Status st = run({.m = t.m,
                                 .a = da->data(),
                                 .lda = lda,
                                 .w = w.view,
                                 .beta = t.beta,
                                 .c = dc->data(),
                                 .ldc = ldc});
    ASSERT_TRUE(st.ok()) << st.to_string();
    ASSERT_TRUE(stream.synchronize().ok());
    const auto got = ulie_test::download_checked(dev, *dc);
    ASSERT_TRUE(got.ok()) << got.status().message();

    std::vector<float> wide(s.n * s.k);
    ulie::cpu::dequant_q4_ref(host.view(), 0, s.n, wide.data());
    const double tu = static_cast<double>(s.k + host.view().groups() + 3) * 0x1p-24;
    const double gamma = tu / (1.0 - tu);
    for (size_t r = 0; r < t.m; ++r) {
        for (size_t j = 0; j < s.n; ++j) {
            const double prior = t.beta == 0.0F ? 0.0
                                                : static_cast<double>(t.beta) *
                                                      static_cast<double>(c0[(r * ldc) + j]);
            double want = prior;
            double size = std::fabs(prior);
            for (size_t c = 0; c < s.k; ++c) {
                const double p = static_cast<double>(a[(r * lda) + c]) *
                                 static_cast<double>(wide[(j * s.k) + c]);
                want += p;
                size += std::fabs(p);
            }
            ASSERT_NEAR((*got)[(r * ldc) + j], want, gamma * size) << "row " << r << " col " << j;
        }
        for (size_t j = s.n; j < ldc; ++j) {
            ASSERT_TRUE(ulie_test::is_poison((*got)[(r * ldc) + j])) << "padding of C";
        }
    }
}

// The scratch memory holds 5 of the 64 rows, so the product is made in 13 parts.
TEST_F(GpuQ4Widen, ProductInPartsStaysWithinTheBound) {
    uint32_t seed = 4747;
    for (const bool vendor : {false, true}) {
        if (vendor && ulie::gpu::blas_api() == nullptr) {
            continue;
        }
        for (const Q4Shape& s : variants(64, 129)) {
            auto scratch = ulie_test::alloc_poisoned(*dev_, (5 * s.k) + 7);
            ASSERT_TRUE(scratch.ok());
            const ulie::gpu::Q4WidenWork work{
                .rows = scratch->data(), .floats = scratch->n, .vendor = vendor};
            check_gemm(
                *dev_, *stream_,
                [&](const GemmQ4Args& g) {
                    return ulie::gpu::gemm_q4_widen(*dev_, g, work, *stream_);
                },
                s, {.m = 33, .beta = seed % 2 != 0 ? 1.0F : 0.0F, .pad = 3}, seed);
            seed += 3;
            const auto used = ulie_test::download_checked(*dev_, *scratch);
            ASSERT_TRUE(used.ok()) << used.status().message();
            if (HasFatalFailure()) {
                return;
            }
        }
    }
}

TEST_F(GpuQ4Direct, StaysWithinTheBoundOnSmallShapes) {
    uint32_t seed = 4700;
    for (const size_t m : {1U, 7U, 8U, 9U, 31U, 32U, 33U}) {
        for (const size_t n : {1U, 7U, 64U}) {
            for (const size_t k : {1U, 127U, 128U, 129U}) {
                for (const Q4Shape& s : variants(n, k)) {
                    // Odd and even cases take turns: a padded, unaligned A with beta 1 (the bias of
                    // a layer) and a packed, aligned one with beta 0.
                    const bool odd = seed % 2 != 0;
                    check_gemm(*dev_, *stream_, direct_, s,
                               {.m = m, .beta = odd ? 1.0F : 0.0F, .pad = odd ? 3U : 0U}, seed);
                    seed += 3;
                    if (HasFatalFailure()) {
                        return;
                    }
                }
            }
        }
    }
}

// The sizes of real models: Qwen3-4B (2560) and Qwen3-14B (5120, 17408), one variant each.
TEST_F(GpuQ4Direct, StaysWithinTheBoundOnModelShapes) {
    struct Large {
        size_t m;
        size_t n;
        size_t k;
    };

    uint32_t seed = 470000;
    size_t variant = 0;
    for (const Large& l :
         {Large{.m = 1, .n = 1024, .k = 2560}, Large{.m = 33, .n = 1024, .k = 2560},
          Large{.m = 512, .n = 64, .k = 2560}, Large{.m = 1, .n = 1024, .k = 5120},
          Large{.m = 8, .n = 1024, .k = 5120}, Large{.m = 512, .n = 7, .k = 5120},
          Large{.m = 1, .n = 1024, .k = 17408}, Large{.m = 9, .n = 64, .k = 17408},
          Large{.m = 32, .n = 7, .k = 17408}, Large{.m = 512, .n = 1, .k = 17408}}) {
        for (size_t i = 0; i < 2; ++i) {
            const std::vector<Q4Shape> all = variants(l.n, l.k);
            check_gemm(*dev_, *stream_, direct_, all[variant % all.size()],
                       {.m = l.m, .beta = i == 0 ? 0.0F : 1.0F}, seed);
            variant += 5;  // steps through all 16 variants
            seed += 3;
            if (HasFatalFailure()) {
                return;
            }
        }
    }
}

TEST_F(GpuQ4Direct, RefusesBadArguments) {
    const Q4 host({.n = 2, .k = 40, .group = 32}, 1);
    const DeviceQ4 w(*dev_, host);
    std::vector<ulie::ops::Buffer> keep;
    auto a = ulie_test::alloc_poisoned(*dev_, 40);
    auto c = ulie_test::alloc_poisoned(*dev_, 80);
    ASSERT_TRUE(a.ok() && c.ok());
    const GemmQ4Args good{.m = 1, .a = a->data(), .lda = 40, .w = w.view, .c = c->data(), .ldc = 2};
    const auto expect_refused = [&](const GemmQ4Args& g) {
        EXPECT_EQ(ulie::gpu::gemm_q4_direct(*dev_, g, *stream_).code(),
                  ulie::ErrorCode::kInvalidArgument);
    };
    GemmQ4Args g = good;
    g.lda = 39;
    expect_refused(g);
    g = good;
    g.ldc = 1;
    expect_refused(g);
    g = good;
    g.a = nullptr;
    expect_refused(g);
    g = good;
    g.w.group = 48;
    expect_refused(g);
    g = good;
    g.w.scale_type = DType::kF32;
    expect_refused(g);
    // Widening: rows past the end, no output, bad weights.
    const auto widen = [&](const Q4Weights& q, size_t first, size_t rows, float* out) {
        return ulie::gpu::dequant_q4(*dev_, q, first, rows, out, *stream_).code();
    };
    EXPECT_EQ(widen(w.view, 1, 2, c->data()), ulie::ErrorCode::kInvalidArgument);
    EXPECT_EQ(widen(w.view, 0, 2, nullptr), ulie::ErrorCode::kInvalidArgument);
    EXPECT_EQ(widen(g.w, 0, 2, c->data()), ulie::ErrorCode::kInvalidArgument);
    // The scratch memory must hold a row.
    EXPECT_EQ(
        ulie::gpu::gemm_q4_widen(*dev_, good, {.rows = c->data(), .floats = 39}, *stream_).code(),
        ulie::ErrorCode::kInvalidArgument);
    // Nothing to do is not an error.
    g = good;
    g.m = 0;
    EXPECT_TRUE(ulie::gpu::gemm_q4_direct(*dev_, g, *stream_).ok());
    EXPECT_TRUE(ulie::gpu::dequant_q4(*dev_, w.view, 0, 0, nullptr, *stream_).ok());
}

// Both kernels run on every device, so the chain has no gap on any architecture.
TEST_F(GpuQ4Direct, BothKernelsAreRegisteredForEveryDevice) {
    ulie::ops::OpsRegistry registry;
    ulie::gpu::register_gpu_ops(registry);
    const auto chain = registry.chain(ulie::ops::OpKind::kGemm, dev_->kind(), DType::kI4);
    ASSERT_EQ(chain.size(), 2U);
    EXPECT_EQ(chain[0].name, "q4_widen");
    EXPECT_EQ(chain[1].name, "q4_direct");
    for (const ulie::ops::OpImpl& impl : chain) {
        EXPECT_EQ(ulie::ops::missing_caps(impl.needs, ulie::ops::DeviceCaps{}), "") << impl.name;
    }
}

}  // namespace
