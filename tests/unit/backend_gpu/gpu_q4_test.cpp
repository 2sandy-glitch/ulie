// SPDX-License-Identifier: Apache-2.0
// gpu_q4_test.cpp: the INT4 kernels (T47, T48, RFC-0008) against their CPU references. dequant_q4
// must equal dequant_q4_ref bit for bit; every form of the product must stay within the summation
// bound of the double-precision product, and the tensor-core one must also give exact results for
// whole numbers. Shapes, group sizes, scale types and zero points follow the grid of the RFC, in
// poison-filled buffers (twin_harness.h). Skips without a GPU.

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <map>
#include <memory>
#include <random>
#include <span>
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
#include "ops/q4_pick.h"
#include "q4_test_util.h"
#include "test_devices.h"
#include "twin_harness.h"
#include "ulie/dtype.h"
#include "ulie/status.h"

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

class GpuQ4TensorCore : public GpuQ4 {
protected:
    void SetUp() override {
        GpuQ4::SetUp();
        if (dev_ == nullptr) {
            return;  // skipped
        }
        const std::string why =
            ulie::ops::missing_caps(ulie::ops::kQ4TensorCoreNeeds, dev_->caps());
        if (!why.empty()) {
            GTEST_SKIP() << dev_->id() << " uses q4_widen: " << why;
        }
    }

    // The scratch memory has exactly the size that the kernel asks for, between guard zones.
    const RunGemm tensor_core_ = [this](const GemmQ4Args& g) -> ulie::Status {
        const size_t values = ulie::gpu::q4_tile_values(g.m, g.w.k);
        ULIE_ASSIGN_OR_RETURN(const auto scratch, ulie_test::alloc_poisoned(*dev_, values / 2));
        ULIE_RETURN_IF_ERROR(ulie::gpu::gemm_q4_tensor_core(
            *dev_, g, {reinterpret_cast<uint16_t*>(scratch.data()), values}, *stream_));
        ULIE_RETURN_IF_ERROR(stream_->synchronize());
        return ulie_test::download_checked(*dev_, scratch).status();
    };
};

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

// What the kernel under test computes with, which decides the values and the bound.
enum class Maths {
    kFp32,
    kTensorCore,  // A rounded to BF16, sums of a group on tensor cores
    kWhole,       // the same with small whole numbers, where no step rounds
    kWideBf16,    // weights widened to BF16, A in FP32, FP32 sums (ULIE's own 16-bit GEMM)
    kVendorBf16,  // weights and A in BF16, sums of the vendor GEMM
};

struct GemmCase {
    size_t m = 0;
    float beta = 0.0F;
    size_t pad = 0;  // of A and C, in columns
    Maths maths = Maths::kFp32;
};

// The t of the bound gamma(t) * S, with gamma(t) = t * u / (1 - t * u), u = 2^-24, and S the sum of
// the absolute terms, |beta * C| too (the RFC leaves that one out).
//
// kFp32, as in the RFC: a term passes its product, the product with the scale, and at most
// k + groups additions, which leaves one for beta * C.
//
// kTensorCore: the product of two BF16 values fits into FP32. NVIDIA promises "at least single
// precision" for the sum, with an unspecified order and rounding, so an addition may cut bits off
// instead of rounding to nearest: 2u, not u. (The hardware model in arXiv 2502.15999 loses less:
// 10u per 8 products.) A group sum of G columns then costs 2 G, its product with the scale and the
// additions of the groups cost groups + 1, and beta * C two. The RFC compares with the unrounded A
// and adds 2 * 2^-9 * S, which is what rounding A may cost (2^-8 of each value). Here the reference
// rounds A as well, so that part cannot hide an error of a sum.
//
// kWideBf16 and kVendorBf16: the reference rounds the widened weights (and A) too. One sum of k
// products and beta * C is left, with u per addition for our kernel and 2u for the vendor's.
size_t bound_terms(const Q4Weights& w, Maths maths) {
    switch (maths) {
        case Maths::kFp32:
            return w.k + w.groups() + 3;
        case Maths::kTensorCore:
            return (2 * std::min(w.group, w.k)) + w.groups() + 3;
        case Maths::kWideBf16:
            return w.k + 3;
        case Maths::kVendorBf16:
            return (2 * w.k) + 3;
        case Maths::kWhole:
            break;
    }
    return 0;
}

// C [m, ldc] after the product that `run` queues, with A [m, lda] and C in poisoned buffers.
ulie::Result<std::vector<float>> product(ulie::ops::Device& dev, ulie::ops::Stream& stream,
                                         const RunGemm& run, const GemmQ4Args& shape,
                                         std::span<const float> a, std::span<const float> c) {
    ULIE_ASSIGN_OR_RETURN(auto da, ulie_test::alloc_poisoned(dev, a.size()));
    ULIE_ASSIGN_OR_RETURN(auto dc, ulie_test::alloc_poisoned(dev, c.size()));
    ULIE_RETURN_IF_ERROR(ulie_test::upload(dev, da, a));
    ULIE_RETURN_IF_ERROR(ulie_test::upload(dev, dc, c));
    GemmQ4Args g = shape;
    g.a = da.data();
    g.c = dc.data();
    ULIE_RETURN_IF_ERROR(run(g));
    ULIE_RETURN_IF_ERROR(stream.synchronize());
    return ulie_test::download_checked(dev, dc);
}

// Compares the product that `run` queues with the double-precision one, within bound_terms().
void check_gemm(ulie::ops::Device& dev, ulie::ops::Stream& stream, const RunGemm& run,
                const Q4Shape& s, const GemmCase& t, uint32_t seed) {
    SCOPED_TRACE(s.text() + " m " + std::to_string(t.m) + " beta " + std::to_string(t.beta) +
                 " pad " + std::to_string(t.pad) + (t.maths == Maths::kWhole ? " whole" : ""));
    Q4 host(s, seed);
    std::mt19937 rng(seed + 1);
    std::uniform_real_distribution<float> u(-1.0F, 1.0F);
    std::uniform_int_distribution<int> whole(-3, 3);
    const auto value = [&] {
        return t.maths == Maths::kWhole ? static_cast<float>(whole(rng)) : u(rng);
    };
    if (t.maths == Maths::kWhole) {
        // Scales 1 to 8: the largest possible sum, 15 * 3 * 8 * 17408, is below 2^24.
        for (uint16_t& bits : host.scales) {
            const auto f = static_cast<float>(1U << (rng() % 4U));
            bits =
                s.scale_type == DType::kBF16 ? ulie::f32_to_bf16_bits(f) : ulie::f32_to_f16_bits(f);
        }
    }
    const DeviceQ4 w(dev, host);
    const size_t lda = s.k + t.pad;
    const size_t ldc = s.n + t.pad;
    std::vector<float> a(t.m * lda, ulie_test::poison());
    std::vector<float> c0(t.m * ldc, ulie_test::poison());
    for (size_t r = 0; r < t.m; ++r) {
        std::generate_n(a.begin() + static_cast<long>(r * lda), s.k, value);
        if (t.beta != 0.0F) {
            std::generate_n(c0.begin() + static_cast<long>(r * ldc), s.n, value);
        }
    }
    const auto got = product(
        dev, stream, run, {.m = t.m, .lda = lda, .w = w.view, .beta = t.beta, .ldc = ldc}, a, c0);
    ASSERT_TRUE(got.ok()) << got.status().to_string();

    const auto round = [](std::vector<float>& values) {
        for (float& x : values) {
            x = ulie::bf16_bits_to_f32(ulie::f32_to_bf16_bits(x));
        }
    };
    if (t.maths != Maths::kFp32 && t.maths != Maths::kWideBf16) {
        round(a);
    }
    std::vector<float> wide(s.n * s.k);
    ulie::cpu::dequant_q4_ref(host.view(), 0, s.n, wide.data());
    if (t.maths == Maths::kWideBf16 || t.maths == Maths::kVendorBf16) {
        round(wide);
    }
    const double tu = static_cast<double>(bound_terms(host.view(), t.maths)) * 0x1p-24;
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

// A row must not depend on the rows it is computed with, or another user's prompt could change the
// last bits of an answer. Three rows are computed alone, then as the first, a middle and the last
// row of batches of other rows, and must come back bit for bit. There is no tolerance on purpose: a
// difference is a finding about the kernel or the GPU, not noise.
void check_rows_alone(ulie::ops::Device& dev, ulie::ops::Stream& stream, const RunGemm& run,
                      const Q4Shape& s, const std::vector<size_t>& batches, uint32_t seed) {
    constexpr size_t kProbes = 3;
    const Q4 host(s, seed);
    const DeviceQ4 w(dev, host);
    std::mt19937 rng(seed + 1);
    std::uniform_real_distribution<float> u(-1.0F, 1.0F);
    const auto random = [&](size_t count) {
        std::vector<float> v(count);
        std::ranges::generate(v, [&] { return u(rng); });
        return v;
    };
    const std::vector<float> a = random(kProbes * s.k);
    const std::vector<float> c = random(kProbes * s.n);
    size_t turn = 0;
    for (const float beta : {0.0F, 1.0F}) {
        const auto run_rows = [&](size_t m, std::span<const float> rows_a,
                                  std::span<const float> rows_c) {
            return product(dev, stream, run,
                           {.m = m, .lda = s.k, .w = w.view, .beta = beta, .ldc = s.n}, rows_a,
                           rows_c);
        };
        std::vector<std::vector<float>> alone;
        for (size_t p = 0; p < kProbes; ++p) {
            auto row =
                run_rows(1, std::span(a).subspan(p * s.k, s.k), std::span(c).subspan(p * s.n, s.n));
            ASSERT_TRUE(row.ok()) << row.status().to_string();
            // Two NaN are equal bit for bit, so a broken product could pass the comparison below.
            ASSERT_TRUE(std::ranges::all_of(*row, [](float x) { return std::isfinite(x); }));
            alone.push_back(std::move(*row));
        }
        for (const size_t m : batches) {
            SCOPED_TRACE(s.text() + " m " + std::to_string(m) + " beta " + std::to_string(beta));
            // New neighbours for every batch, and the three rows take turns at the three places. A
            // batch of one or two rows holds fewer of them.
            std::vector<float> batch_a = random(m * s.k);
            std::vector<float> batch_c = random(m * s.n);
            std::map<size_t, size_t> probe_at;  // row of the batch -> which of the three it is
            for (const size_t place : {size_t{0}, m / 2, m - 1}) {
                probe_at[place] = turn++ % kProbes;
            }
            for (const auto& [row, p] : probe_at) {
                std::ranges::copy(std::span(a).subspan(p * s.k, s.k),
                                  std::span(batch_a).subspan(row * s.k).begin());
                std::ranges::copy(std::span(c).subspan(p * s.n, s.n),
                                  std::span(batch_c).subspan(row * s.n).begin());
            }
            const auto got = run_rows(m, batch_a, batch_c);
            ASSERT_TRUE(got.ok()) << got.status().to_string();
            for (const auto& [row, p] : probe_at) {
                for (size_t j = 0; j < s.n; ++j) {
                    const float in_batch = (*got)[(row * s.n) + j];
                    ASSERT_EQ(std::bit_cast<uint32_t>(in_batch),
                              std::bit_cast<uint32_t>(alone[p][j]))
                        << "row " << row << " output " << j << ": " << in_batch << ", alone "
                        << alone[p][j];
                }
            }
        }
        turn += 1;  // other places for beta 1
    }
}

// Shapes for it: every group size, both scale types, and the row length of Qwen3-4B.
std::vector<Q4Shape> neighbour_shapes() {
    return {{.n = 17, .k = 129, .group = 32, .scale_type = DType::kF16},
            {.n = 64, .k = 1000, .group = 64, .scale_type = DType::kBF16},
            {.n = 65, .k = 2560, .group = 128, .scale_type = DType::kF16},
            {.n = 7, .k = 2560, .group = kWholeRow, .scale_type = DType::kBF16, .symmetric = true}};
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

// Widening to BF16 is the exact FP32 value of the CPU twin, rounded once like the host rounds.
TEST_F(GpuQ4Widen, RoundsToBf16LikeTheHost) {
    uint32_t seed = 4850;
    for (const size_t k : {1U, 127U, 128U, 129U, 2560U}) {
        for (const Q4Shape& s : variants(7, k)) {
            SCOPED_TRACE(s.text());
            const Q4 host(s, seed++);
            const DeviceQ4 w(*dev_, host);
            const size_t count = 3 * k;  // rows 2 to 4
            auto out = ulie_test::alloc_poisoned(*dev_, (count + 1) / 2);
            ASSERT_TRUE(out.ok());
            const ulie::Status st = ulie::gpu::dequant_q4_bf16(
                *dev_, w.view, 2, 3, reinterpret_cast<uint16_t*>(out->data()), *stream_);
            ASSERT_TRUE(st.ok()) << st.to_string();
            ASSERT_TRUE(stream_->synchronize().ok());
            const auto got = ulie_test::download_checked(*dev_, *out);
            ASSERT_TRUE(got.ok()) << got.status().message();
            std::vector<float> want(count);
            ulie::cpu::dequant_q4_ref(host.view(), 2, 3, want.data());
            for (size_t i = 0; i < count; ++i) {
                const auto pair = std::bit_cast<uint32_t>((*got)[i / 2]);
                ASSERT_EQ((pair >> (16 * (i % 2))) & 0xFFFFU, ulie::f32_to_bf16_bits(want[i]))
                    << "element " << i;
            }
        }
    }
}

// The scratch memory holds 5 of the 64 rows, so the product is made in 13 parts.
TEST_F(GpuQ4Widen, Bf16ProductInPartsStaysWithinTheBound) {
    uint32_t seed = 4860;
    const auto* api = ulie::gpu::blas_api();
    for (const bool vendor : {false, true}) {
        if (vendor && (api == nullptr || api->gemm_ex == nullptr || !dev_->caps().bf16)) {
            continue;
        }
        for (const Q4Shape& s : variants(64, 129)) {
            const size_t values = (5 * s.k) + 7;
            auto rows = ulie_test::alloc_poisoned(*dev_, values / 2);
            auto a16 = ulie_test::alloc_poisoned(*dev_, ((33 * s.k) + 1) / 2);
            ASSERT_TRUE(rows.ok() && a16.ok());
            const ulie::gpu::Q4WidenBf16Work work{.rows = reinterpret_cast<uint16_t*>(rows->data()),
                                                  .values = values,
                                                  .a16 = reinterpret_cast<uint16_t*>(a16->data()),
                                                  .vendor = vendor};
            check_gemm(
                *dev_, *stream_,
                [&](const GemmQ4Args& g) {
                    return ulie::gpu::gemm_q4_widen_bf16(*dev_, g, work, *stream_);
                },
                s,
                {.m = 33,
                 .beta = seed % 2 != 0 ? 1.0F : 0.0F,
                 .pad = 3,
                 .maths = vendor ? Maths::kVendorBf16 : Maths::kWideBf16},
                seed);
            seed += 3;
            for (const auto& buffer : {&*rows, &*a16}) {
                const auto used = ulie_test::download_checked(*dev_, *buffer);
                ASSERT_TRUE(used.ok()) << used.status().message();
            }
            if (HasFatalFailure()) {
                return;
            }
        }
    }
    const Q4 host({.n = 2, .k = 40, .group = 32}, 1);
    const DeviceQ4 w(*dev_, host);
    auto small = ulie_test::alloc_poisoned(*dev_, 80);
    ASSERT_TRUE(small.ok());
    const GemmQ4Args g{
        .m = 1, .a = small->data(), .lda = 40, .w = w.view, .c = small->data() + 40, .ldc = 2};
    EXPECT_EQ(
        ulie::gpu::gemm_q4_widen_bf16(
            *dev_, g, {.rows = reinterpret_cast<uint16_t*>(small->data()), .values = 39}, *stream_)
            .code(),
        ulie::ErrorCode::kInvalidArgument);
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

TEST_F(GpuQ4Direct, ARowDoesNotDependOnItsNeighbours) {
    uint32_t seed = 47000000;
    for (const Q4Shape& s : neighbour_shapes()) {
        check_rows_alone(*dev_, *stream_, direct_, s, {1, 2, 3, 4, 5, 7, 8, 9, 15, 16, 17, 31, 32},
                         seed);
        seed += 3;
        if (HasFatalFailure()) {
            return;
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
    g.w.group = 16;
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

// Rows around the 16 of a tile and the 64 of a block, outputs around the 16 of a warp and the 64 of
// a block, columns around the 32 that one step takes. Every shape runs once with whole numbers and
// once with real ones; the variants take turns.
TEST_F(GpuQ4TensorCore, IsExactOrWithinTheBoundOnSmallShapes) {
    uint32_t seed = 4800;
    size_t variant = 0;
    for (const size_t m :
         {1U, 15U, 16U, 17U, 31U, 32U, 33U, 47U, 48U, 49U, 63U, 64U, 65U, 96U, 97U, 128U, 129U}) {
        for (const size_t n : {1U, 7U, 15U, 16U, 17U, 64U, 65U}) {
            for (const size_t k : {1U, 15U, 16U, 17U, 31U, 32U, 33U, 127U, 128U, 129U, 160U}) {
                const std::vector<Q4Shape> all = variants(n, k);
                for (const Maths maths : {Maths::kWhole, Maths::kTensorCore}) {
                    // A padded A and C with beta 1, then packed ones with beta 0, and so on.
                    const bool odd = (variant / all.size()) % 2 != 0;
                    check_gemm(
                        *dev_, *stream_, tensor_core_, all[variant % all.size()],
                        {.m = m, .beta = odd ? 1.0F : 0.0F, .pad = odd ? 3U : 0U, .maths = maths},
                        seed);
                    ++variant;
                    seed += 3;
                    if (HasFatalFailure()) {
                        return;
                    }
                }
            }
        }
    }
}

// Every variant on shapes where the last tile, warp and step are not full.
TEST_F(GpuQ4TensorCore, IsExactOrWithinTheBoundForEveryVariant) {
    uint32_t seed = 480000;
    for (const Q4Shape& s : variants(65, 353)) {
        for (const Maths maths : {Maths::kWhole, Maths::kTensorCore}) {
            for (const float beta : {0.0F, 1.0F, 0.5F}) {
                check_gemm(*dev_, *stream_, tensor_core_, s,
                           {.m = 81, .beta = beta, .pad = 5, .maths = maths}, seed);
                seed += 3;
                if (HasFatalFailure()) {
                    return;
                }
            }
        }
    }
}

// The sizes of real models: Qwen3-4B (2560) and Qwen3-14B (5120, 17408).
TEST_F(GpuQ4TensorCore, IsExactOrWithinTheBoundOnModelShapes) {
    struct Large {
        size_t m;
        size_t n;
        size_t k;
    };

    uint32_t seed = 4800000;
    size_t variant = 0;
    for (const Large& l :
         {Large{.m = 33, .n = 1024, .k = 2560}, Large{.m = 64, .n = 1024, .k = 2560},
          Large{.m = 512, .n = 64, .k = 2560}, Large{.m = 129, .n = 64, .k = 5120},
          Large{.m = 512, .n = 7, .k = 5120}, Large{.m = 48, .n = 64, .k = 17408},
          Large{.m = 100, .n = 17, .k = 17408}, Large{.m = 512, .n = 1, .k = 17408}}) {
        for (const Maths maths : {Maths::kWhole, Maths::kTensorCore}) {
            const std::vector<Q4Shape> all = variants(l.n, l.k);
            check_gemm(*dev_, *stream_, tensor_core_, all[variant % all.size()],
                       {.m = l.m, .beta = variant % 2 == 0 ? 0.0F : 1.0F, .maths = maths}, seed);
            variant += 5;  // steps through all 16 variants
            seed += 3;
            if (HasFatalFailure()) {
                return;
            }
        }
    }
}

TEST_F(GpuQ4TensorCore, ARowDoesNotDependOnItsNeighbours) {
    uint32_t seed = 48000000;
    for (const Q4Shape& s : neighbour_shapes()) {
        check_rows_alone(*dev_, *stream_, tensor_core_, s,
                         {1, 2, 8, 9, 15, 16, 17, 31, 32, 33, 64, 65, 128, 512}, seed);
        seed += 3;
        if (HasFatalFailure()) {
            return;
        }
    }
}

// The rounding of the activations equals f32_to_bf16_bits of the host: times an identity matrix
// they come back as they were rounded, ties and values far from 1 included.
TEST_F(GpuQ4TensorCore, RoundsTheActivationsToBf16LikeTheHost) {
    constexpr size_t kSide = 33;
    constexpr size_t kRows = 512;
    Q4 host({.n = kSide, .k = kSide, .group = 64, .scale_type = DType::kF16, .symmetric = true}, 1);
    std::ranges::fill(host.codes, uint8_t{0x88});  // zero
    std::ranges::fill(host.scales, ulie::f32_to_f16_bits(1.0F));
    for (size_t i = 0; i < kSide; ++i) {
        host.codes[((i * host.stride) + i) / 2] = i % 2 == 0 ? uint8_t{0x89} : uint8_t{0x98};
    }
    std::mt19937 rng(48);
    const auto bits = [&] {
        return static_cast<uint32_t>(rng());
    };
    std::vector<float> a(kRows * kSide);
    for (size_t i = 0; i < a.size(); ++i) {
        // Any sign, 2^-60 to 2^60, any fraction; every fourth value is halfway between two BF16
        // values.
        const uint32_t fraction = i % 4 == 0 ? (bits() & 0x7F0000U) | 0x8000U : bits() & 0x7FFFFFU;
        const uint32_t exponent = 67U + (bits() % 121U);
        a[i] = std::bit_cast<float>((bits() & 0x80000000U) | (exponent << 23) | fraction);
    }
    const DeviceQ4 w(*dev_, host);
    const std::vector<float> none(a.size(), ulie_test::poison());
    const auto got = product(*dev_, *stream_, tensor_core_,
                             {.m = kRows, .lda = kSide, .w = w.view, .ldc = kSide}, a, none);
    ASSERT_TRUE(got.ok()) << got.status().to_string();
    for (size_t i = 0; i < a.size(); ++i) {
        ASSERT_EQ((*got)[i], ulie::bf16_bits_to_f32(ulie::f32_to_bf16_bits(a[i]))) << a[i];
    }
}

TEST_F(GpuQ4TensorCore, RefusesBadArguments) {
    const Q4 host({.n = 2, .k = 40, .group = 32}, 1);
    const DeviceQ4 w(*dev_, host);
    auto a = ulie_test::alloc_poisoned(*dev_, 40);
    auto c = ulie_test::alloc_poisoned(*dev_, 80);
    const size_t values = ulie::gpu::q4_tile_values(1, 40);
    EXPECT_EQ(values, 16U * 64U);
    auto scratch = ulie_test::alloc_poisoned(*dev_, (values / 2) + 1);
    ASSERT_TRUE(a.ok() && c.ok() && scratch.ok());
    const std::span<uint16_t> all(reinterpret_cast<uint16_t*>(scratch->data()), values + 2);
    const GemmQ4Args good{.m = 1, .a = a->data(), .lda = 40, .w = w.view, .c = c->data(), .ldc = 2};
    const auto code = [&](const GemmQ4Args& g, std::span<uint16_t> a16) {
        return ulie::gpu::gemm_q4_tensor_core(*dev_, g, a16, *stream_).code();
    };
    EXPECT_EQ(code(good, all.first(values)), ulie::ErrorCode::kOk);
    const auto expect_refused = [&](const GemmQ4Args& g, std::span<uint16_t> a16) {
        EXPECT_EQ(code(g, a16), ulie::ErrorCode::kInvalidArgument);
    };
    GemmQ4Args g = good;
    g.lda = 39;
    expect_refused(g, all);
    g = good;
    g.ldc = 1;
    expect_refused(g, all);
    g = good;
    g.a = nullptr;
    expect_refused(g, all);
    g = good;
    g.w.group = 16;
    expect_refused(g, all);
    g = good;
    g.w.stride = 72;  // whole words, but not whole steps of 32 codes
    expect_refused(g, all);
    g = good;
    g.w.codes += 1;
    expect_refused(g, all);
    // The scratch memory: missing, one value short, not aligned.
    expect_refused(good, {});
    expect_refused(good, all.first(values - 1));
    expect_refused(good, all.subspan(1));
    // Nothing to do is not an error.
    g = good;
    g.m = 0;
    EXPECT_EQ(code(g, {}), ulie::ErrorCode::kOk);
    g = good;
    g.w.n = 0;
    EXPECT_EQ(code(g, {}), ulie::ErrorCode::kOk);
    ASSERT_TRUE(stream_->synchronize().ok());
}

// Needs no GPU: a device without BF16 tensor cores is refused with the reason, before anything is
// launched. The registry never picks the kernel for it (Q4Pick.FallbackIsLoggedWithItsReason).
TEST(GpuQ4TensorCoreNeeds, OtherDevicesAreRefusedWithTheReason) {
    for (const ulie::ops::DeviceCaps& caps :
         {ulie_test::fake_cuda_caps(7, 5), ulie_test::fake_hip_caps("gfx1100", 32),
          ulie_test::fake_hip_caps("gfx942", 64)}) {
        SCOPED_TRACE(caps.arch);
        ulie_test::FakeDevice device("gpu:0", caps);
        ulie_test::FakeStream stream;
        const ulie::Status st = ulie::gpu::gemm_q4_tensor_core(device, {}, {}, stream);
        EXPECT_EQ(st.code(), ulie::ErrorCode::kUnsupported);
        EXPECT_NE(st.message().find("needs compute capability 8.0"), std::string::npos)
            << st.to_string();
    }
}

// Two kernels run on every device, so the chain has no gap on any architecture.
TEST_F(GpuQ4Direct, TheKernelsAreRegisteredForEveryDevice) {
    ulie::ops::OpsRegistry registry;
    ulie::gpu::register_gpu_ops(registry);
    const auto chain = registry.chain(ulie::ops::OpKind::kGemm, dev_->kind(), DType::kI4);
    ASSERT_EQ(chain.size(), 4U);
    EXPECT_EQ(chain[0].name, "q4_tensor_core");
    EXPECT_NE(ulie::ops::missing_caps(chain[0].needs, ulie::ops::DeviceCaps{}), "");
    EXPECT_EQ(chain[1].name, "q4_widen");
    EXPECT_EQ(chain[2].name, "q4_direct");
    for (const std::size_t i : {std::size_t{1}, std::size_t{2}}) {
        EXPECT_EQ(ulie::ops::missing_caps(chain[i].needs, ulie::ops::DeviceCaps{}), "");
    }
    EXPECT_EQ(chain[3].name, "q4_widen_bf16");
}

}  // namespace
