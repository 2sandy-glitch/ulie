// SPDX-License-Identifier: Apache-2.0
// gpu_kernels_test.cpp: the T22 kernels (embedding, RMSNorm, add, SiLU-mul, RoPE) against their
// CPU twins over shape grids, with poison-filled buffers and guard zones (twin_harness.h).
// Exact ops must match bit for bit; the others within a stated bound. Skips without a GPU.

#include <cfloat>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <random>
#include <span>
#include <string>
#include <utility>
#include <vector>

#include <gtest/gtest.h>

#include "backends/cpu/cpu_kernels.h"
#include "gpu_device.h"
#include "gpu_ops.h"
#include "ops/device.h"
#include "twin_harness.h"

namespace {

using ulie::ops::Device;
using ulie::ops::Stream;
using ulie_test::PoisonedArray;

constexpr float kUlp = FLT_EPSILON;  // 2^-23: one unit in the last place at 1.0

struct Gpu {
    std::unique_ptr<Device> dev;
    std::unique_ptr<Stream> stream;
};

Gpu open_gpu() {
    Gpu g;
    auto r = ulie::gpu::device_probe().probe();
    if (!r.ok() || r->devices.empty()) {
        return g;
    }
    g.dev = std::move(r->devices.front());
    auto s = g.dev->create_stream();
    if (s.ok()) {
        g.stream = std::move(*s);
    }
    return g;
}

#define ULIE_NEED_GPU(g)           \
    Gpu g = open_gpu();            \
    if (!(g).dev || !(g).stream) { \
        GTEST_SKIP() << "no GPU";  \
    }

std::vector<float> random_floats(size_t n, float lo, float hi, std::mt19937& rng) {
    std::uniform_real_distribution<float> u(lo, hi);
    std::vector<float> v(n);
    for (float& x : v) {
        x = u(rng);
    }
    return v;
}

// Device copy of `host` in a poisoned array.
PoisonedArray to_device(Device& dev, std::span<const float> host) {
    auto a = ulie_test::alloc_poisoned(dev, host.size());
    EXPECT_TRUE(a.ok());
    EXPECT_TRUE(ulie_test::upload(dev, *a, host).ok());
    return std::move(*a);
}

// Device copy of int32 values (ids, positions): no poison needed for inputs read whole.
ulie::ops::Buffer ints_to_device(Device& dev, const std::vector<int32_t>& v) {
    auto b = dev.alloc(v.size() * sizeof(int32_t));
    EXPECT_TRUE(b.ok());
    EXPECT_TRUE(dev.copy_to_device(*b, 0, v.data(), v.size() * sizeof(int32_t), nullptr).ok());
    return std::move(*b);
}

// The output, checked for writes outside it, then compared with `want` within `bound`.
std::string check(Gpu& g, const PoisonedArray& out, const std::vector<float>& want,
                  const std::vector<float>& bound) {
    if (const ulie::Status s = g.stream->synchronize(); !s.ok()) {
        return "sync: " + std::string(s.message());
    }
    auto got = ulie_test::download_checked(*g.dev, out);
    if (!got.ok()) {
        return std::string(got.status().message());
    }
    return ulie_test::first_mismatch(*got, want, bound, [](size_t) { return false; });
}

std::vector<float> exact(size_t n) {
    return std::vector<float>(n, 0.0F);
}

TEST(GpuKernels, AddIsBitExact) {
    ULIE_NEED_GPU(g);
    std::mt19937 rng(1);
    for (const size_t n :
         {size_t{1}, size_t{31}, size_t{256}, size_t{1000}, size_t{65537}, size_t{1} << 21}) {
        const auto a = random_floats(n, -100.0F, 100.0F, rng);
        const auto b = random_floats(n, -100.0F, 100.0F, rng);
        std::vector<float> want(n);
        ulie::cpu::add_ref(a.data(), b.data(), want.data(), n);
        const PoisonedArray da = to_device(*g.dev, a);
        const PoisonedArray db = to_device(*g.dev, b);
        auto out = ulie_test::alloc_poisoned(*g.dev, n);
        ASSERT_TRUE(out.ok());
        ASSERT_TRUE(ulie::gpu::add(*g.dev, da.data(), db.data(), out->data(), n, *g.stream).ok());
        EXPECT_EQ(check(g, *out, want, exact(n)), "") << "n=" << n;
    }
}

TEST(GpuKernels, SiluMulWithinFourUlp) {
    ULIE_NEED_GPU(g);
    std::mt19937 rng(2);
    for (const size_t n : {size_t{1}, size_t{33}, size_t{4096}, size_t{100003}}) {
        auto gate = random_floats(n, -12.0F, 12.0F, rng);
        const auto up = random_floats(n, -4.0F, 4.0F, rng);
        // Extreme gates: exp under- and overflow, tiny values, zero.
        const float extremes[] = {-100.0F, -88.7F, -20.0F, -1e-8F, 0.0F,
                                  1e-8F,   20.0F,  88.7F,  100.0F};
        for (size_t i = 0; i < std::size(extremes) && i < n; ++i) {
            gate[i] = extremes[i];
        }
        std::vector<float> want(n);
        ulie::cpu::silu_mul_ref(gate.data(), up.data(), want.data(), n);
        std::vector<float> bound(n);
        for (size_t i = 0; i < n; ++i) {
            bound[i] = 4.0F * kUlp * std::fabs(want[i]) + FLT_MIN;
        }
        const PoisonedArray dg = to_device(*g.dev, gate);
        const PoisonedArray du = to_device(*g.dev, up);
        auto out = ulie_test::alloc_poisoned(*g.dev, n);
        ASSERT_TRUE(out.ok());
        ASSERT_TRUE(
            ulie::gpu::silu_mul(*g.dev, dg.data(), du.data(), out->data(), n, *g.stream).ok());
        EXPECT_EQ(check(g, *out, want, bound), "") << "n=" << n;
    }
}

TEST(GpuKernels, RmsNormWithinTheSumBound) {
    ULIE_NEED_GPU(g);
    std::mt19937 rng(3);
    for (const size_t rows : {size_t{1}, size_t{3}, size_t{7}}) {
        for (const size_t n : {size_t{1}, size_t{64}, size_t{896}, size_t{1024}, size_t{4097}}) {
            const auto x = random_floats(rows * n, -3.0F, 3.0F, rng);
            const auto w = random_floats(n, 0.5F, 1.5F, rng);
            const float eps = 1e-6F;
            std::vector<float> want(rows * n);
            ulie::cpu::rms_norm_ref(x.data(), w.data(), want.data(), rows, n, eps);
            // An FP32 sum of n squares is within n * u of the double sum; the scale takes the
            // square root of that, plus a few roundings for the divide, sqrt and two multiplies.
            std::vector<float> bound(rows * n);
            for (size_t i = 0; i < bound.size(); ++i) {
                bound[i] =
                    (static_cast<float>(n) * kUlp + 8.0F * kUlp) * std::fabs(want[i]) + FLT_MIN;
            }
            const PoisonedArray dx = to_device(*g.dev, x);
            const PoisonedArray dw = to_device(*g.dev, w);
            auto out = ulie_test::alloc_poisoned(*g.dev, rows * n);
            ASSERT_TRUE(out.ok());
            ASSERT_TRUE(ulie::gpu::rms_norm(*g.dev, dx.data(), dw.data(), out->data(), rows, n, eps,
                                            *g.stream)
                            .ok());
            EXPECT_EQ(check(g, *out, want, bound), "") << "rows=" << rows << " n=" << n;
        }
    }
}

TEST(GpuKernels, RopeMatchesTheCpuTwinBitForBit) {
    ULIE_NEED_GPU(g);
    std::mt19937 rng(4);
    std::uniform_int_distribution<int32_t> pos_dist(0, 32767);
    for (const size_t head_dim : {size_t{2}, size_t{64}, size_t{128}}) {
        std::vector<float> inv_freq(head_dim / 2);
        ASSERT_TRUE(ulie::cpu::rope_inv_freq(head_dim, 1e6, nullptr, inv_freq.data()).ok());
        for (const size_t n_tokens : {size_t{1}, size_t{5}, size_t{33}}) {
            for (const size_t n_heads : {size_t{1}, size_t{2}, size_t{16}}) {
                const size_t n = n_tokens * n_heads * head_dim;
                const auto x = random_floats(n, -2.0F, 2.0F, rng);
                std::vector<int32_t> positions(n_tokens);
                for (int32_t& p : positions) {
                    p = pos_dist(rng);
                }
                std::vector<float> want = x;
                ulie::cpu::rope_ref(want.data(), n_tokens, n_heads, head_dim, positions.data(),
                                    inv_freq.data());
                const PoisonedArray dx = to_device(*g.dev, x);
                const PoisonedArray df = to_device(*g.dev, inv_freq);
                const ulie::ops::Buffer dp = ints_to_device(*g.dev, positions);
                ASSERT_TRUE(ulie::gpu::rope(*g.dev, dx.data(), n_tokens, n_heads, head_dim,
                                            static_cast<const int32_t*>(dp.data()), df.data(),
                                            *g.stream)
                                .ok());
                // Same float angle, same double cos/sin rounded once, products and sums rounded
                // one by one (no fused multiply-add on either side): equal bits.
                EXPECT_EQ(check(g, dx, want, exact(n)), "")
                    << "tokens=" << n_tokens << " heads=" << n_heads << " dim=" << head_dim;
            }
        }
    }
}

TEST(GpuKernels, EmbeddingIsBitExactAndFlagsBadIds) {
    ULIE_NEED_GPU(g);
    std::mt19937 rng(5);
    const size_t vocab = 1000;
    for (const size_t dim : {size_t{1}, size_t{64}, size_t{1024}, size_t{1025}}) {
        const auto table = random_floats(vocab * dim, -1.0F, 1.0F, rng);
        const PoisonedArray dt = to_device(*g.dev, table);
        for (const size_t n_ids : {size_t{1}, size_t{17}, size_t{300}}) {
            std::uniform_int_distribution<int32_t> id_dist(0, static_cast<int32_t>(vocab) - 1);
            std::vector<int32_t> ids(n_ids);
            for (int32_t& id : ids) {
                id = id_dist(rng);
            }
            // Not empty (n_ids >= 1); the check also tells GCC 13, which otherwise reports a
            // false -Wnull-dereference on back() here.
            ASSERT_FALSE(ids.empty());
            ids.back() = static_cast<int32_t>(vocab) - 1;  // the last row
            std::vector<float> want(n_ids * dim);
            ASSERT_TRUE(
                ulie::cpu::embedding_ref(table.data(), vocab, dim, ids.data(), n_ids, want.data())
                    .ok());
            const ulie::ops::Buffer di = ints_to_device(*g.dev, ids);
            auto out = ulie_test::alloc_poisoned(*g.dev, n_ids * dim);
            ASSERT_TRUE(out.ok());
            ASSERT_TRUE(ulie::gpu::embedding(*g.dev, dt.data(), vocab, dim,
                                             static_cast<const int32_t*>(di.data()), n_ids,
                                             out->data(), nullptr, *g.stream)
                            .ok());
            EXPECT_EQ(check(g, *out, want, exact(n_ids * dim)), "")
                << "dim=" << dim << " ids=" << n_ids;
        }
    }

    // Ids -1 and vocab are outside the table: zero rows, and the counter says 2.
    const size_t dim = 8;
    const auto table = random_floats(vocab * dim, -1.0F, 1.0F, rng);
    const PoisonedArray dt = to_device(*g.dev, table);
    const std::vector<int32_t> ids = {3, -1, static_cast<int32_t>(vocab), 7};
    const ulie::ops::Buffer di = ints_to_device(*g.dev, ids);
    auto counter = g.dev->alloc(sizeof(unsigned));
    ASSERT_TRUE(counter.ok());
    const unsigned zero = 0;
    ASSERT_TRUE(g.dev->copy_to_device(*counter, 0, &zero, sizeof(zero), nullptr).ok());
    auto out = ulie_test::alloc_poisoned(*g.dev, ids.size() * dim);
    ASSERT_TRUE(out.ok());
    ASSERT_TRUE(ulie::gpu::embedding(
                    *g.dev, dt.data(), vocab, dim, static_cast<const int32_t*>(di.data()),
                    ids.size(), out->data(), static_cast<unsigned*>(counter->data()), *g.stream)
                    .ok());
    std::vector<float> want(ids.size() * dim, 0.0F);
    std::copy_n(table.begin() + 3 * dim, dim, want.begin());
    std::copy_n(table.begin() + 7 * dim, dim, want.begin() + 3 * dim);
    EXPECT_EQ(check(g, *out, want, exact(want.size())), "");
    unsigned bad = 0;
    ASSERT_TRUE(g.dev->copy_to_host(&bad, *counter, 0, sizeof(bad), nullptr).ok());
    EXPECT_EQ(bad, 2U);
}

}  // namespace
