// SPDX-License-Identifier: Apache-2.0
// gpu_gemm_w16_test.cpp: the 16-bit-weight ops (#59, ST8) against CPU twins. The GEMM with BF16
// or FP16 weights (generic kernel and vendor GemmEx) is checked against gemm_ref on the widened
// weights over a grid of shapes, padded leading dimensions and beta 0 / 1, with poison-filled
// buffers (twin_harness.h). The vendor path rounds A to 16 bits first, so its twin does the same.
// Products of two 16-bit values are exact in FP32, so the FP32 summation bound applies to both.
// The 16-bit embedding must widen every value exactly. GPU tests skip without a GPU.

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <iostream>
#include <memory>
#include <random>
#include <string>
#include <utility>
#include <vector>

#include <gtest/gtest.h>

#include "backends/cpu/cpu_kernels.h"
#include "gpu_device.h"
#include "gpu_ops.h"
#include "ops/device.h"
#include "ops/gemm_args.h"
#include "twin_harness.h"
#include "ulie/dtype.h"

namespace {

using ulie::DType;
using ulie::gpu::GemmW16Args;
using Impl =
    std::function<ulie::Status(ulie::ops::Device&, const GemmW16Args&, ulie::ops::Stream&)>;

std::unique_ptr<ulie::ops::Device> first_gpu() {
    auto r = ulie::gpu::device_probe().probe();
    if (!r.ok() || r->devices.empty()) {
        return nullptr;
    }
    return std::move(r->devices.front());
}

uint16_t to16(float v, DType t) {
    return t == DType::kBF16 ? ulie::f32_to_bf16_bits(v) : ulie::f32_to_f16_bits(v);
}

float from16(uint16_t b, DType t) {
    return t == DType::kBF16 ? ulie::bf16_bits_to_f32(b) : ulie::f16_bits_to_f32(b);
}

// A device array of uint16_t, uploaded from `host`.
struct Dev16 {
    ulie::ops::Buffer buf;

    uint16_t* data() const { return static_cast<uint16_t*>(buf.data()); }
};

ulie::Result<Dev16> upload16(ulie::ops::Device& dev, const std::vector<uint16_t>& host) {
    ULIE_ASSIGN_OR_RETURN(ulie::ops::Buffer b, dev.alloc(std::max<size_t>(host.size(), 1) * 2));
    ULIE_RETURN_IF_ERROR(dev.copy_to_device(b, 0, host.data(), host.size() * 2, nullptr));
    return Dev16{std::move(b)};
}

struct Case {
    size_t m, n, k;
    float beta;
};

// "" when the case passes, else what went wrong.
std::string run_case(ulie::ops::Device& dev, ulie::ops::Stream& stream, const Impl& impl,
                     bool rounds_a, DType wt, const Case& t, std::mt19937& rng) {
    const size_t lda = t.k + 3;  // padding holds poison: reading it leaks NaN
    const size_t ldw = t.k + 5;
    const size_t ldc = t.n + 2;  // padding of C must stay poison
    std::uniform_real_distribution<float> u(-1.0F, 1.0F);
    std::vector<float> a(t.m * lda, ulie_test::poison());
    for (size_t r = 0; r < t.m; ++r) {
        for (size_t c = 0; c < t.k; ++c) {
            a[r * lda + c] = u(rng);
        }
    }
    std::vector<uint16_t> w16(t.n * ldw, 0x7FC1U);  // NaN bits in the padding
    std::vector<float> w(t.n * ldw, ulie_test::poison());
    for (size_t r = 0; r < t.n; ++r) {
        for (size_t c = 0; c < t.k; ++c) {
            w16[r * ldw + c] = to16(u(rng), wt);
            w[r * ldw + c] = from16(w16[r * ldw + c], wt);
        }
    }
    std::vector<float> c0(t.m * ldc, ulie_test::poison());
    if (t.beta != 0.0F) {
        for (size_t r = 0; r < t.m; ++r) {
            for (size_t c = 0; c < t.n; ++c) {
                c0[r * ldc + c] = u(rng);
            }
        }
    }
    auto da = ulie_test::alloc_poisoned(dev, a.size());
    auto dc = ulie_test::alloc_poisoned(dev, c0.size());
    auto dw = upload16(dev, w16);
    auto scratch = upload16(dev, std::vector<uint16_t>(std::max<size_t>(t.m * t.k, 1), 0x7FC1U));
    if (!da.ok() || !dc.ok() || !dw.ok() || !scratch.ok()) {
        return "alloc failed";
    }
    if (!ulie_test::upload(dev, *da, a).ok() || !ulie_test::upload(dev, *dc, c0).ok()) {
        return "upload failed";
    }
    const GemmW16Args g{.m = t.m,
                        .n = t.n,
                        .k = t.k,
                        .a = da->data(),
                        .lda = lda,
                        .w = dw->data(),
                        .ldw = ldw,
                        .w_dtype = wt,
                        .beta = t.beta,
                        .c = dc->data(),
                        .ldc = ldc,
                        .a16 = scratch->data()};
    if (const ulie::Status s = impl(dev, g, stream); !s.ok()) {
        return "gemm: " + std::string(s.message());
    }
    if (const ulie::Status s = stream.synchronize(); !s.ok()) {
        return "sync: " + std::string(s.message());
    }
    auto got = ulie_test::download_checked(dev, *dc);
    if (!got.ok()) {
        return std::string(got.status().message());
    }

    // CPU twin: gemm_ref on the widened weights (and on A rounded to 16 bits for the vendor
    // path), with the FP32 bound 2 (k + 2) u (sum |a||w| + |beta||c0|), u = 2^-24.
    std::vector<float> a_twin = a;
    if (rounds_a) {
        for (size_t r = 0; r < t.m; ++r) {
            for (size_t c = 0; c < t.k; ++c) {
                a_twin[r * lda + c] = from16(to16(a[r * lda + c], wt), wt);
            }
        }
    }
    std::vector<float> want = c0;
    const ulie::ops::GemmArgs ref{.trans_b = true,
                                  .m = t.m,
                                  .n = t.n,
                                  .k = t.k,
                                  .a = a_twin.data(),
                                  .lda = lda,
                                  .b = w.data(),
                                  .ldb = ldw,
                                  .beta = t.beta,
                                  .c = want.data(),
                                  .ldc = ldc};
    ulie::cpu::gemm_ref(ref);
    const double unit = std::ldexp(1.0, -24);
    std::vector<float> bound(want.size(), 0.0F);
    for (size_t i = 0; i < t.m; ++i) {
        for (size_t j = 0; j < t.n; ++j) {
            double s = 0.0;
            for (size_t l = 0; l < t.k; ++l) {
                s += std::fabs(static_cast<double>(a_twin[i * lda + l]) *
                               static_cast<double>(w[j * ldw + l]));
            }
            const double c_abs =
                t.beta == 0.0F ? 0.0 : std::fabs(static_cast<double>(c0[i * ldc + j]));
            bound[i * ldc + j] =
                static_cast<float>(2.0 * static_cast<double>(t.k + 2) * unit * (s + c_abs) + 1e-30);
        }
    }
    std::string bad =
        ulie_test::first_mismatch(*got, want, bound, [&](size_t i) { return i % ldc >= t.n; });
    if (bad.empty()) {
        for (size_t i = 0; i < got->size(); ++i) {
            if (i % ldc >= t.n && !ulie_test::is_poison((*got)[i])) {
                return "wrote into the padding of C at element " + std::to_string(i);
            }
        }
    }
    return bad;
}

void run_grid(const Impl& impl, bool rounds_a, DType wt, const char* name) {
    auto dev = first_gpu();
    if (!dev) {
        GTEST_SKIP() << "no GPU";
    }
    auto stream = dev->create_stream();
    ASSERT_TRUE(stream.ok());
    std::mt19937 rng(20261222);
    std::vector<Case> cases;
    const size_t sizes[] = {1, 3, 16, 17, 64, 100};
    for (const size_t m : sizes) {
        for (const size_t n : sizes) {
            for (const size_t k : sizes) {
                cases.push_back({m, n, k, 0.0F});
                cases.push_back({m, n, k, 1.0F});
            }
        }
    }
    cases.push_back({257, 129, 513, 0.0F});   // several tiles, ragged edges
    cases.push_back({1, 2048, 2048, 1.0F});   // a decode row of a 2048-wide layer, with bias
    cases.push_back({384, 512, 1000, 1.0F});  // long k
    int failures = 0;
    for (const Case& t : cases) {
        const std::string bad = run_case(*dev, **stream, impl, rounds_a, wt, t, rng);
        if (!bad.empty()) {
            ADD_FAILURE() << name << " m=" << t.m << " n=" << t.n << " k=" << t.k
                          << " beta=" << t.beta << ": " << bad;
            if (++failures == 5) {
                return;
            }
        }
    }
    std::cout << name << ": " << cases.size() << " cases passed\n";
    EXPECT_TRUE(dev->last_error().ok());
}

bool vendor_available(ulie::ops::Device& dev) {
    auto stream = dev.create_stream();
    const GemmW16Args probe{.m = 0, .n = 0, .k = 0, .lda = 1, .ldw = 1, .ldc = 1};
    return stream.ok() &&
           ulie::gpu::gemm_w16_vendor(dev, probe, **stream).code() != ulie::ErrorCode::kUnsupported;
}

TEST(GpuGemmW16, GenericBf16MatchesCpuTwin) {
    run_grid(ulie::gpu::gemm_w16_generic, false, DType::kBF16, "generic bf16");
}

TEST(GpuGemmW16, GenericF16MatchesCpuTwin) {
    run_grid(ulie::gpu::gemm_w16_generic, false, DType::kF16, "generic f16");
}

TEST(GpuGemmW16, VendorBf16MatchesCpuTwin) {
    auto dev = first_gpu();
    if (!dev || !vendor_available(*dev)) {
        GTEST_SKIP() << "no GPU or no vendor GemmEx";
    }
    run_grid(ulie::gpu::gemm_w16_vendor, true, DType::kBF16, "vendor bf16");
}

TEST(GpuGemmW16, VendorF16MatchesCpuTwin) {
    auto dev = first_gpu();
    if (!dev || !vendor_available(*dev)) {
        GTEST_SKIP() << "no GPU or no vendor GemmEx";
    }
    run_grid(ulie::gpu::gemm_w16_vendor, true, DType::kF16, "vendor f16");
}

TEST(GpuGemmW16, BadArgumentsAreRejected) {
    auto dev = first_gpu();
    if (!dev) {
        GTEST_SKIP() << "no GPU";
    }
    auto stream = dev->create_stream();
    ASSERT_TRUE(stream.ok());
    GemmW16Args g{.m = 4, .n = 4, .k = 4, .lda = 4, .ldw = 4, .w_dtype = DType::kF32, .ldc = 4};
    EXPECT_EQ(ulie::gpu::gemm_w16_generic(*dev, g, **stream).code(),
              ulie::ErrorCode::kInvalidArgument);  // weights must be 16-bit
    g.w_dtype = DType::kBF16;
    g.ldw = 3;  // < k
    EXPECT_EQ(ulie::gpu::gemm_w16_generic(*dev, g, **stream).code(),
              ulie::ErrorCode::kInvalidArgument);
    if (vendor_available(*dev)) {
        g.ldw = 4;
        g.a16 = nullptr;  // the vendor path needs its scratch
        EXPECT_EQ(ulie::gpu::gemm_w16_vendor(*dev, g, **stream).code(),
                  ulie::ErrorCode::kInvalidArgument);
    }
}

// The 16-bit embedding widens exactly, gives zero rows for bad ids and counts them.
TEST(GpuEmbeddingW16, WidensExactlyAndCountsBadIds) {
    auto dev = first_gpu();
    if (!dev) {
        GTEST_SKIP() << "no GPU";
    }
    auto stream = dev->create_stream();
    ASSERT_TRUE(stream.ok());
    const size_t vocab = 37;
    const size_t dim = 300;  // more than one block of threads per row
    std::mt19937 rng(7);
    std::uniform_real_distribution<float> u(-4.0F, 4.0F);
    for (const DType wt : {DType::kBF16, DType::kF16}) {
        std::vector<uint16_t> table(vocab * dim);
        for (uint16_t& v : table) {
            v = to16(u(rng), wt);
        }
        table[5] = to16(INFINITY, wt);  // special values widen too
        table[6] = to16(-0.0F, wt);
        table[7] = 0x0001U;  // the smallest subnormal of either format
        const std::vector<int32_t> ids = {0, 36, -1, 12, 37, 0};
        auto dt = upload16(*dev, table);
        ASSERT_TRUE(dt.ok());
        auto dids = dev->alloc(ids.size() * sizeof(int32_t));
        ASSERT_TRUE(dids.ok());
        ASSERT_TRUE(dev->copy_to_device(*dids, 0, ids.data(), ids.size() * 4, nullptr).ok());
        auto dbad = dev->alloc(sizeof(unsigned));
        ASSERT_TRUE(dbad.ok());
        const unsigned zero = 0;
        ASSERT_TRUE(dev->copy_to_device(*dbad, 0, &zero, sizeof(zero), nullptr).ok());
        auto dout = ulie_test::alloc_poisoned(*dev, ids.size() * dim);
        ASSERT_TRUE(dout.ok());
        ASSERT_TRUE(ulie::gpu::embedding_w16(
                        *dev, dt->data(), wt, vocab, dim, static_cast<const int32_t*>(dids->data()),
                        ids.size(), dout->data(), static_cast<unsigned*>(dbad->data()), **stream)
                        .ok());
        ASSERT_TRUE((*stream)->synchronize().ok());
        auto got = ulie_test::download_checked(*dev, *dout);
        ASSERT_TRUE(got.ok());
        unsigned bad = 0;
        ASSERT_TRUE(dev->copy_to_host(&bad, *dbad, 0, sizeof(bad), nullptr).ok());
        EXPECT_EQ(bad, 2U) << ulie::dtype_name(wt);
        for (size_t t = 0; t < ids.size(); ++t) {
            const bool ok = ids[t] >= 0 && static_cast<size_t>(ids[t]) < vocab;
            for (size_t i = 0; i < dim; ++i) {
                const float want =
                    ok ? from16(table[static_cast<size_t>(ids[t]) * dim + i], wt) : 0.0F;
                const float g = (*got)[t * dim + i];
                ASSERT_TRUE(g == want || (std::isnan(g) && std::isnan(want)))
                    << ulie::dtype_name(wt) << " token " << t << " element " << i << ": " << g
                    << " vs " << want;
            }
        }
    }
    EXPECT_TRUE(dev->last_error().ok());
}

}  // namespace
