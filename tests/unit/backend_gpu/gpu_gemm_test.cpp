// SPDX-License-Identifier: Apache-2.0
// gpu_gemm_test.cpp: the GPU GEMM implementations (vendor BLAS and generic kernel) against the CPU
// twin gemm_ref over a grid of shapes, transposes, padded leading dimensions and alpha/beta, with
// poison-filled buffers (twin_harness.h). Also checks that the harness itself catches the faults
// it exists for. GPU tests skip on machines without a GPU.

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
#include "blas/blas_loader.h"
#include "gpu_device.h"
#include "gpu_ops.h"
#include "ops/device.h"
#include "ops/gemm_args.h"
#include "twin_harness.h"

namespace {

using ulie::ops::GemmArgs;
using GemmImpl =
    std::function<ulie::Status(ulie::ops::Device&, const GemmArgs&, ulie::ops::Stream&)>;

std::unique_ptr<ulie::ops::Device> first_gpu() {
    auto r = ulie::gpu::device_probe().probe();
    if (!r.ok() || r->devices.empty()) {
        return nullptr;
    }
    return std::move(r->devices.front());
}

struct Case {
    size_t m, n, k;
    bool trans_a, trans_b;
    float alpha, beta;
};

// Runs one case on the GPU and the CPU twin; "" when it passes, else what went wrong.
std::string run_case(ulie::ops::Device& dev, ulie::ops::Stream& stream, const GemmImpl& impl,
                     const Case& t, std::mt19937& rng) {
    const size_t rows_a = t.trans_a ? t.k : t.m;
    const size_t cols_a = t.trans_a ? t.m : t.k;
    const size_t rows_b = t.trans_b ? t.n : t.k;
    const size_t cols_b = t.trans_b ? t.k : t.n;
    const size_t lda = cols_a + 3;  // padding columns hold poison: reading them leaks NaN
    const size_t ldb = cols_b + 5;
    const size_t ldc = t.n + 2;  // padding columns of C must stay poison
    std::uniform_real_distribution<float> u(-1.0F, 1.0F);
    auto fill = [&](size_t rows, size_t cols, size_t ld) {
        std::vector<float> v(rows * ld, ulie_test::poison());
        for (size_t r = 0; r < rows; ++r) {
            for (size_t c = 0; c < cols; ++c) {
                v[r * ld + c] = u(rng);
            }
        }
        return v;
    };
    const std::vector<float> a = fill(rows_a, cols_a, lda);
    const std::vector<float> b = fill(rows_b, cols_b, ldb);
    // beta == 0: C starts as poison everywhere, and BLAS rules say it must not be read.
    const std::vector<float> c0 =
        t.beta == 0.0F ? std::vector<float>(t.m * ldc, ulie_test::poison()) : fill(t.m, t.n, ldc);

    auto da = ulie_test::alloc_poisoned(dev, a.size());
    auto db = ulie_test::alloc_poisoned(dev, b.size());
    auto dc = ulie_test::alloc_poisoned(dev, c0.size());
    if (!da.ok() || !db.ok() || !dc.ok()) {
        return "alloc failed";
    }
    if (!ulie_test::upload(dev, *da, a).ok() || !ulie_test::upload(dev, *db, b).ok() ||
        !ulie_test::upload(dev, *dc, c0).ok()) {
        return "upload failed";
    }
    GemmArgs g{.trans_a = t.trans_a,
               .trans_b = t.trans_b,
               .m = t.m,
               .n = t.n,
               .k = t.k,
               .alpha = t.alpha,
               .a = da->data(),
               .lda = lda,
               .b = db->data(),
               .ldb = ldb,
               .beta = t.beta,
               .c = dc->data(),
               .ldc = ldc};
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

    // CPU twin, and the standard error bound for a length-k dot product, doubled because both
    // sides round: |err| <= 2 (k + 2) u (|alpha| sum |a||b| + |beta| |c0|), u = 2^-24.
    std::vector<float> want = c0;
    g.a = a.data();
    g.b = b.data();
    g.c = want.data();
    ulie::cpu::gemm_ref(g);
    const double unit = std::ldexp(1.0, -24);
    std::vector<float> bound(want.size(), 0.0F);
    for (size_t i = 0; i < t.m; ++i) {
        for (size_t j = 0; j < t.n; ++j) {
            double s = 0.0;
            for (size_t l = 0; l < t.k; ++l) {
                const float av = t.trans_a ? a[l * lda + i] : a[i * lda + l];
                const float bv = t.trans_b ? b[j * ldb + l] : b[l * ldb + j];
                s += std::fabs(static_cast<double>(av) * static_cast<double>(bv));
            }
            const double c_abs =
                t.beta == 0.0F ? 0.0 : std::fabs(static_cast<double>(c0[i * ldc + j]));
            bound[i * ldc + j] =
                static_cast<float>(2.0 * static_cast<double>(t.k + 2) * unit *
                                       (std::fabs(static_cast<double>(t.alpha)) * s +
                                        std::fabs(static_cast<double>(t.beta)) * c_abs) +
                                   1e-30);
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

void run_grid(const GemmImpl& impl, const char* name) {
    auto dev = first_gpu();
    if (!dev) {
        GTEST_SKIP() << "no GPU";
    }
    auto stream = dev->create_stream();
    ASSERT_TRUE(stream.ok());
    std::mt19937 rng(20261209);
    std::vector<Case> cases;
    const size_t sizes[] = {1, 3, 16, 17, 64, 100};
    for (const size_t m : sizes) {
        for (const size_t n : sizes) {
            for (const size_t k : sizes) {
                for (int tr = 0; tr < 4; ++tr) {
                    const bool ta = (tr & 1) != 0;
                    const bool tb = (tr & 2) != 0;
                    cases.push_back({m, n, k, ta, tb, 1.0F, 0.0F});
                    cases.push_back({m, n, k, ta, tb, -0.75F, 0.5F});
                }
            }
        }
    }
    cases.push_back({257, 129, 513, false, false, 1.0F, 0.0F});  // several tiles, ragged edges
    cases.push_back({384, 512, 1000, true, false, 0.5F, 1.0F});  // long k
    int failures = 0;
    for (const Case& t : cases) {
        const std::string bad = run_case(*dev, **stream, impl, t, rng);
        if (!bad.empty()) {
            ADD_FAILURE() << name << " m=" << t.m << " n=" << t.n << " k=" << t.k
                          << " ta=" << t.trans_a << " tb=" << t.trans_b << " alpha=" << t.alpha
                          << " beta=" << t.beta << ": " << bad;
            if (++failures == 5) {
                return;
            }
        }
    }
    std::cout << name << ": " << cases.size() << " cases passed\n";
    EXPECT_TRUE(dev->last_error().ok());
}

TEST(GpuGemm, GenericKernelMatchesCpuTwin) {
    run_grid(ulie::gpu::gemm_generic, "generic");
}

TEST(GpuGemm, VendorBlasMatchesCpuTwin) {
    if (ulie::gpu::blas_api() == nullptr) {
        GTEST_SKIP() << ulie::gpu::blas_note();
    }
    run_grid(ulie::gpu::gemm_vendor, "vendor");
}

TEST(GpuGemm, BadArgumentsAreRejected) {
    auto dev = first_gpu();
    if (!dev) {
        GTEST_SKIP() << "no GPU";
    }
    auto stream = dev->create_stream();
    ASSERT_TRUE(stream.ok());
    GemmArgs g{.m = 4, .n = 4, .k = 4, .lda = 3, .ldb = 4, .ldc = 4};  // lda < k
    EXPECT_EQ(ulie::gpu::gemm_generic(*dev, g, **stream).code(), ulie::ErrorCode::kInvalidArgument);
}

// The harness itself: each fault it exists for is reported.
TEST(TwinHarness, ReportsUnwrittenWrongAndPaddingFaults) {
    const std::vector<float> want = {1.0F, 2.0F, 3.0F};
    const std::vector<float> bound = {0.01F, 0.01F, 0.01F};
    auto none = [](size_t) {
        return false;
    };
    EXPECT_EQ(ulie_test::first_mismatch(std::vector<float>{1.0F, 2.0F, 3.005F}, want, bound, none),
              "");
    EXPECT_NE(ulie_test::first_mismatch(std::vector<float>{1.0F, ulie_test::poison(), 3.0F}, want,
                                        bound, none)
                  .find("never written"),
              std::string::npos);
    EXPECT_NE(ulie_test::first_mismatch(std::vector<float>{1.0F, 2.5F, 3.0F}, want, bound, none)
                  .find("over bound"),
              std::string::npos);
    EXPECT_NE(ulie_test::first_mismatch(std::vector<float>{1.0F, 2.0F, NAN}, want, bound, none)
                  .find("NaN mismatch"),
              std::string::npos);
}

TEST(TwinHarness, CatchesAWriteOutsideTheArray) {
    auto dev = first_gpu();
    if (!dev) {
        GTEST_SKIP() << "no GPU";
    }
    auto arr = ulie_test::alloc_poisoned(*dev, 8, 4);
    ASSERT_TRUE(arr.ok());
    const float stray = 1.0F;
    // One float just past the body, where an off-by-one kernel would write.
    ASSERT_TRUE(
        dev->copy_to_device(arr->buffer, (4 + 8) * sizeof(float), &stray, sizeof(float), nullptr)
            .ok());
    auto got = ulie_test::download_checked(*dev, *arr);
    ASSERT_FALSE(got.ok());
    EXPECT_NE(std::string(got.status().message()).find("element 8"), std::string::npos);
}

}  // namespace
