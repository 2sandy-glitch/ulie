// SPDX-License-Identifier: Apache-2.0
// testkit/cpu_checks.cpp: the CPU kernels against their scalar references.

#include "testkit/cpu_checks.h"

#include <cmath>
#include <cstddef>
#include <random>
#include <string>
#include <vector>

#include "ops/gemm_args.h"
#include "ops/op_kind.h"

namespace ulie::testkit {

namespace {

constexpr const char* kDevice = "cpu";

// |got - want| <= rtol * |want| + atol, per element.
std::vector<float> rel_bound(const std::vector<float>& want, double rtol, double atol) {
    std::vector<float> b(want.size());
    for (std::size_t i = 0; i < want.size(); ++i) {
        b[i] = static_cast<float>(rtol * std::fabs(static_cast<double>(want[i])) + atol);
    }
    return b;
}

std::string name_of(const cpu::CpuKernels& k, ops::OpKind op) {
    return "kernel." + std::string(ops::op_kind_name(op)) + "." + std::string(k.variant(op));
}

std::string sizes_text(const std::vector<std::size_t>& sizes) {
    std::string s = "n in {";
    for (std::size_t i = 0; i < sizes.size(); ++i) {
        s += (i > 0 ? ", " : "") + std::to_string(sizes[i]);
    }
    return s + "}";
}

}  // namespace

std::vector<Check> cpu_kernel_checks(const cpu::CpuKernels& k, bool full) {
    std::vector<Check> checks;
    std::mt19937 rng(20261211);
    const std::vector<std::size_t> sizes =
        full ? std::vector<std::size_t>{1, 7, 8, 15, 16, 33, 255, 1031, 4099}
             : std::vector<std::size_t>{1, 7, 16, 33, 1031};
    const std::string sizes_s = sizes_text(sizes);

    for (const ops::OpKind op :
         {ops::OpKind::kEmbedding, ops::OpKind::kRope, ops::OpKind::kArgmax}) {
        checks.push_back({.name = name_of(k, op),
                          .device = kDevice,
                          .status = "skipped",
                          .detail = "the scalar reference is the only CPU kernel for this op",
                          .max_error = std::nullopt});
    }

    {  // add: exact (one IEEE add per element in both)
        std::vector<Comparison> cases;
        for (const std::size_t n : sizes) {
            const auto a = random_floats(rng, n, -4.0F, 4.0F);
            const auto b = random_floats(rng, n, -4.0F, 4.0F);
            std::vector<float> got(n);
            std::vector<float> want(n);
            k.add(a.data(), b.data(), got.data(), n);
            cpu::add_ref(a.data(), b.data(), want.data(), n);
            cases.push_back(compare_exact(got, want));
        }
        add_result(checks, name_of(k, ops::OpKind::kAdd), kDevice, cases, sizes_s);
    }
    {  // axpy: rtol 1e-6, atol 1e-6 |alpha x| (FMA rounds once, the reference twice)
        std::vector<Comparison> cases;
        for (const std::size_t n : sizes) {
            const float alpha = 0.75F;
            const auto x = random_floats(rng, n, -4.0F, 4.0F);
            auto got = random_floats(rng, n, -4.0F, 4.0F);
            auto want = got;
            k.axpy(alpha, x.data(), got.data(), n);
            cpu::axpy_ref(alpha, x.data(), want.data(), n);
            std::vector<float> bound(n);
            for (std::size_t i = 0; i < n; ++i) {
                bound[i] = static_cast<float>(1e-6 * std::fabs(static_cast<double>(want[i])) +
                                              1e-6 * std::fabs(static_cast<double>(alpha * x[i])));
            }
            cases.push_back(compare(got, want, bound));
        }
        add_result(checks, name_of(k, ops::OpKind::kAxpy), kDevice, cases, sizes_s);
    }
    {  // dot: |diff| <= 1e-5 sum |a b| + 1e-30 (float lanes against a double sum)
        std::vector<Comparison> cases;
        for (const std::size_t n : sizes) {
            const auto a = random_floats(rng, n, -2.0F, 2.0F);
            const auto b = random_floats(rng, n, -2.0F, 2.0F);
            double s = 0.0;
            for (std::size_t i = 0; i < n; ++i) {
                s += std::fabs(static_cast<double>(a[i]) * static_cast<double>(b[i]));
            }
            cases.push_back(compare({k.dot(a.data(), b.data(), n)},
                                    {cpu::dot_ref(a.data(), b.data(), n)},
                                    {static_cast<float>(1e-5 * s + 1e-30)}));
        }
        add_result(checks, name_of(k, ops::OpKind::kDot), kDevice, cases, sizes_s);
    }
    {  // rms_norm: rtol 1e-5, atol 1e-6 (float lane sums against a double sum)
        std::vector<Comparison> cases;
        for (const std::size_t n : sizes) {
            const std::size_t rows = 3;
            const auto x = random_floats(rng, rows * n, -8.0F, 8.0F);
            const auto w = random_floats(rng, n, 0.5F, 1.5F);
            std::vector<float> got(rows * n);
            std::vector<float> want(rows * n);
            k.rms_norm(x.data(), w.data(), got.data(), rows, n, 1e-6F);
            cpu::rms_norm_ref(x.data(), w.data(), want.data(), rows, n, 1e-6F);
            cases.push_back(compare(got, want, rel_bound(want, 1e-5, 1e-6)));
        }
        add_result(checks, name_of(k, ops::OpKind::kRmsNorm), kDevice, cases, "3 rows, " + sizes_s);
    }
    {  // silu_mul: rtol 1e-5, atol 1e-6 (polynomial exp, about 2e-7 relative)
        std::vector<Comparison> cases;
        for (const std::size_t n : sizes) {
            const auto gate = random_floats(rng, n, -20.0F, 20.0F);
            const auto up = random_floats(rng, n, -4.0F, 4.0F);
            std::vector<float> got(n);
            std::vector<float> want(n);
            k.silu_mul(gate.data(), up.data(), got.data(), n);
            cpu::silu_mul_ref(gate.data(), up.data(), want.data(), n);
            cases.push_back(compare(got, want, rel_bound(want, 1e-5, 1e-6)));
        }
        add_result(checks, name_of(k, ops::OpKind::kSiluMul), kDevice, cases, sizes_s);
    }
    {  // softmax: rtol 1e-5, atol 1e-7 (polynomial exp; values in [0, 1]); a causal tail too
        std::vector<Comparison> cases;
        for (const std::size_t n : sizes) {
            auto got = random_floats(rng, n, -30.0F, 30.0F);
            auto want = got;
            const std::size_t valid = n > 2 ? n - 2 : n;
            k.softmax(got.data(), n, valid, nullptr);
            cpu::softmax_ref(want.data(), n, valid, nullptr);
            cases.push_back(compare(got, want, rel_bound(want, 1e-5, 1e-7)));
        }
        add_result(checks, name_of(k, ops::OpKind::kSoftmax), kDevice, cases,
                   sizes_s + ", the last 2 positions hidden");
    }
    {  // gemm: the doubled length-k bound

        struct Shape {
            std::size_t m, n, k;
        };

        const std::vector<Shape> shapes =
            full ? std::vector<Shape>{{1, 64, 64},
                                      {3, 17, 100},
                                      {17, 33, 65},
                                      {64, 64, 256},
                                      {128, 96, 512}}
                 : std::vector<Shape>{{1, 64, 64}, {17, 33, 65}, {64, 64, 256}};
        std::vector<Comparison> cases;
        std::string text;
        for (const Shape& s : shapes) {
            const auto a = random_floats(rng, s.m * s.k, -1.0F, 1.0F);
            const auto b = random_floats(rng, s.k * s.n, -1.0F, 1.0F);
            std::vector<float> got(s.m * s.n);
            std::vector<float> want(s.m * s.n);
            ops::GemmArgs g{.m = s.m,
                            .n = s.n,
                            .k = s.k,
                            .a = a.data(),
                            .lda = s.k,
                            .b = b.data(),
                            .ldb = s.n,
                            .c = got.data(),
                            .ldc = s.n};
            k.gemm(g);
            g.c = want.data();
            cpu::gemm_ref(g);
            cases.push_back(compare(got, want, gemm_bound(a, b, s.m, s.n, s.k)));
            text += (text.empty() ? "" : ", ") + std::to_string(s.m) + "x" + std::to_string(s.n) +
                    "x" + std::to_string(s.k);
        }
        add_result(checks, name_of(k, ops::OpKind::kGemm), kDevice, cases, "m x n x k: " + text);
    }
    return checks;
}

}  // namespace ulie::testkit
