// SPDX-License-Identifier: Apache-2.0
// attention_test.cpp: dense causal grouped-query attention against a naive per-head loop in double,
// with 4 query heads over 2 KV heads, prefill (n_q == n_kv) and decode with a cached past
// (n_q < n_kv), through the blocked GEMM, the BLAS GEMM and every SIMD softmax this CPU runs.
// Tolerance: rtol 1e-4, atol 1e-5 per output (two GEMMs and a softmax in float).

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <string>
#include <vector>

#include <gtest/gtest.h>

#include "backends/cpu/cpu_kernels.h"
#include "kernel_test_util.h"
#include "ops/simd_level.h"
#include "ulie/status.h"

namespace {

using ulie::cpu::AttentionShape;

std::vector<float> naive_attention(const AttentionShape& s, const std::vector<float>& q,
                                   const std::vector<float>& k, const std::vector<float>& v) {
    const size_t group = s.n_heads / s.n_kv_heads;
    std::vector<float> out(s.n_q * s.n_heads * s.head_dim);
    for (size_t h = 0; h < s.n_heads; ++h) {
        const size_t g = h / group;
        for (size_t i = 0; i < s.n_q; ++i) {
            const size_t visible = s.n_kv - s.n_q + i + 1;
            std::vector<double> w(visible);
            double max_score = -1e300;
            for (size_t j = 0; j < visible; ++j) {
                double dot = 0.0;
                for (size_t d = 0; d < s.head_dim; ++d) {
                    dot += static_cast<double>(q[((i * s.n_heads + h) * s.head_dim) + d]) *
                           static_cast<double>(k[((j * s.n_kv_heads + g) * s.head_dim) + d]);
                }
                w[j] = dot * static_cast<double>(s.scale);
                max_score = std::max(max_score, w[j]);
            }
            double sum = 0.0;
            for (double& x : w) {
                x = std::exp(x - max_score);
                sum += x;
            }
            for (size_t d = 0; d < s.head_dim; ++d) {
                double acc = 0.0;
                for (size_t j = 0; j < visible; ++j) {
                    acc += w[j] / sum *
                           static_cast<double>(v[((j * s.n_kv_heads + g) * s.head_dim) + d]);
                }
                out[((i * s.n_heads + h) * s.head_dim) + d] = static_cast<float>(acc);
            }
        }
    }
    return out;
}

struct Case {
    size_t n_q;
    size_t n_kv;
    size_t head_dim;
};

constexpr Case kCases[] = {
    {.n_q = 1, .n_kv = 1, .head_dim = 8},    {.n_q = 5, .n_kv = 5, .head_dim = 16},
    {.n_q = 1, .n_kv = 9, .head_dim = 16},   {.n_q = 3, .n_kv = 17, .head_dim = 64},
    {.n_q = 33, .n_kv = 33, .head_dim = 64}, {.n_q = 7, .n_kv = 70, .head_dim = 128}};

void check_table(const ulie::cpu::CpuKernels& table, const std::string& label) {
    unsigned seed = 300;
    for (const Case& c : kCases) {
        const AttentionShape s{.n_q = c.n_q,
                               .n_kv = c.n_kv,
                               .n_heads = 4,
                               .n_kv_heads = 2,
                               .head_dim = c.head_dim,
                               .scale = 1.0F / std::sqrt(static_cast<float>(c.head_dim))};
        const auto q =
            ulie_test::random_vector(s.n_q * s.n_heads * s.head_dim, seed++, -2.0F, 2.0F);
        const auto k =
            ulie_test::random_vector(s.n_kv * s.n_kv_heads * s.head_dim, seed++, -2.0F, 2.0F);
        const auto v = ulie_test::random_vector(s.n_kv * s.n_kv_heads * s.head_dim, seed++);
        std::vector<float> out(q.size(), -7.0F);
        ASSERT_TRUE(
            ulie::cpu::attention_causal(table, s, q.data(), k.data(), v.data(), out.data()).ok());
        EXPECT_TRUE(ulie_test::all_near(out, naive_attention(s, q, k, v), 1e-4, 1e-5))
            << label << " n_q=" << c.n_q << " n_kv=" << c.n_kv << " d=" << c.head_dim;
    }
}

TEST(Attention, MatchesNaiveWithBlockedGemm) {
    ulie::cpu::CpuKernels table = ulie_test::table_for(ulie::ops::SimdLevel::kScalar);
    table.gemm = ulie::cpu::gemm_blocked;
    check_table(table, "scalar softmax, blocked gemm");
}

TEST(Attention, MatchesNaiveWithBlasGemm) {
    if (ulie::cpu::blas_gemm() == nullptr) {
        GTEST_SKIP() << "this build has no BLAS";
    }
    ulie::cpu::CpuKernels table = ulie_test::table_for(ulie::ops::SimdLevel::kScalar);
    table.gemm = ulie::cpu::blas_gemm();
    check_table(table, "scalar softmax, blas gemm");
}

TEST(Attention, MatchesNaiveWithEverySimdSoftmax) {
    int ran = 0;
    for (const ulie::ops::SimdLevel level : ulie_test::kAllLevels) {
        std::string why;
        if (!ulie_test::level_runs_here(level, &why)) {
            continue;
        }
        check_table(ulie_test::table_for(level), std::string(ulie::ops::simd_level_name(level)));
        ++ran;
    }
    EXPECT_GE(ran, 1);  // scalar always runs
}

TEST(Attention, RejectsBadShapes) {
    const ulie::cpu::CpuKernels& table = ulie::cpu::cpu_kernels();
    const std::vector<float> buf(64);
    std::vector<float> out(64);
    const auto run = [&](const AttentionShape& s) {
        return ulie::cpu::attention_causal(table, s, buf.data(), buf.data(), buf.data(), out.data())
            .code();
    };
    EXPECT_EQ(run({.n_q = 2, .n_kv = 1, .n_heads = 4, .n_kv_heads = 2, .head_dim = 4, .scale = 1}),
              ulie::ErrorCode::kInvalidArgument);  // n_kv < n_q
    EXPECT_EQ(run({.n_q = 1, .n_kv = 1, .n_heads = 3, .n_kv_heads = 2, .head_dim = 4, .scale = 1}),
              ulie::ErrorCode::kInvalidArgument);  // 3 heads over 2 KV heads
    EXPECT_EQ(run({.n_q = 0, .n_kv = 1, .n_heads = 4, .n_kv_heads = 2, .head_dim = 4, .scale = 1}),
              ulie::ErrorCode::kInvalidArgument);
}

}  // namespace
