// SPDX-License-Identifier: Apache-2.0
// decoder_layer_test.cpp: one decoder layer on random tiny weights against a naive double
// precision loop written from the Hugging Face formulas, for prefill and token-by-token decode,
// with and without q/k/v/o bias and QK-norm. Also: a prefill equals the same tokens fed one at a
// time through the KV cache.

#include "models/cpu/decoder_layer.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <random>
#include <string>
#include <vector>

#include <gtest/gtest.h>

#include "backends/cpu/cpu_kernels.h"
#include "models/cpu/contiguous_kv_cache.h"
#include "models/cpu/weight_store.h"

namespace {

using ulie::models::cpu::ContiguousKvCache;
using ulie::models::cpu::LayerShape;
using ulie::models::cpu::LayerWeights;
using ulie::models::cpu::LayerWorkspace;

struct TinyLayer {
    LayerShape shape;
    std::vector<std::vector<float>> storage;
    LayerWeights w;
    std::vector<float> inv_freq;
};

std::vector<float> random_vec(std::mt19937& rng, std::size_t n, float scale, float offset = 0.0F) {
    std::normal_distribution<float> dist(0.0F, 1.0F);
    std::vector<float> v(n);
    for (float& x : v) {
        x = offset + (scale * dist(rng));
    }
    return v;
}

// hidden 16, 4 heads of 8 over 2 KV heads, MLP 24.
TinyLayer make_layer(bool bias, bool qk_norm, uint32_t seed) {
    TinyLayer t;
    t.shape = {.hidden = 16,
               .heads = 4,
               .kv_heads = 2,
               .head_dim = 8,
               .intermediate = 24,
               .rms_eps = 1e-6F,
               .attn_scale = static_cast<float>(1.0 / std::sqrt(8.0))};
    std::mt19937 rng(seed);
    const LayerShape& s = t.shape;
    const std::size_t qd = s.heads * s.head_dim;
    const std::size_t kvd = s.kv_heads * s.head_dim;
    t.storage.reserve(16);
    auto add = [&](std::size_t n, float scale, float offset = 0.0F) {
        t.storage.push_back(random_vec(rng, n, scale, offset));
        return t.storage.back().data();
    };
    t.w.input_norm = add(s.hidden, 0.1F, 1.0F);
    t.w.q_proj = add(qd * s.hidden, 0.3F);
    t.w.k_proj = add(kvd * s.hidden, 0.3F);
    t.w.v_proj = add(kvd * s.hidden, 0.3F);
    t.w.o_proj = add(s.hidden * qd, 0.3F);
    if (bias) {
        t.w.q_bias = add(qd, 0.2F);
        t.w.k_bias = add(kvd, 0.2F);
        t.w.v_bias = add(kvd, 0.2F);
        t.w.o_bias = add(s.hidden, 0.2F);
    }
    if (qk_norm) {
        t.w.q_norm = add(s.head_dim, 0.1F, 1.0F);
        t.w.k_norm = add(s.head_dim, 0.1F, 1.0F);
    }
    t.w.post_norm = add(s.hidden, 0.1F, 1.0F);
    t.w.gate_proj = add(s.intermediate * s.hidden, 0.3F);
    t.w.up_proj = add(s.intermediate * s.hidden, 0.3F);
    t.w.down_proj = add(s.hidden * s.intermediate, 0.3F);
    t.inv_freq.resize(s.head_dim / 2);
    EXPECT_TRUE(ulie::cpu::rope_inv_freq(s.head_dim, 10000.0, nullptr, t.inv_freq.data()).ok());
    return t;
}

// ---- Naive double-precision reference -------------------------------------------------------

using Vec = std::vector<double>;

Vec rms_norm(const Vec& x, const float* w, double eps) {
    double ss = 0.0;
    for (const double v : x) {
        ss += v * v;
    }
    const double inv = 1.0 / std::sqrt((ss / static_cast<double>(x.size())) + eps);
    Vec y(x.size());
    for (std::size_t i = 0; i < x.size(); ++i) {
        y[i] = x[i] * inv * static_cast<double>(w[i]);
    }
    return y;
}

Vec matvec(const float* w, const float* b, const Vec& x, std::size_t out) {
    Vec y(out);
    for (std::size_t o = 0; o < out; ++o) {
        double acc = b != nullptr ? static_cast<double>(b[o]) : 0.0;
        for (std::size_t i = 0; i < x.size(); ++i) {
            acc += static_cast<double>(w[(o * x.size()) + i]) * x[i];
        }
        y[o] = acc;
    }
    return y;
}

// rotate_half form: x * cos + rotate_half(x) * sin, per head.
void rope(Vec& x, std::size_t heads, std::size_t d, int pos, const std::vector<float>& inv_freq) {
    for (std::size_t h = 0; h < heads; ++h) {
        for (std::size_t i = 0; i < d / 2; ++i) {
            const auto a = static_cast<double>(static_cast<float>(pos) * inv_freq[i]);
            const double x0 = x[(h * d) + i];
            const double x1 = x[(h * d) + i + (d / 2)];
            x[(h * d) + i] = (x0 * std::cos(a)) - (x1 * std::sin(a));
            x[(h * d) + i + (d / 2)] = (x1 * std::cos(a)) + (x0 * std::sin(a));
        }
    }
}

// Runs the layer on `tokens` (rows of `hidden` doubles) at positions 0..n-1 with full causal
// attention; returns the new residual stream.
std::vector<Vec> naive_layer(const TinyLayer& t, const std::vector<Vec>& tokens) {
    const LayerShape& s = t.shape;
    const std::size_t n = tokens.size();
    const std::size_t d = s.head_dim;
    std::vector<Vec> q(n);
    std::vector<Vec> k(n);
    std::vector<Vec> v(n);
    for (std::size_t p = 0; p < n; ++p) {
        const Vec x = rms_norm(tokens[p], t.w.input_norm, static_cast<double>(s.rms_eps));
        q[p] = matvec(t.w.q_proj, t.w.q_bias, x, s.heads * d);
        k[p] = matvec(t.w.k_proj, t.w.k_bias, x, s.kv_heads * d);
        v[p] = matvec(t.w.v_proj, t.w.v_bias, x, s.kv_heads * d);
        if (t.w.q_norm != nullptr) {
            for (std::size_t h = 0; h < s.heads; ++h) {
                const Vec head(q[p].begin() + static_cast<std::ptrdiff_t>(h * d),
                               q[p].begin() + static_cast<std::ptrdiff_t>((h + 1) * d));
                const Vec nh = rms_norm(head, t.w.q_norm, static_cast<double>(s.rms_eps));
                std::ranges::copy(nh, q[p].begin() + static_cast<std::ptrdiff_t>(h * d));
            }
            for (std::size_t h = 0; h < s.kv_heads; ++h) {
                const Vec head(k[p].begin() + static_cast<std::ptrdiff_t>(h * d),
                               k[p].begin() + static_cast<std::ptrdiff_t>((h + 1) * d));
                const Vec nh = rms_norm(head, t.w.k_norm, static_cast<double>(s.rms_eps));
                std::ranges::copy(nh, k[p].begin() + static_cast<std::ptrdiff_t>(h * d));
            }
        }
        rope(q[p], s.heads, d, static_cast<int>(p), t.inv_freq);
        rope(k[p], s.kv_heads, d, static_cast<int>(p), t.inv_freq);
    }
    std::vector<Vec> out(n);
    if (s.kv_heads == 0 || s.heads < s.kv_heads) {
        ADD_FAILURE() << "bad head counts";
        return out;
    }
    const std::size_t group = s.heads / s.kv_heads;
    for (std::size_t p = 0; p < n; ++p) {
        Vec attn(s.heads * d, 0.0);
        for (std::size_t h = 0; h < s.heads; ++h) {
            const std::size_t g = h / group;
            Vec scores(p + 1);
            double mx = -1e300;
            for (std::size_t j = 0; j <= p; ++j) {
                double dot = 0.0;
                for (std::size_t i = 0; i < d; ++i) {
                    dot += q[p][(h * d) + i] * k[j][(g * d) + i];
                }
                scores[j] = dot * static_cast<double>(s.attn_scale);
                mx = std::max(mx, scores[j]);
            }
            double sum = 0.0;
            for (double& sc : scores) {
                sc = std::exp(sc - mx);
                sum += sc;
            }
            for (std::size_t j = 0; j <= p; ++j) {
                for (std::size_t i = 0; i < d; ++i) {
                    attn[(h * d) + i] += scores[j] / sum * v[j][(g * d) + i];
                }
            }
        }
        Vec h1 = matvec(t.w.o_proj, t.w.o_bias, attn, s.hidden);
        for (std::size_t i = 0; i < s.hidden; ++i) {
            h1[i] += tokens[p][i];
        }
        const Vec x2 = rms_norm(h1, t.w.post_norm, static_cast<double>(s.rms_eps));
        const Vec gate = matvec(t.w.gate_proj, nullptr, x2, s.intermediate);
        const Vec up = matvec(t.w.up_proj, nullptr, x2, s.intermediate);
        Vec act(s.intermediate);
        for (std::size_t i = 0; i < s.intermediate; ++i) {
            act[i] = gate[i] / (1.0 + std::exp(-gate[i])) * up[i];
        }
        const Vec down = matvec(t.w.down_proj, nullptr, act, s.hidden);
        out[p] = h1;
        for (std::size_t i = 0; i < s.hidden; ++i) {
            out[p][i] += down[i];
        }
    }
    return out;
}

struct Case {
    bool bias;
    bool qk_norm;
};

class DecoderLayerTest : public ::testing::TestWithParam<Case> {};

TEST_P(DecoderLayerTest, PrefillThenDecodeMatchesNaiveLoop) {
    const Case c = GetParam();
    const TinyLayer t = make_layer(c.bias, c.qk_norm, 42);
    const LayerShape& s = t.shape;
    constexpr std::size_t kPrefill = 5;
    constexpr std::size_t kTotal = 8;
    std::mt19937 rng(7);
    std::vector<Vec> tokens(kTotal);
    std::vector<float> input(kTotal * s.hidden);
    for (std::size_t p = 0; p < kTotal; ++p) {
        const auto row = random_vec(rng, s.hidden, 1.0F);
        tokens[p].assign(row.begin(), row.end());
        std::ranges::copy(row, input.begin() + static_cast<std::ptrdiff_t>(p * s.hidden));
    }
    const std::vector<Vec> want = naive_layer(t, tokens);

    const auto& kernels = ulie::cpu::cpu_kernels();
    ContiguousKvCache cache(1, kTotal, s.kv_heads, s.head_dim);
    LayerWorkspace ws(s, kTotal);
    std::vector<float> got = input;
    std::vector<int32_t> positions(kTotal);
    for (std::size_t p = 0; p < kTotal; ++p) {
        positions[p] = static_cast<int32_t>(p);
    }
    // Prefill kPrefill tokens, then decode the rest one by one.
    ASSERT_TRUE(ulie::models::cpu::decoder_layer_forward(kernels, s, t.w, t.inv_freq.data(),
                                                         positions.data(), kPrefill, 0, cache,
                                                         got.data(), ws)
                    .ok());
    ASSERT_TRUE(cache.advance(kPrefill).ok());
    for (std::size_t p = kPrefill; p < kTotal; ++p) {
        ASSERT_TRUE(ulie::models::cpu::decoder_layer_forward(kernels, s, t.w, t.inv_freq.data(),
                                                             positions.data() + p, 1, 0, cache,
                                                             got.data() + (p * s.hidden), ws)
                        .ok());
        ASSERT_TRUE(cache.advance(1).ok());
    }
    double max_err = 0.0;
    for (std::size_t p = 0; p < kTotal; ++p) {
        for (std::size_t i = 0; i < s.hidden; ++i) {
            const double e = std::fabs(static_cast<double>(got[(p * s.hidden) + i]) - want[p][i]);
            max_err = std::max(max_err, e / (1.0 + std::fabs(want[p][i])));
        }
    }
    EXPECT_LT(max_err, 2e-5) << "bias " << c.bias << " qk_norm " << c.qk_norm;
}

TEST_P(DecoderLayerTest, OnePrefillEqualsTokenByTokenDecode) {
    const Case c = GetParam();
    const TinyLayer t = make_layer(c.bias, c.qk_norm, 3);
    const LayerShape& s = t.shape;
    constexpr std::size_t kTokens = 6;
    std::mt19937 rng(11);
    const std::vector<float> input = random_vec(rng, kTokens * s.hidden, 1.0F);
    std::vector<int32_t> positions(kTokens);
    for (std::size_t p = 0; p < kTokens; ++p) {
        positions[p] = static_cast<int32_t>(p);
    }
    const auto& kernels = ulie::cpu::cpu_kernels();
    LayerWorkspace ws(s, kTokens);

    ContiguousKvCache all(1, kTokens, s.kv_heads, s.head_dim);
    std::vector<float> prefill = input;
    ASSERT_TRUE(ulie::models::cpu::decoder_layer_forward(kernels, s, t.w, t.inv_freq.data(),
                                                         positions.data(), kTokens, 0, all,
                                                         prefill.data(), ws)
                    .ok());

    ContiguousKvCache one(1, kTokens, s.kv_heads, s.head_dim);
    std::vector<float> stepwise = input;
    for (std::size_t p = 0; p < kTokens; ++p) {
        ASSERT_TRUE(ulie::models::cpu::decoder_layer_forward(kernels, s, t.w, t.inv_freq.data(),
                                                             positions.data() + p, 1, 0, one,
                                                             stepwise.data() + (p * s.hidden), ws)
                        .ok());
        ASSERT_TRUE(one.advance(1).ok());
    }
    // Same maths in a different GEMM shape: equal up to float rounding.
    for (std::size_t i = 0; i < input.size(); ++i) {
        EXPECT_NEAR(prefill[i], stepwise[i], 1e-5F * (1.0F + std::fabs(prefill[i]))) << i;
    }
}

TEST(DecoderLayer, RefusesMoreTokensThanTheWorkspace) {
    const TinyLayer t = make_layer(false, false, 1);
    LayerWorkspace ws(t.shape, 2);
    ContiguousKvCache cache(1, 8, t.shape.kv_heads, t.shape.head_dim);
    std::vector<float> hidden(3 * t.shape.hidden);
    const std::vector<int32_t> positions = {0, 1, 2};
    EXPECT_EQ(ulie::models::cpu::decoder_layer_forward(ulie::cpu::cpu_kernels(), t.shape, t.w,
                                                       t.inv_freq.data(), positions.data(), 3, 0,
                                                       cache, hidden.data(), ws)
                  .code(),
              ulie::ErrorCode::kInvalidArgument);
}

INSTANTIATE_TEST_SUITE_P(Variants, DecoderLayerTest,
                         ::testing::Values(Case{false, false}, Case{true, false}, Case{false, true},
                                           Case{true, true}),
                         [](const ::testing::TestParamInfo<Case>& param) {
                             return std::string(param.param.bias ? "bias" : "nobias") + "_" +
                                    (param.param.qk_norm ? "qknorm" : "noqknorm");
                         });

}  // namespace
