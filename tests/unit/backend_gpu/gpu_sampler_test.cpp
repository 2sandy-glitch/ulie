// SPDX-License-Identifier: Apache-2.0
// gpu_sampler_test.cpp: the GPU sampler (T24) against the CPU sampler (sampler/sampler.h). For the
// same logits, params and DrawKey both must pick the same token: greedy and every mix of
// temperature, top-k, top-p and min-p, with masks, logit bias and many tied logits, over vocab
// sizes up to a real one. Skips without a GPU.

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <random>
#include <string>
#include <utility>
#include <vector>

#include <gtest/gtest.h>

#include "gpu_device.h"
#include "gpu_ops.h"
#include "ops/device.h"
#include "sampler/philox.h"
#include "sampler/sampler.h"
#include "sampler/sampling_params.h"

namespace {

using ulie::ops::Buffer;
using ulie::ops::Device;
using ulie::ops::Stream;
using ulie::sampler::DrawKey;
using ulie::sampler::SamplingParams;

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

template <typename T>
Buffer to_device(Device& dev, const std::vector<T>& v) {
    auto b = dev.alloc(std::max<size_t>(v.size(), 1) * sizeof(T));
    EXPECT_TRUE(b.ok());
    if (!v.empty()) {
        EXPECT_TRUE(dev.copy_to_device(*b, 0, v.data(), v.size() * sizeof(T), nullptr).ok());
    }
    return std::move(*b);
}

// One row of a batch: its logits, params, key, optional mask, and what the CPU picked.
struct Row {
    std::vector<float> logits;
    SamplingParams params;
    DrawKey key;
    std::vector<uint8_t> allowed;  // empty: all allowed
    std::string what;
};

enum class Shape { kNormal, kTied, kPeaked };

std::vector<float> make_logits(size_t vocab, Shape shape, std::mt19937& rng) {
    std::normal_distribution<float> n(0.0F, 3.0F);
    std::vector<float> v(vocab);
    for (float& x : v) {
        x = n(rng);
        if (shape == Shape::kTied) {
            x = std::round(x * 2.0F) / 2.0F;  // few distinct values: ties everywhere
        }
    }
    if (shape == Shape::kPeaked) {
        std::uniform_int_distribution<size_t> pick(0, vocab - 1);
        v[pick(rng)] += 25.0F;  // one token holds almost all the mass
    }
    return v;
}

// The settings mixes every row cycles through.
std::vector<std::pair<std::string, SamplingParams>> param_mixes() {
    std::vector<std::pair<std::string, SamplingParams>> m;
    auto add = [&](std::string name, float t, int32_t k, float p, float minp) {
        SamplingParams s;
        s.temperature = t;
        s.top_k = k;
        s.top_p = p;
        s.min_p = minp;
        m.emplace_back(std::move(name), s);
    };
    add("greedy", 0.0F, 0, 1.0F, 0.0F);
    add("plain", 1.0F, 0, 1.0F, 0.0F);
    add("hot", 1.7F, 0, 1.0F, 0.0F);
    add("top-k 40", 0.7F, 40, 1.0F, 0.0F);
    add("top-k 1", 1.0F, 1, 1.0F, 0.0F);
    add("top-p 0.9", 0.8F, 0, 0.9F, 0.0F);
    add("top-p 0.3", 1.0F, 0, 0.3F, 0.0F);
    add("min-p 0.05", 1.0F, 0, 1.0F, 0.05F);
    add("all", 0.6F, 50, 0.95F, 0.02F);
    add("top-k 7 + top-p 0.5", 1.2F, 7, 0.5F, 0.0F);
    return m;
}

// Runs every row through the CPU sampler and the GPU sampler (one launch) and compares the ids.
void run_rows(Gpu& g, size_t vocab, std::vector<Row>& rows) {
    ulie::sampler::Sampler cpu;
    std::vector<int32_t> want;
    std::vector<float> logits;
    std::vector<ulie::gpu::SampleRow> gpu_rows;
    std::vector<int32_t> bias_ids;
    std::vector<float> bias_values;
    std::vector<uint8_t> allowed;
    bool any_mask = false;
    for (const Row& r : rows) {
        any_mask = any_mask || !r.allowed.empty();
    }
    for (const Row& r : rows) {
        ASSERT_TRUE(ulie::sampler::validate(r.params, static_cast<int64_t>(vocab)).ok()) << r.what;
        auto id = cpu.sample(r.logits, r.params, r.key, r.allowed);
        want.push_back(id.ok() ? *id : std::numeric_limits<int32_t>::min());
        logits.insert(logits.end(), r.logits.begin(), r.logits.end());
        ulie::gpu::SampleRow g_row{
            .temperature = r.params.temperature,
            .top_k = r.params.top_k,
            .top_p = r.params.top_p,
            .min_p = r.params.min_p,
            .greedy = ulie::sampler::is_greedy(r.params) ? uint8_t{1} : uint8_t{0},
            .u = ulie::sampler::uniform_double(r.key),
            .bias_begin = static_cast<int32_t>(bias_ids.size()),
            .bias_end = 0};
        for (const auto& [bid, bval] : r.params.logit_bias) {
            bias_ids.push_back(bid);
            bias_values.push_back(bval);
        }
        g_row.bias_end = static_cast<int32_t>(bias_ids.size());
        gpu_rows.push_back(g_row);
        if (any_mask) {
            if (r.allowed.empty()) {
                allowed.insert(allowed.end(), vocab, uint8_t{1});
            } else {
                allowed.insert(allowed.end(), r.allowed.begin(), r.allowed.end());
            }
        }
    }
    const Buffer logits_d = to_device(*g.dev, logits);
    const Buffer rows_d = to_device(*g.dev, gpu_rows);
    const Buffer bias_ids_d = to_device(*g.dev, bias_ids);
    const Buffer bias_values_d = to_device(*g.dev, bias_values);
    const Buffer allowed_d = to_device(*g.dev, allowed);
    auto work = g.dev->alloc(logits.size() * sizeof(float));
    ASSERT_TRUE(work.ok());
    const Buffer out_d = to_device(*g.dev, std::vector<int32_t>(rows.size(), 12345));
    ASSERT_TRUE(
        ulie::gpu::sample(*g.dev, static_cast<const float*>(logits_d.data()), rows.size(), vocab,
                          static_cast<const ulie::gpu::SampleRow*>(rows_d.data()),
                          static_cast<const int32_t*>(bias_ids_d.data()),
                          static_cast<const float*>(bias_values_d.data()),
                          any_mask ? static_cast<const uint8_t*>(allowed_d.data()) : nullptr,
                          static_cast<float*>(work->data()), static_cast<int32_t*>(out_d.data()),
                          *g.stream)
            .ok());
    ASSERT_TRUE(g.stream->synchronize().ok());
    std::vector<int32_t> got(rows.size());
    ASSERT_TRUE(
        g.dev->copy_to_host(got.data(), out_d, 0, got.size() * sizeof(int32_t), nullptr).ok());
    for (size_t i = 0; i < rows.size(); ++i) {
        EXPECT_EQ(got[i], want[i]) << "vocab " << vocab << ", " << rows[i].what << ", seed "
                                   << rows[i].key.seed << ", position " << rows[i].key.position;
    }
}

}  // namespace

// Every settings mix over three logit shapes, many seeds per row, and several vocab sizes: the
// GPU picks the CPU's token every time.
TEST(GpuSampler, MatchesCpuSamplerOverTheGrid) {
    ULIE_NEED_GPU(g);
    std::mt19937 rng(24);
    for (const size_t vocab : {size_t{1}, size_t{7}, size_t{1000}, size_t{32000}, size_t{151936}}) {
        const size_t draws = vocab > 50000 ? 4 : 16;
        std::vector<Row> rows;
        for (const Shape shape : {Shape::kNormal, Shape::kTied, Shape::kPeaked}) {
            const std::vector<float> logits = make_logits(vocab, shape, rng);
            for (const auto& [name, params] : param_mixes()) {
                for (size_t d = 0; d < draws; ++d) {
                    Row r{.logits = logits,
                          .params = params,
                          .key = {.seed = 1000 + d, .stream = d % 3, .position = 17 * d},
                          .allowed = {},
                          .what = name + " shape " + std::to_string(static_cast<int>(shape))};
                    rows.push_back(std::move(r));
                }
            }
        }
        run_rows(g, vocab, rows);
    }
}

// A mask and logit bias, alone and with sampling: masked ids are never picked, bias moves the
// choice, and both match the CPU.
TEST(GpuSampler, MaskAndBiasMatchCpu) {
    ULIE_NEED_GPU(g);
    std::mt19937 rng(2400);
    const size_t vocab = 5000;
    std::vector<Row> rows;
    std::bernoulli_distribution keep(0.3);
    std::uniform_int_distribution<int32_t> any_id(0, static_cast<int32_t>(vocab) - 1);
    for (const auto& [name, params] : param_mixes()) {
        for (size_t d = 0; d < 8; ++d) {
            Row r{.logits = make_logits(vocab, d % 2 == 0 ? Shape::kNormal : Shape::kTied, rng),
                  .params = params,
                  .key = {.seed = 77, .stream = 0, .position = d},
                  .allowed = {},
                  .what = name};
            if (d % 4 != 3) {
                r.allowed.resize(vocab);
                for (uint8_t& a : r.allowed) {
                    a = keep(rng) ? 1 : 0;
                }
                r.allowed[static_cast<size_t>(any_id(rng))] = 1;  // never empty
                r.what += " masked";
            }
            if (d % 2 == 1) {
                for (int b = 0; b < 5; ++b) {
                    r.params.logit_bias.emplace_back(any_id(rng), b % 2 == 0 ? 8.0F : -30.0F);
                }
                r.what += " biased";
            }
            rows.push_back(std::move(r));
        }
    }
    run_rows(g, vocab, rows);
}

// A NaN or infinite logit and a mask that allows nothing end the row with a code, as the CPU
// sampler's errors end the request; the other rows of the batch are not affected.
TEST(GpuSampler, BadRowsGiveCodes) {
    ULIE_NEED_GPU(g);
    const size_t vocab = 300;
    std::mt19937 rng(2401);
    SamplingParams plain;
    std::vector<float> good = make_logits(vocab, Shape::kNormal, rng);
    ASSERT_EQ(good.size(), vocab);
    // Written through checked data pointers: GCC 13 at -O3 cannot see that the copies are
    // non-empty and warns -Wnull-dereference on operator[] (#46).
    std::vector<float> nan_row = good;
    float* nan_data = nan_row.data();
    ASSERT_NE(nan_data, nullptr);
    nan_data[123] = std::numeric_limits<float>::quiet_NaN();
    std::vector<float> inf_row = good;
    float* inf_data = inf_row.data();
    ASSERT_NE(inf_data, nullptr);
    inf_data[5] = std::numeric_limits<float>::infinity();
    const std::vector<std::vector<float>> all = {good, nan_row, inf_row, good};
    std::vector<float> logits;
    for (const auto& r : all) {
        logits.insert(logits.end(), r.begin(), r.end());
    }
    std::vector<uint8_t> allowed(4 * vocab, 1);
    std::fill_n(allowed.begin() + static_cast<long>(3 * vocab), vocab, uint8_t{0});
    std::vector<ulie::gpu::SampleRow> rows(4);
    rows[0].greedy = 1;
    const Buffer logits_d = to_device(*g.dev, logits);
    const Buffer rows_d = to_device(*g.dev, rows);
    const Buffer allowed_d = to_device(*g.dev, allowed);
    auto work = g.dev->alloc(logits.size() * sizeof(float));
    ASSERT_TRUE(work.ok());
    const Buffer out_d = to_device(*g.dev, std::vector<int32_t>(4, 12345));
    ASSERT_TRUE(ulie::gpu::sample(*g.dev, static_cast<const float*>(logits_d.data()), 4, vocab,
                                  static_cast<const ulie::gpu::SampleRow*>(rows_d.data()), nullptr,
                                  nullptr, static_cast<const uint8_t*>(allowed_d.data()),
                                  static_cast<float*>(work->data()),
                                  static_cast<int32_t*>(out_d.data()), *g.stream)
                    .ok());
    ASSERT_TRUE(g.stream->synchronize().ok());
    std::vector<int32_t> got(4);
    ASSERT_TRUE(g.dev->copy_to_host(got.data(), out_d, 0, 4 * sizeof(int32_t), nullptr).ok());
    ulie::sampler::Sampler cpu;
    SamplingParams greedy;
    greedy.temperature = 0.0F;
    EXPECT_EQ(got[0], *cpu.sample(good, greedy, DrawKey{}));
    EXPECT_EQ(got[1], ulie::gpu::kSampleNonFinite);
    EXPECT_EQ(got[2], ulie::gpu::kSampleNonFinite);
    EXPECT_EQ(got[3], ulie::gpu::kSampleNoneAllowed);
}

// Sizes the kernel cannot take are refused before launch.
TEST(GpuSampler, RefusesBadArguments) {
    ULIE_NEED_GPU(g);
    float x = 0.0F;
    int32_t id = 0;
    ulie::gpu::SampleRow row;
    EXPECT_EQ(
        ulie::gpu::sample(*g.dev, &x, 1, 0, &row, nullptr, nullptr, nullptr, &x, &id, *g.stream)
            .code(),
        ulie::ErrorCode::kInvalidArgument);
    EXPECT_EQ(ulie::gpu::sample(*g.dev, nullptr, 1, 4, &row, nullptr, nullptr, nullptr, &x, &id,
                                *g.stream)
                  .code(),
              ulie::ErrorCode::kInvalidArgument);
}
