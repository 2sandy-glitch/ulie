// SPDX-License-Identifier: Apache-2.0
// gguf_twin_test.cpp: the tiny GGUF model and its FP32 safetensors twin hold the same bits and give
// the same logits (RFC-0009). The twin is loaded by the safetensors path, which has its own
// goldens.

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

#include <gtest/gtest.h>

#include "backends/cpu/cpu_kernels.h"
#include "loader_test_util.h"
#include "models/cpu/contiguous_kv_cache.h"
#include "models/cpu/llama_cpu_model.h"
#include "tiny_gguf_util.h"
#include "ulie/model_weights.h"
#include "ulie/status.h"

namespace {

using ulie::Result;
using ulie::loader::testing::TempDir;
using ulie::models::cpu::ContiguousKvCache;
using ulie::models::cpu::LlamaCpuModel;
using ulie::models::cpu::testing::TinyGguf;

Result<LlamaCpuModel> load_gguf(const TinyGguf& tiny, const TempDir& dir) {
    tiny.write_gguf(dir / "tiny.gguf");
    return LlamaCpuModel::load_gguf(dir / "tiny.gguf", nullptr, ulie::cpu::cpu_kernels());
}

Result<LlamaCpuModel> load_twin(const TinyGguf& tiny, const TempDir& dir) {
    tiny.write_twin(dir / "twin");
    return LlamaCpuModel::load(dir / "twin", nullptr);
}

// The logits after a prompt of 20 tokens and after each of 8 greedy steps.
std::vector<float> logits_of(const LlamaCpuModel& model) {
    const auto vocab = static_cast<std::size_t>(model.config().vocab_size);
    ContiguousKvCache cache = model.new_cache(64);
    std::vector<int32_t> ids(20);
    for (std::size_t i = 0; i < ids.size(); ++i) {
        ids[i] = static_cast<int32_t>((i * 37) % 256);
    }
    std::vector<float> all;
    std::vector<float> row(vocab);
    for (int step = 0; step < 9; ++step) {
        const ulie::Status s = model.forward(ids, cache, row);
        EXPECT_TRUE(s.ok()) << s.to_string();
        all.insert(all.end(), row.begin(), row.end());
        std::size_t best = 0;
        for (std::size_t i = 1; i < vocab; ++i) {
            best = row[i] > row[best] ? i : best;
        }
        ids = {static_cast<int32_t>(best)};
    }
    return all;
}

TEST(GgufTwin, BothLoadsHoldTheSameBits) {
    const TempDir dir;
    const TinyGguf tiny;
    auto gguf = load_gguf(tiny, dir);
    auto twin = load_twin(tiny, dir);
    ASSERT_TRUE(gguf.ok()) << gguf.status().to_string();
    ASSERT_TRUE(twin.ok()) << twin.status().to_string();
    EXPECT_EQ(gguf->weights().bytes(), twin->weights().bytes());
    std::size_t compared = 0;
    for (const auto& t : ulie::models::expected_weights(twin->config())) {
        if (t.name == "lm_head.weight") {
            continue;  // tied
        }
        std::size_t n = 1;
        for (const int64_t d : t.shape) {
            n *= static_cast<std::size_t>(d);
        }
        const float* a = gguf->weights().find(t.name);
        const float* b = twin->weights().find(t.name);
        ASSERT_TRUE(a != nullptr && b != nullptr) << t.name;
        EXPECT_EQ(std::memcmp(a, b, n * sizeof(float)), 0) << t.name;
        ++compared;
    }
    EXPECT_EQ(compared, 24U);  // 11 in each of 2 layers, the embedding table, the final norm
}

TEST(GgufTwin, BothLoadsGiveTheSameLogits) {
    const TempDir dir;
    const TinyGguf tiny;
    auto gguf = load_gguf(tiny, dir);
    auto twin = load_twin(tiny, dir);
    ASSERT_TRUE(gguf.ok()) << gguf.status().to_string();
    ASSERT_TRUE(twin.ok()) << twin.status().to_string();
    const std::vector<float> a = logits_of(*gguf);
    const std::vector<float> b = logits_of(*twin);
    ASSERT_EQ(a.size(), b.size());
    EXPECT_EQ(std::memcmp(a.data(), b.data(), a.size() * sizeof(float)), 0);
}

// The comparison above can fail: one weight of the file is changed.
TEST(GgufTwin, OneChangedWeightChangesTheLogits) {
    const TempDir dir;
    TinyGguf tiny;
    auto twin = load_twin(tiny, dir);
    tiny.changed_weight = true;
    auto gguf = load_gguf(tiny, dir);
    ASSERT_TRUE(gguf.ok()) << gguf.status().to_string();
    ASSERT_TRUE(twin.ok()) << twin.status().to_string();
    EXPECT_NE(logits_of(*gguf), logits_of(*twin));
}

}  // namespace
