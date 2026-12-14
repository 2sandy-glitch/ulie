// SPDX-License-Identifier: Apache-2.0
// gguf_dequant_golden_test.cpp: CPU dequantisation equals llama.cpp bit for bit (T42, T43).
// tests/golden/gguf-dequant/<type>.safetensors (tools/gguf/make_dequant_refs.py; locked by
// Santhosh, D27) holds raw blocks from the pinned Qwen3-0.6B GGUF files and synthetic edge blocks,
// with the values the reference dequantiser of the llama.cpp repository (`gguf` package) gives.

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <string>
#include <vector>

#include <gtest/gtest.h>

#include "backends/cpu/quant/gguf_dequant.h"
#include "ulie/loader.h"
#include "ulie/status.h"

namespace {

namespace fs = std::filesystem;

struct TypeCase {
    const char* name;
    uint32_t id;
};

class GgufDequantGolden : public ::testing::TestWithParam<TypeCase> {};

TEST_P(GgufDequantGolden, EqualsLlamaCppBitForBit) {
    const fs::path file = fs::path(ULIE_GOLDEN_DIR) / "gguf-dequant" /
                          (std::string(GetParam().name) + ".safetensors");
    auto src = ulie::loader::WeightSource::open_safetensors(file);
    ASSERT_TRUE(src.ok()) << src.status().to_string()
                          << " (tools/gguf/make_dequant_refs.py writes it; Santhosh locks it)";
    int cases = 0;
    for (const auto& t : (*src)->tensors()) {
        const std::string suffix = ".blocks";
        if (!t.name.ends_with(suffix)) {
            continue;
        }
        const std::string base = t.name.substr(0, t.name.size() - suffix.size());
        SCOPED_TRACE(base);
        const auto* values = (*src)->find(base + ".values");
        ASSERT_NE(values, nullptr);
        const auto want = (*src)->bytes(*values);
        std::vector<float> got(want.size() / sizeof(float));
        const ulie::Status s = ulie::cpu::dequantize(GetParam().id, (*src)->bytes(t), got);
        ASSERT_TRUE(s.ok()) << s.to_string();
        size_t diffs = 0;
        size_t first = 0;
        for (size_t i = 0; i < got.size(); ++i) {
            if (std::memcmp(&got[i], want.data() + (i * sizeof(float)), sizeof(float)) != 0) {
                first = diffs == 0 ? i : first;
                ++diffs;
            }
        }
        float w = 0.0F;
        std::memcpy(&w, want.data() + (first * sizeof(float)), sizeof(float));
        EXPECT_EQ(diffs, 0U) << "first at " << first << ": got " << got[first] << " want " << w;
        ++cases;
    }
    EXPECT_GT(cases, 0);
}

INSTANTIATE_TEST_SUITE_P(Types, GgufDequantGolden,
                         ::testing::Values(TypeCase{"F32", 0}, TypeCase{"F16", 1},
                                           TypeCase{"BF16", 30}, TypeCase{"Q8_0", 8}),
                         [](const ::testing::TestParamInfo<TypeCase>& p) {
                             return std::string(p.param.name);
                         });

}  // namespace
