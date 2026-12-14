// SPDX-License-Identifier: Apache-2.0
// gguf_dequant_golden_test.cpp: CPU dequantisation equals llama.cpp bit for bit (T42, T43).
// tests/golden/gguf-dequant/<type>.safetensors (tools/gguf/make_dequant_refs.py; locked by
// Santhosh, D27) holds raw blocks from the pinned Qwen3-0.6B GGUF files and synthetic edge blocks,
// with the values the reference dequantiser of the llama.cpp repository (`gguf` package) gives.

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <string>
#include <vector>

#include <gtest/gtest.h>

#include "backends/cpu/quant/gguf_dequant.h"
#include "ulie/gguf.h"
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
                                           TypeCase{"BF16", 30}, TypeCase{"Q8_0", 8},
                                           TypeCase{"Q4_K", 12}, TypeCase{"Q5_K", 13},
                                           TypeCase{"Q6_K", 14}),
                         [](const ::testing::TestParamInfo<TypeCase>& p) {
                             return std::string(p.param.name);
                         });

}  // namespace

namespace {

// Every tensor of the pinned Qwen3-0.6B GGUF files dequantises without error to finite values.
// Skipped when a file is not in the Hugging Face cache (see gguf_real_file_test).
class GgufDequantWholeFile : public ::testing::TestWithParam<const char*> {};

TEST_P(GgufDequantWholeFile, EveryTensorIsFinite) {
    auto manifest = ulie::loader::read_model_manifest(fs::path(ULIE_SOURCE_DIR) /
                                                      "src/models/manifests" / GetParam());
    ASSERT_TRUE(manifest.ok()) << manifest.status().to_string();
    const char* home = std::getenv("HOME");  // NOLINT(concurrency-mt-unsafe): single-threaded
    const char* hub_env = std::getenv("HF_HUB_CACHE");  // NOLINT(concurrency-mt-unsafe)
    const fs::path hub = hub_env != nullptr
                             ? fs::path(hub_env)
                             : fs::path(home != nullptr ? home : ".") / ".cache/huggingface/hub";
    std::string folder = "models--" + manifest->repo;
    for (size_t p = 0; (p = folder.find('/', p)) != std::string::npos;) {
        folder.replace(p, 1, "--");
    }
    const fs::path file =
        hub / folder / "snapshots" / manifest->revision / manifest->files.at(0).path;
    if (!fs::exists(file)) {
        GTEST_SKIP() << file << " is not here";
    }
    auto gguf = ulie::loader::GgufFile::open(file);
    ASSERT_TRUE(gguf.ok()) << gguf.status().to_string();
    std::vector<float> out;
    size_t values = 0;
    for (const auto& t : (*gguf)->tensors()) {
        size_t n = 1;
        for (const int64_t d : t.shape) {
            n *= static_cast<size_t>(d);
        }
        out.resize(n);
        const ulie::Status s =
            ulie::cpu::dequantize(static_cast<uint32_t>(t.type), (*gguf)->bytes(t), out);
        ASSERT_TRUE(s.ok()) << t.name << ": " << s.to_string();
        for (const float v : out) {
            ASSERT_TRUE(std::isfinite(v)) << t.name;
        }
        values += n;
    }
    EXPECT_GT(values, size_t{500'000'000});  // Qwen3-0.6B: about 596 million weights
}

INSTANTIATE_TEST_SUITE_P(Qwen3, GgufDequantWholeFile,
                         ::testing::Values("qwen3-0.6b-q8_0-gguf.json",
                                           "qwen3-0.6b-q4_k_m-gguf.json"),
                         [](const ::testing::TestParamInfo<const char*>& p) {
                             return p.index == 0 ? std::string("Q8_0") : std::string("Q4_K_M");
                         });

}  // namespace
