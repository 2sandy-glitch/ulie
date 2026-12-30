// SPDX-License-Identifier: Apache-2.0
// real_model_config_test.cpp: load_model_config + validate_weights on real checkpoints in the
// Hugging Face cache (Qwen3-0.6B and the three tiny random models). Each is skipped, with
// download instructions, when it is not on this machine.

#include <cstdlib>
#include <filesystem>
#include <iostream>
#include <ostream>
#include <string>

#include <gtest/gtest.h>

#include "ulie/loader.h"
#include "ulie/model_config.h"
#include "ulie/model_weights.h"
#include "ulie/status.h"

namespace {

namespace fs = std::filesystem;

// The test is single-threaded, so getenv is safe here.
const char* env(const char* name) {
#if defined(_MSC_VER)
#pragma warning(push)
#pragma warning(disable : 4996)  // getenv: deprecated by MSVC, fine in single-threaded tests
#endif
    const char* v = std::getenv(name);  // NOLINT(concurrency-mt-unsafe)
#if defined(_MSC_VER)
#pragma warning(pop)
#endif
    return v != nullptr && *v != '\0' ? v : nullptr;
}

fs::path hub_dir() {
    if (const char* v = env("HF_HUB_CACHE"); v != nullptr) {
        return v;
    }
    if (const char* h = env("HF_HOME"); h != nullptr) {
        return fs::path(h) / "hub";
    }
    if (const char* home = env("HOME"); home != nullptr) {
        return fs::path(home) / ".cache/huggingface/hub";
    }
    return {};
}

struct RealModel {
    const char* repo;      // "Qwen/Qwen3-0.6B"
    const char* revision;  // pinned snapshot
    const char* architecture;
    bool qkv_bias;
    bool qk_norm;
};

// Revisions as in tests/data/configs/README.md and src/models/manifests/qwen3-0.6b.json.
const RealModel kModels[] = {
    {.repo = "Qwen/Qwen3-0.6B",
     .revision = "c1899de289a04d12100db370d81485cdf75e47ca",
     .architecture = "Qwen3ForCausalLM",
     .qkv_bias = false,
     .qk_norm = true},
    {.repo = "trl-internal-testing/tiny-Qwen3ForCausalLM",
     .revision = "92ee0a3c801d3ffbec16626c3b9f5fe60e778253",
     .architecture = "Qwen3ForCausalLM",
     .qkv_bias = false,
     .qk_norm = true},
    {.repo = "trl-internal-testing/tiny-Qwen2ForCausalLM-2.5",
     .revision = "edca82771e1fad8f0b7ce110ffe770c682043fec",
     .architecture = "Qwen2ForCausalLM",
     .qkv_bias = true,
     .qk_norm = false},
    {.repo = "trl-internal-testing/tiny-LlamaForCausalLM-3.2",
     .revision = "ca56c655e3da5ec96243a4b470faf767a3085783",
     .architecture = "LlamaForCausalLM",
     .qkv_bias = false,
     .qk_norm = false},
    {.repo = "trl-internal-testing/tiny-MistralForCausalLM-0.2",
     .revision = "49f9e51102f6800add4544c2a6b62f3ed895dd5b",
     .architecture = "MistralForCausalLM",
     .qkv_bias = false,
     .qk_norm = false},
};

// Readable ctest names (gtest_discover_tests prints the parameter, else as raw bytes).
// NOLINTNEXTLINE(readability-identifier-naming): GoogleTest finds this exact name.
void PrintTo(const RealModel& m, std::ostream* os) {
    *os << m.repo;
}

class RealModelConfig : public ::testing::TestWithParam<RealModel> {};

TEST_P(RealModelConfig, ConfigNormalisesAndWeightsValidate) {
    const RealModel& m = GetParam();
    std::string folder = std::string("models--") + m.repo;
    folder.replace(folder.find('/'), 1, "--");
    const fs::path dir = hub_dir() / folder / "snapshots" / m.revision;
    if (!fs::exists(dir / "model.safetensors")) {
        GTEST_SKIP() << m.repo << " not found at " << dir << ". Download it with: hf download "
                     << m.repo << " --revision " << m.revision;
    }
    const auto cfg = ulie::models::load_model_config(dir);
    ASSERT_TRUE(cfg.ok()) << cfg.status().to_string();
    EXPECT_EQ(cfg->architecture, m.architecture);
    EXPECT_EQ(cfg->attention_bias, m.qkv_bias);
    EXPECT_EQ(cfg->qk_norm, m.qk_norm);
    EXPECT_TRUE(cfg->generation.present);

    const auto src = ulie::loader::WeightSource::open_safetensors(dir);
    ASSERT_TRUE(src.ok()) << src.status().to_string();
    const ulie::Status s = ulie::models::validate_weights(*cfg, **src);
    EXPECT_TRUE(s.ok()) << s.to_string();
    std::cout << "[ models ] " << m.repo << ": " << cfg->num_hidden_layers << " layers, "
              << (*src)->tensors().size() << " tensors validated\n";
}

INSTANTIATE_TEST_SUITE_P(HfCache, RealModelConfig, ::testing::ValuesIn(kModels),
                         [](const ::testing::TestParamInfo<RealModel>& param_info) {
                             std::string name = param_info.param.repo;
                             for (char& ch : name) {
                                 if ((ch < 'a' || ch > 'z') && (ch < 'A' || ch > 'Z') &&
                                     (ch < '0' || ch > '9')) {
                                     ch = '_';
                                 }
                             }
                             return name;
                         });

}  // namespace
