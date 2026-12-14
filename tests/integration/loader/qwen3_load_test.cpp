// SPDX-License-Identifier: Apache-2.0
// qwen3_load_test.cpp: loads the real Qwen3-0.6B (if present locally) and checks it against the
// pinned manifest. Skipped, with download instructions, when the model is not on this machine.

#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <iostream>
#include <string>
#include <utility>
#include <vector>

#include <gtest/gtest.h>

#include "ulie/dtype.h"
#include "ulie/loader.h"
#include "ulie/status.h"

namespace {

namespace fs = std::filesystem;
using ulie::DType;
using ulie::loader::ModelManifest;
using ulie::loader::WeightSource;

ModelManifest load_manifest() {
    auto m = ulie::loader::read_model_manifest(fs::path(ULIE_SOURCE_DIR) /
                                               "src/models/manifests/qwen3-0.6b.json");
    EXPECT_TRUE(m.ok()) << m.status().to_string();
    return m.ok() ? std::move(m).value() : ModelManifest{};
}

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

// ULIE_TEST_MODEL_DIR, else the standard Hugging Face cache at the pinned revision.
fs::path model_dir(const ModelManifest& m) {
    if (const char* dir = env("ULIE_TEST_MODEL_DIR"); dir != nullptr) {
        return dir;
    }
    fs::path hub;
    if (const char* v = env("HF_HUB_CACHE"); v != nullptr) {
        hub = v;
    } else if (const char* h = env("HF_HOME"); h != nullptr) {
        hub = fs::path(h) / "hub";
    } else if (const char* home = env("HOME"); home != nullptr) {
        hub = fs::path(home) / ".cache/huggingface/hub";
    }
    return hub / "models--Qwen--Qwen3-0.6B/snapshots" / m.revision;
}

class Qwen3Load : public ::testing::Test {
protected:
    void SetUp() override {
        manifest_ = load_manifest();
        dir_ = model_dir(manifest_);
        if (!fs::exists(dir_ / "model.safetensors")) {
            GTEST_SKIP() << "Qwen3-0.6B not found at " << dir_
                         << ". Download it with: hf download Qwen/Qwen3-0.6B --revision "
                         << manifest_.revision
                         << " (or huggingface-cli download), or set ULIE_TEST_MODEL_DIR.";
        }
    }

    ModelManifest manifest_;
    fs::path dir_;
};

struct Expected {
    const char* name;
    std::vector<int64_t> shape;
};

TEST_F(Qwen3Load, OpensWithKnownTensors) {
    const auto start = std::chrono::steady_clock::now();
    const auto src = WeightSource::open_safetensors(dir_);
    const auto ms =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
    ASSERT_TRUE(src.ok()) << src.status().to_string();
    const WeightSource& ws = **src;
    std::cout << "[ qwen3 ] opened " << ws.tensors().size() << " tensors in " << ms << " ms\n";

    // 28 layers x 11 tensors + embed_tokens + norm + lm_head.
    EXPECT_EQ(ws.tensors().size(), 311U);
    const std::vector<Expected> expected = {
        {"model.embed_tokens.weight", {151936, 1024}},
        {"lm_head.weight", {151936, 1024}},
        {"model.norm.weight", {1024}},
        {"model.layers.0.self_attn.q_proj.weight", {2048, 1024}},
        {"model.layers.0.self_attn.k_proj.weight", {1024, 1024}},
        {"model.layers.0.self_attn.q_norm.weight", {128}},
        {"model.layers.27.mlp.down_proj.weight", {1024, 3072}},
    };
    for (const Expected& e : expected) {
        SCOPED_TRACE(e.name);
        const auto* t = ws.find(e.name);
        ASSERT_NE(t, nullptr);
        EXPECT_EQ(t->dtype, DType::kBF16);
        EXPECT_EQ(t->shape, e.shape);
        const auto view = ws.view(e.name);
        ASSERT_TRUE(view.ok()) << view.status().to_string();
        EXPECT_EQ(view->nbytes(), t->nbytes);
    }
    for (const auto& t : ws.tensors()) {
        EXPECT_EQ(t.dtype, DType::kBF16) << t.name;
    }
    // The final norm weight is the last tensor in the file; read a value to prove the mapping
    // reaches the end. RMSNorm weights are finite and positive-ish; just check it is finite.
    const auto norm = ws.bytes(*ws.find("model.norm.weight"));
    ASSERT_EQ(norm.size(), 2048U);
    const auto bits = static_cast<uint16_t>(static_cast<unsigned>(norm[norm.size() - 2]) |
                                            (static_cast<unsigned>(norm[norm.size() - 1]) << 8U));
    const float last = ulie::bf16_bits_to_f32(bits);
    EXPECT_TRUE(last == last && last < 1e30F && last > -1e30F) << last;
}

TEST_F(Qwen3Load, Sha256MatchesPinnedRevision) {
    const auto start = std::chrono::steady_clock::now();
    const ulie::Status s = ulie::loader::verify_model_files(dir_, manifest_);
    const auto ms =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
    EXPECT_TRUE(s.ok()) << s.to_string();
    std::cout << "[ qwen3 ] verified " << manifest_.files.size() << " files in " << ms << " ms\n";
}

}  // namespace
