// SPDX-License-Identifier: Apache-2.0
// int4_checkpoint_test.cpp: real GPTQ and AWQ INT4 checkpoints from the Hugging Face cache (T46):
// file hashes, every tensor, and sampled weights against tools/int4/dequant_reference.py. The Qwen2
// file was made with AutoGPTQ 0.6.0, which adds biases of zeros. Each model is skipped, with
// download instructions, when it is not on this machine.

#include "models/int4_checkpoint.h"

#include <algorithm>
#include <cstddef>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <memory>
#include <ostream>
#include <span>
#include <string>
#include <utility>
#include <vector>

#include <gtest/gtest.h>
#include <nlohmann/json.hpp>

#include "integrity/sha256.h"
#include "models/int4_weights.h"
#include "ulie/dtype.h"
#include "ulie/loader.h"
#include "ulie/log.h"
#include "ulie/model_weights.h"
#include "ulie/status.h"

namespace {

namespace fs = std::filesystem;
using ulie::loader::ModelManifest;
using ulie::loader::WeightSource;
using ulie::models::CheckpointConfig;
using ulie::models::Int4Format;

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
    const char* home = env("HOME");
    return home != nullptr ? fs::path(home) / ".cache/huggingface/hub" : fs::path();
}

struct Model {
    const char* manifest;  // under src/models/manifests, without .json
    Int4Format format;
    std::size_t packed;           // projections stored as INT4: 7 per layer
    std::size_t zero_biases = 0;  // of projections that have no bias in the model
};

void PrintTo(const Model& m, std::ostream* os) {
    *os << m.manifest;
}

class Int4Checkpoint : public ::testing::TestWithParam<Model> {
protected:
    void SetUp() override {
        auto m =
            ulie::loader::read_model_manifest(fs::path(ULIE_SOURCE_DIR) / "src/models/manifests" /
                                              (std::string(GetParam().manifest) + ".json"));
        ASSERT_TRUE(m.ok()) << m.status().to_string();
        manifest_ = std::move(m).value();
        std::string folder = "models--" + manifest_.repo;
        folder.replace(folder.find('/'), 1, "--");
        dir_ = hub_dir() / folder / "snapshots" / manifest_.revision;
        if (!fs::exists(dir_ / "model.safetensors")) {
            GTEST_SKIP() << manifest_.repo << " not found at " << dir_
                         << ". Download it with: hf download " << manifest_.repo << " --revision "
                         << manifest_.revision;
        }
        auto config = ulie::models::load_checkpoint_config(dir_);
        ASSERT_TRUE(config.ok()) << config.status().to_string();
        config_ = std::move(config).value();
        ASSERT_TRUE(config_.int4.has_value());
        auto source = WeightSource::open_safetensors(dir_);
        ASSERT_TRUE(source.ok()) << source.status().to_string();
        source_ = std::move(source).value();
    }

    ModelManifest manifest_;
    fs::path dir_;
    CheckpointConfig config_;
    std::unique_ptr<WeightSource> source_;
};

TEST_P(Int4Checkpoint, FilesMatchThePinnedRevision) {
    const ulie::Status s = ulie::loader::verify_model_files(dir_, manifest_);
    EXPECT_TRUE(s.ok()) << s.to_string();
}

// Unpacks every projection of the model, one at a time.
TEST_P(Int4Checkpoint, EveryWeightUnpacks) {
    EXPECT_EQ(config_.int4->format, GetParam().format);
    EXPECT_EQ(config_.int4->group_size, 128);
    std::vector<std::size_t> ignored;  // biases, from each log line about them
    ulie::Logger logger{ulie::LogOptions{
        .level = ulie::LogLevel::kInfo, .format = ulie::LogFormat::kJson, .sink = [&](auto line) {
            ignored.push_back(nlohmann::json::parse(line).value("tensors", std::size_t{0}));
        }}};
    const ulie::Status s =
        ulie::models::validate_int4_weights(config_.model, *config_.int4, *source_, &logger);
    ASSERT_TRUE(s.ok()) << s.to_string();
    const std::size_t zeros = GetParam().zero_biases;
    EXPECT_EQ(ignored, zeros == 0 ? std::vector<std::size_t>{} : std::vector<std::size_t>{zeros});
    std::size_t packed = 0;
    for (const auto& e : ulie::models::expected_weights(config_.model)) {
        const std::string module = ulie::models::int4_module(e.name, *source_);
        if (module.empty()) {
            continue;
        }
        const auto w = ulie::models::unpack_int4(*config_.int4, *source_, module,
                                                 static_cast<std::size_t>(e.shape[0]),
                                                 static_cast<std::size_t>(e.shape[1]));
        ASSERT_TRUE(w.ok()) << w.status().to_string();
        EXPECT_TRUE(w->order.empty()) << module;
        EXPECT_EQ(w->scale_type, ulie::DType::kF16) << module;
        ++packed;
    }
    EXPECT_EQ(packed, GetParam().packed);
}

// Set ULIE_TEST_INT4_REFERENCE to a folder with <manifest name>.json files, each the output of
// tools/int4/dequant_reference.py. The FP32 weights must be equal bit for bit.
TEST_P(Int4Checkpoint, SampledWeightsEqualTheReference) {
    const char* folder = env("ULIE_TEST_INT4_REFERENCE");
    if (folder == nullptr) {
        GTEST_SKIP() << "ULIE_TEST_INT4_REFERENCE is not set; see tools/int4/README.md";
    }
    std::ifstream in(fs::path(folder) / (std::string(GetParam().manifest) + ".json"));
    ASSERT_TRUE(in) << "no reference for " << GetParam().manifest;
    const auto ref = nlohmann::json::parse(in);
    ASSERT_EQ(ref.at("revision").get<std::string>(), manifest_.revision);
    ASSERT_FALSE(ref.at("tensors").empty());
    for (const auto& [module, want] : ref.at("tensors").items()) {
        const auto rows = want.at("shape").at(0).get<std::size_t>();
        const auto cols = want.at("shape").at(1).get<std::size_t>();
        const auto w = ulie::models::unpack_int4(*config_.int4, *source_, module, rows, cols);
        ASSERT_TRUE(w.ok()) << w.status().to_string();
        std::vector<float> f(rows * cols);
        ASSERT_TRUE(ulie::models::dequantize_int4(*w, f).ok());
        const auto first = want.at("first").get<std::vector<float>>();
        EXPECT_TRUE(std::ranges::equal(first, std::span(f).first(first.size()))) << module;
        ulie::loader::detail::Sha256 sha;
        sha.update(std::as_bytes(std::span(f)));
        EXPECT_EQ(ulie::loader::detail::Sha256::to_hex(sha.finish()),
                  want.at("sha256").get<std::string>())
            << module;
    }
}

INSTANTIATE_TEST_SUITE_P(
    Official, Int4Checkpoint,
    ::testing::Values(Model{"qwen2.5-0.5b-instruct-gptq-int4", Int4Format::kGptqV1, 24 * 7},
                      Model{"qwen2.5-0.5b-instruct-awq", Int4Format::kAwqGemm, 24 * 7},
                      Model{"qwen3-4b-awq", Int4Format::kAwqGemm, 36 * 7},
                      Model{"qwen2-0.5b-instruct-gptq-int4", Int4Format::kGptqV1, 24 * 7, 24 * 4}),
    [](const auto& test) {
        std::string name = test.param.manifest;
        std::ranges::replace_if(name, [](char c) { return c == '-' || c == '.'; }, '_');
        return name;
    });

}  // namespace
