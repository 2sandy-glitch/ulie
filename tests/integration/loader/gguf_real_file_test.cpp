// SPDX-License-Identifier: Apache-2.0
// gguf_real_file_test.cpp: the GGUF reader (T41) on real llama.cpp files of Qwen3-0.6B: Qwen's own
// Q8_0 and a Q4_K_M, pinned by revision and SHA-256 in src/models/manifests/. Each file is checked
// against its manifest, then opened (mapped and read) and its header compared with the known
// Qwen3-0.6B layout. Skipped, with the download command, when a file is not on this machine.

#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <map>
#include <string>
#include <vector>

#include <gtest/gtest.h>

#include "ulie/gguf.h"
#include "ulie/loader.h"
#include "ulie/status.h"

namespace {

namespace fs = std::filesystem;
using ulie::loader::GgufFile;

struct Case {
    const char* manifest;
    std::map<std::string, int> type_counts;  // ggml type name -> tensors
};

const char* env(const char* name) {
    const char* v = std::getenv(name);  // NOLINT(concurrency-mt-unsafe): single-threaded test
    return v != nullptr && *v != '\0' ? v : nullptr;
}

fs::path hub_cache() {
    if (const char* v = env("HF_HUB_CACHE"); v != nullptr) {
        return v;
    }
    if (const char* h = env("HF_HOME"); h != nullptr) {
        return fs::path(h) / "hub";
    }
    const char* home = env("HOME");
    return fs::path(home != nullptr ? home : ".") / ".cache/huggingface/hub";
}

class GgufRealFile : public ::testing::TestWithParam<Case> {
protected:
    void SetUp() override {
        auto m = ulie::loader::read_model_manifest(fs::path(ULIE_SOURCE_DIR) /
                                                   "src/models/manifests" / GetParam().manifest);
        ASSERT_TRUE(m.ok()) << m.status().to_string();
        manifest_ = std::move(m).value();
        std::string folder = "models--" + manifest_.repo;
        for (size_t p = 0; (p = folder.find('/', p)) != std::string::npos;) {
            folder.replace(p, 1, "--");
        }
        dir_ = hub_cache() / folder / "snapshots" / manifest_.revision;
        file_ = dir_ / manifest_.files.at(0).path;
        if (!fs::exists(file_)) {
            GTEST_SKIP() << file_
                         << " is not here. Download it with:\n  uvx --from huggingface_hub "
                         << "hf download " << manifest_.repo << " " << manifest_.files.at(0).path
                         << " --revision " << manifest_.revision;
        }
    }

    ulie::loader::ModelManifest manifest_;
    fs::path dir_;
    fs::path file_;
};

TEST_P(GgufRealFile, MatchesTheManifestAndTheQwen3Layout) {
    ASSERT_TRUE(ulie::loader::verify_model_files(dir_, manifest_).ok());
    for (const auto mode : {ulie::loader::MapMode::kMapOrRead, ulie::loader::MapMode::kRead}) {
        auto f = GgufFile::open(file_, {.map_mode = mode});
        ASSERT_TRUE(f.ok()) << f.status().to_string();
        const GgufFile& g = **f;
        EXPECT_EQ(g.version(), 3U);
        EXPECT_EQ(g.alignment(), 32U);
        EXPECT_EQ(*g.get_string("general.architecture"), "qwen3");
        EXPECT_EQ(*g.get_uint("qwen3.block_count"), 28U);
        EXPECT_EQ(*g.get_uint("qwen3.embedding_length"), 1024U);
        EXPECT_EQ(*g.get_uint("qwen3.feed_forward_length"), 3072U);
        EXPECT_EQ(*g.get_uint("qwen3.attention.head_count"), 16U);
        EXPECT_EQ(*g.get_uint("qwen3.attention.head_count_kv"), 8U);
        EXPECT_EQ(*g.get_uint("qwen3.attention.key_length"), 128U);
        EXPECT_DOUBLE_EQ(*g.get_float("qwen3.rope.freq_base"), 1e6);
        EXPECT_EQ(*g.get_uint("tokenizer.ggml.eos_token_id"), 151645U);
        const auto* tokens = g.find_value("tokenizer.ggml.tokens");
        ASSERT_NE(tokens, nullptr);
        EXPECT_EQ(std::get<std::vector<std::string>>(*tokens).size(), 151936U);

        // 28 blocks of 11 tensors, the embedding (tied: no output.weight) and the final norm.
        ASSERT_EQ(g.tensors().size(), 310U);
        std::map<std::string, int> types;
        for (const auto& t : g.tensors()) {
            ++types[std::string(ulie::loader::ggml_type_name(static_cast<uint32_t>(t.type)))];
            EXPECT_EQ(g.bytes(t).size(), t.nbytes) << t.name;
        }
        EXPECT_EQ(types, GetParam().type_counts);
        for (int b = 0; b < 28; ++b) {
            for (const char* n :
                 {"attn_norm", "attn_q", "attn_k", "attn_v", "attn_output", "attn_q_norm",
                  "attn_k_norm", "ffn_norm", "ffn_gate", "ffn_up", "ffn_down"}) {
                const std::string name = "blk." + std::to_string(b) + "." + n + ".weight";
                EXPECT_NE(g.find(name), nullptr) << name;
            }
        }
        EXPECT_EQ(g.find("token_embd.weight")->shape, (std::vector<int64_t>{151936, 1024}));
        EXPECT_EQ(g.find("blk.0.attn_q.weight")->shape, (std::vector<int64_t>{2048, 1024}));
        EXPECT_EQ(g.find("blk.27.ffn_down.weight")->shape, (std::vector<int64_t>{1024, 3072}));
        EXPECT_EQ(g.find("output_norm.weight")->shape, (std::vector<int64_t>{1024}));
    }
}

INSTANTIATE_TEST_SUITE_P(Qwen3, GgufRealFile,
                         ::testing::Values(Case{"qwen3-0.6b-q8_0-gguf.json",
                                                {{"F32", 113}, {"Q8_0", 197}}},
                                           Case{"qwen3-0.6b-q4_k_m-gguf.json",
                                                {{"F32", 113}, {"Q4_K", 168}, {"Q6_K", 29}}}),
                         [](const ::testing::TestParamInfo<Case>& param) {
                             return param.index == 0 ? std::string("Q8_0") : std::string("Q4_K_M");
                         });

}  // namespace
