// SPDX-License-Identifier: Apache-2.0
// gguf_model_test.cpp: a tiny Qwen3 GGUF built in memory maps to the right config and weights
// (T44); unsupported architectures, missing keys, extra, misshapen and unsupported-type tensors
// are refused with errors that name them.

#include "models/gguf_model.h"

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include <gtest/gtest.h>

#include "backends/cpu/cpu_kernels.h"
#include "backends/cpu/quant/gguf_dequant.h"
#include "gguf_test_util.h"
#include "models/cpu/llama_cpu_model.h"
#include "models/cpu/weight_store.h"
#include "ulie/gguf.h"
#include "ulie/status.h"

namespace {

namespace fs = std::filesystem;
using ulie::ErrorCode;
using ulie::loader::GgufFile;
using ulie::loader::testing::GgufBuilder;
using ulie::models::gguf_model_config;
using ulie::models::gguf_tensor_name;

constexpr uint32_t kF32 = 0;
constexpr uint32_t kQ4_0 = 2;
constexpr uint32_t kQ8_0 = 8;

constexpr uint64_t kVocab = 32;
constexpr uint64_t kHidden = 64;
constexpr uint64_t kFfn = 128;
constexpr uint64_t kHeadDim = 32;
constexpr uint64_t kHeads = 2;
constexpr uint64_t kKvHeads = 1;

struct Options {
    std::string arch = "qwen3";
    bool head_count = true;
    bool output = false;           // an untied output.weight
    bool extra = false;            // a tensor the model does not use
    bool bad_shape = false;        // ffn_up one column short
    uint32_t ffn_up_type = kQ8_0;  // Q8_0 exercises dequantisation
};

GgufBuilder::Tensor f32(std::string name, std::vector<uint64_t> ne) {
    uint64_t n = 1;
    for (const uint64_t d : ne) {
        n *= d;
    }
    return {.name = std::move(name), .ne = std::move(ne), .type = kF32, .nbytes = n * 4};
}

// A one-layer Qwen3 with every weight F32 except ffn_up. ne is innermost first.
GgufBuilder tiny(const Options& o) {
    GgufBuilder b;
    const std::string p = o.arch + ".";
    b.kv_string("general.architecture", o.arch);
    b.kv_u32(p + "block_count", 1);
    b.kv_u32(p + "context_length", 128);
    b.kv_u32(p + "embedding_length", kHidden);
    b.kv_u32(p + "feed_forward_length", kFfn);
    if (o.head_count) {
        b.kv_u32(p + "attention.head_count", kHeads);
    }
    b.kv_u32(p + "attention.head_count_kv", kKvHeads);
    b.kv_u32(p + "attention.key_length", kHeadDim);
    b.kv_u32(p + "attention.value_length", kHeadDim);
    b.kv_f32(p + "rope.freq_base", 1000000.0F);
    b.kv_f32(p + "attention.layer_norm_rms_epsilon", 1e-6F);
    b.kv_u32("tokenizer.ggml.eos_token_id", 7);
    b.tensor(f32("token_embd.weight", {kHidden, kVocab}));
    b.tensor(f32("blk.0.attn_norm.weight", {kHidden}));
    b.tensor(f32("blk.0.attn_q.weight", {kHidden, kHeads * kHeadDim}));
    b.tensor(f32("blk.0.attn_k.weight", {kHidden, kKvHeads * kHeadDim}));
    b.tensor(f32("blk.0.attn_v.weight", {kHidden, kKvHeads * kHeadDim}));
    b.tensor(f32("blk.0.attn_output.weight", {kHeads * kHeadDim, kHidden}));
    b.tensor(f32("blk.0.attn_q_norm.weight", {kHeadDim}));
    b.tensor(f32("blk.0.attn_k_norm.weight", {kHeadDim}));
    b.tensor(f32("blk.0.ffn_norm.weight", {kHidden}));
    b.tensor(f32("blk.0.ffn_gate.weight", {kHidden, kFfn}));
    const uint64_t up_rows = o.bad_shape ? kFfn - 1 : kFfn;
    const uint64_t up_bytes = o.ffn_up_type == kQ8_0 ? up_rows * (kHidden / 32) * 34
                                                     : up_rows * (kHidden / 32) * 18;  // Q4_0
    b.tensor({.name = "blk.0.ffn_up.weight",
              .ne = {kHidden, up_rows},
              .type = o.ffn_up_type,
              .nbytes = up_bytes});
    b.tensor(f32("blk.0.ffn_down.weight", {kFfn, kHidden}));
    b.tensor(f32("output_norm.weight", {kHidden}));
    if (o.output) {
        b.tensor(f32("output.weight", {kHidden, kVocab}));
    }
    if (o.extra) {
        b.tensor(f32("blk.0.extra.weight", {kHidden}));
    }
    return b;
}

class GgufModel : public ::testing::Test {
protected:
    // Writes the file and opens it.
    std::unique_ptr<GgufFile> open(const Options& o) {
        const auto bytes = tiny(o).build();
        {
            std::ofstream out(path_, std::ios::binary);
            out.write(reinterpret_cast<const char*>(bytes.data()),  // NOLINT: byte I/O
                      static_cast<std::streamsize>(bytes.size()));
        }
        auto f = GgufFile::open(path_);
        EXPECT_TRUE(f.ok()) << f.status().to_string();
        return f.ok() ? std::move(*f) : nullptr;
    }

    void TearDown() override { fs::remove(path_); }

    fs::path path_ =
        fs::temp_directory_path() /
        ("ulie_gguf_model_" +
         std::string(::testing::UnitTest::GetInstance()->current_test_info()->name()) + ".gguf");
};

TEST_F(GgufModel, MetadataMapsToTheQwen3Config) {
    auto file = open({});
    ASSERT_NE(file, nullptr);
    auto c = gguf_model_config(*file);
    ASSERT_TRUE(c.ok()) << c.status().to_string();
    EXPECT_EQ(c->architecture, "Qwen3ForCausalLM");
    EXPECT_EQ(c->model_type, "qwen3");
    EXPECT_EQ(c->vocab_size, int64_t{kVocab});
    EXPECT_EQ(c->hidden_size, int64_t{kHidden});
    EXPECT_EQ(c->intermediate_size, int64_t{kFfn});
    EXPECT_EQ(c->num_hidden_layers, 1);
    EXPECT_EQ(c->num_attention_heads, int64_t{kHeads});
    EXPECT_EQ(c->num_key_value_heads, int64_t{kKvHeads});
    EXPECT_EQ(c->head_dim, int64_t{kHeadDim});
    EXPECT_EQ(c->max_position_embeddings, 128);
    EXPECT_EQ(static_cast<float>(c->rms_norm_eps), 1e-6F);
    EXPECT_EQ(c->rope_theta, 1000000.0);
    EXPECT_TRUE(c->tie_word_embeddings);
    EXPECT_TRUE(c->qk_norm);
    EXPECT_FALSE(c->attention_bias);
    EXPECT_EQ(c->eos_token_ids, std::vector<int64_t>{7});
}

TEST_F(GgufModel, WeightsLoadUnderTheirHuggingFaceNames) {
    auto file = open({});
    ASSERT_NE(file, nullptr);
    auto c = gguf_model_config(*file);
    ASSERT_TRUE(c.ok()) << c.status().to_string();
    auto store = ulie::models::cpu::WeightStore::load_gguf(*c, *file);
    ASSERT_TRUE(store.ok()) << store.status().to_string();
    EXPECT_EQ(store->weights().lm_head, store->weights().embed);  // tied

    // An F32 tensor is copied as is.
    const auto* norm = file->find("output_norm.weight");
    std::vector<float> want(kHidden);
    std::memcpy(want.data(), file->bytes(*norm).data(), kHidden * 4);
    const float* got = store->find("model.norm.weight");
    ASSERT_NE(got, nullptr);
    EXPECT_EQ(std::memcmp(got, want.data(), kHidden * 4), 0);

    // A Q8_0 tensor is dequantised.
    const auto* up = file->find("blk.0.ffn_up.weight");
    std::vector<float> up_want(kHidden * kFfn);
    ASSERT_TRUE(ulie::cpu::dequantize(kQ8_0, file->bytes(*up), up_want).ok());
    const float* up_got = store->find("model.layers.0.mlp.up_proj.weight");
    ASSERT_NE(up_got, nullptr);
    EXPECT_EQ(std::memcmp(up_got, up_want.data(), up_want.size() * 4), 0);
}

TEST_F(GgufModel, AnOutputTensorUntiesTheHead) {
    auto file = open({.output = true});
    ASSERT_NE(file, nullptr);
    auto c = gguf_model_config(*file);
    ASSERT_TRUE(c.ok()) << c.status().to_string();
    EXPECT_FALSE(c->tie_word_embeddings);
    auto store = ulie::models::cpu::WeightStore::load_gguf(*c, *file);
    ASSERT_TRUE(store.ok()) << store.status().to_string();
    EXPECT_NE(store->weights().lm_head, store->weights().embed);
}

TEST_F(GgufModel, TheWholeModelLoads) {
    auto file = open({});
    ASSERT_NE(file, nullptr);
    file.reset();
    auto model =
        ulie::models::cpu::LlamaCpuModel::load_gguf(path_, nullptr, ulie::cpu::cpu_kernels());
    ASSERT_TRUE(model.ok()) << model.status().to_string();
    EXPECT_EQ(model->config().num_hidden_layers, 1);
}

TEST_F(GgufModel, OtherArchitecturesAreUnsupported) {
    auto file = open({.arch = "llama"});
    ASSERT_NE(file, nullptr);
    auto c = gguf_model_config(*file);
    ASSERT_FALSE(c.ok());
    EXPECT_EQ(c.status().code(), ErrorCode::kUnsupported);
    EXPECT_NE(c.status().message().find("llama"), std::string_view::npos);
}

TEST_F(GgufModel, AMissingKeyIsNamed) {
    auto file = open({.head_count = false});
    ASSERT_NE(file, nullptr);
    auto c = gguf_model_config(*file);
    ASSERT_FALSE(c.ok());
    EXPECT_EQ(c.status().code(), ErrorCode::kInvalidArgument);
    EXPECT_NE(c.status().message().find("qwen3.attention.head_count"), std::string_view::npos);
}

TEST_F(GgufModel, ExtraAndMisshapenTensorsAreListed) {
    auto file = open({.extra = true, .bad_shape = true});
    ASSERT_NE(file, nullptr);
    auto c = gguf_model_config(*file);
    ASSERT_TRUE(c.ok()) << c.status().to_string();
    auto store = ulie::models::cpu::WeightStore::load_gguf(*c, *file);
    ASSERT_FALSE(store.ok());
    EXPECT_EQ(store.status().code(), ErrorCode::kInvalidArgument);
    const std::string m(store.status().message());  // status() returns a copy
    EXPECT_NE(m.find("blk.0.extra.weight: unexpected"), std::string::npos) << m;
    EXPECT_NE(m.find("blk.0.ffn_up.weight: shape [127, 64], expected [128, 64]"), std::string::npos)
        << m;
}

TEST_F(GgufModel, ATypeWithoutDequantisationIsUnsupported) {
    auto file = open({.ffn_up_type = kQ4_0});
    ASSERT_NE(file, nullptr);
    auto c = gguf_model_config(*file);
    ASSERT_TRUE(c.ok()) << c.status().to_string();
    auto store = ulie::models::cpu::WeightStore::load_gguf(*c, *file);
    ASSERT_FALSE(store.ok());
    EXPECT_EQ(store.status().code(), ErrorCode::kUnsupported);
    EXPECT_NE(store.status().message().find("Q4_0"), std::string_view::npos)
        << store.status().message();
}

TEST(GgufTensorName, MapsHuggingFaceNames) {
    EXPECT_EQ(gguf_tensor_name("model.embed_tokens.weight"), "token_embd.weight");
    EXPECT_EQ(gguf_tensor_name("model.norm.weight"), "output_norm.weight");
    EXPECT_EQ(gguf_tensor_name("lm_head.weight"), "output.weight");
    EXPECT_EQ(gguf_tensor_name("model.layers.27.self_attn.q_proj.weight"), "blk.27.attn_q.weight");
    EXPECT_EQ(gguf_tensor_name("model.layers.0.post_attention_layernorm.weight"),
              "blk.0.ffn_norm.weight");
    EXPECT_EQ(gguf_tensor_name("model.layers.3.self_attn.k_norm.weight"),
              "blk.3.attn_k_norm.weight");
    EXPECT_EQ(gguf_tensor_name("model.layers.3.mlp.down_proj.weight"), "blk.3.ffn_down.weight");
    EXPECT_EQ(gguf_tensor_name("model.layers.x.mlp.up_proj.weight"), "");
    EXPECT_EQ(gguf_tensor_name("model.layers..mlp.up_proj.weight"), "");
    EXPECT_EQ(gguf_tensor_name("model.layers.3.mlp.foo.weight"), "");
    EXPECT_EQ(gguf_tensor_name("model.layers.3"), "");
    EXPECT_EQ(gguf_tensor_name("rotary_emb.inv_freq"), "");
}

}  // namespace
