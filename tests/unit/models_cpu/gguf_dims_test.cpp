// SPDX-License-Identifier: Apache-2.0
// gguf_dims_test.cpp: a GGUF file gives the same model in every form in which programs write the
// shapes of its weights (T44). A weight with one row matches too; a wrong shape does not. Counts of
// 0 in the metadata and tensor names with a NUL byte are refused.

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <map>
#include <memory>
#include <set>
#include <string>
#include <utility>
#include <vector>

#include <gtest/gtest.h>

#include "gguf_test_util.h"
#include "loader_test_util.h"
#include "models/cpu/weight_store.h"
#include "models/gguf_model.h"
#include "ulie/gguf.h"
#include "ulie/model_config.h"
#include "ulie/model_weights.h"
#include "ulie/status.h"

namespace {

using ulie::ErrorCode;
using ulie::Result;
using ulie::loader::GgufFile;
using ulie::loader::testing::GgufBuilder;
using ulie::models::ModelConfig;
using ulie::models::cpu::WeightStore;

using Dims = std::vector<uint64_t>;  // innermost first, as stored

// How a program writes a shape that ends in dims of 1.
enum class Form {
    kShort,  // without them: llama.cpp's own programs before its pull request 31845
    kAsIs,   // as the weight has them: the Python package of llama.cpp
    kFour,   // four dims for every tensor: llama.cpp since that pull request (December 2026)
};

// A one-layer Qwen3 with a feed-forward size of `ffn`. With ffn 1, two of its matrices have one
// row.
ModelConfig tiny(int64_t ffn) {
    ModelConfig c;
    c.vocab_size = 8;
    c.hidden_size = 64;
    c.intermediate_size = ffn;
    c.num_hidden_layers = 1;
    c.num_attention_heads = 2;
    c.num_key_value_heads = 1;
    c.head_dim = 32;
    c.max_position_embeddings = 128;
    c.tie_word_embeddings = true;
    c.qk_norm = true;
    return c;
}

// The model as a GGUF file with F32 weights. `changed` holds other dims for some of them, `zeros`
// the keys (without "qwen3.") whose value is 0, `extra` the name of one more tensor.
std::vector<std::byte> gguf(const ModelConfig& c, Form form,
                            const std::map<std::string, Dims>& changed = {},
                            const std::set<std::string>& zeros = {},
                            const std::string& extra = "") {
    GgufBuilder b;
    b.kv_string("general.architecture", "qwen3");
    const std::vector<std::pair<std::string, int64_t>> counts = {
        {"block_count", c.num_hidden_layers},
        {"context_length", c.max_position_embeddings},
        {"embedding_length", c.hidden_size},
        {"feed_forward_length", c.intermediate_size},
        {"attention.head_count", c.num_attention_heads},
        {"attention.head_count_kv", c.num_key_value_heads},
        {"attention.key_length", c.head_dim},
        {"attention.value_length", c.head_dim}};
    for (const auto& [key, value] : counts) {
        b.kv_u32("qwen3." + key, zeros.contains(key) ? 0U : static_cast<uint32_t>(value));
    }
    const std::vector<std::pair<std::string, float>> numbers = {
        {"rope.freq_base", 1000000.0F}, {"attention.layer_norm_rms_epsilon", 1e-6F}};
    for (const auto& [key, value] : numbers) {
        b.kv_f32("qwen3." + key, zeros.contains(key) ? 0.0F : value);
    }
    b.min_dims = form == Form::kFour ? 4 : 0;
    for (const auto& weight : ulie::models::expected_weights(c)) {
        if (weight.name == "lm_head.weight") {
            continue;  // tied
        }
        const std::string name = ulie::models::gguf_tensor_name(weight.name);
        Dims ne(weight.shape.rbegin(), weight.shape.rend());
        if (const auto other = changed.find(name); other != changed.end()) {
            ne = other->second;
        }
        uint64_t nbytes = 4;
        for (const uint64_t d : ne) {
            nbytes *= d;
        }
        while (form == Form::kShort && ne.size() > 1 && ne.back() == 1) {
            ne.pop_back();
        }
        b.tensor({.name = name, .ne = std::move(ne), .nbytes = nbytes});
    }
    if (!extra.empty()) {
        b.tensor({.name = extra, .ne = {1}, .nbytes = 4});
    }
    return b.build();
}

Result<WeightStore> load(const std::vector<std::byte>& bytes, const ModelConfig& want) {
    const ulie::loader::testing::TempDir dir;
    ulie::loader::testing::write_file(dir / "m.gguf", bytes);
    ULIE_ASSIGN_OR_RETURN(const std::unique_ptr<GgufFile> file, GgufFile::open(dir / "m.gguf"));
    ULIE_ASSIGN_OR_RETURN(const ModelConfig config, ulie::models::gguf_model_config(*file));
    EXPECT_EQ(config.vocab_size, want.vocab_size);
    EXPECT_EQ(config.intermediate_size, want.intermediate_size);
    return WeightStore::load_gguf(config, *file);
}

TEST(GgufDims, EveryFormIsTheSameModel) {
    for (const int64_t ffn : {128, 1}) {
        const ModelConfig c = tiny(ffn);
        const auto want = load(gguf(c, Form::kAsIs), c);
        ASSERT_TRUE(want.ok()) << want.status().to_string();
        for (const Form form : {Form::kShort, Form::kFour}) {
            const auto got = load(gguf(c, form), c);
            ASSERT_TRUE(got.ok()) << "form " << static_cast<int>(form) << ", ffn " << ffn << ": "
                                  << got.status().to_string();
            EXPECT_EQ(got->bytes(), want->bytes());
            for (const auto& weight : ulie::models::expected_weights(c)) {
                if (weight.name == "lm_head.weight") {
                    continue;  // tied
                }
                std::size_t numel = 1;
                for (const int64_t d : weight.shape) {
                    numel *= static_cast<std::size_t>(d);
                }
                const float* a = want->find(weight.name);
                const float* b = got->find(weight.name);
                ASSERT_TRUE(a != nullptr && b != nullptr) << weight.name;
                EXPECT_EQ(std::memcmp(a, b, numel * sizeof(float)), 0) << weight.name;
            }
        }
    }
}

// Only outer dims of 1 mean nothing. A column is not a row, and every other size must match.
TEST(GgufDims, AWrongShapeIsRefusedInEveryForm) {
    struct Case {
        int64_t ffn;
        std::string name;
        Dims ne;
        std::string message;
    };

    const std::vector<Case> cases = {
        {1, "blk.0.ffn_up.weight", {63, 1}, "shape [63], expected [1, 64]"},
        {1, "blk.0.ffn_up.weight", {64, 2}, "shape [2, 64], expected [1, 64]"},
        {1, "blk.0.ffn_down.weight", {64, 1}, "shape [64], expected [64, 1]"},
        {128, "blk.0.ffn_up.weight", {128, 64}, "shape [64, 128], expected [128, 64]"},
        {128, "blk.0.ffn_up.weight", {64, 128, 2}, "shape [2, 128, 64], expected [128, 64]"},
        {128, "output_norm.weight", {1, 64}, "shape [64, 1], expected [64]"},
    };
    for (const Case& t : cases) {
        const ModelConfig c = tiny(t.ffn);
        for (const Form form : {Form::kShort, Form::kAsIs, Form::kFour}) {
            const auto got = load(gguf(c, form, {{t.name, t.ne}}), c);
            ASSERT_FALSE(got.ok()) << t.message;
            EXPECT_EQ(got.status().code(), ErrorCode::kInvalidArgument);
            const std::string m(got.status().message());
            EXPECT_NE(m.find("1 problem(s): " + t.name + ": " + t.message), std::string::npos) << m;
        }
    }
}

// The sizes of the model come from these keys, and some of them divide others: llama.cpp's pull
// request 35489 fixes a division by a 0 that came from a file.
TEST(GgufDims, ACountOfZeroIsRefused) {
    const ModelConfig c = tiny(128);
    ASSERT_TRUE(load(gguf(c, Form::kFour), c).ok());
    const std::vector<std::set<std::string>> cases = {
        {"block_count"},
        {"context_length"},
        {"embedding_length"},
        {"feed_forward_length"},
        {"attention.head_count"},
        {"attention.head_count_kv"},
        {"attention.head_count", "attention.head_count_kv"},
        {"attention.key_length", "attention.value_length"},
        {"rope.freq_base"},
        {"attention.layer_norm_rms_epsilon"},
    };
    for (const auto& zeros : cases) {
        const auto got = load(gguf(c, Form::kFour, {}, zeros), c);
        ASSERT_FALSE(got.ok()) << *zeros.begin();
        EXPECT_EQ(got.status().code(), ErrorCode::kOutOfRange)
            << *zeros.begin() << ": " << got.status().to_string();
    }
}

// As a C string, the name of the second tensor is the name of the first one, and one of the two
// would hide the other. Whole names are compared, so it is a tensor that the model does not have.
TEST(GgufDims, ANameWithANulByteIsAnotherName) {
    const ModelConfig c = tiny(128);
    const std::string name = std::string("output_norm.weight") + '\0';
    const auto got = load(gguf(c, Form::kFour, {}, {}, name), c);
    ASSERT_FALSE(got.ok());
    EXPECT_EQ(got.status().code(), ErrorCode::kInvalidArgument);
    const std::string m(got.status().message());
    EXPECT_NE(m.find("1 problem(s): output_norm.weight"), std::string::npos) << m;
    EXPECT_NE(m.find("unexpected"), std::string::npos) << m;
}

}  // namespace
