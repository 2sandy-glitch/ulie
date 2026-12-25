// SPDX-License-Identifier: Apache-2.0
// weight_store_test.cpp: FP32 widening of BF16/F16/F32 weights, unaligned sources, tied embeddings
// and the per-layer pointer view of WeightStore.

#include "models/cpu/weight_store.h"

#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <memory>
#include <numeric>
#include <random>
#include <span>
#include <string>
#include <utility>
#include <vector>

#include <gtest/gtest.h>

#include "loader_test_util.h"
#include "tiny_model_util.h"
#include "ulie/dtype.h"
#include "ulie/loader.h"
#include "ulie/model_config.h"
#include "ulie/model_weights.h"
#include "ulie/status.h"

namespace {

using ulie::DType;
using ulie::loader::TensorInfo;
using ulie::loader::WeightSource;
using ulie::loader::testing::Bytes;
using ulie::loader::testing::TempDir;
using ulie::models::ModelConfig;
using ulie::models::cpu::convert_tensor_to_f32;
using ulie::models::cpu::convert_tensor_to_half;
using ulie::models::cpu::WeightStore;
using ulie::models::cpu::testing::append;
using ulie::models::cpu::testing::values;
using ulie::models::cpu::testing::write_model;

ModelConfig tiny_config(bool tied) {
    ModelConfig c;
    c.architecture = "Qwen3ForCausalLM";
    c.vocab_size = 10;
    c.hidden_size = 8;
    c.intermediate_size = 16;
    c.num_hidden_layers = 2;
    c.num_attention_heads = 2;
    c.num_key_value_heads = 1;
    c.head_dim = 4;
    c.max_position_embeddings = 64;
    c.qk_norm = true;
    c.tie_word_embeddings = tied;
    return c;
}

TEST(ConvertTensor, WidensEveryDtypeFromUnalignedBytes) {
    const std::vector<float> want = values(37, 7);
    for (const DType dtype : {DType::kF32, DType::kBF16, DType::kF16}) {
        Bytes data(1);  // one leading byte: the tensor data starts at an odd address
        append(data, want, dtype);
        const TensorInfo info{.name = "t", .dtype = dtype, .shape = {37}};
        std::vector<float> got(37, -1.0F);
        const std::span<const std::byte> bytes(data.data() + 1, data.size() - 1);
        ASSERT_TRUE(convert_tensor_to_f32(info, bytes, got).ok()) << ulie::dtype_name(dtype);
        EXPECT_EQ(got, want) << ulie::dtype_name(dtype);
    }
}

TEST(ConvertTensor, RejectsWrongSizeAndIntegerDtypes) {
    Bytes data(8);
    std::vector<float> out(3);
    const TensorInfo f32{.name = "w", .dtype = DType::kF32, .shape = {2}};
    EXPECT_EQ(convert_tensor_to_f32(f32, data, out).code(), ulie::ErrorCode::kInvalidArgument);
    const TensorInfo i32{.name = "ids", .dtype = DType::kI32, .shape = {2}};
    std::vector<float> two(2);
    EXPECT_EQ(convert_tensor_to_f32(i32, data, two).code(), ulie::ErrorCode::kUnsupported);
}

// Straight to 16 bits (ST9): the result equals widening to FP32 and rounding, for every 16-bit
// pattern that is a number, from an odd address and for more elements than one internal chunk.
TEST(ConvertTensorToHalf, EqualsWideningThenRounding) {
    std::vector<uint16_t> patterns(65536);
    std::iota(patterns.begin(), patterns.end(), uint16_t{0});
    for (const DType from : {DType::kF32, DType::kBF16, DType::kF16}) {
        for (const DType to : {DType::kBF16, DType::kF16}) {
            SCOPED_TRACE(std::string(ulie::dtype_name(from)) + " to " +
                         std::string(ulie::dtype_name(to)));
            Bytes data(1);
            std::vector<uint16_t> want;
            for (const uint16_t p : patterns) {
                // F32 sources: the pattern as the top bits, with low bits set so rounding matters.
                const float v = from == DType::kF32
                                    ? std::bit_cast<float>((uint32_t{p} << 16U) | 0x9234U)
                                : from == DType::kBF16 ? ulie::bf16_bits_to_f32(p)
                                                       : ulie::f16_bits_to_f32(p);
                const uint16_t h =
                    to == DType::kBF16 ? ulie::f32_to_bf16_bits(v) : ulie::f32_to_f16_bits(v);
                const bool overflows =
                    to == DType::kF16 && std::isfinite(v) && (h & 0x7FFFU) == 0x7C00U;
                if (std::isnan(v) || overflows) {
                    continue;
                }
                want.push_back(h);
                std::array<std::byte, 4> raw{};
                if (from == DType::kF32) {
                    std::memcpy(raw.data(), &v, 4);
                } else {
                    std::memcpy(raw.data(), &p, 2);
                }
                data.insert(data.end(), raw.begin(),
                            raw.begin() + static_cast<std::ptrdiff_t>(ulie::dtype_size(from)));
            }
            ASSERT_GT(want.size(), 20000U);
            const TensorInfo info{.name = "t", .dtype = from, .shape = {}};
            std::vector<uint16_t> got(want.size());
            const std::span<const std::byte> bytes(data.data() + 1, data.size() - 1);
            const ulie::Status s = convert_tensor_to_half(info, bytes, to, got);
            ASSERT_TRUE(s.ok()) << s.to_string();
            EXPECT_EQ(got, want);
        }
    }
}

TEST(ConvertTensorToHalf, RefusesOverflowWrongSizeAndDtypes) {
    std::vector<uint16_t> out(2);
    Bytes data;
    append(data, {1.0F, 1.0e6F}, DType::kF32);
    const TensorInfo f32{.name = "big", .dtype = DType::kF32, .shape = {2}};
    const ulie::Status overflow = convert_tensor_to_half(f32, data, DType::kF16, out);
    EXPECT_EQ(overflow.code(), ulie::ErrorCode::kOutOfRange);  // would become infinity
    EXPECT_NE(overflow.message().find("big"), std::string::npos) << overflow.to_string();
    EXPECT_TRUE(convert_tensor_to_half(f32, data, DType::kBF16, out).ok());
    std::vector<uint16_t> three(3);
    EXPECT_EQ(convert_tensor_to_half(f32, data, DType::kBF16, three).code(),
              ulie::ErrorCode::kInvalidArgument);
    EXPECT_EQ(convert_tensor_to_half(f32, data, DType::kF32, out).code(),
              ulie::ErrorCode::kUnsupported);
    const TensorInfo i32{.name = "ids", .dtype = DType::kI32, .shape = {2}};
    EXPECT_EQ(convert_tensor_to_half(i32, data, DType::kBF16, out).code(),
              ulie::ErrorCode::kUnsupported);
}

TEST(WeightStore, LoadsEveryTensorAsF32AndFillsTheLayerView) {
    const TempDir dir;
    const ModelConfig config = tiny_config(/*tied=*/false);
    const auto written = write_model(config, dir / "model.safetensors", true);
    auto source = WeightSource::open_safetensors(dir.path());
    ASSERT_TRUE(source.ok()) << source.status().to_string();
    auto store = WeightStore::load(config, **source);
    ASSERT_TRUE(store.ok()) << store.status().to_string();
    std::size_t floats = 0;
    for (const auto& [name, want] : written) {
        const float* got = store->find(name);
        ASSERT_NE(got, nullptr) << name;
        EXPECT_EQ(reinterpret_cast<std::uintptr_t>(got) % 64, 0U) << name << " is not aligned";
        EXPECT_EQ(std::vector<float>(got, got + want.size()), want) << name;
        floats += want.size();
    }
    EXPECT_EQ(store->bytes(), floats * sizeof(float));
    const auto& w = store->weights();
    ASSERT_EQ(w.layers.size(), 2U);
    EXPECT_EQ(w.embed, store->find("model.embed_tokens.weight"));
    EXPECT_EQ(w.lm_head, store->find("lm_head.weight"));
    EXPECT_EQ(w.layers[1].q_norm, store->find("model.layers.1.self_attn.q_norm.weight"));
    EXPECT_EQ(w.layers[0].down_proj, store->find("model.layers.0.mlp.down_proj.weight"));
    EXPECT_EQ(w.layers[0].q_bias, nullptr);  // no attention_bias in this config
    EXPECT_EQ(w.layers[0].o_bias, nullptr);

    // Moving the store keeps every pointer valid.
    const float* embed = w.embed;
    const WeightStore moved = std::move(store).value();
    EXPECT_EQ(moved.weights().embed, embed);
}

TEST(WeightStore, TiedModelReadsTheEmbeddingAsLmHead) {
    const TempDir dir;
    const ModelConfig config = tiny_config(/*tied=*/true);
    // Qwen3-0.6B ships lm_head.weight although it is tied: it is not loaded.
    write_model(config, dir / "model.safetensors", true);
    auto source = WeightSource::open_safetensors(dir.path());
    ASSERT_TRUE(source.ok());
    auto store = WeightStore::load(config, **source);
    ASSERT_TRUE(store.ok()) << store.status().to_string();
    EXPECT_EQ(store->weights().lm_head, store->weights().embed);
    EXPECT_EQ(store->find("lm_head.weight"), nullptr);
}

TEST(WeightStore, RefusesInvalidWeights) {
    const TempDir dir;
    ModelConfig config = tiny_config(false);
    write_model(config, dir / "model.safetensors", true);
    auto source = WeightSource::open_safetensors(dir.path());
    ASSERT_TRUE(source.ok());
    config.intermediate_size = 12;  // every MLP shape is now wrong
    auto store = WeightStore::load(config, **source);
    ASSERT_FALSE(store.ok());
    EXPECT_EQ(store.status().code(), ulie::ErrorCode::kInvalidArgument);
    EXPECT_NE(store.status().message().find("mlp.gate_proj"), std::string::npos);
}

}  // namespace
