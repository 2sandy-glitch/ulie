// SPDX-License-Identifier: Apache-2.0
// quality_test.cpp: the reference and comparison passes on a tiny random model (T50): a model
// against itself, a damaged one, INT8 weights, other batch sizes, and what must be refused.

#include "quality.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include <gtest/gtest.h>

#include "loader_test_util.h"
#include "tiny_model_util.h"
#include "ulie/dtype.h"
#include "ulie/loader.h"
#include "ulie/model_config.h"

#if defined(ULIE_WITH_CUDA)
#define ULIE_TEST_GPU "cuda:0"  // NOLINT(cppcoreguidelines-macro-usage)
#elif defined(ULIE_WITH_HIP)
#define ULIE_TEST_GPU "hip:0"  // NOLINT(cppcoreguidelines-macro-usage)
#endif

namespace {

using ulie::DType;
using ulie::ErrorCode;
using ulie::Result;
using ulie::Status;
using ulie::loader::WeightSource;
using ulie::loader::testing::TempDir;
using ulie::loader::testing::write_text;
using ulie::quality::ChunkPlan;
using ulie::quality::cut_text;
using ulie::quality::DeviceModel;
using ulie::quality::PositionScore;
using ulie::quality::ReferenceFile;
using ulie::quality::summarize;
using ulie::quality::Summary;

constexpr std::size_t kVocab = 64;

std::string config_text(int layers) {
    return R"({"architectures": ["Qwen3ForCausalLM"], "model_type": "qwen3",
  "vocab_size": 64, "hidden_size": 32, "intermediate_size": 48, "num_hidden_layers": )" +
           std::to_string(layers) + R"(,
  "num_attention_heads": 4, "num_key_value_heads": 2, "head_dim": 8,
  "max_position_embeddings": 64, "rms_norm_eps": 1e-6, "rope_theta": 10000.0,
  "tie_word_embeddings": false, "torch_dtype": "float32", "eos_token_id": 2})";
}

class QualityPasses : public ::testing::Test {
protected:
    void SetUp() override {
        make_model("model", 2);
        std::vector<int32_t> text(400);
        for (std::size_t i = 0; i < text.size(); ++i) {
            text[i] = static_cast<int32_t>((i * i + 7 * i) % kVocab);
        }
        auto plan = cut_text(text, {}, kVocab, 40, 20, 6);
        ASSERT_TRUE(plan.ok()) << plan.status().to_string();
        plan_ = std::move(plan).value();
    }

    void make_model(const std::string& name, int layers) {
        std::filesystem::create_directory(dir_ / name);
        write_text(dir_ / name / "config.json", config_text(layers));
        const auto config = ulie::models::parse_model_config(config_text(layers));
        ASSERT_TRUE(config.ok());
        ulie::models::cpu::testing::write_model(*config, dir_ / name / "model.safetensors", true);
    }

    [[nodiscard]] Result<std::unique_ptr<DeviceModel>> load(DType weights, std::size_t batch,
                                                            const std::string& name = "model",
                                                            const std::string& device = "cpu",
                                                            const std::string& impl = "") {
        return DeviceModel::load({.model_dir = dir_ / name,
                                  .model_id = {},
                                  .device = device,
                                  .weights = weights,
                                  .chunk_tokens = 40,
                                  .batch = batch,
                                  .force_impl = impl});
    }

    Result<ReferenceFile> reference(double rest_mass = 1e-3, std::size_t batch = 16,
                                    DType weights = DType::kF32, const std::string& device = "cpu",
                                    const std::string& impl = "") {
        ULIE_ASSIGN_OR_RETURN(const auto model, load(weights, batch, "model", device, impl));
        ULIE_RETURN_IF_ERROR(write_reference(*model, plan_, batch, rest_mass, {{"name", "t"}},
                                             "test", dir_ / "ref.safetensors"));
        return ReferenceFile::open(dir_ / "ref.safetensors");
    }

    TempDir dir_;
    ChunkPlan plan_;
};

TEST_F(QualityPasses, AModelAgainstItselfIsZero) {
    for (const DType weights : {DType::kF32, DType::kBF16, DType::kI8}) {
        const auto ref = reference(1e-3, 16, weights);
        ASSERT_TRUE(ref.ok()) << ref.status().to_string();
        const auto model = load(weights, 16);
        ASSERT_TRUE(model.ok());
        const auto scores = compare(**model, *ref, 16);
        ASSERT_TRUE(scores.ok()) << scores.status().to_string();
        const Summary s = summarize(*scores, plan_.chunks());
        EXPECT_EQ(s.positions, 6U * 20U);
        EXPECT_EQ(s.kl_max, 0.0);
        EXPECT_EQ(s.agreement(), 1.0);
        EXPECT_EQ(s.nll_change.mean, 0.0);
        EXPECT_EQ(s.reference_perplexity, s.candidate_perplexity);
    }
}

// The scored rows are the model's own: the logits of each prefix run alone.
TEST_F(QualityPasses, RowsBelongToTheirTokens) {
    const auto model = load(DType::kF32, 7);
    ASSERT_TRUE(model.ok());
    const auto oracle = ulie::models::cpu::LlamaCpuModel::load(dir_ / "model", nullptr);
    ASSERT_TRUE(oracle.ok());
    std::size_t position = 0;
    const auto check = [&](std::span<const float> logits, int32_t next) -> Status {
        const std::size_t length = plan_.first_scored + (position % plan_.scored_per_chunk());
        const auto chunk = plan_.chunk(position / plan_.scored_per_chunk());
        ++position;
        EXPECT_EQ(next, chunk[length]);
        auto cache = oracle->new_cache(length);
        std::vector<float> want(kVocab);
        ULIE_RETURN_IF_ERROR(oracle->forward(chunk.first(length), cache, want));
        float scale = 1.0F;
        for (const float x : want) {
            scale = std::max(scale, std::fabs(x));
        }
        for (std::size_t i = 0; i < want.size(); ++i) {
            EXPECT_NEAR(logits[i], want[i], 1e-4F * scale);
        }
        return {};
    };
    const Status s = for_each_row(**model, plan_, 7, check);
    EXPECT_TRUE(s.ok()) << s.to_string();
    EXPECT_EQ(position, plan_.positions());
}

TEST_F(QualityPasses, ADamagedModelIsNoticed) {
    const auto ref = reference();
    ASSERT_TRUE(ref.ok()) << ref.status().to_string();
    // Negates a quarter of one projection's bytes' sign bits: still a valid file.
    make_model("damaged", 2);
    {
        const auto file = WeightSource::open_safetensors(dir_ / "damaged");
        ASSERT_TRUE(file.ok());
        const auto* t = (*file)->find("model.layers.1.mlp.down_proj.weight");
        ASSERT_NE(t, nullptr);
        const std::size_t elem = ulie::dtype_size(t->dtype);
        std::fstream f(dir_ / "damaged" / "model.safetensors",
                       std::ios::binary | std::ios::in | std::ios::out);
        for (std::size_t at = elem - 1; at < t->nbytes / 4; at += elem) {
            const auto pos = static_cast<std::streamoff>(t->offset + at);
            f.seekg(pos);
            const int byte = f.get();
            f.seekp(pos);
            f.put(static_cast<char>(byte ^ 0x80));
        }
    }
    const auto damaged = load(DType::kF32, 16, "damaged");
    ASSERT_TRUE(damaged.ok()) << damaged.status().to_string();
    const auto bad = compare(**damaged, *ref, 16);
    ASSERT_TRUE(bad.ok());
    const auto int8 = load(DType::kI8, 16);
    ASSERT_TRUE(int8.ok()) << int8.status().to_string();
    const auto rounded = compare(**int8, *ref, 16);
    ASSERT_TRUE(rounded.ok());
    const Summary worse = summarize(*bad, plan_.chunks());
    const Summary slight = summarize(*rounded, plan_.chunks());
    EXPECT_GT(slight.kl.mean, 0.0);
    EXPECT_GT(worse.kl.mean, 20.0 * slight.kl.mean);
    EXPECT_LT(worse.agreement(), slight.agreement());
}

TEST_F(QualityPasses, LumpingTheRestOnlyLowersTheDivergence) {
    const auto int8 = load(DType::kI8, 16);
    ASSERT_TRUE(int8.ok());
    const auto mean = [&](double rest_mass) {
        const auto ref = reference(rest_mass);
        EXPECT_TRUE(ref.ok());
        const auto scores = compare(**int8, *ref, 16);
        EXPECT_TRUE(scores.ok());
        return summarize(*scores, plan_.chunks()).kl.mean;
    };
    const double exact = mean(0.0);
    const double kept = mean(1e-3);
    EXPECT_LE(kept, exact);
    EXPECT_NEAR(kept, exact, 0.01 * exact);
}

// A GEMM that computes each row by itself makes the batch size invisible, bit for bit. BLAS picks
// its kernels by size, so there the last bits move and the scores differ by rounding only.
TEST_F(QualityPasses, BatchSizeChangesNothingButRounding) {
    for (const auto& [impl, limit] : {std::pair{"gemm:blocked", 0.0}, std::pair{"", 1e-7}}) {
        const auto ref = reference(1e-3, 39, DType::kF32, "cpu", impl);
        ASSERT_TRUE(ref.ok()) << ref.status().to_string();
        for (const std::size_t batch : {1U, 7U, 16U, 64U}) {
            const auto model = load(DType::kF32, batch, "model", "cpu", impl);
            ASSERT_TRUE(model.ok());
            const auto scores = compare(**model, *ref, batch);
            ASSERT_TRUE(scores.ok());
            const Summary s = summarize(*scores, plan_.chunks());
            EXPECT_LE(s.kl_max, limit) << impl << " batch " << batch;
            EXPECT_EQ(s.agreement(), 1.0) << impl << " batch " << batch;
        }
    }
}

TEST_F(QualityPasses, RefusesWhatDoesNotMatch) {
    const auto ref = reference();
    ASSERT_TRUE(ref.ok());
    make_model("deeper", 3);
    const auto deeper = load(DType::kF32, 16, "deeper");
    ASSERT_TRUE(deeper.ok());
    const auto scores = compare(**deeper, *ref, 16);
    EXPECT_EQ(scores.status().code(), ErrorCode::kInvalidArgument);
    EXPECT_NE(scores.status().message().find("another model"), std::string_view::npos);

    EXPECT_EQ(load(DType::kF32, 0).status().code(), ErrorCode::kInvalidArgument);
    EXPECT_EQ(load(DType::kI32, 16).status().code(), ErrorCode::kUnsupported);
    EXPECT_EQ(load(DType::kF32, 16, "model", "cuda:99").status().code(), ErrorCode::kUnsupported);
    EXPECT_EQ(load(DType::kF32, 16, "model", "cpu", "no-such-op:x").status().code(),
              ErrorCode::kInvalidArgument);
    const auto too_long = DeviceModel::load({.model_dir = dir_ / "model",
                                             .model_id = {},
                                             .device = "cpu",
                                             .weights = DType::kF32,
                                             .chunk_tokens = 65,
                                             .batch = 16,
                                             .force_impl = {}});
    EXPECT_EQ(too_long.status().code(), ErrorCode::kInvalidArgument);
}

TEST_F(QualityPasses, TheReportSaysHowToRepeatTheRun) {
    const auto ref = reference();
    ASSERT_TRUE(ref.ok());
    const auto model = load(DType::kI8, 16);
    ASSERT_TRUE(model.ok());
    const auto scores = compare(**model, *ref, 16);
    ASSERT_TRUE(scores.ok());
    const nlohmann::json r = make_report(**model, *ref, summarize(*scores, plan_.chunks()), "pc-0");
    EXPECT_EQ(r["text"]["name"], "t");
    EXPECT_EQ(r["chunk_tokens"], 40);
    EXPECT_EQ(r["first_scored"], 20);
    EXPECT_EQ(r["reference"]["weights"], "f32");
    EXPECT_EQ(r["reference"]["machine_label"], "test");
    EXPECT_EQ(r["reference"]["rest_mass"], 1e-3);
    EXPECT_EQ(r["reference"]["file_sha256"], ref->sha256());
    EXPECT_EQ(r["candidate"]["weights"], "int8");
    EXPECT_EQ(r["candidate"]["machine_label"], "pc-0");
    EXPECT_EQ(r["candidate"]["model"]["id"], "model");
    EXPECT_EQ(r["candidate"]["batch"], 16);
    EXPECT_EQ(r["result"]["positions"], 120);
    EXPECT_EQ(r.dump().find(dir_.path().string()), std::string::npos) << "a local path leaked";
}

TEST_F(QualityPasses, ModelNameAndRevisionComeFromTheCacheFolder) {
    const auto config = ulie::models::parse_model_config(config_text(2));
    ASSERT_TRUE(config.ok());
    const auto snapshot = dir_ / "models--org--some-model" / "snapshots" / "abc123";
    std::filesystem::create_directories(snapshot);
    write_text(snapshot / "config.json", config_text(2));
    const auto m = ulie::quality::describe_model(snapshot / "", "", *config);
    ASSERT_TRUE(m.ok()) << m.status().to_string();
    EXPECT_EQ((*m)["id"], "org/some-model");
    EXPECT_EQ((*m)["revision"], "abc123");
}

TEST(CutText, SpreadsChunksOverTheText) {
    std::vector<int32_t> text(103);
    for (std::size_t i = 0; i < text.size(); ++i) {
        text[i] = static_cast<int32_t>(i);
    }
    const auto p = cut_text(text, std::vector<int32_t>{200}, 256, 11, 5, 4);
    ASSERT_TRUE(p.ok()) << p.status().to_string();
    ASSERT_EQ(p->chunks(), 4U);
    for (std::size_t c = 0; c < 4; ++c) {
        EXPECT_EQ(p->chunk(c)[0], 200);  // BOS
        EXPECT_EQ(p->chunk(c)[1], static_cast<int32_t>(31 * c));
        EXPECT_EQ(p->chunk(c)[10], static_cast<int32_t>((31 * c) + 9));
    }
    EXPECT_EQ(cut_text(text, {}, 256, 10, 5, 0)->chunks(), 10U);  // all that fit
    EXPECT_FALSE(cut_text(text, {}, 256, 10, 5, 11).ok());        // would overlap
    EXPECT_FALSE(cut_text(text, {}, 100, 10, 5, 0).ok());         // ids outside the vocabulary
    EXPECT_FALSE(cut_text({}, {}, 256, 10, 5, 0).ok());
}

#ifdef ULIE_TEST_GPU
// The GPU against the CPU model with the same rounded weights, in steps that use the direct INT8
// kernel (16 tokens) and steps that widen the weights (39). ULIE's own GEMM is forced: a vendor
// GEMM with 16-bit weights, which INT8 models keep for the LM head, also rounds the activations,
// and the CPU does not. What is left is FP32 rounding: logits at most d apart give a KL of at most
// d * d / 2, so the limit allows 1.4e-4. Skips without a GPU.
TEST_F(QualityPasses, GpuAgreesWithTheCpu) {
    for (const DType weights : {DType::kF32, DType::kBF16, DType::kI8}) {
        const auto ref = reference(1e-3, 16, weights);
        ASSERT_TRUE(ref.ok());
        for (const std::size_t batch : {16U, 64U}) {
            const auto model = load(weights, batch, "model", ULIE_TEST_GPU, "gemm:generic");
            if (!model.ok() && model.status().code() == ErrorCode::kUnsupported) {
                GTEST_SKIP() << model.status().to_string();
            }
            ASSERT_TRUE(model.ok()) << model.status().to_string();
            const auto scores = compare(**model, *ref, batch);
            ASSERT_TRUE(scores.ok()) << scores.status().to_string();
            const double worst = summarize(*scores, plan_.chunks()).kl_max;
            EXPECT_LT(worst, 1e-8) << ulie::dtype_name(weights) << " batch " << batch;
        }
    }
}

// The usual kernels, as in a real run.
TEST_F(QualityPasses, AGpuModelAgainstItselfIsZero) {
    for (const DType weights : {DType::kF32, DType::kBF16, DType::kI8}) {
        const auto ref = reference(1e-3, 16, weights, ULIE_TEST_GPU);
        if (!ref.ok() && ref.status().code() == ErrorCode::kUnsupported) {
            GTEST_SKIP() << ref.status().to_string();
        }
        ASSERT_TRUE(ref.ok()) << ref.status().to_string();
        const auto model = load(weights, 16, "model", ULIE_TEST_GPU);
        ASSERT_TRUE(model.ok()) << model.status().to_string();
        const auto scores = compare(**model, *ref, 16);
        ASSERT_TRUE(scores.ok()) << scores.status().to_string();
        const Summary s = summarize(*scores, plan_.chunks());
        EXPECT_EQ(s.kl_max, 0.0) << ulie::dtype_name(weights);
        EXPECT_EQ(s.agreement(), 1.0) << ulie::dtype_name(weights);
    }
}
#endif

}  // namespace
