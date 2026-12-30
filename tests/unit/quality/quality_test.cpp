// SPDX-License-Identifier: Apache-2.0
// quality_test.cpp: the reference and comparison passes on a tiny random model (T50): a model
// against itself, a damaged one, INT8 weights, a GPTQ checkpoint and a GGUF file against their
// float twins, other batch sizes, and what must be refused.

#include "quality.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include <gtest/gtest.h>

#include "gguf_test_util.h"
#include "int4_test_util.h"
#include "loader_test_util.h"
#include "models/gguf_model.h"
#include "tiny_model_util.h"
#include "ulie/dtype.h"
#include "ulie/gguf.h"
#include "ulie/loader.h"
#include "ulie/model_config.h"
#include "ulie/model_weights.h"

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

std::string config_text(int layers, const std::string& more = "") {
    return R"({"architectures": ["Qwen3ForCausalLM"], "model_type": "qwen3",
  "vocab_size": 64, "hidden_size": 32, "intermediate_size": 48, "num_hidden_layers": )" +
           std::to_string(layers) + R"(,
  "num_attention_heads": 4, "num_key_value_heads": 2, "head_dim": 8,
  "max_position_embeddings": 64, "rms_norm_eps": 1e-6, "rope_theta": 10000.0,
  "tie_word_embeddings": false, "torch_dtype": "float32", "eos_token_id": 2)" +
           more + "}";
}

constexpr const char* kGptq =
    R"(, "quantization_config": {"quant_method": "gptq", "bits": 4, "group_size": 32,
  "sym": false, "desc_act": false})";

class QualityPasses : public ::testing::Test {
protected:
    void SetUp() override {
        make_model("model", 2);
        make_int4_and_twin();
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

    // "int4", a GPTQ checkpoint, and "twin", the FP32 values of the same codes. Everything else in
    // them is the same, and exact in 16 bits.
    void make_int4_and_twin() {
        const auto config = ulie::models::parse_model_config(config_text(2));
        ASSERT_TRUE(config.ok());
        std::vector<ulie::models::testing::StTensor> packed;
        std::vector<ulie::models::testing::StTensor> floats;
        uint32_t seed = 1;
        for (const auto& t : ulie::models::expected_weights(*config)) {
            ++seed;
            const auto rows = static_cast<std::size_t>(t.shape[0]);
            const std::size_t cols = t.shape.size() > 1 ? static_cast<std::size_t>(t.shape[1]) : 1;
            if (!t.name.ends_with("_proj.weight")) {
                packed.push_back(ulie::models::testing::f16(
                    t.name, t.shape, ulie::models::cpu::testing::values(rows * cols, seed)));
                floats.push_back(packed.back());
                continue;
            }
            const auto p = ulie::models::testing::random_int4(rows, cols, 32, seed, 1, false);
            const std::string module = t.name.substr(0, t.name.size() - 7);
            const auto parts = ulie::models::testing::gptq_tensors(module, p, 1);
            packed.insert(packed.end(), parts.begin(), parts.end());
            floats.push_back(ulie::models::testing::f32(t.name, t.shape, p.weight()));
        }
        const auto write = [&](const char* name, const std::string& text, const auto& tensors) {
            std::filesystem::create_directory(dir_ / name);
            write_text(dir_ / name / "config.json", text);
            ulie::models::testing::write_st(dir_ / name / "model.safetensors", tensors);
        };
        write("int4", config_text(2, kGptq), packed);
        write("twin", config_text(2), floats);
    }

    // `name`.gguf with the tensors of the model folder `name`, each in the type it has there.
    void make_gguf(const std::string& name) {
        ulie::loader::testing::GgufBuilder b;
        b.kv_string("general.architecture", "qwen3");
        b.kv_u32("qwen3.block_count", 2);
        b.kv_u32("qwen3.context_length", 64);
        b.kv_u32("qwen3.embedding_length", 32);
        b.kv_u32("qwen3.feed_forward_length", 48);
        b.kv_u32("qwen3.attention.head_count", 4);
        b.kv_u32("qwen3.attention.head_count_kv", 2);
        b.kv_u32("qwen3.attention.key_length", 8);
        b.kv_u32("qwen3.attention.value_length", 8);
        b.kv_f32("qwen3.rope.freq_base", 10000.0F);
        b.kv_f32("qwen3.attention.layer_norm_rms_epsilon", 1e-6F);
        b.kv_u32("tokenizer.ggml.eos_token_id", 2);
        const auto file = WeightSource::open_safetensors(dir_ / name);
        ASSERT_TRUE(file.ok()) << file.status().to_string();
        for (const auto& t : (*file)->tensors()) {
            const auto bytes = (*file)->bytes(t);
            const auto type = t.dtype == DType::kF32   ? ulie::loader::GgmlType::kF32
                              : t.dtype == DType::kF16 ? ulie::loader::GgmlType::kF16
                                                       : ulie::loader::GgmlType::kBF16;
            b.tensor({.name = ulie::models::gguf_tensor_name(t.name),
                      .ne = {t.shape.rbegin(), t.shape.rend()},
                      .type = static_cast<uint32_t>(type),
                      .nbytes = bytes.size(),
                      .data = {bytes.begin(), bytes.end()}});
        }
        ulie::loader::testing::write_file(dir_ / (name + ".gguf"), b.build());
    }

    // The folder that holds a model for this weight type.
    static std::string folder(DType weights) { return weights == DType::kI4 ? "int4" : "model"; }

    [[nodiscard]] Result<std::unique_ptr<DeviceModel>> load(std::optional<DType> weights,
                                                            std::size_t batch,
                                                            const std::string& name = "model",
                                                            const std::string& device = "cpu",
                                                            const std::string& impl = "") {
        return DeviceModel::load({.model = dir_ / name,
                                  .model_id = {},
                                  .device = device,
                                  .weights = weights,
                                  .chunk_tokens = 40,
                                  .batch = batch,
                                  .force_impl = impl});
    }

    Result<ReferenceFile> reference(double rest_mass = 1e-3, std::size_t batch = 16,
                                    DType weights = DType::kF32, const std::string& device = "cpu",
                                    const std::string& impl = "", const std::string& name = "") {
        ULIE_ASSIGN_OR_RETURN(
            const auto model,
            load(weights, batch, name.empty() ? folder(weights) : name, device, impl));
        ULIE_RETURN_IF_ERROR(write_reference(*model, plan_, batch, rest_mass, {{"name", "t"}},
                                             "test", dir_ / "ref.safetensors"));
        return ReferenceFile::open(dir_ / "ref.safetensors");
    }

    TempDir dir_;
    ChunkPlan plan_;
};

TEST_F(QualityPasses, AModelAgainstItselfIsZero) {
    for (const DType weights : {DType::kF32, DType::kBF16, DType::kI8, DType::kI4}) {
        const auto ref = reference(1e-3, 16, weights);
        ASSERT_TRUE(ref.ok()) << ref.status().to_string();
        const auto model = load(weights, 16, folder(weights));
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

// A code minus its zero point, times an FP16 scale, is exact in FP32.
TEST_F(QualityPasses, AGptqCheckpointEqualsItsFloatTwin) {
    const auto ref = reference(1e-3, 16, DType::kF32, "cpu", "", "twin");
    ASSERT_TRUE(ref.ok()) << ref.status().to_string();
    const auto model = load(DType::kI4, 16, "int4");
    ASSERT_TRUE(model.ok()) << model.status().to_string();
    EXPECT_EQ((*model)->about()["weights"], "int4");
    const auto scores = compare(**model, *ref, 16);
    ASSERT_TRUE(scores.ok()) << scores.status().to_string();
    const Summary s = summarize(*scores, plan_.chunks());
    EXPECT_EQ(s.kl_max, 0.0);
    EXPECT_EQ(s.agreement(), 1.0);
}

// The file says how each tensor is stored; the report repeats it and names the file.
TEST_F(QualityPasses, AGgufFileEqualsItsSafetensorsTwin) {
    make_gguf("model");
    const auto ref = reference();
    ASSERT_TRUE(ref.ok()) << ref.status().to_string();
    const auto model = load(std::nullopt, 16, "model.gguf");
    ASSERT_TRUE(model.ok()) << model.status().to_string();
    const auto scores = compare(**model, *ref, 16);
    ASSERT_TRUE(scores.ok()) << scores.status().to_string();
    EXPECT_EQ(summarize(*scores, plan_.chunks()).kl_max, 0.0);

    const nlohmann::json about = (*model)->about();
    EXPECT_EQ(about["weights"], "gguf (8 F32, 8 F16, 9 BF16)");
    EXPECT_EQ(about["model"]["id"], "model.gguf");
    EXPECT_EQ(about["model"]["file_sha256"], *ulie::loader::sha256_file(dir_ / "model.gguf"));
    EXPECT_EQ(about.dump().find(dir_.path().string()), std::string::npos) << "a local path leaked";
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
    const auto too_long = DeviceModel::load({.model = dir_ / "model",
                                             .model_id = {},
                                             .device = "cpu",
                                             .weights = DType::kF32,
                                             .chunk_tokens = 65,
                                             .batch = 16,
                                             .force_impl = {}});
    EXPECT_EQ(too_long.status().code(), ErrorCode::kInvalidArgument);
}

// A report must not call a model by a weight type that it does not have.
TEST_F(QualityPasses, RefusesAWeightTypeThatIsNotInTheModel) {
    make_gguf("model");
    const auto expect_refused = [&](std::optional<DType> weights, const std::string& name,
                                    const std::string& device, ErrorCode code,
                                    const std::string& says) {
        const Status s = load(weights, 16, name, device).status();
        EXPECT_EQ(s.code(), code) << name << ": " << s.to_string();
        EXPECT_NE(s.message().find(says), std::string_view::npos) << name << ": " << s.to_string();
    };
    constexpr ErrorCode kBad = ErrorCode::kInvalidArgument;
    for (const DType other : {DType::kF32, DType::kBF16, DType::kI8}) {
        expect_refused(other, "int4", "cpu", kBad, "--weights int4");
    }
    expect_refused(DType::kI4, "model", "cpu", kBad, "GPTQ or AWQ");
    expect_refused(DType::kF16, "model.gguf", "cpu", kBad, "--weights gguf");
    expect_refused(std::nullopt, "model", "cpu", kBad, "a GGUF file");
    expect_refused(std::nullopt, "model.gguf", "cuda:0", ErrorCode::kUnsupported, "CPU");
    write_text(dir_ / "text.gguf", "not a model");
    EXPECT_FALSE(load(std::nullopt, 16, "text.gguf").ok());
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
    // A folder may hold several GGUF files, so the name of the file is a part of the id.
    make_gguf("model");
    std::filesystem::copy_file(dir_ / "model.gguf", snapshot / "some-Q8_0.gguf");
    const auto gguf = ulie::quality::describe_model(snapshot / "some-Q8_0.gguf", "", *config);
    ASSERT_TRUE(gguf.ok()) << gguf.status().to_string();
    EXPECT_EQ((*gguf)["id"], "org/some-model/some-Q8_0.gguf");
    EXPECT_EQ((*gguf)["revision"], "abc123");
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
// The GPU against the CPU model with the same rounded weights, in steps that use the direct INT8 or
// INT4 kernel (16 tokens) and steps that widen the weights (39). ULIE's own GEMM is forced: a
// vendor GEMM with 16-bit weights, which these models keep for the LM head, also rounds the
// activations, and the CPU does not. What is left is FP32 rounding: logits at most d apart give a
// KL of at most d * d / 2, so the limit allows 1.4e-4. Skips without a GPU.
TEST_F(QualityPasses, GpuAgreesWithTheCpu) {
    for (const DType weights : {DType::kF32, DType::kBF16, DType::kI8, DType::kI4}) {
        const auto ref = reference(1e-3, 16, weights);
        ASSERT_TRUE(ref.ok());
        for (const std::size_t batch : {16U, 64U}) {
            const auto model = load(weights, batch, folder(weights), ULIE_TEST_GPU, "gemm:generic");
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
    for (const DType weights : {DType::kF32, DType::kBF16, DType::kI8, DType::kI4}) {
        const auto ref = reference(1e-3, 16, weights, ULIE_TEST_GPU);
        if (!ref.ok() && ref.status().code() == ErrorCode::kUnsupported) {
            GTEST_SKIP() << ref.status().to_string();
        }
        ASSERT_TRUE(ref.ok()) << ref.status().to_string();
        const auto model = load(weights, 16, folder(weights), ULIE_TEST_GPU);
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
