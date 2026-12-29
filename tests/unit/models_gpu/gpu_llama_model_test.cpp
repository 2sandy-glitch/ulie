// SPDX-License-Identifier: Apache-2.0
// gpu_llama_model_test.cpp: GpuLlamaModel (T25) against its CPU twin, LlamaCpuModel, on tiny
// random checkpoints that hold every optional tensor the family has: QK-norm (Qwen3), q/k/v bias
// (Qwen2), q/k/v/o bias with Llama 3 RoPE scaling and tied embeddings (Llama), and the plain
// Llama 3 shape. The golden models
// cannot cover these: the tiny Qwen2.5 golden's biases are all zero, so a dropped bias passes it.
//
// Each test step mixes a long prefill chunk (several prefill tiles) of one sequence with a decode
// token of another, the batch shape the engine builds. Logits and every traced activation must be
// within a small bound of the CPU (the same FP32 maths in another summation order). Also: the
// decode kernel path (every sequence one token), error codes, and the limits. Skips without a GPU.

#include "models/gpu/gpu_llama_model.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <memory>
#include <numeric>
#include <span>
#include <string>
#include <string_view>
#include <tuple>
#include <utility>
#include <vector>

#include <gtest/gtest.h>

#include "backends/cpu/attention/paged_kv.h"
#include "gpu_device.h"
#include "loader_test_util.h"
#include "models/cpu/llama_cpu_model.h"
#include "models/quantize_q8.h"
#include "ops/device.h"
#include "ops/ops_registry.h"
#include "tiny_model_util.h"
#include "ulie/dtype.h"
#include "ulie/log.h"
#include "ulie/model_config.h"
#include "ulie/model_weights.h"
#include "ulie/status.h"

namespace {

using ulie::loader::testing::TempDir;
using ulie::loader::testing::write_text;
using ulie::models::cpu::LlamaCpuModel;
using ulie::models::cpu::PagedBatch;
using ulie::models::cpu::TraceFn;
using ulie::models::cpu::TracePoint;
using ulie::models::gpu::GpuLlamaModel;
using ulie::models::gpu::GpuModelLimits;

// vocab 64, hidden 32, 2 layers, 4 heads of 8 over 2 KV heads, MLP 48.
constexpr const char* kQwen3 = R"({
  "architectures": ["Qwen3ForCausalLM"], "model_type": "qwen3",
  "vocab_size": 64, "hidden_size": 32, "intermediate_size": 48, "num_hidden_layers": 2,
  "num_attention_heads": 4, "num_key_value_heads": 2, "head_dim": 8,
  "max_position_embeddings": 128, "rms_norm_eps": 1e-6, "rope_theta": 10000.0,
  "tie_word_embeddings": false, "torch_dtype": "float32", "eos_token_id": 2
})";
constexpr const char* kQwen2 = R"({
  "architectures": ["Qwen2ForCausalLM"], "model_type": "qwen2",
  "vocab_size": 64, "hidden_size": 32, "intermediate_size": 48, "num_hidden_layers": 2,
  "num_attention_heads": 4, "num_key_value_heads": 2,
  "max_position_embeddings": 128, "rms_norm_eps": 1e-6, "rope_theta": 1000000.0,
  "tie_word_embeddings": false, "torch_dtype": "float32", "eos_token_id": 2
})";
constexpr const char* kLlama = R"({
  "architectures": ["LlamaForCausalLM"], "model_type": "llama",
  "vocab_size": 64, "hidden_size": 32, "intermediate_size": 48, "num_hidden_layers": 2,
  "num_attention_heads": 4, "num_key_value_heads": 2, "attention_bias": true,
  "max_position_embeddings": 128, "rms_norm_eps": 1e-5, "rope_theta": 500000.0,
  "rope_scaling": {"rope_type": "llama3", "factor": 8.0, "low_freq_factor": 1.0,
                   "high_freq_factor": 4.0, "original_max_position_embeddings": 16},
  "tie_word_embeddings": true, "torch_dtype": "float32", "eos_token_id": 2
})";

// The plain Llama 3 shape: no bias, no RoPE scaling, untied.
constexpr const char* kLlamaPlain = R"({
  "architectures": ["LlamaForCausalLM"], "model_type": "llama",
  "vocab_size": 64, "hidden_size": 32, "intermediate_size": 48, "num_hidden_layers": 2,
  "num_attention_heads": 4, "num_key_value_heads": 2,
  "max_position_embeddings": 128, "rms_norm_eps": 1e-5, "rope_theta": 500000.0,
  "tie_word_embeddings": false, "torch_dtype": "float32", "eos_token_id": 2
})";

// Sliding windows (T38): Qwen2 with a window on layer 1 only, Mistral with one on every layer.
// Both are shorter than the test's contexts, so an ignored or misplaced window fails.
constexpr const char* kQwen2Window = R"({
  "architectures": ["Qwen2ForCausalLM"], "model_type": "qwen2",
  "vocab_size": 64, "hidden_size": 32, "intermediate_size": 48, "num_hidden_layers": 2,
  "num_attention_heads": 4, "num_key_value_heads": 2,
  "use_sliding_window": true, "sliding_window": 3, "max_window_layers": 1,
  "max_position_embeddings": 128, "rms_norm_eps": 1e-6, "rope_theta": 1000000.0,
  "tie_word_embeddings": false, "torch_dtype": "float32", "eos_token_id": 2
})";
constexpr const char* kMistral = R"({
  "architectures": ["MistralForCausalLM"], "model_type": "mistral",
  "vocab_size": 64, "hidden_size": 32, "intermediate_size": 48, "num_hidden_layers": 2,
  "num_attention_heads": 4, "num_key_value_heads": 2, "sliding_window": 5,
  "max_position_embeddings": 128, "rms_norm_eps": 1e-5, "rope_theta": 10000.0,
  "tie_word_embeddings": false, "torch_dtype": "float32", "eos_token_id": 2
})";

constexpr GpuModelLimits kLimits{
    .max_tokens = 64, .max_seqs = 4, .max_blocks_per_seq = 16, .num_blocks = 32, .block_size = 4};

// max |a - b| <= 5e-5 * max(1, max |b|): FP32 in another summation order. Measured on the plain
// Llama checkpoint (residual stream near 1200 after layer 0): GPU and CPU differ by up to 1.2e-5
// of the scale, while a double-precision recomputation of layer 0 puts both within 1e-6 of exact.
// Any missing tensor or wrong op changes these random weights' outputs by far more (a dropped q
// bias: errors of the same size as the values).
::testing::AssertionResult close(std::span<const float> a, std::span<const float> b) {
    if (a.size() != b.size()) {
        return ::testing::AssertionFailure() << "size " << a.size() << " vs " << b.size();
    }
    float err = 0.0F;
    float scale = 1.0F;
    for (std::size_t i = 0; i < a.size(); ++i) {
        err = std::max(err, std::fabs(a[i] - b[i]));
        scale = std::max(scale, std::fabs(b[i]));
    }
    if (!(err <= 5e-5F * scale)) {
        return ::testing::AssertionFailure() << "max error " << err << " over scale " << scale;
    }
    return ::testing::AssertionSuccess();
}

// One step for the CPU and the GPU: the same batch.
struct Step {
    std::vector<int32_t> ids;
    std::vector<int32_t> positions;
    std::vector<int32_t> token_seq;
    std::vector<int32_t> indptr;
    std::vector<int32_t> indices;
    std::vector<int32_t> logit_tokens;

    [[nodiscard]] PagedBatch batch() const {
        return PagedBatch{.token_ids = ids,
                          .positions = positions,
                          .token_seq = token_seq,
                          .indptr = indptr,
                          .indices = indices,
                          .logit_tokens = logit_tokens};
    }
};

// A step with only the page table set; the test adds the tokens.
Step with_table(const std::vector<int32_t>& indptr, const std::vector<int32_t>& indices) {
    Step s;
    s.indptr = indptr;
    s.indices = indices;
    return s;
}

// A family's config.json, and whether the fast kernels are switched off (T27: the generic GEMM
// and the tiled attention kernel for decode, which must match the CPU just as well).
using TwinParam = std::tuple<const char*, bool>;

std::string family_name(const ::testing::TestParamInfo<TwinParam>& info) {
    const char* config = std::get<0>(info.param);
    std::string name = config == kQwen3         ? "qwen3_qk_norm"
                       : config == kQwen2       ? "qwen2_qkv_bias"
                       : config == kLlama       ? "llama_bias_rope_scaling_tied"
                       : config == kQwen2Window ? "qwen2_window_on_layer_1"
                       : config == kMistral     ? "mistral_window"
                                                : "llama_plain";
    return name + (std::get<1>(info.param) ? "_generic_kernels" : "");
}

// force-impl for the generic run.
const ulie::ops::ForcedImpl kGenericGemm[] = {{.op = ulie::ops::OpKind::kGemm, .impl = "generic"}};

class GpuTwin : public ::testing::TestWithParam<TwinParam> {
protected:
    void SetUp() override {
        auto probe = ulie::gpu::device_probe().probe();
        if (!probe.ok() || probe->devices.empty()) {
            GTEST_SKIP() << "no GPU";
        }
        device_ = std::move(probe->devices.front());
        write_text(dir_ / "config.json", std::get<0>(GetParam()));
        auto config = ulie::models::parse_model_config(std::get<0>(GetParam()));
        ASSERT_TRUE(config.ok()) << config.status().to_string();
        ulie::models::cpu::testing::write_model(*config, dir_ / "model.safetensors",
                                                !config->tie_word_embeddings);
        auto cpu = LlamaCpuModel::load(dir_.path(), nullptr);
        ASSERT_TRUE(cpu.ok()) << cpu.status().to_string();
        cpu_ = std::make_unique<LlamaCpuModel>(std::move(cpu).value());
        auto cache = cpu_->new_paged_cache(kLimits.num_blocks, kLimits.block_size);
        ASSERT_TRUE(cache.ok());
        cache_ = std::make_unique<ulie::cpu::CpuPagedKvCache>(std::move(cache).value());
        const bool generic = std::get<1>(GetParam());
        ulie::models::gpu::GpuKernelOptions kernels;
        if (generic) {
            kernels.forced_impls = kGenericGemm;
            kernels.decode_kernel = false;
        }
        auto gpu = GpuLlamaModel::create(*cpu_, *device_, kLimits, nullptr, kernels);
        ASSERT_TRUE(gpu.ok()) << gpu.status().to_string();
        gpu_ = std::move(gpu).value();
        if (generic) {
            ASSERT_EQ(gpu_->gemm_name(), "generic");
        }
        ASSERT_EQ(gpu_->decode_kernel(), !generic);
        vocab_ = static_cast<std::size_t>(cpu_->config().vocab_size);
    }

    // Runs `step` on both and checks the logits and every traced activation.
    void run_both(const Step& step) {
        std::vector<std::vector<float>> cpu_trace;
        std::vector<std::vector<float>> gpu_trace;
        const TraceFn cpu_fn = [&](TracePoint, int, std::span<const float> rows, std::size_t) {
            cpu_trace.emplace_back(rows.begin(), rows.end());
        };
        const TraceFn gpu_fn = [&](TracePoint, int, std::span<const float> rows, std::size_t) {
            gpu_trace.emplace_back(rows.begin(), rows.end());
        };
        std::vector<float> cpu_logits(step.logit_tokens.size() * vocab_);
        std::vector<float> gpu_logits(cpu_logits.size());
        ASSERT_TRUE(cpu_->forward_paged(step.batch(), *cache_, cpu_logits, &cpu_fn).ok());
        const ulie::Status s = gpu_->forward_paged(step.batch(), gpu_logits, &gpu_fn);
        ASSERT_TRUE(s.ok()) << s.to_string();
        EXPECT_TRUE(close(gpu_logits, cpu_logits)) << "logits";
        ASSERT_EQ(gpu_trace.size(), cpu_trace.size());
        for (std::size_t i = 0; i < cpu_trace.size(); ++i) {
            EXPECT_TRUE(close(gpu_trace[i], cpu_trace[i])) << "trace point " << i;
        }
    }

    std::unique_ptr<ulie::ops::Device> device_;
    TempDir dir_;
    std::unique_ptr<LlamaCpuModel> cpu_;
    std::unique_ptr<ulie::cpu::CpuPagedKvCache> cache_;
    std::unique_ptr<GpuLlamaModel> gpu_;
    std::size_t vocab_ = 0;
};

// Sequence 0 owns blocks 0..7 and sequence 1 blocks 8..15 (out of order, to catch a table that
// is ignored). Step 1: 21 prompt tokens of sequence 0 (three prefill tiles). Step 2: one decode
// token of sequence 0 plus 13 prompt tokens of sequence 1. Steps 3-6: one decode token of each
// (the decode kernel).
TEST_P(GpuTwin, MixedPrefillAndDecodeStepsEqualTheCpu) {
    const std::vector<int32_t> table0{3, 0, 7, 1, 6, 2, 5, 4};
    const std::vector<int32_t> table1{15, 8, 14, 9, 13, 10, 12, 11};
    std::vector<int32_t> indices = table0;
    indices.insert(indices.end(), table1.begin(), table1.end());
    const std::vector<int32_t> indptr{0, 8, 16};

    Step s1 = with_table(indptr, indices);
    for (int32_t p = 0; p < 21; ++p) {
        s1.ids.push_back((p * 7 + 3) % 64);
        s1.positions.push_back(p);
        s1.token_seq.push_back(0);
    }
    s1.logit_tokens = {20};
    run_both(s1);

    Step s2 = with_table(indptr, indices);
    s2.ids.push_back(11);
    s2.positions.push_back(21);
    s2.token_seq.push_back(0);
    for (int32_t p = 0; p < 13; ++p) {
        s2.ids.push_back((p * 5 + 1) % 64);
        s2.positions.push_back(p);
        s2.token_seq.push_back(1);
    }
    s2.logit_tokens = {0, 13};
    run_both(s2);

    for (int32_t i = 0; i < 4; ++i) {
        Step d = with_table(indptr, indices);
        d.ids = {(i * 9 + 4) % 64, (i * 13 + 6) % 64};
        d.positions = {22 + i, 13 + i};
        d.token_seq = {0, 1};
        d.logit_tokens = {1, 0};  // order follows logit_tokens, not the batch
        run_both(d);
    }
}

TEST_P(GpuTwin, ACopiedKvBlockGivesTheSameLogits) {
    // ST3: a sequence forked with its half-filled block copied decodes to the same bits as the
    // original, and a later write into the copy leaves the original alone.
    Step prompt = with_table({0, 2}, {4, 9});
    for (int32_t p = 0; p < 6; ++p) {
        prompt.ids.push_back((p * 7 + 3) % 64);
        prompt.positions.push_back(p);
        prompt.token_seq.push_back(0);
    }
    prompt.logit_tokens = {5};
    std::vector<float> logits(vocab_);
    ASSERT_TRUE(gpu_->forward_paged(prompt.batch(), logits).ok());
    ASSERT_TRUE(gpu_->copy_kv_block(9, 20).ok());
    const auto decode = [&](int32_t last_block, int32_t token) {
        Step d = with_table({0, 2}, {4, last_block});
        d.ids = {token};
        d.positions = {6};
        d.token_seq = {0};
        d.logit_tokens = {0};
        std::vector<float> out(vocab_);
        EXPECT_TRUE(gpu_->forward_paged(d.batch(), out).ok());
        return out;
    };
    const std::vector<float> original = decode(9, 11);
    const std::vector<float> other = decode(20, 12);  // writes slot 2 of the copy
    EXPECT_NE(original, other);
    EXPECT_EQ(decode(20, 11), original);
    EXPECT_EQ(decode(9, 11), original);
    EXPECT_EQ(gpu_->copy_kv_block(0, 32).code(), ulie::ErrorCode::kOutOfRange);
    EXPECT_EQ(gpu_->copy_kv_block(-1, 0).code(), ulie::ErrorCode::kOutOfRange);
}

TEST_P(GpuTwin, BadInputsGiveTypedErrors) {
    std::vector<float> logits(vocab_);
    const std::vector<int32_t> indptr{0, 1};
    const std::vector<int32_t> indices{0};
    Step bad_id{.ids = {64},
                .positions = {0},
                .token_seq = {0},
                .indptr = indptr,
                .indices = indices,
                .logit_tokens = {0}};
    EXPECT_EQ(gpu_->forward_paged(bad_id.batch(), logits).code(), ulie::ErrorCode::kOutOfRange);
    Step past_blocks = bad_id;
    past_blocks.ids = {1};
    past_blocks.positions = {static_cast<int32_t>(kLimits.block_size)};  // block 1 not owned
    EXPECT_EQ(gpu_->forward_paged(past_blocks.batch(), logits).code(),
              ulie::ErrorCode::kOutOfRange);
    Step bad_logit = past_blocks;
    bad_logit.positions = {0};
    bad_logit.logit_tokens = {1};
    EXPECT_EQ(gpu_->forward_paged(bad_logit.batch(), logits).code(), ulie::ErrorCode::kOutOfRange);
    std::vector<float> wrong_size(vocab_ + 1);
    bad_logit.logit_tokens = {0};
    EXPECT_EQ(gpu_->forward_paged(bad_logit.batch(), wrong_size).code(),
              ulie::ErrorCode::kInvalidArgument);
    Step too_many = bad_logit;
    too_many.ids.assign(kLimits.max_tokens + 1, 1);
    too_many.positions.assign(kLimits.max_tokens + 1, 0);
    too_many.token_seq.assign(kLimits.max_tokens + 1, 0);
    EXPECT_EQ(gpu_->forward_paged(too_many.batch(), logits).code(),
              ulie::ErrorCode::kInvalidArgument);
    // A good step still runs after the refusals.
    EXPECT_TRUE(gpu_->forward_paged(bad_logit.batch(), logits).ok());
}

INSTANTIATE_TEST_SUITE_P(Families, GpuTwin,
                         ::testing::Combine(::testing::Values(kQwen3, kQwen2, kLlama, kLlamaPlain,
                                                              kQwen2Window, kMistral),
                                            ::testing::Bool()),
                         family_name);

// ---- Decode graphs (ST1) ------------------------------------------------------------------------

using ulie::DType;
using ulie::models::gpu::DecodeGraphs;

// One checkpoint on the GPU several times, with different graph settings and one set of steps.
class GpuDecodeGraphs : public ::testing::TestWithParam<std::tuple<const char*, DType>> {
protected:
    void SetUp() override {
        auto probe = ulie::gpu::device_probe().probe();
        if (!probe.ok() || probe->devices.empty()) {
            GTEST_SKIP() << "no GPU";
        }
        device_ = std::move(probe->devices.front());
        load_model(1.0F);
    }

    void load_model(float qk_scale) {
        const char* text = std::get<0>(GetParam());
        write_text(dir_ / "config.json", text);
        auto config = ulie::models::parse_model_config(text);
        ASSERT_TRUE(config.ok()) << config.status().to_string();
        ulie::models::cpu::testing::write_model(*config, dir_ / "model.safetensors",
                                                !config->tie_word_embeddings, qk_scale);
        auto cpu = LlamaCpuModel::load(dir_.path(), nullptr);
        ASSERT_TRUE(cpu.ok()) << cpu.status().to_string();
        cpu_ = std::make_unique<LlamaCpuModel>(std::move(cpu).value());
        vocab_ = static_cast<std::size_t>(cpu_->config().vocab_size);
    }

    std::unique_ptr<GpuLlamaModel> make(DecodeGraphs graphs, bool generic = false,
                                        std::size_t split_chunk = 8, DType kv = DType::kF32) {
        // Ranges of 8 keys, so the contexts below (up to 32 keys) cross several split counts.
        ulie::models::gpu::GpuKernelOptions kernels{.weight_dtype = std::get<1>(GetParam()),
                                                    .split_kv_chunk = split_chunk,
                                                    .decode_graphs = graphs,
                                                    .kv_dtype = kv};
        if (generic) {
            kernels.forced_impls = kGenericGemm;
        }
        auto gpu = GpuLlamaModel::create(*cpu_, *device_, kLimits, &log_, kernels);
        EXPECT_TRUE(gpu.ok()) << gpu.status().to_string();
        return gpu.ok() ? std::move(gpu).value() : nullptr;
    }

    static constexpr std::size_t kPrefills = 4;  // the first steps of run()

    // Four sequences of 8 shuffled blocks: a prefill step each, then decode steps whose batch
    // size and members change. Returns the logits of every step.
    std::vector<std::vector<float>> run(GpuLlamaModel& model) {
        std::vector<std::vector<int32_t>> tables(4);
        for (int32_t b = 0; b < 32; ++b) {
            tables[static_cast<std::size_t>(b % 4)].push_back((b * 13 + 5) % 32);
        }
        std::vector<int32_t> length{12, 5, 9, 3};
        std::vector<std::vector<float>> out;
        const auto step = [&](const std::vector<std::size_t>& members, bool prefill) {
            Step s;
            s.indptr = {0};
            for (std::size_t row = 0; row < members.size(); ++row) {
                const std::size_t m = members[row];
                s.indices.insert(s.indices.end(), tables[m].begin(), tables[m].end());
                s.indptr.push_back(static_cast<int32_t>(s.indices.size()));
                const int32_t first = prefill ? 0 : length[m];
                const int32_t last = prefill ? length[m] : ++length[m];
                for (int32_t p = first; p < last; ++p) {
                    s.ids.push_back((p * 11 + static_cast<int32_t>(m) * 17 + 2) % 64);
                    s.positions.push_back(p);
                    s.token_seq.push_back(static_cast<int32_t>(row));
                }
                s.logit_tokens.push_back(static_cast<int32_t>(s.ids.size() - 1));
            }
            std::vector<float> logits(s.logit_tokens.size() * vocab_);
            const ulie::Status status = model.forward_paged(s.batch(), logits);
            EXPECT_TRUE(status.ok()) << status.to_string();
            out.push_back(std::move(logits));
        };
        for (std::size_t m = 0; m < kPrefills; ++m) {
            step({m}, true);
        }
        const std::vector<std::vector<std::size_t>> batches{
            {0, 1, 2, 3}, {3, 1, 0, 2}, {2}, {0, 3}, {1}, {3, 0, 2}, {0, 1, 2, 3}, {1, 2}};
        for (int round = 0; round < 3; ++round) {
            for (const auto& b : batches) {
                step(b, false);
            }
        }
        return out;
    }

    static void expect_same_bits(const std::vector<std::vector<float>>& a,
                                 const std::vector<std::vector<float>>& b) {
        ASSERT_EQ(a.size(), b.size());
        for (std::size_t i = 0; i < a.size(); ++i) {
            ASSERT_EQ(a[i].size(), b[i].size());
            EXPECT_EQ(std::memcmp(a[i].data(), b[i].data(), a[i].size() * sizeof(float)), 0)
                << "step " << i;
        }
    }

    [[nodiscard]] int lines_with(std::string_view text) const {
        return static_cast<int>(std::count_if(
            lines_.begin(), lines_.end(),
            [text](const std::string& line) { return line.find(text) != std::string::npos; }));
    }

    std::vector<std::string> lines_;
    ulie::Logger log_{
        ulie::LogOptions{.level = ulie::LogLevel::kInfo,
                         .format = ulie::LogFormat::kJson,
                         .sink = [this](std::string_view line) { lines_.emplace_back(line); }}};
    std::unique_ptr<ulie::ops::Device> device_;
    TempDir dir_;
    std::unique_ptr<LlamaCpuModel> cpu_;
    std::size_t vocab_ = 0;
};

// The ST1 done-check on tiny models: every step's logits are the eager ones bit for bit, with
// batch sizes, sequence order and split-KV range counts that change between steps.
TEST_P(GpuDecodeGraphs, ReplayEqualsEagerBitForBit) {
    for (const bool generic : {false, true}) {
        SCOPED_TRACE(generic ? "generic gemm" : "best gemm");
        auto eager = make(DecodeGraphs::kOff, generic);
        auto graphs = make(DecodeGraphs::kOn, generic);
        ASSERT_TRUE(eager && graphs);
        const auto want = run(*eager);
        const auto got = run(*graphs);
        expect_same_bits(got, want);
        EXPECT_EQ(eager->graph_stats().captured, 0U);
        EXPECT_EQ(eager->graph_stats().launches, 0U);
        EXPECT_TRUE(graphs->graph_stats().enabled);
        EXPECT_GT(graphs->graph_stats().captured, 0U);
        // Shapes that come back get their graph; then only known graphs are launched.
        for (int pass = 0; pass < 3; ++pass) {
            expect_same_bits(run(*graphs), want);
        }
        const auto before = graphs->graph_stats();
        const auto last = run(*graphs);
        expect_same_bits(last, want);
        EXPECT_EQ(graphs->graph_stats().captured, before.captured);
        EXPECT_EQ(graphs->graph_stats().launches, before.launches + last.size() - kPrefills);
    }
    EXPECT_EQ(lines_with("decode graphs failed"), 0);
}

// More step shapes than graphs are kept (ranges of 2 keys, so contexts of 4 to 28 keys have up to
// 14 range counts): old graphs are dropped and captured again, and the bits stay the eager ones.
TEST_P(GpuDecodeGraphs, DroppingOldGraphsKeepsTheOutput) {
    auto eager = make(DecodeGraphs::kOff, false, 2);
    auto graphs = make(DecodeGraphs::kOn, false, 2);
    ASSERT_TRUE(eager && graphs);
    const auto want = run(*eager);
    for (int pass = 0; pass < 6; ++pass) {
        expect_same_bits(run(*graphs), want);
    }
    EXPECT_GT(graphs->graph_stats().captured, 16U);
    EXPECT_TRUE(graphs->graph_stats().enabled);
}

// A capture that breaks (the captured step waits for its own stream, which capture forbids)
// gives one warning, and every step still runs, eagerly.
TEST_P(GpuDecodeGraphs, FailedCaptureFallsBackToEagerWithOneWarning) {
    auto eager = make(DecodeGraphs::kOff);
    auto broken = make(DecodeGraphs::kBrokenCapture);
    ASSERT_TRUE(eager && broken);
    EXPECT_TRUE(broken->graph_stats().enabled);
    expect_same_bits(run(*broken), run(*eager));
    EXPECT_FALSE(broken->graph_stats().enabled);
    EXPECT_EQ(broken->graph_stats().launches, 0U);
    EXPECT_EQ(lines_with("decode graphs failed; decode steps run eagerly"), 1);
}

// int8 KV (ST2): graphs replay it bit for bit, the logits stay near the FP32 KV ones but are not
// the same, and the pool takes (3 head_dim + 4) / (8 head_dim) of the memory. Small queries and
// keys keep softmax smooth, so a rounding error in a key cannot move a token's attention elsewhere.
TEST_P(GpuDecodeGraphs, Int8KvIsCloseToFp32AndReplaysExactly) {
    load_model(0.1F);
    auto fp32 = make(DecodeGraphs::kOff);
    auto eager = make(DecodeGraphs::kOff, false, 8, DType::kI8);
    auto graphs = make(DecodeGraphs::kOn, false, 8, DType::kI8);
    ASSERT_TRUE(fp32 && eager && graphs);
    EXPECT_EQ(eager->kv_dtype(), DType::kI8);
    EXPECT_EQ(eager->kv_bytes() * 64, fp32->kv_bytes() * 28);  // head_dim 8: 28 bytes for 64
    const auto want = run(*eager);
    for (int pass = 0; pass < 3; ++pass) {
        expect_same_bits(run(*graphs), want);
    }
    EXPECT_GT(graphs->graph_stats().launches, 0U);
    const auto exact = run(*fp32);
    float err = 0.0F;
    float scale = 0.0F;
    for (std::size_t i = 0; i < exact.size(); ++i) {
        for (std::size_t j = 0; j < exact[i].size(); ++j) {
            err = std::max(err, std::fabs(want[i][j] - exact[i][j]));
            scale = std::max(scale, std::fabs(exact[i][j]));
        }
    }
    std::cout << "[int8 kv] largest logit error " << err << ", largest logit " << scale << "\n";
    EXPECT_GT(err, 0.0F);
    EXPECT_LT(err, 0.05F * scale);  // a wiring check (wrong scale or row), not a quality bar
}

// int8 KV (ST2) with the copy-on-write copy of ST3: keys, values and scales all move, and a later
// write into the copy leaves the original alone.
TEST_P(GpuDecodeGraphs, ACopiedInt8KvBlockGivesTheSameLogits) {
    auto model = make(DecodeGraphs::kOff, false, 8, DType::kI8);
    ASSERT_TRUE(model);
    const auto forward = [&](std::vector<int32_t> ids, int32_t first, int32_t last_block) {
        std::vector<int32_t> positions(ids.size());
        std::iota(positions.begin(), positions.end(), first);
        const std::vector<int32_t> seq(ids.size(), 0);
        const std::vector<int32_t> indptr{0, 2};
        const std::vector<int32_t> blocks{4, last_block};
        const std::vector<int32_t> last{static_cast<int32_t>(ids.size() - 1)};
        std::vector<float> out(vocab_);
        const ulie::Status status = model->forward_paged({.token_ids = ids,
                                                          .positions = positions,
                                                          .token_seq = seq,
                                                          .indptr = indptr,
                                                          .indices = blocks,
                                                          .logit_tokens = last},
                                                         out);
        EXPECT_TRUE(status.ok()) << status.to_string();
        return out;
    };
    forward({3, 10, 17, 24, 31, 38}, 0, 9);
    ASSERT_TRUE(model->copy_kv_block(9, 20).ok());
    const std::vector<float> original = forward({11}, 6, 9);
    EXPECT_NE(forward({12}, 6, 20), original);
    EXPECT_EQ(forward({11}, 6, 20), original);
    EXPECT_EQ(forward({11}, 6, 9), original);
}

std::string graphs_name(
    const ::testing::TestParamInfo<std::tuple<const char*, DType>>& param_info) {
    const char* config = std::get<0>(param_info.param);
    const std::string name = config == kQwen3 ? "qwen3" : config == kQwen2 ? "qwen2" : "llama";
    return name + "_" + std::string(ulie::dtype_name(std::get<1>(param_info.param)));
}

INSTANTIATE_TEST_SUITE_P(Families, GpuDecodeGraphs,
                         ::testing::Combine(::testing::Values(kQwen3, kQwen2, kLlama),
                                            ::testing::Values(DType::kF32, DType::kBF16)),
                         graphs_name);

TEST(GpuLlamaModel, ZeroLimitIsRefused) {
    auto probe = ulie::gpu::device_probe().probe();
    if (!probe.ok() || probe->devices.empty()) {
        GTEST_SKIP() << "no GPU";
    }
    const TempDir dir;
    write_text(dir / "config.json", kQwen3);
    auto config = ulie::models::parse_model_config(kQwen3);
    ASSERT_TRUE(config.ok());
    ulie::models::cpu::testing::write_model(*config, dir / "model.safetensors", true);
    auto cpu = LlamaCpuModel::load(dir.path(), nullptr);
    ASSERT_TRUE(cpu.ok());
    GpuModelLimits limits = kLimits;
    limits.max_seqs = 0;
    EXPECT_EQ(GpuLlamaModel::create(*cpu, *probe->devices.front(), limits, nullptr).status().code(),
              ulie::ErrorCode::kInvalidArgument);
}

// GpuLlamaModel::load (ST9) reads the checkpoint itself; with 16-bit weights no FP32 copy of them
// is made. The files mix F32, BF16 and F16 tensors, and the logits must equal, bit for bit, those
// of a model created from the FP32 host copy.
TEST(GpuLlamaModel, LoadEqualsCreateBitForBit) {
    auto probe = ulie::gpu::device_probe().probe();
    if (!probe.ok() || probe->devices.empty()) {
        GTEST_SKIP() << "no GPU";
    }
    ulie::ops::Device& device = *probe->devices.front();
    for (const char* json : {kQwen3, kQwen2, kLlama, kMistral}) {
        const TempDir dir;
        write_text(dir / "config.json", json);
        auto config = ulie::models::parse_model_config(json);
        ASSERT_TRUE(config.ok()) << config.status().to_string();
        ulie::models::cpu::testing::write_model(*config, dir / "model.safetensors",
                                                !config->tie_word_embeddings);
        auto host = LlamaCpuModel::load(dir.path(), nullptr);
        ASSERT_TRUE(host.ok()) << host.status().to_string();
        for (const ulie::DType dtype :
             {ulie::DType::kF32, ulie::DType::kBF16, ulie::DType::kF16, ulie::DType::kI8}) {
            SCOPED_TRACE(config->architecture + " " + std::string(ulie::dtype_name(dtype)));
            const ulie::models::gpu::GpuKernelOptions kernels{.weight_dtype = dtype};
            auto want_model = GpuLlamaModel::create(*host, device, kLimits, nullptr, kernels);
            ASSERT_TRUE(want_model.ok()) << want_model.status().to_string();
            auto got_model = GpuLlamaModel::load(dir.path(), device, kLimits, nullptr, kernels);
            ASSERT_TRUE(got_model.ok()) << got_model.status().to_string();
            EXPECT_EQ((*got_model)->weight_bytes(), (*want_model)->weight_bytes());
            EXPECT_EQ((*got_model)->weight_dtype(), dtype);

            Step s = with_table({0, 4}, {3, 0, 2, 1});
            for (int32_t p = 0; p < 13; ++p) {
                s.ids.push_back((p * 7 + 3) % 64);
                s.positions.push_back(p);
                s.token_seq.push_back(0);
            }
            s.logit_tokens = {3, 12};
            std::vector<float> want(2 * 64);
            std::vector<float> got(want.size());
            ASSERT_TRUE((*want_model)->forward_paged(s.batch(), want).ok());
            ASSERT_TRUE((*got_model)->forward_paged(s.batch(), got).ok());
            EXPECT_EQ(got, want);
        }
    }
}

// Writes `host`'s weights as FP32, with every projection quantised to INT8 groups and widened
// again.
void write_dequantised(const LlamaCpuModel& host, const std::filesystem::path& file) {
    std::string header = "{";
    ulie::loader::testing::Bytes data;
    for (const auto& t : ulie::models::expected_weights(host.config())) {
        const float* p = host.weights().find(t.name);
        if (p == nullptr) {
            continue;  // the LM head of tied embeddings
        }
        const bool matrix = t.shape.size() > 1;
        const auto rows = static_cast<std::size_t>(t.shape[0]);
        const std::size_t cols = matrix ? static_cast<std::size_t>(t.shape[1]) : 1;
        std::vector<float> v(p, p + (rows * cols));
        if (t.name.ends_with("_proj.weight")) {
            const std::size_t stride = ulie::models::q8_stride(cols);
            std::vector<int8_t> q(rows * stride);
            std::vector<uint16_t> scale(rows * stride / ulie::models::kQ8GroupSize);
            ASSERT_TRUE(ulie::models::quantize_q8(v, rows, cols, q, scale).ok());
            for (std::size_t i = 0; i < v.size(); ++i) {
                const std::size_t at = ((i / cols) * stride) + (i % cols);
                v[i] = static_cast<float>(q[at]) *
                       ulie::f16_bits_to_f32(scale[at / ulie::models::kQ8GroupSize]);
            }
        }
        const std::size_t begin = data.size();
        ulie::models::cpu::testing::append(data, v, ulie::DType::kF32);
        header += std::string(header.size() > 1 ? "," : "") + "\"" + t.name +
                  R"(":{"dtype":"F32","shape":[)" + std::to_string(rows) +
                  (matrix ? "," + std::to_string(cols) : std::string()) + R"(],"data_offsets":[)" +
                  std::to_string(begin) + "," + std::to_string(data.size()) + "]}";
    }
    header += "}";
    header.append((8 - (header.size() % 8)) % 8, ' ');
    ulie::loader::testing::write_file(file, ulie::loader::testing::st_file(header, data));
}

// INT8 weights (T39): the GPU model must equal the CPU model run on the dequantised projections,
// for a step that widens the weights (40 tokens) and for steps that read them packed (1 token).
TEST(GpuLlamaModel, Int8WeightsEqualTheCpuOnDequantisedWeights) {
    auto probe = ulie::gpu::device_probe().probe();
    if (!probe.ok() || probe->devices.empty()) {
        GTEST_SKIP() << "no GPU";
    }
    for (const char* json : {kQwen3, kQwen2, kLlama, kMistral}) {
        const TempDir dir;
        const TempDir widened;
        write_text(dir / "config.json", json);
        write_text(widened / "config.json", json);
        auto config = ulie::models::parse_model_config(json);
        ASSERT_TRUE(config.ok()) << config.status().to_string();
        SCOPED_TRACE(config->architecture);
        ulie::models::cpu::testing::write_model(*config, dir / "model.safetensors",
                                                !config->tie_word_embeddings);
        auto original = LlamaCpuModel::load(dir.path(), nullptr);
        ASSERT_TRUE(original.ok()) << original.status().to_string();
        ASSERT_NO_FATAL_FAILURE(write_dequantised(*original, widened / "model.safetensors"));
        auto cpu = LlamaCpuModel::load(widened.path(), nullptr);
        ASSERT_TRUE(cpu.ok()) << cpu.status().to_string();
        auto cache = cpu->new_paged_cache(kLimits.num_blocks, kLimits.block_size);
        ASSERT_TRUE(cache.ok());
        ulie::models::gpu::GpuKernelOptions kernels;
        kernels.weight_dtype = ulie::DType::kI8;
        // The LM head stays in 16 bits. The vendor GEMM also rounds its activations to 16 bits,
        // which the CPU reference does not do; ULIE's own GEMM keeps them in FP32, so it can be
        // compared.
        kernels.forced_impls = kGenericGemm;
        auto gpu =
            GpuLlamaModel::load(dir.path(), *probe->devices.front(), kLimits, nullptr, kernels);
        ASSERT_TRUE(gpu.ok()) << gpu.status().to_string();

        const std::vector<int32_t> blocks{3, 0, 7, 1, 6, 2, 5, 4, 9, 8, 11, 10};
        int32_t pos = 0;
        for (const int32_t n : {40, 1, 1}) {
            Step s = with_table({0, 12}, blocks);
            for (int32_t i = 0; i < n; ++i, ++pos) {
                s.ids.push_back((pos * 7 + 3) % 64);
                s.positions.push_back(pos);
                s.token_seq.push_back(0);
            }
            s.logit_tokens = {n - 1};
            std::vector<float> want(64);
            std::vector<float> got(64);
            ASSERT_TRUE(cpu->forward_paged(s.batch(), *cache, want).ok());
            const ulie::Status run = (*gpu)->forward_paged(s.batch(), got);
            ASSERT_TRUE(run.ok()) << run.to_string();
            EXPECT_TRUE(close(got, want)) << n << " tokens";
        }
    }
}

TEST(GpuLlamaModel, LoadReportsBadCheckpoints) {
    auto probe = ulie::gpu::device_probe().probe();
    if (!probe.ok() || probe->devices.empty()) {
        GTEST_SKIP() << "no GPU";
    }
    ulie::ops::Device& device = *probe->devices.front();
    const ulie::models::gpu::GpuKernelOptions bf16{.weight_dtype = ulie::DType::kBF16};
    const TempDir dir;
    EXPECT_EQ(GpuLlamaModel::load(dir.path(), device, kLimits, nullptr, bf16).status().code(),
              ulie::ErrorCode::kNotFound);  // no config.json
    write_text(dir / "config.json", kQwen3);
    auto config = ulie::models::parse_model_config(kQwen3);
    ASSERT_TRUE(config.ok());
    config->intermediate_size = 40;  // the file's MLP shapes differ from config.json
    ulie::models::cpu::testing::write_model(*config, dir / "model.safetensors", true);
    const auto bad = GpuLlamaModel::load(dir.path(), device, kLimits, nullptr, bf16);
    EXPECT_EQ(bad.status().code(), ulie::ErrorCode::kInvalidArgument);
    EXPECT_NE(bad.status().to_string().find("mlp.gate_proj"), std::string::npos)
        << bad.status().to_string();
}

// A per-layer window reaches its own layer only: windows on, off and past the last layer all load,
// and the windowed twins above compare every layer output with the CPU.
TEST(GpuLlamaModel, SlidingWindowModelsLoad) {
    auto probe = ulie::gpu::device_probe().probe();
    if (!probe.ok() || probe->devices.empty()) {
        GTEST_SKIP() << "no GPU";
    }
    const char* window_keys[] = {
        R"("use_sliding_window": true, "sliding_window": 3, "max_window_layers": 1,)",
        R"("use_sliding_window": true, "sliding_window": 3, "max_window_layers": 2,)",
        R"("use_sliding_window": false, "sliding_window": 3, "max_window_layers": 1,)"};
    for (const char* keys : window_keys) {
        SCOPED_TRACE(keys);
        std::string json = kQwen2;
        json.insert(json.find('{') + 1, keys);
        const TempDir dir;
        write_text(dir / "config.json", json);
        auto config = ulie::models::parse_model_config(json);
        ASSERT_TRUE(config.ok()) << config.status().to_string();
        ulie::models::cpu::testing::write_model(*config, dir / "model.safetensors", true);
        auto cpu = LlamaCpuModel::load(dir.path(), nullptr);
        ASSERT_TRUE(cpu.ok()) << cpu.status().to_string();
        auto gpu = GpuLlamaModel::create(*cpu, *probe->devices.front(), kLimits, nullptr);
        EXPECT_TRUE(gpu.ok()) << gpu.status().to_string();
    }
}

}  // namespace
