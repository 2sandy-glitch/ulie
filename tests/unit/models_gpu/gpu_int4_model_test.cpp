// SPDX-License-Identifier: Apache-2.0
// gpu_int4_model_test.cpp: tiny GPTQ and AWQ checkpoints on the GPU (T47, T48) against the CPU
// model, which widens the same files to FP32 exactly. Steps of up to 32 tokens multiply from the
// packed weights (q4_direct), a step of 40 tokens uses the kernel for many rows. The memory plan
// (T49) must know such a checkpoint to the byte. Skips without a GPU.

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <numeric>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include <gtest/gtest.h>
#include <nlohmann/json.hpp>

#include "backends/cpu/cpu_kernels.h"
#include "gpu_device.h"
#include "int4_test_util.h"
#include "loader_test_util.h"
#include "models/cpu/llama_cpu_model.h"
#include "models/gpu/gpu_llama_model.h"
#include "models/memory_plan.h"
#include "ops/device.h"
#include "ops/op_kind.h"
#include "ops/ops_registry.h"
#include "ops/q4_pick.h"
#include "tiny_model_util.h"
#include "ulie/dtype.h"
#include "ulie/log.h"
#include "ulie/model_config.h"
#include "ulie/model_weights.h"
#include "ulie/status.h"

namespace {

using nlohmann::json;
using ulie::DType;
using ulie::ErrorCode;
using ulie::loader::testing::TempDir;
using ulie::models::cpu::LlamaCpuModel;
using ulie::models::cpu::PagedBatch;
using ulie::models::cpu::TraceFn;
using ulie::models::cpu::TracePoint;
using ulie::models::gpu::DecodeGraphs;
using ulie::models::gpu::GpuKernelOptions;
using ulie::models::gpu::GpuLlamaModel;
using ulie::models::gpu::GpuModelLimits;
using ulie::models::testing::StTensor;
using ulie::ops::ForcedImpl;
using ulie::ops::OpKind;

constexpr GpuModelLimits kLimits{
    .max_tokens = 64, .max_seqs = 1, .max_blocks_per_seq = 16, .num_blocks = 16, .block_size = 4};
constexpr std::size_t kVocab = 64;

// The LM head stays in 16 bits. The vendor GEMM also rounds its activations to 16 bits, which the
// CPU does not do; ULIE's own GEMM keeps them in FP32, so its logits can be compared.
const std::vector<ForcedImpl> kGenericGemm = {{.op = OpKind::kGemm, .impl = "generic"}};

// The largest difference for a run that rounds activations to 16 bits before a product, as a share
// of the largest value of a row.
constexpr float kRounded = 0.02F;

// One tiny checkpoint: hidden 64, 2 layers, 4 heads of 16 over 2 KV heads.
struct Checkpoint {
    std::string_view family;  // "qwen3" (QK-norm), "qwen2" (q/k/v bias) or "llama" (bias, tied)
    bool awq = false;
    int group = 32;  // -1: the whole row
    bool symmetric = false;
    int mlp = 80;
    bool act_order = false;
    bool zero_biases = false;  // for the packed projections that have no bias, as AutoGPTQ adds

    [[nodiscard]] json config() const {
        json c = json::parse(R"({
          "vocab_size": 64, "hidden_size": 64, "num_hidden_layers": 2, "num_attention_heads": 4,
          "num_key_value_heads": 2, "max_position_embeddings": 128, "rms_norm_eps": 1e-6,
          "rope_theta": 10000.0, "tie_word_embeddings": false, "torch_dtype": "float16",
          "eos_token_id": 2})");
        c["intermediate_size"] = mlp;
        c["model_type"] = family;
        if (family == "qwen3") {
            c["architectures"] = {"Qwen3ForCausalLM"};
            c["head_dim"] = 16;
        } else if (family == "qwen2") {
            c["architectures"] = {"Qwen2ForCausalLM"};
        } else {
            c["architectures"] = {"LlamaForCausalLM"};
            c["attention_bias"] = true;
            c["tie_word_embeddings"] = true;
        }
        return c;
    }

    [[nodiscard]] json quantization() const {
        if (awq) {
            return {{"quant_method", "awq"},
                    {"version", "gemm"},
                    {"bits", 4},
                    {"group_size", group},
                    {"zero_point", !symmetric}};
        }
        return {{"quant_method", "gptq"},
                {"bits", 4},
                {"group_size", group},
                {"sym", symmetric},
                {"desc_act", act_order}};
    }

    [[nodiscard]] std::string text() const {
        return std::string(family) + (awq ? " awq" : " gptq") + " group " + std::to_string(group) +
               (symmetric ? " symmetric" : "") + (zero_biases ? " zero biases" : "");
    }
};

const std::vector<Checkpoint> kCheckpoints = {
    {.family = "qwen3"},  // the last group of the MLP output has 16 columns
    {.family = "qwen2", .symmetric = true},
    {.family = "llama", .group = -1},
    {.family = "qwen3", .group = 128, .mlp = 160},
    {.family = "qwen2", .awq = true, .mlp = 128},
    {.family = "llama", .awq = true, .group = 64, .mlp = 128},
    {.family = "qwen2", .symmetric = true, .zero_biases = true},
};

// Writes the checkpoint; the projection `plain` (without ".weight") stays an ordinary float weight.
// Returns the bytes its weights take on a GPU: packed projections, 16-bit tables, FP32 norms,
// biases and RoPE frequencies. Biases that the model does not have take none.
std::size_t write_checkpoint(const TempDir& dir, const Checkpoint& c, std::string_view plain = "") {
    const json config = c.config();
    const auto model = ulie::models::parse_model_config(config.dump());
    EXPECT_TRUE(model.ok()) << model.status().to_string();
    std::vector<StTensor> tensors;
    std::size_t bytes = 16 / 2 * sizeof(float);
    uint32_t seed = 1;
    const auto expected = ulie::models::expected_weights(*model);
    for (const auto& t : expected) {
        ++seed;
        if (t.name == "lm_head.weight" && model->tie_word_embeddings) {
            continue;
        }
        const auto rows = static_cast<std::size_t>(t.shape[0]);
        const std::size_t cols = t.shape.size() > 1 ? static_cast<std::size_t>(t.shape[1]) : 1;
        const std::string module = t.name.substr(0, t.name.size() - 7);
        if (!t.name.ends_with("_proj.weight") || module == plain) {
            bytes += rows * cols * (t.shape.size() > 1 ? 2 : sizeof(float));
            tensors.push_back(ulie::models::testing::f16(
                t.name, t.shape, ulie::models::cpu::testing::values(rows * cols, seed)));
            continue;
        }
        const std::size_t group =
            c.group < 0 ? cols : std::min(static_cast<std::size_t>(c.group), cols);
        ulie::models::testing::PlainInt4 p =
            ulie::models::testing::random_int4(rows, cols, group, seed, 1, c.act_order);
        if (c.symmetric) {
            std::ranges::fill(p.zeros, 8U);
        }
        const std::size_t unit = group < cols ? group : 32;
        const std::size_t stride = (cols + unit - 1) / unit * unit;
        bytes += rows * ((stride / 2) + (p.groups() * (c.symmetric ? 2 : 3)));
        const std::vector<StTensor> packed =
            c.awq ? ulie::models::testing::awq_tensors(module, p)
                  : ulie::models::testing::gptq_tensors(module, p, 1);
        tensors.insert(tensors.end(), packed.begin(), packed.end());
        const std::string bias = module + ".bias";
        if (c.zero_biases &&
            std::ranges::none_of(expected, [&](const auto& e) { return e.name == bias; })) {
            tensors.push_back(
                ulie::models::testing::f16(bias, {t.shape[0]}, std::vector<float>(rows)));
        }
    }
    json with_int4 = config;
    with_int4["quantization_config"] = c.quantization();
    ulie::loader::testing::write_text(dir / "config.json", with_int4.dump());
    ulie::models::testing::write_st(dir / "model.safetensors", tensors);
    return bytes;
}

// What a run of steps gives: every traced activation, and the logits of the last token.
struct Output {
    std::vector<std::vector<float>> trace;
    std::vector<std::vector<float>> logits;
};

// The steps of one sequence, by their number of tokens.
using Steps = std::vector<std::size_t>;
const Steps kLongPrompt = {40, 1, 1, 1};
const Steps kUpTo32 = {32, 8, 1, 1, 1};

template <class Forward>
Output run(const Forward& forward, const Steps& steps, bool traced) {
    Output out;
    std::vector<int32_t> blocks(16);
    std::iota(blocks.rbegin(), blocks.rend(), 0);
    const std::vector<int32_t> indptr{0, 16};
    int32_t at = 0;
    for (const std::size_t n : steps) {
        std::vector<int32_t> ids(n);
        std::vector<int32_t> positions(n);
        for (std::size_t i = 0; i < n; ++i, ++at) {
            ids[i] = (at * 7 + 3) % static_cast<int32_t>(kVocab);
            positions[i] = at;
        }
        const std::vector<int32_t> sequence(n, 0);
        const std::vector<int32_t> last{static_cast<int32_t>(n) - 1};
        const TraceFn trace = [&out](TracePoint, int, std::span<const float> rows, std::size_t) {
            out.trace.emplace_back(rows.begin(), rows.end());
        };
        std::vector<float>& logits = out.logits.emplace_back(kVocab);
        const ulie::Status s = forward(PagedBatch{.token_ids = ids,
                                                  .positions = positions,
                                                  .token_seq = sequence,
                                                  .indptr = indptr,
                                                  .indices = blocks,
                                                  .logit_tokens = last},
                                       logits, traced ? &trace : nullptr);
        EXPECT_TRUE(s.ok()) << s.to_string();
    }
    return out;
}

// The CPU's GEMM after the rounding that a GPU kernel gives its activations.
void gemm_bf16(const ulie::cpu::GemmArgs& g) {
    ASSERT_FALSE(g.trans_a);
    std::vector<float> a(g.m * g.k);
    for (std::size_t r = 0; r < g.m; ++r) {
        for (std::size_t c = 0; c < g.k; ++c) {
            a[(r * g.k) + c] = ulie::bf16_bits_to_f32(ulie::f32_to_bf16_bits(g.a[(r * g.lda) + c]));
        }
    }
    ulie::cpu::GemmArgs rounded = g;
    rounded.a = a.data();
    rounded.lda = g.k;
    ulie::cpu::gemm_blocked(rounded);
}

// The same with the weights rounded to BF16, for q4_widen_bf16: the vendor GEMM takes A in BF16
// too, ULIE's own one in FP32.
template <bool kRoundA>
void gemm_bf16_weights(const ulie::cpu::GemmArgs& g) {
    ASSERT_TRUE(g.trans_b);
    std::vector<float> b(g.n * g.k);
    for (std::size_t r = 0; r < g.n; ++r) {
        for (std::size_t c = 0; c < g.k; ++c) {
            b[(r * g.k) + c] = ulie::bf16_bits_to_f32(ulie::f32_to_bf16_bits(g.b[(r * g.ldb) + c]));
        }
    }
    ulie::cpu::GemmArgs rounded = g;
    rounded.b = b.data();
    rounded.ldb = g.k;
    kRoundA ? gemm_bf16(rounded) : ulie::cpu::gemm_blocked(rounded);
}

Output run_cpu(const TempDir& dir, const Steps& steps,
               ulie::cpu::GemmFn gemm = ulie::cpu::cpu_kernels().gemm) {
    ulie::cpu::CpuKernels kernels = ulie::cpu::cpu_kernels();
    kernels.gemm = gemm;
    const auto cpu = LlamaCpuModel::load(dir.path(), nullptr, kernels);
    if (!cpu.ok()) {
        ADD_FAILURE() << cpu.status().to_string();
        return {};
    }
    auto cache = cpu->new_paged_cache(kLimits.num_blocks, kLimits.block_size);
    if (!cache.ok()) {
        ADD_FAILURE() << cache.status().to_string();
        return {};
    }
    return run(
        [&](const PagedBatch& batch, std::span<float> logits, const TraceFn* trace) {
            return cpu->forward_paged(batch, *cache, logits, trace);
        },
        steps, true);
}

Output run_gpu(GpuLlamaModel& gpu, const Steps& steps, bool traced = true) {
    return run([&](const PagedBatch& batch, std::span<float> logits,
                   const TraceFn* trace) { return gpu.forward_paged(batch, logits, trace); },
               steps, traced);
}

// The largest difference against `share` of the largest value: 5e-5 for the same FP32 maths in
// another summation order, as in gpu_llama_model_test.cpp.
void expect_close(const std::vector<std::vector<float>>& got,
                  const std::vector<std::vector<float>>& want, float share = 5e-5F) {
    ASSERT_EQ(got.size(), want.size());
    for (std::size_t i = 0; i < want.size(); ++i) {
        ASSERT_EQ(got[i].size(), want[i].size());
        float err = 0.0F;
        float scale = 1.0F;
        for (std::size_t j = 0; j < want[i].size(); ++j) {
            err = std::max(err, std::fabs(got[i][j] - want[i][j]));
            scale = std::max(scale, std::fabs(want[i][j]));
        }
        EXPECT_LE(err, share * scale) << "row " << i << ", largest value " << scale;
    }
}

class GpuInt4Model : public ::testing::Test {
protected:
    void SetUp() override {
        auto probe = ulie::gpu::device_probe().probe();
        if (!probe.ok() || probe->devices.empty()) {
            GTEST_SKIP() << "no GPU";
        }
        device_ = std::move(probe->devices.front());
    }

    std::unique_ptr<GpuLlamaModel> load(const TempDir& dir, GpuKernelOptions options) {
        options.weight_dtype = DType::kI4;
        auto gpu = GpuLlamaModel::load(dir.path(), *device_, kLimits, nullptr, options);
        EXPECT_TRUE(gpu.ok()) << gpu.status().to_string();
        return gpu.ok() ? std::move(gpu).value() : nullptr;
    }

    // With one INT4 kernel for every number of rows. The LM head then runs on the vendor GEMM, so
    // tests compare the activations and not the logits.
    std::unique_ptr<GpuLlamaModel> load_forced(const TempDir& dir, std::string_view kernel) {
        const std::vector<ForcedImpl> forced = {{.op = OpKind::kGemm, .impl = std::string(kernel)}};
        return load(dir, {.forced_impls = forced});
    }

    // Why this GPU has no q4_tensor_core, or "" when it has.
    [[nodiscard]] std::string no_tensor_cores() const {
        return ulie::ops::missing_caps(ulie::ops::kQ4TensorCoreNeeds, device_->caps());
    }

    std::unique_ptr<ulie::ops::Device> device_;
};

// q4_direct sums in FP32 like the CPU, and so does the LM head: the logits must agree too.
TEST_F(GpuInt4Model, EqualsTheCpuModelOnTheSameCheckpoint) {
    for (const Checkpoint& c : kCheckpoints) {
        SCOPED_TRACE(c.text());
        const TempDir dir;
        const std::size_t bytes = write_checkpoint(dir, c);
        const auto gpu = load(dir, {.forced_impls = kGenericGemm});
        ASSERT_TRUE(gpu);
        EXPECT_EQ(gpu->weight_dtype(), DType::kI4);
        EXPECT_EQ(gpu->weight_bytes(), bytes);
        const Output want = run_cpu(dir, kUpTo32);
        const Output got = run_gpu(*gpu, kUpTo32);
        expect_close(got.trace, want.trace);
        expect_close(got.logits, want.logits);
    }
}

// Each kernel serves every number of rows when it is forced.
TEST_F(GpuInt4Model, ForcedKernelsGiveTheSameActivations) {
    for (const Checkpoint& c : kCheckpoints) {
        const TempDir dir;
        write_checkpoint(dir, c);
        const Output want = run_cpu(dir, kLongPrompt);
        for (const std::string_view name : {ulie::ops::kQ4Direct, ulie::ops::kQ4Widen}) {
            SCOPED_TRACE(c.text() + " " + std::string(name));
            const auto gpu = load_forced(dir, name);
            ASSERT_TRUE(gpu);
            expect_close(run_gpu(*gpu, kLongPrompt).trace, want.trace);
        }
    }
}

// q4_tensor_core rounds the activations to BF16, for the prompt and, when forced, for one token.
// The CPU model does the same here: these random models amplify that rounding to several percent,
// which would hide a mistake. What is left are values that round to different sides.
TEST_F(GpuInt4Model, TensorCoresStayCloseToTheCpuModel) {
    if (!no_tensor_cores().empty()) {
        GTEST_SKIP() << device_->id() << " uses q4_widen: " << no_tensor_cores();
    }
    for (const Checkpoint& c : kCheckpoints) {
        SCOPED_TRACE(c.text());
        const TempDir dir;
        write_checkpoint(dir, c);
        const auto gpu = load_forced(dir, ulie::ops::kQ4TensorCore);
        ASSERT_TRUE(gpu);
        expect_close(run_gpu(*gpu, kLongPrompt).trace, run_cpu(dir, kLongPrompt, gemm_bf16).trace,
                     kRounded);
    }
}

// q4_widen_bf16 rounds the weights, and the vendor GEMM the activations.
TEST_F(GpuInt4Model, WideningToBf16StaysCloseToTheCpuModel) {
    if (!no_tensor_cores().empty()) {
        GTEST_SKIP() << device_->id() << " widens to FP32: " << no_tensor_cores();
    }
    for (const Checkpoint& c : kCheckpoints) {
        SCOPED_TRACE(c.text());
        const TempDir dir;
        write_checkpoint(dir, c);
        const auto gpu = load_forced(dir, ulie::ops::kQ4WidenBf16);
        ASSERT_TRUE(gpu);
        const bool vendor = gpu->gemm_name() != "generic";
        const Output want =
            run_cpu(dir, kLongPrompt, vendor ? gemm_bf16_weights<true> : gemm_bf16_weights<false>);
        expect_close(run_gpu(*gpu, kLongPrompt).trace, want.trace, kRounded);
    }
}

// Without a forced kernel a step has the bits of q4_direct up to 32 rows. Above them it has those
// of q4_tensor_core, or of q4_widen on a GPU without BF16 tensor cores.
TEST_F(GpuInt4Model, PicksTheKernelByTheNumberOfRows) {
    const TempDir dir;
    write_checkpoint(dir, {.family = "qwen2", .awq = true, .mlp = 128});
    const auto trace = [&](std::string_view kernel, const Steps& steps) {
        const auto gpu = kernel.empty() ? load(dir, {}) : load_forced(dir, kernel);
        return gpu ? run_gpu(*gpu, steps).trace : std::vector<std::vector<float>>{};
    };
    EXPECT_EQ(trace("", {32, 1}), trace(ulie::ops::kQ4Direct, {32, 1}));
    const auto above = trace("", {33});
    const auto widen = trace(ulie::ops::kQ4Widen, {33});
    EXPECT_NE(above, trace(ulie::ops::kQ4Direct, {33}));
    if (no_tensor_cores().empty()) {
        EXPECT_EQ(above, trace(ulie::ops::kQ4TensorCore, {33}));
        EXPECT_NE(above, widen);
    } else {
        EXPECT_EQ(above, widen);
    }
}

// Quantisers may leave a projection as it was; it is stored in 16 bits. These values fit BF16.
TEST_F(GpuInt4Model, AProjectionMayStayFloat) {
    const TempDir dir;
    const std::size_t bytes =
        write_checkpoint(dir, {.family = "qwen3"}, "model.layers.1.mlp.down_proj");
    const Output want = run_cpu(dir, kUpTo32);
    const auto exact = load(dir, {.forced_impls = kGenericGemm});
    ASSERT_TRUE(exact);
    EXPECT_EQ(exact->weight_bytes(), bytes);
    const Output got = run_gpu(*exact, kUpTo32);
    expect_close(got.trace, want.trace);
    expect_close(got.logits, want.logits);
    // The vendor GEMM rounds the activations of this projection first (scratch memory for 64 rows).
    // The other projections stay in FP32, so that this is the only rounding.
    const auto rounded = load_forced(dir, ulie::ops::kQ4Widen);
    ASSERT_TRUE(rounded);
    expect_close(run_gpu(*rounded, kLongPrompt).trace, run_cpu(dir, kLongPrompt).trace, kRounded);
}

// The start-up log states the plan first and what was allocated last: the same number for every
// form of checkpoint, with either kernel, and for steps that need no scratch memory.
TEST_F(GpuInt4Model, TheMemoryPlanEqualsWhatIsAllocated) {
    struct Case {
        Checkpoint checkpoint;
        std::string_view plain{};   // a projection left as floats
        std::string_view forced{};  // a kernel used for every number of rows
        std::size_t max_tokens = kLimits.max_tokens;
    };

    for (const Case& c : {
             Case{.checkpoint = {.family = "qwen3"}},
             Case{.checkpoint = {.family = "qwen2", .symmetric = true}},
             Case{.checkpoint = {.family = "llama", .group = -1}},
             Case{.checkpoint = {.family = "qwen2", .awq = true, .mlp = 128}},
             Case{.checkpoint = {.family = "qwen2", .symmetric = true, .zero_biases = true}},
             Case{.checkpoint = {.family = "qwen3"}, .plain = "model.layers.1.mlp.down_proj"},
             Case{.checkpoint = {.family = "qwen3"}, .forced = ulie::ops::kQ4Direct},
             Case{.checkpoint = {.family = "qwen3"}, .forced = ulie::ops::kQ4Widen},
             Case{.checkpoint = {.family = "qwen3"}, .forced = ulie::ops::kQ4TensorCore},
             Case{.checkpoint = {.family = "qwen3"}, .forced = ulie::ops::kQ4WidenBf16},
             Case{.checkpoint = {.family = "qwen3"}, .max_tokens = 24},
         }) {
        SCOPED_TRACE(c.checkpoint.text() + ", float: " + std::string(c.plain) + ", forced: " +
                     std::string(c.forced) + ", tokens: " + std::to_string(c.max_tokens));
        const TempDir dir;
        write_checkpoint(dir, c.checkpoint, c.plain);
        std::vector<json> lines;
        ulie::Logger logger{ulie::LogOptions{
            .level = ulie::LogLevel::kInfo,
            .format = ulie::LogFormat::kJson,
            .sink = [&lines](std::string_view line) { lines.push_back(json::parse(line)); }}};
        std::vector<ForcedImpl> forced;
        if (!c.forced.empty()) {
            forced.push_back({.op = OpKind::kGemm, .impl = std::string(c.forced)});
        }
        GpuModelLimits limits = kLimits;
        limits.max_tokens = c.max_tokens;
        const GpuKernelOptions options{.forced_impls = forced, .weight_dtype = DType::kI4};
        const auto gpu = GpuLlamaModel::load(dir.path(), *device_, limits, &logger, options);
        ASSERT_TRUE(gpu.ok()) << gpu.status().to_string();
        const auto field = [&lines](std::string_view message, const char* key) {
            for (const json& line : lines) {
                if (line.value("msg", "") == message) {
                    return line.value(key, int64_t{-1});
                }
            }
            return int64_t{-2};
        };
        EXPECT_EQ(field("memory plan", "weights_bytes"),
                  static_cast<int64_t>((*gpu)->weight_bytes()));
        EXPECT_EQ(field("memory plan", "total_bytes"), field("model on gpu", "allocated_bytes"));
    }
}

// A KV cache twice the size of the card is refused before anything is allocated.
TEST_F(GpuInt4Model, OneThatDoesNotFitIsRefused) {
    const TempDir dir;
    write_checkpoint(dir, {.family = "qwen3"});
    const auto config =
        ulie::models::parse_model_config(Checkpoint{.family = "qwen3"}.config().dump());
    ASSERT_TRUE(config.ok()) << config.status().to_string();
    const ulie::ops::MemoryStats before = device_->memory_stats();
    GpuModelLimits limits = kLimits;
    limits.num_blocks = static_cast<std::size_t>(
        2 * before.total / ulie::models::kv_block_bytes(*config, DType::kF32, limits.block_size));
    const GpuKernelOptions options{.weight_dtype = DType::kI4};
    const ulie::Status s =
        GpuLlamaModel::load(dir.path(), *device_, limits, nullptr, options).status();
    EXPECT_EQ(s.code(), ErrorCode::kResourceExhausted) << s.to_string();
    EXPECT_NE(s.message().find("the model does not fit"), std::string_view::npos) << s.to_string();
    EXPECT_NE(s.message().find("(int4)"), std::string_view::npos) << s.to_string();
    EXPECT_EQ(device_->memory_stats().allocated, before.allocated);
}

// With the kernels that the engine picks, and with q4_tensor_core for single tokens too (a GPU
// without it falls back to the first case).
TEST_F(GpuInt4Model, DecodeGraphsReplayTheSameBits) {
    const TempDir dir;
    write_checkpoint(dir, {.family = "qwen3", .awq = true, .mlp = 128});
    Steps steps(21, 1);
    steps.front() = 40;
    const std::vector<ForcedImpl> tensor_core = {
        {.op = OpKind::kGemm, .impl = std::string(ulie::ops::kQ4TensorCore)}};
    for (const std::vector<ForcedImpl>& forced : {std::vector<ForcedImpl>{}, tensor_core}) {
        const auto eager = load(dir, {.forced_impls = forced, .decode_graphs = DecodeGraphs::kOff});
        const auto graphs = load(dir, {.forced_impls = forced, .decode_graphs = DecodeGraphs::kOn});
        ASSERT_TRUE(eager && graphs);
        const Output want = run_gpu(*eager, steps, false);
        for (int pass = 0; pass < 3; ++pass) {
            EXPECT_EQ(run_gpu(*graphs, steps, false).logits, want.logits);
        }
        EXPECT_TRUE(graphs->graph_stats().enabled);
        EXPECT_GT(graphs->graph_stats().launches, 0U);
    }
}

TEST_F(GpuInt4Model, RefusesWhatItCannotRun) {
    const auto error = [&](const TempDir& dir, DType dtype) {
        const GpuKernelOptions options{.weight_dtype = dtype};
        return GpuLlamaModel::load(dir.path(), *device_, kLimits, nullptr, options).status();
    };
    const TempDir reordered;
    write_checkpoint(reordered, {.family = "qwen3", .act_order = true});
    const ulie::Status order = error(reordered, DType::kI4);
    EXPECT_EQ(order.code(), ErrorCode::kUnsupported) << order.to_string();
    EXPECT_NE(order.message().find("desc_act"), std::string_view::npos) << order.to_string();
    const TempDir small_groups;
    write_checkpoint(small_groups, {.family = "qwen3", .group = 8});
    const ulie::Status group = error(small_groups, DType::kI4);
    EXPECT_EQ(group.code(), ErrorCode::kUnsupported) << group.to_string();

    // The storage type and the checkpoint must match; `auto` picks the one that does.
    const TempDir dir;
    write_checkpoint(dir, {.family = "qwen3"});
    for (const DType other : {DType::kF32, DType::kBF16, DType::kI8}) {
        EXPECT_EQ(error(dir, other).code(), ErrorCode::kInvalidArgument);
    }
    const auto picked = ulie::models::gpu::pick_weight_dtype("auto", true, *device_, nullptr);
    ASSERT_TRUE(picked.ok()) << picked.status().to_string();
    EXPECT_EQ(*picked, DType::kI4);
    EXPECT_FALSE(ulie::models::gpu::pick_weight_dtype("bf16", true, *device_, nullptr).ok());
    const auto host = LlamaCpuModel::load(dir.path(), nullptr);
    ASSERT_TRUE(host.ok()) << host.status().to_string();
    const GpuKernelOptions int4{.weight_dtype = DType::kI4};
    EXPECT_EQ(GpuLlamaModel::create(*host, *device_, kLimits, nullptr, int4).status().code(),
              ErrorCode::kInvalidArgument);

    const TempDir plain;
    const json config = Checkpoint{.family = "qwen3"}.config();
    const auto model = ulie::models::parse_model_config(config.dump());
    ASSERT_TRUE(model.ok()) << model.status().to_string();
    ulie::loader::testing::write_text(plain / "config.json", config.dump());
    ulie::models::cpu::testing::write_model(*model, plain / "model.safetensors", true);
    EXPECT_EQ(error(plain, DType::kI4).code(), ErrorCode::kInvalidArgument);
    EXPECT_FALSE(ulie::models::gpu::pick_weight_dtype("int4", false, *device_, nullptr).ok());
}

}  // namespace
