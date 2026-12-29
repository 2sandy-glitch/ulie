// SPDX-License-Identifier: Apache-2.0
// gpu_engine_kv_test.cpp: the engine on the GPU with FP32 and BF16 weights, FP32 and int8 KV (ST2,
// #70), on a tiny random Qwen3 checkpoint. A request's answer must not depend on what runs beside
// it: alone, batched, chunked, from the prefix cache, and preempted and recomputed in a tight pool
// all give the same tokens and, bit for bit, the same log-probabilities. int8 KV makes this a sharp
// test, because a cached row that is quantised twice, or read with another row's scale, changes
// the numbers.
//
// Exact equality needs kernels whose rows do not depend on the batch shape: the generic GEMM and
// the tiled attention kernel. With the fast kernels the same schedule must give the same tokens
// and log-probabilities with decode graphs on and off (ST1). Skips without a GPU.

#include <cstddef>
#include <cstdint>
#include <map>
#include <memory>
#include <random>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include <gtest/gtest.h>

#include "engine/engine.h"
#include "engine/gpu/gpu_model_runner.h"
#include "gpu_device.h"
#include "loader_test_util.h"
#include "models/cpu/llama_cpu_model.h"
#include "models/gpu/gpu_llama_model.h"
#include "ops/device.h"
#include "ops/ops_registry.h"
#include "sampler/sampling_params.h"
#include "tiny_model_util.h"
#include "ulie/dtype.h"
#include "ulie/model_config.h"
#include "ulie/status.h"

namespace {

using ulie::DType;
using ulie::engine::Engine;
using ulie::engine::EngineConfig;
using ulie::engine::EngineRequest;
using ulie::models::cpu::LlamaCpuModel;
using ulie::models::gpu::DecodeGraphs;
using ulie::models::gpu::GpuKernelOptions;
using ulie::models::gpu::GpuLlamaModel;

// vocab 48, hidden 16, 2 layers, 4 heads of 8 over 2 KV heads, as tests/unit/engine.
constexpr const char* kConfig = R"({
  "architectures": ["Qwen3ForCausalLM"], "model_type": "qwen3",
  "vocab_size": 48, "hidden_size": 16, "intermediate_size": 24, "num_hidden_layers": 2,
  "num_attention_heads": 4, "num_key_value_heads": 2, "head_dim": 8,
  "max_position_embeddings": 64, "rms_norm_eps": 1e-6, "rope_theta": 10000.0,
  "tie_word_embeddings": false, "torch_dtype": "float32", "eos_token_id": 2
})";

const ulie::ops::ForcedImpl kGenericGemm[] = {{.op = ulie::ops::OpKind::kGemm, .impl = "generic"}};

using Tokens = std::map<uint64_t, std::vector<int32_t>>;
// Per request and token: its log-probability, then id and log-probability of the 20 best tokens.
using Logprobs = std::map<uint64_t, std::vector<double>>;

struct RunResult {
    Tokens tokens;
    Logprobs logprobs;
    ulie::engine::EngineStats stats;
    uint64_t graph_launches = 0;
};

// Every log-probability is a function of the whole FP32 logit row, so comparing them finds a
// changed bit that is too small to change a token.
void expect_same_answers(const RunResult& got, const RunResult& want, const char* what) {
    EXPECT_EQ(got.tokens, want.tokens) << what;
    EXPECT_FALSE(want.logprobs.empty());
    EXPECT_TRUE(got.logprobs == want.logprobs) << what << ": other log-probabilities";
}

// Storage of the weights and of the KV cache.
using KvParam = std::tuple<DType, DType>;

class GpuEngineKv : public ::testing::TestWithParam<KvParam> {
protected:
    void SetUp() override {
        auto probe = ulie::gpu::device_probe().probe();
        if (!probe.ok() || probe->devices.empty()) {
            GTEST_SKIP() << "no GPU";
        }
        device_ = std::move(probe->devices.front());
        ulie::loader::testing::write_text(dir_ / "config.json", kConfig);
        auto config = ulie::models::parse_model_config(kConfig);
        ASSERT_TRUE(config.ok()) << config.status().to_string();
        ulie::models::cpu::testing::write_model(*config, dir_ / "model.safetensors", true);
        auto host = LlamaCpuModel::load(dir_.path(), nullptr);
        ASSERT_TRUE(host.ok()) << host.status().to_string();
        host_ = std::make_unique<LlamaCpuModel>(std::move(host).value());
    }

    static GpuKernelOptions batch_invariant_kernels() {
        return {.forced_impls = kGenericGemm,
                .decode_kernel = false,
                .weight_dtype = std::get<0>(GetParam()),
                .decode_graphs = DecodeGraphs::kOff,
                .kv_dtype = std::get<1>(GetParam())};
    }

    static EngineConfig small_config() {
        EngineConfig c;
        c.scheduler.max_num_batched_tokens = 8;  // long prompts are chunked
        c.scheduler.max_num_seqs = 4;            // the rest wait
        c.num_blocks = 64;
        c.block_size = 4;
        c.max_waiting = 32;
        return c;
    }

    // Requests that share a 13-token start, greedy and seeded sampling, 12 new tokens each.
    static std::vector<EngineRequest> requests() {
        std::mt19937 rng(70);
        std::vector<EngineRequest> out;
        for (std::size_t i = 0; i < 8; ++i) {
            EngineRequest r;
            r.id = 100 + i;
            for (int32_t t = 0; t < 13; ++t) {
                r.prompt.push_back(5 + (t * 7) % 40);
            }
            const std::size_t own = 3 + (rng() % 12);
            for (std::size_t t = 0; t < own; ++t) {
                r.prompt.push_back(3 + static_cast<int32_t>(rng() % 45));
            }
            r.params.temperature = i % 2 == 0 ? 0.0F : 1.3F;
            r.params.seed = 7 + i;
            r.params.max_tokens = 12;
            r.params.ignore_eos = true;
            r.params.logprobs = ulie::sampler::kMaxLogprobs;
            out.push_back(std::move(r));
        }
        return out;
    }

    // Runs `waves` one after another (each to idle) through one engine on a new GPU model.
    RunResult run(const EngineConfig& config, const GpuKernelOptions& kernels,
                  const std::vector<std::vector<EngineRequest>>& waves) {
        RunResult out;
        auto model = GpuLlamaModel::create(
            *host_, *device_,
            {.max_tokens = static_cast<std::size_t>(config.scheduler.max_num_batched_tokens),
             .max_seqs = static_cast<std::size_t>(config.scheduler.max_num_seqs),
             .max_blocks_per_seq = 16,
             .num_blocks = static_cast<std::size_t>(config.num_blocks),
             .block_size = static_cast<std::size_t>(config.block_size)},
            nullptr, kernels);
        EXPECT_TRUE(model.ok()) << model.status().to_string();
        if (!model.ok()) {
            return out;
        }
        GpuLlamaModel& m = **model;
        EXPECT_EQ(m.kv_dtype(), kernels.kv_dtype);
        auto engine = Engine::create(
            config, m.config(),
            [&](const ulie::engine::RowTable& rows)
                -> ulie::Result<std::unique_ptr<ulie::engine::ModelRunner>> {
                ULIE_ASSIGN_OR_RETURN(std::unique_ptr<ulie::engine::GpuModelRunner> r,
                                      ulie::engine::GpuModelRunner::create(
                                          m, rows, config.num_blocks, config.block_size));
                return std::unique_ptr<ulie::engine::ModelRunner>(std::move(r));
            },
            [&](const ulie::engine::EngineOutput& o) {
                EXPECT_TRUE(o.error.ok()) << o.error.to_string();
                auto& ids = out.tokens[o.id];
                ids.insert(ids.end(), o.tokens.begin(), o.tokens.end());
                auto& logprobs = out.logprobs[o.id];
                for (const auto& token : o.logprobs) {
                    logprobs.push_back(token.logprob);
                    for (const auto& best : token.top) {
                        logprobs.push_back(static_cast<double>(best.id));
                        logprobs.push_back(best.logprob);
                    }
                }
            },
            nullptr);
        EXPECT_TRUE(engine.ok()) << engine.status().to_string();
        if (!engine.ok()) {
            return out;
        }
        for (const auto& wave : waves) {
            for (const EngineRequest& r : wave) {
                EXPECT_TRUE((*engine)->submit(r).ok());
            }
            for (int i = 0; i < 10000; ++i) {
                auto ran = (*engine)->step();
                EXPECT_TRUE(ran.ok()) << ran.status().to_string();
                EXPECT_TRUE((*engine)->check_invariants().ok());
                if (!ran.ok() || !*ran) {
                    break;
                }
            }
        }
        out.stats = (*engine)->stats();
        out.graph_launches = m.graph_stats().launches;
        return out;
    }

    // Every request in its own wave.
    static std::vector<std::vector<EngineRequest>> one_by_one(
        const std::vector<EngineRequest>& reqs) {
        std::vector<std::vector<EngineRequest>> waves;
        for (const EngineRequest& r : reqs) {
            waves.push_back({r});
        }
        return waves;
    }

    std::unique_ptr<ulie::ops::Device> device_;
    ulie::loader::testing::TempDir dir_;
    std::unique_ptr<LlamaCpuModel> host_;
};

TEST_P(GpuEngineKv, TokensDoNotDependOnTheSchedule) {
    const auto reqs = requests();
    const auto kernels = batch_invariant_kernels();
    EngineConfig whole = small_config();  // whole prompts, one request at a time
    whole.scheduler.max_num_batched_tokens = 64;
    whole.scheduler.enable_chunked_prefill = false;
    const RunResult want = run(whole, kernels, one_by_one(reqs));
    ASSERT_EQ(want.tokens.size(), reqs.size());
    for (const auto& [id, ids] : want.tokens) {
        ASSERT_EQ(ids.size(), 12U) << id;
    }

    expect_same_answers(run(small_config(), kernels, {reqs}), want, "batched and chunked");

    // Two waves, so the second one starts from blocks the first one left in the prefix cache.
    const std::vector<std::vector<EngineRequest>> halves{{reqs.begin(), reqs.begin() + 4},
                                                         {reqs.begin() + 4, reqs.end()}};
    EngineConfig cached = small_config();
    cached.scheduler.enable_prefix_caching = true;
    const RunResult with_cache = run(cached, kernels, halves);
    expect_same_answers(with_cache, want, "prefix cache");
    EXPECT_GT(with_cache.stats.prefix_hit_tokens, 0U);

    EngineConfig tight = small_config();  // 56 tokens for 4 running requests of up to 39
    tight.scheduler.admission = ulie::scheduler::AdmissionMode::kRecompute;
    tight.num_blocks = 14;
    const RunResult preempted = run(tight, kernels, {reqs});
    expect_same_answers(preempted, want, "preemption");
    EXPECT_GT(preempted.stats.preemptions, 0U);

    tight.scheduler.enable_prefix_caching = true;
    const RunResult both = run(tight, kernels, halves);
    expect_same_answers(both, want, "prefix cache and preemption");
    EXPECT_GT(both.stats.preemptions, 0U);
    EXPECT_GT(both.stats.prefix_hit_tokens, 0U);
}

TEST_P(GpuEngineKv, GraphsGiveTheEagerTokens) {
    const auto reqs = requests();
    EngineConfig config = small_config();
    config.scheduler.enable_prefix_caching = true;
    config.scheduler.admission = ulie::scheduler::AdmissionMode::kRecompute;
    config.num_blocks = 14;
    GpuKernelOptions kernels{.weight_dtype = std::get<0>(GetParam()),
                             .split_kv_chunk = 8,
                             .decode_graphs = DecodeGraphs::kOff,
                             .kv_dtype = std::get<1>(GetParam())};
    const RunResult eager = run(config, kernels, {reqs, reqs});
    kernels.decode_graphs = DecodeGraphs::kOn;
    const RunResult graphs = run(config, kernels, {reqs, reqs});
    expect_same_answers(graphs, eager, "graphs");
    EXPECT_EQ(eager.graph_launches, 0U);
    EXPECT_GT(graphs.graph_launches, 0U);
    EXPECT_GT(graphs.stats.preemptions, 0U);
}

INSTANTIATE_TEST_SUITE_P(WeightAndKvDtypes, GpuEngineKv,
                         ::testing::Combine(::testing::Values(DType::kF32, DType::kBF16),
                                            ::testing::Values(DType::kF32, DType::kI8)),
                         [](const ::testing::TestParamInfo<KvParam>& param_info) {
                             return std::string(ulie::dtype_name(std::get<0>(param_info.param))) +
                                    "_weights_" +
                                    std::string(ulie::dtype_name(std::get<1>(param_info.param))) +
                                    "_kv";
                         });

}  // namespace
