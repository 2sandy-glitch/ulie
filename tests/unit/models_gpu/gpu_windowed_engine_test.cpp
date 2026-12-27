// SPDX-License-Identifier: Apache-2.0
// gpu_windowed_engine_test.cpp: a tiny random Mistral with a window of 4 through the engine on the
// GPU (T38). Running requests give back the KV blocks their next token cannot see, as on the CPU
// (T37), and every request still gets the tokens the CPU engine gives it, with chunked prefill,
// prefix caching and preemption. Skips without a GPU.

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <map>
#include <memory>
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
#include "tiny_model_util.h"
#include "ulie/model_config.h"
#include "ulie/status.h"

namespace {

using ulie::engine::Engine;
using ulie::engine::EngineConfig;
using ulie::engine::EngineOutput;
using ulie::engine::EngineRequest;
using ulie::engine::GpuModelRunner;
using ulie::engine::ModelRunner;
using ulie::models::cpu::LlamaCpuModel;
using ulie::models::gpu::GpuLlamaModel;

constexpr const char* kConfig = R"({
  "architectures": ["MistralForCausalLM"], "model_type": "mistral",
  "vocab_size": 48, "hidden_size": 16, "intermediate_size": 24, "num_hidden_layers": 2,
  "num_attention_heads": 4, "num_key_value_heads": 2, "head_dim": 8, "sliding_window": 4,
  "max_position_embeddings": 64, "rms_norm_eps": 1e-6, "rope_theta": 10000.0,
  "tie_word_embeddings": false, "torch_dtype": "float32", "eos_token_id": 2
})";

using Tokens = std::map<ulie::engine::RequestId, std::vector<int32_t>>;

EngineConfig small_config() {
    EngineConfig c;
    c.scheduler.max_num_batched_tokens = 8;
    c.scheduler.max_num_seqs = 4;
    c.num_blocks = 64;
    c.block_size = 4;
    return c;
}

std::vector<EngineRequest> requests() {
    std::vector<EngineRequest> out;
    for (std::size_t i = 0; i < 6; ++i) {
        EngineRequest r;
        r.id = i + 1;
        for (std::size_t p = 0; p < 5 + (5 * i); ++p) {
            r.prompt.push_back(static_cast<int32_t>(((p * 7) + (i % 3)) % 48));
        }
        r.params.temperature = 0.0F;
        r.params.ignore_eos = true;
        r.params.max_tokens = 12;
        out.push_back(std::move(r));
    }
    return out;
}

// Runs every request to its end; returns the most KV blocks in use after a step.
int64_t run(Engine& e) {
    int64_t peak = 0;
    for (EngineRequest& r : requests()) {
        EXPECT_TRUE(e.submit(std::move(r)).ok());
    }
    for (int i = 0; i < 10000; ++i) {
        const auto ran = e.step();
        EXPECT_TRUE(ran.ok()) << ran.status().to_string();
        const ulie::Status inv = e.check_invariants();
        EXPECT_TRUE(inv.ok()) << inv.to_string();
        peak = std::max(peak, static_cast<int64_t>(e.stats().kv_blocks_used));
        if (!ran.ok() || !*ran) {
            break;
        }
    }
    return peak;
}

TEST(GpuWindowedEngine, FreesOldBlocksAndEqualsTheCpu) {
    auto probe = ulie::gpu::device_probe().probe();
    if (!probe.ok() || probe->devices.empty()) {
        GTEST_SKIP() << "no GPU";
    }
    const ulie::loader::testing::TempDir dir;
    ulie::loader::testing::write_text(dir / "config.json", kConfig);
    const auto parsed = ulie::models::parse_model_config(kConfig);
    ASSERT_TRUE(parsed.ok()) << parsed.status().to_string();
    ulie::models::cpu::testing::write_model(*parsed, dir / "model.safetensors", true);
    const auto cpu = LlamaCpuModel::load(dir.path(), nullptr);
    ASSERT_TRUE(cpu.ok()) << cpu.status().to_string();

    const auto sink_to = [](Tokens& out) {
        return [&out](const EngineOutput& o) {
            EXPECT_TRUE(o.error.ok()) << o.error.to_string();
            auto& ids = out[o.id];
            ids.insert(ids.end(), o.tokens.begin(), o.tokens.end());
        };
    };
    Tokens want;
    {
        auto e = Engine::create(small_config(), *cpu, sink_to(want), nullptr);
        ASSERT_TRUE(e.ok()) << e.status().to_string();
        run(**e);
    }
    ASSERT_EQ(want.size(), requests().size());

    EngineConfig cached = small_config();
    cached.scheduler.enable_prefix_caching = true;
    EngineConfig tight = small_config();
    tight.scheduler.admission = ulie::scheduler::AdmissionMode::kRecompute;
    tight.num_blocks = 11;  // the longest request needs 42 tokens
    const std::vector<EngineConfig> configs = {small_config(), cached, tight};
    for (std::size_t c = 0; c < configs.size(); ++c) {
        SCOPED_TRACE(c);
        const EngineConfig& config = configs[c];
        auto gpu = GpuLlamaModel::create(*cpu, *probe->devices.front(),
                                         {.max_tokens = 8,
                                          .max_seqs = 4,
                                          .max_blocks_per_seq = 16,
                                          .num_blocks = static_cast<std::size_t>(config.num_blocks),
                                          .block_size = 4},
                                         nullptr);
        ASSERT_TRUE(gpu.ok()) << gpu.status().to_string();
        GpuLlamaModel& model = **gpu;
        const Engine::RunnerFactory factory =
            [&](const ulie::engine::RowTable& rows) -> ulie::Result<std::unique_ptr<ModelRunner>> {
            ULIE_ASSIGN_OR_RETURN(
                std::unique_ptr<GpuModelRunner> r,
                GpuModelRunner::create(model, rows, config.num_blocks, config.block_size));
            return std::unique_ptr<ModelRunner>(std::move(r));
        };
        Tokens got;
        auto e = Engine::create(config, model.config(), factory, sink_to(got), nullptr);
        ASSERT_TRUE(e.ok()) << e.status().to_string();
        // At most 3 blocks for each of 4 requests, and 2 more while a prefill chunk runs.
        EXPECT_LE(run(**e), (4 * 3) + 2);
        EXPECT_EQ((*e)->stats().kv_blocks_used, 0);
        EXPECT_EQ(got, want);
    }
}

}  // namespace
