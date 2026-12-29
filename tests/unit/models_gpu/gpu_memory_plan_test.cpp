// SPDX-License-Identifier: Apache-2.0
// gpu_memory_plan_test.cpp: the memory plan (models/memory_plan.h) against the bytes GpuLlamaModel
// really allocates, and a model that cannot fit is refused before anything is allocated (T49,
// D32). Skips without a GPU.

#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include <gtest/gtest.h>
#include <nlohmann/json.hpp>

#include "gpu_device.h"
#include "loader_test_util.h"
#include "models/cpu/llama_cpu_model.h"
#include "models/gpu/gpu_llama_model.h"
#include "models/gpu/gpu_memory_check.h"
#include "models/memory_plan.h"
#include "ops/device.h"
#include "tiny_model_util.h"
#include "ulie/dtype.h"
#include "ulie/log.h"
#include "ulie/model_config.h"
#include "ulie/status.h"

namespace {

using ulie::DType;
using ulie::ErrorCode;
using ulie::loader::testing::TempDir;
using ulie::loader::testing::write_text;
using ulie::models::kv_block_bytes;
using ulie::models::ModelConfig;
using ulie::models::plan_memory;
using ulie::models::cpu::LlamaCpuModel;
using ulie::models::gpu::GpuKernelOptions;
using ulie::models::gpu::GpuLlamaModel;
using ulie::models::gpu::GpuModelLimits;
using ulie::models::gpu::memory_settings;

// 2 layers of the shapes in gpu_llama_model_test.cpp. The families differ in the optional tensors:
// QK-norm (Qwen3), q/k/v bias (Qwen2), q/k/v/o bias and a tied LM head (Llama).
std::string tiny_config(std::string_view family) {
    nlohmann::json j = {{"vocab_size", 64},
                        {"hidden_size", 32},
                        {"intermediate_size", 48},
                        {"num_hidden_layers", 2},
                        {"num_attention_heads", 4},
                        {"num_key_value_heads", 2},
                        {"max_position_embeddings", 128},
                        {"rms_norm_eps", 1e-6},
                        {"rope_theta", 10000.0},
                        {"tie_word_embeddings", false},
                        {"torch_dtype", "float32"},
                        {"eos_token_id", 2}};
    if (family == "qwen3") {
        j.update({{"architectures", {"Qwen3ForCausalLM"}}, {"model_type", "qwen3"}});
        j["head_dim"] = 8;
    } else if (family == "qwen2") {
        j.update({{"architectures", {"Qwen2ForCausalLM"}}, {"model_type", "qwen2"}});
    } else {
        j.update({{"architectures", {"LlamaForCausalLM"}}, {"model_type", "llama"}});
        j["attention_bias"] = true;
        j["tie_word_embeddings"] = true;
    }
    return j.dump();
}

// The first GPU and one tiny checkpoint, on disk and loaded on the CPU.
struct Fixture {
    explicit Fixture(std::string_view family) {
        auto probe = ulie::gpu::device_probe().probe();
        if (!probe.ok() || probe->devices.empty()) {
            return;
        }
        const std::string json = tiny_config(family);
        write_text(dir / "config.json", json);
        auto parsed = ulie::models::parse_model_config(json);
        EXPECT_TRUE(parsed.ok()) << parsed.status().to_string();
        if (!parsed.ok()) {
            return;
        }
        config = std::move(parsed).value();
        ulie::models::cpu::testing::write_model(config, dir / "model.safetensors",
                                                !config.tie_word_embeddings);
        auto cpu = LlamaCpuModel::load(dir.path(), nullptr);
        EXPECT_TRUE(cpu.ok()) << cpu.status().to_string();
        if (cpu.ok()) {
            host.emplace(std::move(cpu).value());
            device = std::move(probe->devices.front());
        }
    }

    TempDir dir;
    ModelConfig config;
    std::optional<LlamaCpuModel> host;
    std::unique_ptr<ulie::ops::Device> device;  // null: no GPU
};

// Every byte GpuLlamaModel takes is in the plan, and the plan has no byte more.
TEST(GpuMemoryPlan, EqualsWhatTheModelAllocates) {
    // Steps over 32 tokens need a scratch buffer with INT8 weights, and contexts over
    // split_kv_chunk keys the split-KV workspace: one set of limits with both, one with neither.
    const GpuModelLimits large{.max_tokens = 64,
                               .max_seqs = 4,
                               .max_blocks_per_seq = 16,
                               .num_blocks = 32,
                               .block_size = 4};
    const GpuModelLimits small{
        .max_tokens = 24, .max_seqs = 3, .max_blocks_per_seq = 2, .num_blocks = 7, .block_size = 4};
    for (const char* family : {"qwen3", "qwen2", "llama"}) {
        const Fixture f(family);
        if (f.device == nullptr) {
            GTEST_SKIP() << "no GPU";
        }
        for (const GpuModelLimits& limits : {large, small}) {
            for (const DType weights : {DType::kF32, DType::kBF16, DType::kF16, DType::kI8}) {
                for (const DType kv : {DType::kF32, DType::kI8}) {
                    SCOPED_TRACE(std::string(family) + " weights " +
                                 std::string(ulie::dtype_name(weights)) + " kv " +
                                 std::string(ulie::dtype_name(kv)) + " tokens " +
                                 std::to_string(limits.max_tokens));
                    const GpuKernelOptions kernels{
                        .weight_dtype = weights, .split_kv_chunk = 8, .kv_dtype = kv};
                    const auto plan = plan_memory(f.config, memory_settings(limits, kernels));
                    ASSERT_TRUE(plan.ok()) << plan.status().to_string();

                    const uint64_t before = f.device->memory_stats().allocated;
                    const auto model =
                        GpuLlamaModel::create(*f.host, *f.device, limits, nullptr, kernels);
                    ASSERT_TRUE(model.ok()) << model.status().to_string();
                    EXPECT_EQ((*model)->weight_bytes(), plan->weights);
                    EXPECT_EQ((*model)->kv_bytes(), plan->kv);
                    EXPECT_EQ(f.device->memory_stats().allocated - before, plan->total());
                }
            }
        }
    }
}

// A KV cache twice the size of the card: refused by create() and by both ways through load(), with
// no memory taken and a message that names settings that fit. Under WSL2 the driver would have
// "allocated" it in system memory.
TEST(GpuMemoryPlan, AModelLargerThanTheCardIsRefused) {
    const Fixture f("qwen3");
    if (f.device == nullptr) {
        GTEST_SKIP() << "no GPU";
    }
    constexpr std::size_t kBlockSize = 16;
    const uint64_t total = f.device->memory_stats().total;
    const uint64_t blocks = 2 * total / kv_block_bytes(f.config, DType::kF32, kBlockSize);
    const GpuModelLimits limits{.max_tokens = 64,
                                .max_seqs = 4,
                                .max_blocks_per_seq = 8,
                                .num_blocks = static_cast<std::size_t>(blocks),
                                .block_size = kBlockSize};
    const uint64_t before = f.device->memory_stats().allocated;
    const auto expect_refused = [&](const ulie::Status& status) {
        EXPECT_EQ(status.code(), ErrorCode::kResourceExhausted) << status.to_string();
        EXPECT_NE(status.message().find("the model does not fit"), std::string_view::npos)
            << status.to_string();
        EXPECT_NE(status.message().find("kv-cache-mib"), std::string_view::npos)
            << status.to_string();
        EXPECT_EQ(f.device->memory_stats().allocated, before);
    };
    expect_refused(GpuLlamaModel::create(*f.host, *f.device, limits, nullptr).status());
    for (const DType weights : {DType::kF32, DType::kBF16}) {
        SCOPED_TRACE(ulie::dtype_name(weights));
        expect_refused(GpuLlamaModel::load(f.dir.path(), *f.device, limits, nullptr,
                                           GpuKernelOptions{.weight_dtype = weights})
                           .status());
    }
}

// The start-up log states the plan first and what was allocated last: the same number.
TEST(GpuMemoryPlan, TheLogStatesPlanAndResult) {
    const Fixture f("qwen3");
    if (f.device == nullptr) {
        GTEST_SKIP() << "no GPU";
    }
    std::vector<nlohmann::json> lines;
    ulie::Logger logger{ulie::LogOptions{
        .level = ulie::LogLevel::kInfo,
        .format = ulie::LogFormat::kJson,
        .sink = [&lines](std::string_view line) { lines.push_back(nlohmann::json::parse(line)); }}};
    const GpuModelLimits limits{.max_tokens = 64,
                                .max_seqs = 4,
                                .max_blocks_per_seq = 8,
                                .num_blocks = 32,
                                .block_size = 4};
    const auto model = GpuLlamaModel::create(*f.host, *f.device, limits, &logger);
    ASSERT_TRUE(model.ok()) << model.status().to_string();
    const auto field = [&lines](std::string_view message, const char* key) {
        for (const nlohmann::json& line : lines) {
            if (line.value("msg", "") == message) {
                return line.value(key, int64_t{-1});
            }
        }
        return int64_t{-2};
    };
    EXPECT_GT(field("memory plan", "total_bytes"), 0);
    EXPECT_EQ(field("memory plan", "total_bytes"), field("model on gpu", "allocated_bytes"));
    EXPECT_GT(field("memory plan", "free_bytes"), 0);
    EXPECT_GE(field("model on gpu", "free_bytes"), 0);
}

}  // namespace
