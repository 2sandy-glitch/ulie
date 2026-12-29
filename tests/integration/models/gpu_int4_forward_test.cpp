// SPDX-License-Identifier: Apache-2.0
// gpu_int4_forward_test.cpp: real GPTQ and AWQ checkpoints on a GPU (T47) against the CPU model,
// which widens the same weights to FP32 exactly. Both run the same tokens: the CPU model's greedy
// choice after each golden prompt of Qwen3-0.6B (the Qwen models share their token ids).
//
// No rule says yet how far an INT4 model may be from that reference (D27: Santhosh sets it). So the
// test asserts that every step runs and gives finite logits, and prints what a rule would judge:
// each step where the GPU prefers another token, with the gap between the reference's two best
// logits, and the largest logit error.
//
// A model is skipped when it is not in the Hugging Face cache; ULIE_TEST_INT4_MODEL=<folder> adds
// one. The reference needs host memory for the FP32 weights. Skips without a GPU.

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <iostream>
#include <memory>
#include <numeric>
#include <string>
#include <string_view>
#include <tuple>
#include <utility>
#include <vector>

#include <gtest/gtest.h>

#include "gpu_device.h"
#include "models/cpu/llama_cpu_model.h"
#include "models/gpu/gpu_llama_model.h"
#include "ops/device.h"
#include "ops/op_kind.h"
#include "ops/ops_registry.h"
#include "testkit/golden_check.h"
#include "ulie/dtype.h"

namespace {

namespace fs = std::filesystem;
using ulie::models::cpu::LlamaCpuModel;
using ulie::models::gpu::GpuKernelOptions;
using ulie::models::gpu::GpuLlamaModel;
using ulie::models::gpu::GpuModelLimits;
using ulie::ops::ForcedImpl;
using ulie::ops::OpKind;

constexpr std::size_t kNewTokens = 32;
constexpr GpuModelLimits kLimits{
    .max_tokens = 512, .max_seqs = 1, .max_blocks_per_seq = 32, .num_blocks = 32, .block_size = 16};

struct Model {
    std::string_view name;
    std::string_view repo;  // empty: the folder in ULIE_TEST_INT4_MODEL
    std::string_view revision;
};

constexpr Model kGptq{.name = "qwen2_5_0_5b_gptq",
                      .repo = "Qwen/Qwen2.5-0.5B-Instruct-GPTQ-Int4",
                      .revision = "c34a4a91629f09f73a285f32dbd26106b033c654"};
constexpr Model kAwq{.name = "qwen2_5_0_5b_awq",
                     .repo = "Qwen/Qwen2.5-0.5B-Instruct-AWQ",
                     .revision = "db09cd27ead7fee40cdee309693cf83601b9c899"};
constexpr Model kExtra{.name = "extra", .repo = {}, .revision = {}};

fs::path model_dir(const Model& m) {
    if (m.repo.empty()) {
#if defined(_MSC_VER)
#pragma warning(push)
#pragma warning(disable : 4996)  // getenv: deprecated by MSVC, fine in single-threaded tests
#endif
        const char* v = std::getenv("ULIE_TEST_INT4_MODEL");  // NOLINT(concurrency-mt-unsafe)
#if defined(_MSC_VER)
#pragma warning(pop)
#endif
        return v != nullptr ? fs::path(v) : fs::path();
    }
    ulie::testkit::GoldenSet pinned;
    pinned.repo = m.repo;
    pinned.revision = m.revision;
    return ulie::testkit::hf_snapshot(pinned);
}

// The model, and whether the vendor GEMM is switched off. It rounds the activations of the 16-bit
// LM head to 16 bits, which moves the logits more than the INT4 kernels do.
using Param = std::tuple<Model, bool>;

class GpuInt4Checkpoint : public ::testing::TestWithParam<Param> {};

TEST_P(GpuInt4Checkpoint, ReportsAgreementWithTheCpuModel) {
    const auto& [model, generic] = GetParam();
    auto probe = ulie::gpu::device_probe().probe();
    if (!probe.ok() || probe->devices.empty()) {
        GTEST_SKIP() << "no GPU";
    }
    const fs::path dir = model_dir(model);
    if (dir.empty() || !fs::exists(dir / "config.json")) {
        GTEST_SKIP() << "no model at \"" << dir.string() << "\"";
    }
    const auto golden = ulie::testkit::load_golden(fs::path(ULIE_GOLDEN_DIR) / "qwen3-0.6b");
    ASSERT_TRUE(golden.ok()) << golden.status().to_string();

    const std::vector<ForcedImpl> no_vendor = {{.op = OpKind::kGemm, .impl = "generic"}};
    GpuKernelOptions options{.weight_dtype = ulie::DType::kI4};
    if (generic) {
        options.forced_impls = no_vendor;
    }
    auto gpu = GpuLlamaModel::load(dir, *probe->devices.front(), kLimits, nullptr, options);
    ASSERT_TRUE(gpu.ok()) << gpu.status().to_string();
    const auto cpu = LlamaCpuModel::load(dir, nullptr);
    ASSERT_TRUE(cpu.ok()) << cpu.status().to_string();

    const std::string label = "[gpu int4] " + std::string(model.name) + " " +
                              std::string((*gpu)->gemm_name()) + " LM head";
    const auto vocab = static_cast<std::size_t>(cpu->config().vocab_size);
    std::vector<int32_t> blocks(kLimits.num_blocks);
    std::iota(blocks.begin(), blocks.end(), 0);
    const std::vector<int32_t> indptr{0, static_cast<int32_t>(blocks.size())};
    std::size_t steps = 0;
    std::size_t same = 0;
    float worst_error = 0.0F;
    float worst_gap = 0.0F;  // of the reference, at a step where the GPU prefers another token
    for (const ulie::testkit::GoldenPrompt& p : golden->prompts) {
        ASSERT_LE(p.input.size() + kNewTokens, blocks.size() * kLimits.block_size);
        auto cache = cpu->new_paged_cache(kLimits.num_blocks, kLimits.block_size);
        ASSERT_TRUE(cache.ok()) << cache.status().to_string();
        std::vector<int32_t> ids = p.input;
        int32_t done = 0;
        for (std::size_t s = 0; s < kNewTokens; ++s, ++steps) {
            std::vector<int32_t> positions(ids.size());
            std::iota(positions.begin(), positions.end(), done);
            const std::vector<int32_t> sequence(ids.size(), 0);
            const std::vector<int32_t> last{static_cast<int32_t>(ids.size()) - 1};
            const ulie::models::cpu::PagedBatch batch{.token_ids = ids,
                                                      .positions = positions,
                                                      .token_seq = sequence,
                                                      .indptr = indptr,
                                                      .indices = blocks,
                                                      .logit_tokens = last};
            std::vector<float> want(vocab);
            std::vector<float> got(vocab);
            ASSERT_TRUE(cpu->forward_paged(batch, *cache, want).ok());
            const ulie::Status run = (*gpu)->forward_paged(batch, got);
            ASSERT_TRUE(run.ok()) << run.to_string();
            ASSERT_TRUE(std::ranges::all_of(got, [](float v) { return std::isfinite(v); }))
                << p.id << ", step " << s;
            for (std::size_t i = 0; i < vocab; ++i) {
                worst_error = std::max(worst_error, std::fabs(got[i] - want[i]));
            }
            const auto best = std::ranges::max_element(want) - want.begin();
            const auto best_gpu = std::ranges::max_element(got) - got.begin();
            if (best_gpu == best) {
                ++same;
            } else {
                std::vector<float> rest = want;
                rest[static_cast<std::size_t>(best)] = -INFINITY;
                const float gap = want[static_cast<std::size_t>(best)] - std::ranges::max(rest);
                worst_gap = std::max(worst_gap, gap);
                std::cout << label << ", " << p.id << " step " << s << ": token " << best_gpu
                          << ", reference " << best << ", gap of the reference's best two " << gap
                          << "\n";
            }
            done += static_cast<int32_t>(ids.size());
            ids = {static_cast<int32_t>(best)};
        }
    }
    std::cout << label << ": " << same << " of " << steps
              << " steps give the reference's token; largest logit error " << worst_error
              << "; largest gap with another token " << worst_gap << "; weights "
              << (*gpu)->weight_bytes() << " bytes\n";
}

INSTANTIATE_TEST_SUITE_P(Models, GpuInt4Checkpoint,
                         ::testing::Combine(::testing::Values(kGptq, kAwq, kExtra),
                                            ::testing::Bool()),
                         [](const ::testing::TestParamInfo<Param>& test) {
                             return std::string(std::get<0>(test.param).name) +
                                    (std::get<1>(test.param) ? "_generic" : "");
                         });

}  // namespace
