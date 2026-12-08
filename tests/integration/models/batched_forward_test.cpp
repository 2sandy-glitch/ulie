// SPDX-License-Identifier: Apache-2.0
// batched_forward_test.cpp: batch invariance of the paged CPU forward on the real golden models
// (T14, D27 invariance). For every model, the 8 golden prompts run one at a time (paged greedy,
// the reference), then all together in several batched schedules that mix prefill chunks and
// decode tokens in one flattened batch, with different admission orders, prefill chunk sizes, step
// budgets and block sizes. Every prompt must get the same ids and bit-identical logits at every
// step as when it ran alone, and the ids must equal the Hugging Face goldens.
//
// The GEMM is gemm_blocked: its rows do not depend on how many rows a call has. OpenBLAS breaks
// that (measured on the laptop: row results change between m <= 5 and m >= 7), so a batch through
// BLAS is close to, but not bit-identical with, the same prompts run alone. See
// docs/design/modules/backend-cpu.md (T14).

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <memory>
#include <span>
#include <sstream>
#include <string>
#include <vector>

#include <gtest/gtest.h>
#include <nlohmann/json.hpp>

#include "backends/cpu/cpu_kernels.h"
#include "engine/batch_generate.h"
#include "engine/greedy_generate.h"
#include "models/cpu/llama_cpu_model.h"
#include "ulie/status.h"

namespace {

namespace fs = std::filesystem;
using nlohmann::json;
using ulie::engine::BatchGreedyOptions;
using ulie::engine::BatchToken;
using ulie::models::cpu::LlamaCpuModel;

const fs::path kGoldenDir = ULIE_GOLDEN_DIR;  // NOLINT(cert-err58-cpp): test constant

json read_json(const fs::path& path) {
    const std::ifstream in(path, std::ios::binary);
    if (!in) {
        return {};
    }
    std::stringstream buf;
    buf << in.rdbuf();
    return json::parse(buf.str(), nullptr, /*allow_exceptions=*/false);
}

std::string env_or_empty(const char* name) {
    const char* v = std::getenv(name);  // NOLINT(concurrency-mt-unsafe): tests are single-threaded
    return v != nullptr ? std::string(v) : std::string();
}

// Hugging Face hub cache, resolved like huggingface_hub does.
fs::path hf_hub_cache() {
    if (auto v = env_or_empty("HF_HUB_CACHE"); !v.empty()) {
        return v;
    }
    if (auto v = env_or_empty("HF_HOME"); !v.empty()) {
        return fs::path(v) / "hub";
    }
    if (auto v = env_or_empty("XDG_CACHE_HOME"); !v.empty()) {
        return fs::path(v) / "huggingface" / "hub";
    }
    auto home = env_or_empty("HOME");
    if (home.empty()) {
        home = env_or_empty("USERPROFILE");
    }
    return fs::path(home) / ".cache" / "huggingface" / "hub";
}

bool same_bits(const std::vector<float>& a, const std::vector<float>& b) {
    return a.size() == b.size() && std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0;
}

struct Alone {
    std::vector<int32_t> tokens;
    std::vector<std::vector<float>> logits;
};

class BatchedForward : public ::testing::TestWithParam<std::string> {
protected:
    void SetUp() override {
        manifest_ = read_json(kGoldenDir / GetParam() / "manifest.json");
        ASSERT_TRUE(manifest_.is_object()) << "missing golden manifest for " << GetParam();
        const std::string repo = manifest_.at("repo").get<std::string>();
        const std::string revision = manifest_.at("revision").get<std::string>();
        std::string folder = "models--" + repo;
        for (std::size_t pos = 0; (pos = folder.find('/', pos)) != std::string::npos;) {
            folder.replace(pos, 1, "--");
        }
        const fs::path snapshot = hf_hub_cache() / folder / "snapshots" / revision;
        if (!fs::exists(snapshot / "config.json") || !fs::exists(snapshot / "model.safetensors")) {
            GTEST_SKIP() << "weights of " << repo << "@" << revision << " are not in " << snapshot
                         << ". Download them with:\n  uvx --from huggingface_hub hf download "
                         << repo << " --revision " << revision;
        }
        kernels_ = ulie::cpu::cpu_kernels();
        kernels_.gemm = ulie::cpu::gemm_blocked;  // row-invariant (see the file comment)
        auto model = LlamaCpuModel::load(snapshot, nullptr, kernels_);
        ASSERT_TRUE(model.ok()) << model.status().to_string();
        model_ = std::make_unique<LlamaCpuModel>(std::move(model).value());
    }

    json manifest_;
    ulie::cpu::CpuKernels kernels_;
    std::unique_ptr<LlamaCpuModel> model_;
};

TEST_P(BatchedForward, EveryPromptInABatchEqualsItAloneBitwise) {
    std::vector<std::vector<int32_t>> prompts;
    std::vector<std::vector<int32_t>> golden_ids;
    for (const json& p : manifest_.at("prompts")) {
        prompts.push_back(p.at("input_ids").get<std::vector<int32_t>>());
        golden_ids.push_back(p.at("generated_ids").get<std::vector<int32_t>>());
    }
    ASSERT_EQ(prompts.size(), 8U);
    const std::size_t steps = golden_ids.front().size();

    // Reference: each prompt alone on the paged path.
    std::vector<Alone> alone(prompts.size());
    double alone_seconds = 0.0;
    std::size_t alone_tokens = 0;
    for (std::size_t i = 0; i < prompts.size(); ++i) {
        ulie::engine::GreedyOptions o;
        o.max_new_tokens = steps;
        auto r = ulie::engine::greedy_generate(
            *model_, prompts[i], o, [&](const ulie::engine::GreedyStep& s) {
                alone[i].logits.emplace_back(s.logits.begin(), s.logits.end());
                return ulie::Status{};
            });
        ASSERT_TRUE(r.ok()) << r.status().to_string();
        alone[i].tokens = r->tokens;
        EXPECT_EQ(r->tokens, golden_ids[i]) << "prompt " << i << " differs from Hugging Face";
        alone_seconds += r->prefill_seconds + r->decode_seconds;
        alone_tokens += prompts[i].size() + r->decode_forwards;
    }
    std::cout << std::setprecision(4) << "[batched] " << GetParam()
              << " one by one: " << alone_seconds << " s for " << alone_tokens << " tokens\n";

    std::vector<BatchGreedyOptions> schedules(3);
    // 0: all 8 prompts prefill in the first step, then decode together.
    // 1: reversed order, one new prompt per step next to the running decodes, 8-token chunks.
    schedules[1].order = {7, 6, 5, 4, 3, 2, 1, 0};
    schedules[1].admit_per_step = 1;
    schedules[1].max_prefill_chunk = 8;
    // 2: shuffled order, two new prompts per step, a 32-token step budget, block size 4.
    schedules[2].order = {3, 0, 6, 1, 7, 4, 2, 5};
    schedules[2].admit_per_step = 2;
    schedules[2].max_step_tokens = 32;
    schedules[2].block_size = 4;
    for (std::size_t c = 0; c < schedules.size(); ++c) {
        SCOPED_TRACE("schedule " + std::to_string(c));
        BatchGreedyOptions o = schedules[c];
        o.max_new_tokens = steps;
        std::vector<std::size_t> differing(prompts.size(), 0);
        auto r = ulie::engine::greedy_generate_batch(*model_, prompts, o, [&](const BatchToken& t) {
            if (t.step >= alone[t.seq].logits.size() ||
                !same_bits(std::vector<float>(t.logits.begin(), t.logits.end()),
                           alone[t.seq].logits[t.step])) {
                ++differing[t.seq];
            }
            return ulie::Status{};
        });
        ASSERT_TRUE(r.ok()) << r.status().to_string();
        bool all_equal = true;
        for (std::size_t i = 0; i < prompts.size(); ++i) {
            EXPECT_EQ(r->tokens[i], alone[i].tokens) << "prompt " << i;
            EXPECT_EQ(differing[i], 0U) << "prompt " << i << ": logit steps not bit-identical";
            all_equal = all_equal && r->tokens[i] == alone[i].tokens && differing[i] == 0;
        }
        std::cout << "[batched] " << GetParam() << " schedule " << c << ": " << r->forwards
                  << " steps, " << r->tokens_processed << " tokens, " << r->seconds
                  << " s; ids and logits bitwise equal to alone: " << (all_equal ? "yes" : "NO")
                  << "\n"
                  << std::flush;
    }
}

INSTANTIATE_TEST_SUITE_P(Models, BatchedForward,
                         ::testing::Values("qwen3-0.6b", "tiny-qwen3", "tiny-qwen2.5",
                                           "tiny-llama3.2"),
                         [](const ::testing::TestParamInfo<std::string>& param) {
                             std::string name = param.param;
                             std::ranges::replace_if(
                                 name, [](char c) { return c == '-' || c == '.'; }, '_');
                             return name;
                         });

}  // namespace
