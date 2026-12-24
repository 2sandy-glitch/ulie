// SPDX-License-Identifier: Apache-2.0
// logprob_golden_test.cpp: the ST4 done-check on the CPU. All golden prompts of a model run through
// the engine together (chunked prefill, continuous batching) with 20 log-probabilities per token,
// and every value must match Hugging Face within the limit derived from the locked FP32 logit
// rule (logprob_golden.h). Weights come from the Hugging Face cache; without them the model's test
// is skipped with the download command.

#include "logprob_golden.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <iostream>
#include <map>
#include <string>
#include <vector>

#include <gtest/gtest.h>
#include <nlohmann/json.hpp>

#include "engine/engine.h"
#include "golden_files.h"
#include "models/cpu/llama_cpu_model.h"

namespace {

namespace fs = std::filesystem;
using nlohmann::json;

const fs::path kGoldenDir = ULIE_GOLDEN_DIR;  // NOLINT(cert-err58-cpp): test constant

class LogprobGoldenCpu : public ::testing::TestWithParam<std::string> {};

TEST_P(LogprobGoldenCpu, EngineLogprobsMatchHuggingFace) {
    const fs::path dir = kGoldenDir / GetParam();
    const json manifest = ulie_golden::read_json(dir / "manifest.json");
    ASSERT_TRUE(manifest.is_object()) << "missing golden manifest in " << dir;
    const fs::path snapshot = ulie_golden::snapshot_dir(manifest);
    if (!ulie_golden::has_weights(snapshot)) {
        GTEST_SKIP() << "no weights in " << snapshot << "; uvx --from huggingface_hub hf download "
                     << manifest.at("repo").get<std::string>() << " --revision "
                     << manifest.at("revision").get<std::string>();
    }
    const json tolerances = ulie_golden::read_json(kGoldenDir / "tolerances.json");
    const ulie_golden::Tolerance tol = ulie_golden::cpu_tolerance(tolerances, "logits");
    auto model = ulie::models::cpu::LlamaCpuModel::load(snapshot, nullptr);
    ASSERT_TRUE(model.ok()) << model.status().to_string();

    std::vector<std::map<std::string, ulie_golden::GoldenTensor>> golden;
    for (const json& p : manifest.at("prompts")) {
        golden.push_back(ulie_golden::read_golden(dir / p.at("file").get<std::string>()));
    }
    ulie::engine::EngineConfig config;
    config.scheduler.max_num_batched_tokens = 64;
    config.scheduler.max_num_seqs = 8;
    config.num_blocks = 256;  // 4,096 tokens: room for every golden prompt at once
    ulie_golden::LogprobRun run;
    auto engine = ulie::engine::Engine::create(
        config, *model, [&run](const ulie::engine::EngineOutput& out) { run.add(out); }, nullptr);
    ASSERT_TRUE(engine.ok()) << engine.status().to_string();
    for (std::size_t i = 0; i < golden.size(); ++i) {
        ASSERT_TRUE(
            (*engine)
                ->submit(ulie_golden::logprob_request(i, golden[i].at("input_ids").i32,
                                                      golden[i].at("generated_ids").i32.size()))
                .ok());
    }
    ulie_golden::step_until(**engine, run, golden.size());

    ulie_golden::LogprobStat stat;
    for (std::size_t i = 0; i < golden.size(); ++i) {
        auto& g = golden[i];
        const std::vector<int32_t>& want = g.at("generated_ids").i32;
        ASSERT_EQ(run.ids[i + 1], want);
        ulie_golden::LogprobGolden lg;
        lg.id = manifest.at("prompts")[i].at("id").get<std::string>();
        lg.generated = want;
        lg.topk_ids = g.at("topk_ids").i32;
        lg.topk_values = g.at("topk_values").f32;
        if (g.contains("logits_full")) {
            lg.logits_full = g.at("logits_full").f32;
        }
        lg.k = static_cast<std::size_t>(g.at("topk_ids").shape.at(1));
        lg.vocab = static_cast<std::size_t>(model->config().vocab_size);
        lg.rtol = tol.rtol;
        lg.atol = tol.atol;
        ulie_golden::check_logprobs(lg, run.logprobs[i + 1], want.size(), stat);
    }
    EXPECT_GT(stat.absolute, 0U);
    std::cout << "[logprob golden] " << GetParam() << " cpu: " << stat.absolute << " absolute and "
              << stat.relative << " relative values, worst " << stat.worst_ratio
              << " x the limit\n";
}

INSTANTIATE_TEST_SUITE_P(Models, LogprobGoldenCpu,
                         ::testing::Values("qwen3-0.6b", "tiny-qwen3", "tiny-qwen2.5",
                                           "tiny-llama3.2"),
                         [](const ::testing::TestParamInfo<std::string>& param) {
                             std::string name = param.param;
                             std::ranges::replace_if(
                                 name, [](char c) { return c == '-' || c == '.'; }, '_');
                             return name;
                         });

}  // namespace
