// SPDX-License-Identifier: Apache-2.0
// gpu_golden_forward_test.cpp: the T25 done-check on a real GPU. The FP32 GPU forward must give
// the Hugging Face greedy ids of every golden prompt, except at a recorded near-tie: a step whose
// golden top-1 and top-2 logits are closer than tolerances.json "gpu".near_tie_gap_abs. After a
// near-tie divergence the rest of that prompt is not compared (the texts differ from there).
//
// Two paths: the model alone (one prompt, prefill then decode, logits checked per step), and the
// engine with the GPU runner (all prompts at once, chunked prefill, continuous batching), which is
// what `ulie serve --device cuda:N` runs. ULIE_GOLDEN_EXTRA=<folder> adds one more model: a
// folder that tools/golden/make_goldens.py wrote (manifest.json and the prompt files), for one-time
// checks of models that are not locked goldens; unset, that case skips. On the model-alone path
// the logits at the golden top-k ids must also be within tolerances.json "gpu" "fp32" "logits"
// (decision #44): per prompt, max |GPU - golden| <= atol + rtol * max |golden| over the compared
// steps; the worst ratio to that limit is printed per model. Skips without a GPU or without the
// weights.
//
// T27 (GpuFallbackGolden): the same two checks with each fast kernel switched off in turn (the
// vendor GEMM by force-impl, the decode attention kernel by GpuKernelOptions), and the choice
// must appear in the model's log lines.
//
// ST4: the engine run again with 20 log-probabilities per token, against Hugging Face within the
// limit derived from the same FP32 logit rule (logprob_golden.h).

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <map>
#include <memory>
#include <span>
#include <sstream>
#include <string>
#include <string_view>
#include <tuple>
#include <utility>
#include <vector>

#include <gtest/gtest.h>
#include <nlohmann/json.hpp>

#include "engine/engine.h"
#include "engine/gpu/gpu_model_runner.h"
#include "golden_files.h"
#include "gpu_device.h"
#include "logprob_golden.h"
#include "models/cpu/llama_cpu_model.h"  // PagedBatch
#include "models/gpu/gpu_llama_model.h"
#include "ops/device.h"
#include "ops/ops_registry.h"
#include "ulie/dtype.h"
#include "ulie/loader.h"
#include "ulie/log.h"
#include "ulie/status.h"

namespace {

namespace fs = std::filesystem;
using nlohmann::json;
using ulie::models::gpu::DecodeGraphs;
using ulie::models::gpu::GpuKernelOptions;
using ulie::models::gpu::GpuLlamaModel;
using ulie::models::gpu::GpuModelLimits;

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
#if defined(_MSC_VER)
#pragma warning(push)
#pragma warning(disable : 4996)  // getenv: deprecated by MSVC, fine in single-threaded tests
#endif
    const char* v = std::getenv(name);  // NOLINT(concurrency-mt-unsafe): tests are single-threaded
#if defined(_MSC_VER)
#pragma warning(pop)
#endif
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
    return fs::path(env_or_empty("HOME")) / ".cache" / "huggingface" / "hub";
}

struct GoldenTensor {
    std::vector<int64_t> shape;
    std::vector<float> f32;
    std::vector<int32_t> i32;
};

std::map<std::string, GoldenTensor> read_golden(const fs::path& file) {
    std::map<std::string, GoldenTensor> out;
    auto src = ulie::loader::WeightSource::open_safetensors(file);
    EXPECT_TRUE(src.ok()) << src.status().to_string();
    if (!src.ok()) {
        return out;
    }
    for (const auto& info : (*src)->tensors()) {
        GoldenTensor t;
        t.shape = info.shape;
        const auto bytes = (*src)->bytes(info);
        if (info.dtype == ulie::DType::kF32) {
            t.f32.resize(bytes.size() / sizeof(float));
            std::memcpy(t.f32.data(), bytes.data(), bytes.size());
        } else if (info.dtype == ulie::DType::kI32) {
            t.i32.resize(bytes.size() / sizeof(int32_t));
            std::memcpy(t.i32.data(), bytes.data(), bytes.size());
        }
        out.emplace(info.name, std::move(t));
    }
    return out;
}

// One golden prompt: its input, the HF ids and each step's HF top-1/top-2 gap.
struct Prompt {
    std::string id;
    std::vector<int32_t> input;
    std::vector<int32_t> want;
    std::vector<float> gap;          // per step: golden top-1 minus top-2 logit
    std::vector<int32_t> topk_ids;   // [steps, k]
    std::vector<float> topk_values;  // [steps, k]
    std::vector<float> logits_full;  // [first steps, vocab], empty when not stored
    std::size_t k = 0;
};

// Compares `got` with the golden ids under the near-tie rule. Returns the number of steps
// compared; adds a failure for a divergence at a step that is not a near-tie.
std::size_t compare_ids(const Prompt& p, const std::vector<int32_t>& got, double near_tie,
                        int& near_ties) {
    const std::size_t steps = std::min(got.size(), p.want.size());
    for (std::size_t s = 0; s < steps; ++s) {
        if (got[s] == p.want[s]) {
            continue;
        }
        if (static_cast<double>(p.gap[s]) < near_tie) {
            ++near_ties;
            std::cout << "[gpu golden] " << p.id << ": near-tie at step " << s << " (gap "
                      << p.gap[s] << "), got " << got[s] << " want " << p.want[s] << "\n";
            return s;
        }
        ADD_FAILURE() << p.id << ": step " << s << " got id " << got[s] << ", HF gives "
                      << p.want[s] << " with a top-2 gap of " << p.gap[s] << " (not a near-tie)";
        return s;
    }
    EXPECT_EQ(got.size(), p.want.size()) << p.id << ": generated length differs";
    return steps;
}

// Loads one golden model (a folder under tests/golden, or "extra") onto the first GPU with the
// given kernel choices and runs the two checks. The model's log lines are kept in lines_.
class GoldenRun : public ::testing::Test {
protected:
    void load(const std::string& name, const GpuKernelOptions& kernels) {
        name_ = name;
        auto probe = ulie::gpu::device_probe().probe();
        if (!probe.ok() || probe->devices.empty()) {
            GTEST_SKIP() << "no GPU";
        }
        device_ = std::move(probe->devices.front());
        fs::path dir = kGoldenDir / name;
        if (name == "extra") {
            const std::string extra = env_or_empty("ULIE_GOLDEN_EXTRA");
            if (extra.empty()) {
                GTEST_SKIP() << "ULIE_GOLDEN_EXTRA is not set";
            }
            dir = extra;
        }
        const json manifest = read_json(dir / "manifest.json");
        ASSERT_TRUE(manifest.is_object()) << "missing golden manifest " << dir / "manifest.json";
        const json tolerances = read_json(kGoldenDir / "tolerances.json");
        ASSERT_TRUE(tolerances.is_object()) << "missing " << kGoldenDir / "tolerances.json";
        near_tie_ = tolerances.at("gpu").at("near_tie_gap_abs").get<double>();
        const json& gpu_logits = tolerances.at("gpu").at("fp32").at("logits");
        logits_rtol_ = gpu_logits.at("rtol").get<double>();
        logits_atol_ = gpu_logits.at("atol").get<double>();

        const std::string repo = manifest.at("repo").get<std::string>();
        const std::string revision = manifest.at("revision").get<std::string>();
        std::string folder = "models--" + repo;
        for (std::size_t pos = 0; (pos = folder.find('/', pos)) != std::string::npos;) {
            folder.replace(pos, 1, "--");
        }
        const fs::path snapshot = hf_hub_cache() / folder / "snapshots" / revision;
        // One file, or shards listed by the index (models above about 2 GB are sharded).
        const bool has_weights = fs::exists(snapshot / "model.safetensors") ||
                                 fs::exists(snapshot / "model.safetensors.index.json");
        if (!fs::exists(snapshot / "config.json") || !has_weights) {
            GTEST_SKIP() << "weights of " << repo << "@" << revision << " are not in " << snapshot;
        }
        // One folder per test: ctest may run several tests of one model at the same time.
        const auto* info = ::testing::UnitTest::GetInstance()->current_test_info();
        std::string test = std::string(info->test_suite_name()) + "_" + info->name();
        std::replace(test.begin(), test.end(), '/', '_');
        const fs::path scratch = fs::temp_directory_path() / ("ulie_golden_" + test);
        const fs::path model_dir = ulie_golden::golden_model_dir(manifest, snapshot, scratch);
        if (model_dir == scratch) {
            overridden_ = scratch;
        }
        // 16-bit weights go from the file straight to the GPU (ST9), as `ulie serve` loads them.
        auto model = GpuLlamaModel::load(model_dir, *device_, kLimits, &log_, kernels);
        ASSERT_TRUE(model.ok()) << model.status().to_string();
        model_ = std::move(model).value();
        std::cout << "[gpu golden] " << name_ << " on " << device_->id() << ", gemm "
                  << model_->gemm_name() << "\n";

        for (const json& j : manifest.at("prompts")) {
            auto g = read_golden(dir / j.at("file").get<std::string>());
            ASSERT_TRUE(g.contains("generated_ids") && g.contains("topk_values"));
            Prompt p;
            p.id = j.at("id").get<std::string>();
            p.input = g.at("input_ids").i32;
            p.want = g.at("generated_ids").i32;
            p.topk_ids = g.at("topk_ids").i32;
            p.topk_values = g.at("topk_values").f32;
            if (g.contains("logits_full")) {
                p.logits_full = g.at("logits_full").f32;
            }
            p.k = static_cast<std::size_t>(g.at("topk_ids").shape.at(1));
            ASSERT_GE(p.k, 2U);
            for (std::size_t s = 0; s < p.want.size(); ++s) {
                p.gap.push_back(p.topk_values[s * p.k] - p.topk_values[(s * p.k) + 1]);
            }
            prompts_.push_back(std::move(p));
        }
    }

    void TearDown() override {
        if (!overridden_.empty()) {
            fs::remove_all(overridden_);
        }
    }

    fs::path overridden_;  // the scratch model folder of a golden with config_overrides

    // Room for every golden prompt plus its generation (the longest is under 300 tokens), one
    // sequence per prompt; small enough that a 3B FP32 model still fits a 16 GB card.
    static constexpr GpuModelLimits kLimits{.max_tokens = 1024,
                                            .max_seqs = 16,
                                            .max_blocks_per_seq = 64,
                                            .num_blocks = 256,
                                            .block_size = 16};

    // The model alone: each prompt in one prefill step, then one decode step per token, greedy.
    void check_alone();
    // The engine with the GPU runner: every prompt at once, chunked prefill (a token budget of
    // 64), greedy, each request's ids judged like the model alone. With `logprobs` every request
    // also asks for 20 log-probabilities per token, judged by logprob_golden.h (ST4). `n` choices
    // per request: greedy, so every choice must give the golden ids (ST3).
    void check_engine(bool logprobs = false, int32_t n = 1);

    // The JSON log lines with this msg (and this op, when not empty).
    std::vector<json> log_lines(std::string_view msg, std::string_view op = {}) const {
        std::vector<json> out;
        for (const std::string& line : lines_) {
            json j = json::parse(line, nullptr, /*allow_exceptions=*/false);
            if (j.is_object() && j.value("msg", "") == msg &&
                (op.empty() || j.value("op", "") == op)) {
                out.push_back(std::move(j));
            }
        }
        return out;
    }

    std::vector<std::string> lines_;
    ulie::Logger log_{
        ulie::LogOptions{.level = ulie::LogLevel::kInfo,
                         .format = ulie::LogFormat::kJson,
                         .sink = [this](std::string_view line) { lines_.emplace_back(line); }}};
    std::string name_;
    std::unique_ptr<ulie::ops::Device> device_;
    std::unique_ptr<GpuLlamaModel> model_;
    std::vector<Prompt> prompts_;
    double near_tie_ = 0.0;
    double logits_rtol_ = 0.0;  // tolerances.json "gpu" "fp32" "logits"
    double logits_atol_ = 0.0;
};

void GoldenRun::check_alone() {
    const auto vocab = static_cast<std::size_t>(model_->config().vocab_size);
    int near_ties = 0;
    double worst_ratio = 0.0;
    double worst_abs = 0.0;
    for (const Prompt& p : prompts_) {
        SCOPED_TRACE(p.id);
        double err_max = 0.0;     // max |GPU - golden| at the golden top-k ids, compared steps
        double golden_max = 0.0;  // max |golden| top-k logit, compared steps
        std::size_t err_step = 0;
        const std::size_t total = p.input.size() + p.want.size();
        std::vector<int32_t> blocks((total + kLimits.block_size - 1) / kLimits.block_size);
        for (std::size_t b = 0; b < blocks.size(); ++b) {
            blocks[b] = static_cast<int32_t>(b);
        }
        const std::vector<int32_t> indptr{0, static_cast<int32_t>(blocks.size())};
        std::vector<int32_t> ids = p.input;
        std::vector<int32_t> got;
        std::vector<float> logits(vocab);
        std::size_t done = 0;  // tokens already in the cache
        while (got.size() < p.want.size()) {
            const std::vector<int32_t> step(ids.begin() + static_cast<long>(done), ids.end());
            std::vector<int32_t> positions(step.size());
            for (std::size_t i = 0; i < step.size(); ++i) {
                positions[i] = static_cast<int32_t>(done + i);
            }
            const std::vector<int32_t> token_seq(step.size(), 0);
            const std::vector<int32_t> logit_tokens{static_cast<int32_t>(step.size() - 1)};
            const ulie::models::cpu::PagedBatch batch{.token_ids = step,
                                                      .positions = positions,
                                                      .token_seq = token_seq,
                                                      .indptr = indptr,
                                                      .indices = blocks,
                                                      .logit_tokens = logit_tokens};
            ASSERT_TRUE(model_->forward_paged(batch, logits).ok());
            done = ids.size();
            const std::size_t s = got.size();
            // Error at the golden top-k ids (judged against the GPU FP32 limit below).
            for (std::size_t j = 0; j < p.k; ++j) {
                const float want = p.topk_values[(s * p.k) + j];
                const auto tok = static_cast<std::size_t>(p.topk_ids[(s * p.k) + j]);
                golden_max = std::max(golden_max, static_cast<double>(std::fabs(want)));
                const auto err = static_cast<double>(std::fabs(logits[tok] - want));
                if (err > err_max) {
                    err_max = err;
                    err_step = s;
                }
            }
            const auto top = static_cast<int32_t>(std::max_element(logits.begin(), logits.end()) -
                                                  logits.begin());
            got.push_back(top);
            ids.push_back(top);
            if (top != p.want[s]) {
                break;  // compare_ids judges it
            }
        }
        compare_ids(p, got, near_tie_, near_ties);
        const double limit = logits_atol_ + (logits_rtol_ * golden_max);
        const double ratio = err_max / limit;
        EXPECT_LE(ratio, 1.0) << "model " << name_ << ", prompt " << p.id << ", step " << err_step
                              << ": top-k logit error " << err_max << " is " << ratio
                              << " x the GPU FP32 limit " << limit
                              << " (tolerances.json gpu.fp32.logits)";
        worst_abs = std::max(worst_abs, err_max);
        worst_ratio = std::max(worst_ratio, ratio);
    }
    std::cout << "[gpu golden] " << name_ << " alone: " << prompts_.size() << " prompts, "
              << near_ties << " near-tie(s); top-k logit error max " << worst_abs
              << ", worst prompt " << worst_ratio << " x the GPU FP32 limit\n";
}

void GoldenRun::check_engine(bool logprobs, int32_t n) {
    ulie::engine::EngineConfig config;
    config.scheduler.max_num_batched_tokens = 64;
    config.scheduler.max_num_seqs = static_cast<int32_t>(kLimits.max_seqs);
    config.num_blocks = static_cast<int32_t>(kLimits.num_blocks);
    config.block_size = static_cast<int32_t>(kLimits.block_size);
    std::map<ulie::engine::RequestId, std::vector<int32_t>> got;
    std::map<ulie::engine::RequestId, std::vector<ulie::sampler::TokenLogprobs>> got_logprobs;
    std::map<ulie::engine::RequestId, bool> finished;
    // Choice c of prompt i is kept under (c * 1000) + i + 1.
    GpuLlamaModel& model = *model_;
    const ulie::engine::Engine::RunnerFactory gpu = [&model,
                                                     &config](const ulie::engine::RowTable& rows)
        -> ulie::Result<std::unique_ptr<ulie::engine::ModelRunner>> {
        ULIE_ASSIGN_OR_RETURN(std::unique_ptr<ulie::engine::GpuModelRunner> r,
                              ulie::engine::GpuModelRunner::create(model, rows, config.num_blocks,
                                                                   config.block_size));
        return std::unique_ptr<ulie::engine::ModelRunner>(std::move(r));
    };
    auto engine = ulie::engine::Engine::create(
        config, model.config(), gpu,
        [&](ulie::engine::EngineOutput out) {
            EXPECT_TRUE(out.error.ok()) << out.error.to_string();
            const auto key = out.id + (static_cast<ulie::engine::RequestId>(out.choice) * 1000);
            auto& ids = got[key];
            ids.insert(ids.end(), out.tokens.begin(), out.tokens.end());
            auto& lps = got_logprobs[key];
            lps.insert(lps.end(), out.logprobs.begin(), out.logprobs.end());
            if (out.finish != ulie::engine::FinishReason::kNone) {
                finished[key] = true;
            }
        },
        nullptr);
    ASSERT_TRUE(engine.ok()) << engine.status().to_string();
    for (std::size_t i = 0; i < prompts_.size(); ++i) {
        ulie::engine::EngineRequest r;
        r.id = static_cast<ulie::engine::RequestId>(i + 1);
        r.prompt = prompts_[i].input;
        r.params.temperature = 0.0F;
        // The reference generates its fixed count past EOS (e.g. Qwen2.5-3B's code prompt
        // samples <|endoftext|> at step 7), so the engine must not stop there either.
        r.params.ignore_eos = true;
        r.params.max_tokens = static_cast<int64_t>(prompts_[i].want.size());
        if (logprobs) {
            r.params.logprobs = static_cast<int32_t>(prompts_[i].k);
        }
        r.n = n;
        ASSERT_TRUE((*engine)->submit(std::move(r)).ok());
    }
    for (int steps = 0; finished.size() < prompts_.size() * static_cast<std::size_t>(n); ++steps) {
        ASSERT_LT(steps, 100000) << "the engine stopped making progress";
        auto more = (*engine)->step();
        ASSERT_TRUE(more.ok()) << more.status().to_string();
        ASSERT_TRUE((*engine)->check_invariants().ok());
    }
    int near_ties = 0;
    ulie_golden::LogprobStat stat;
    for (std::size_t j = 0; j < prompts_.size() * static_cast<std::size_t>(n); ++j) {
        const std::size_t i = j % prompts_.size();
        const Prompt& p = prompts_[i];
        SCOPED_TRACE(p.id);
        const std::size_t choice = j / prompts_.size();
        const auto id = static_cast<ulie::engine::RequestId>((choice * 1000) + i + 1);
        const std::size_t same = compare_ids(p, got[id], near_tie_, near_ties);
        if (logprobs) {
            ulie_golden::LogprobGolden g;
            g.id = p.id;
            g.generated = p.want;
            g.topk_ids = p.topk_ids;
            g.topk_values = p.topk_values;
            g.logits_full = p.logits_full;
            g.k = p.k;
            g.vocab = static_cast<std::size_t>(model.config().vocab_size);
            g.rtol = logits_rtol_;
            g.atol = logits_atol_;
            ulie_golden::check_logprobs(g, got_logprobs[id], same, stat);
        }
    }
    if (logprobs) {
        std::cout << "[gpu golden] " << name_ << " logprobs: " << stat.absolute << " absolute and "
                  << stat.relative << " relative values, worst " << stat.worst_ratio
                  << " x the limit\n";
    }
    std::cout << "[gpu golden] " << name_ << " engine: " << prompts_.size() << " prompts, "
              << near_ties << " near-tie(s)\n";
}

// T25: the fastest kernels the device has.
class GpuGoldenForward : public GoldenRun, public ::testing::WithParamInterface<std::string> {
protected:
    void SetUp() override { load(GetParam(), {}); }
};

TEST_P(GpuGoldenForward, GreedyIdsMatchHuggingFaceAlone) {
    check_alone();
}

TEST_P(GpuGoldenForward, GreedyIdsMatchHuggingFaceThroughTheEngine) {
    check_engine();
}

TEST_P(GpuGoldenForward, LogprobsMatchHuggingFaceThroughTheEngine) {
    check_engine(/*logprobs=*/true);
}

TEST_P(GpuGoldenForward, EveryChoiceMatchesHuggingFaceThroughTheEngine) {
    check_engine(/*logprobs=*/false, /*n=*/2);
}

std::string param_name(std::string name) {
    std::replace(name.begin(), name.end(), '-', '_');
    std::replace(name.begin(), name.end(), '.', '_');
    return name;
}

INSTANTIATE_TEST_SUITE_P(Models, GpuGoldenForward,
                         ::testing::Values("qwen3-0.6b", "tiny-qwen3", "tiny-qwen2.5",
                                           "tiny-llama3.2", "tiny-qwen2.5-swa", "tiny-mistral",
                                           "tiny-mistral-swa", "extra"),
                         [](const ::testing::TestParamInfo<std::string>& param) {
                             return param_name(param.param);
                         });

// T27: each fast kernel switched off in turn. The output must still equal the golden ids (same
// rule: near-ties only) and the choice must be in the log.
struct Fallback {
    const char* name;                  // test name part
    const char* force_impl;            // the force-impl value (ULIE_FORCE_IMPL)
    bool decode_kernel;                // false: decode steps run the tiled prefill attention kernel
    std::size_t split_kv_chunk = 256;  // ST7: keys per split-KV range; 0: split-KV off
    DecodeGraphs decode_graphs = DecodeGraphs::kAuto;  // ST1: decode steps replay a graph
};

constexpr Fallback kFallbacks[] = {
    // The vendor BLAS (rank 1) off: ULIE's generic GEMM (rank 3) does every product.
    {.name = "generic_gemm", .force_impl = "gemm:generic", .decode_kernel = true},
    // The decode attention kernel off: decode tokens go through the tiled prefill kernel.
    {.name = "tiled_decode", .force_impl = "", .decode_kernel = false},
    // Both off: only generic and tiled kernels run.
    {.name = "all_generic", .force_impl = "gemm:generic", .decode_kernel = false},
    // A forced GEMM this build does not have: the best GEMM runs, with a warning.
    {.name = "unknown_gemm", .force_impl = "gemm:no_such_kernel", .decode_kernel = true},
    // ST7: split-KV with 4-key ranges, so every golden decode step is split and merged.
    {.name = "split_kv_tiny_chunk", .force_impl = "", .decode_kernel = true, .split_kv_chunk = 4},
    // ST7: split-KV off: every decode step runs the one-block-per-head kernel.
    {.name = "split_kv_off", .force_impl = "", .decode_kernel = true, .split_kv_chunk = 0},
    // ST1: decode graphs off, and a capture that fails: every step runs eagerly.
    {.name = "graphs_off",
     .force_impl = "",
     .decode_kernel = true,
     .decode_graphs = DecodeGraphs::kOff},
    {.name = "graphs_broken",
     .force_impl = "",
     .decode_kernel = true,
     .decode_graphs = DecodeGraphs::kBrokenCapture},
};

using FallbackParam = std::tuple<std::string, Fallback>;

class GpuFallbackGolden : public GoldenRun, public ::testing::WithParamInterface<FallbackParam> {
protected:
    void SetUp() override {
        const Fallback& f = std::get<1>(GetParam());
        auto forced = ulie::ops::parse_force_impl(f.force_impl);
        ASSERT_TRUE(forced.ok()) << forced.status().to_string();
        forced_ = std::move(forced).value();
        load(std::get<0>(GetParam()), GpuKernelOptions{.forced_impls = forced_,
                                                       .decode_kernel = f.decode_kernel,
                                                       .split_kv_chunk = f.split_kv_chunk,
                                                       .decode_graphs = f.decode_graphs});
    }

    // The fallback chosen at load is the one asked for, and the log says so.
    void check_logged() {
        const Fallback& f = std::get<1>(GetParam());
        const std::vector<json> gemm = log_lines("kernel selected", "gemm");
        ASSERT_EQ(gemm.size(), 1U) << "one gemm selection line";
        const std::string force = f.force_impl;
        if (force == "gemm:generic") {
            EXPECT_EQ(model_->gemm_name(), "generic");
            EXPECT_EQ(gemm[0].value("variant", ""), "generic") << gemm[0].dump();
            EXPECT_EQ(gemm[0].value("wanted", ""), "generic") << gemm[0].dump();
        } else if (force == "gemm:no_such_kernel") {
            EXPECT_NE(model_->gemm_name(), "no_such_kernel");
            EXPECT_EQ(gemm[0].value("level", ""), "warn") << gemm[0].dump();
            EXPECT_EQ(gemm[0].value("wanted", ""), "no_such_kernel") << gemm[0].dump();
        }
        const std::vector<json> attention = log_lines("attention selected");
        ASSERT_EQ(attention.size(), 1U) << "one attention selection line";
        EXPECT_EQ(attention[0].value("decode", ""), f.decode_kernel ? "decode" : "tiled")
            << attention[0].dump();
        const std::size_t want_chunk = f.decode_kernel ? f.split_kv_chunk : 0;
        EXPECT_EQ(attention[0].value("split_kv_chunk", int64_t{-1}),
                  static_cast<int64_t>(want_chunk))
            << attention[0].dump();
        EXPECT_EQ(model_->split_kv_chunk(), want_chunk);
        EXPECT_EQ(log_lines("decode graphs selected").size(), 1U);
    }

    // ST1: off means no graph was ever captured; a broken capture was logged once.
    void check_graphs_after() {
        const Fallback& f = std::get<1>(GetParam());
        const auto stats = model_->graph_stats();
        const bool broken = f.decode_graphs == DecodeGraphs::kBrokenCapture;
        if (f.decode_graphs == DecodeGraphs::kOff || broken) {
            EXPECT_EQ(stats.launches, 0U);
        }
        EXPECT_EQ(log_lines("decode graphs failed; decode steps run eagerly").size(),
                  broken ? 1U : 0U);
    }

    std::vector<ulie::ops::ForcedImpl> forced_;
};

TEST_P(GpuFallbackGolden, GreedyIdsMatchHuggingFaceAlone) {
    check_logged();
    check_alone();
    check_graphs_after();
}

TEST_P(GpuFallbackGolden, GreedyIdsMatchHuggingFaceThroughTheEngine) {
    check_logged();
    check_engine();
    check_graphs_after();
}

INSTANTIATE_TEST_SUITE_P(
    Kernels, GpuFallbackGolden,
    ::testing::Combine(::testing::Values("qwen3-0.6b", "tiny-qwen3", "tiny-qwen2.5",
                                         "tiny-llama3.2", "tiny-qwen2.5-swa", "tiny-mistral-swa"),
                       ::testing::ValuesIn(kFallbacks)),
    [](const ::testing::TestParamInfo<FallbackParam>& param) {
        return param_name(std::get<0>(param.param)) + "_" + std::get<1>(param.param).name;
    });

// ST1: the done-check on real checkpoints. Every golden prompt is prefilled, then decoded with its
// golden ids in steps of changing batch size, with graphs off and on; every logit must have the
// same bits.
using GraphParam = std::tuple<std::string, ulie::DType>;

class GpuGraphGolden : public GoldenRun, public ::testing::WithParamInterface<GraphParam> {
protected:
    // Loads the model and appends the logits of every step to `out`.
    void collect(DecodeGraphs graphs, std::vector<std::vector<float>>& out) {
        prompts_.clear();
        load(std::get<0>(GetParam()), GpuKernelOptions{.weight_dtype = std::get<1>(GetParam()),
                                                       .split_kv_chunk = 64,
                                                       .decode_graphs = graphs});
        if (IsSkipped() || HasFatalFailure()) {
            return;
        }
        const auto vocab = static_cast<std::size_t>(model_->config().vocab_size);
        std::vector<std::vector<int32_t>> ids;     // prompt, then golden ids
        std::vector<std::vector<int32_t>> blocks;  // each prompt's own KV blocks
        std::vector<std::size_t> done(prompts_.size(), 0);
        int32_t next_block = 0;
        for (const Prompt& p : prompts_) {
            ids.push_back(p.input);
            ids.back().insert(ids.back().end(), p.want.begin(), p.want.end());
            blocks.emplace_back((ids.back().size() + kLimits.block_size - 1) / kLimits.block_size);
            for (int32_t& b : blocks.back()) {
                b = next_block++;
            }
        }
        ASSERT_LE(static_cast<std::size_t>(next_block), kLimits.num_blocks);
        // One step: prompts first .. first + members - 1, each its whole prompt or one more id.
        const auto step = [&](std::size_t first, std::size_t members, bool prefill) {
            std::vector<int32_t> tokens;
            std::vector<int32_t> positions;
            std::vector<int32_t> seq;
            std::vector<int32_t> indptr{0};
            std::vector<int32_t> indices;
            std::vector<int32_t> last;
            for (std::size_t m = first; m < first + members; ++m) {
                const std::size_t n = prefill ? prompts_[m].input.size() : 1;
                for (std::size_t t = 0; t < n; ++t, ++done[m]) {
                    tokens.push_back(ids[m][done[m]]);
                    positions.push_back(static_cast<int32_t>(done[m]));
                    seq.push_back(static_cast<int32_t>(m - first));
                }
                indices.insert(indices.end(), blocks[m].begin(), blocks[m].end());
                indptr.push_back(static_cast<int32_t>(indices.size()));
                last.push_back(static_cast<int32_t>(tokens.size() - 1));
            }
            out.emplace_back(members * vocab);
            const ulie::Status s = model_->forward_paged({.token_ids = tokens,
                                                          .positions = positions,
                                                          .token_seq = seq,
                                                          .indptr = indptr,
                                                          .indices = indices,
                                                          .logit_tokens = last},
                                                         out.back());
            ASSERT_TRUE(s.ok()) << s.to_string();
        };
        for (std::size_t m = 0; m < prompts_.size(); ++m) {
            step(m, 1, /*prefill=*/true);
        }
        // Together, then the first three, then the last alone, until a prompt runs out of ids.
        const std::size_t all = prompts_.size();
        for (std::size_t i = 0; i < prompts_[0].want.size() / 2 && !HasFatalFailure(); ++i) {
            step(0, all, false);
            step(0, 3, false);
            step(all - 1, 1, false);
        }
    }
};

TEST_P(GpuGraphGolden, ReplayEqualsEagerBitForBit) {
    std::vector<std::vector<float>> eager;
    collect(DecodeGraphs::kOff, eager);
    if (IsSkipped() || HasFatalFailure()) {
        return;
    }
    model_.reset();  // the FP32 weights need not fit twice
    std::vector<std::vector<float>> replay;
    collect(DecodeGraphs::kOn, replay);
    ASSERT_EQ(replay.size(), eager.size());
    for (std::size_t i = 0; i < eager.size(); ++i) {
        EXPECT_EQ(std::memcmp(replay[i].data(), eager[i].data(), eager[i].size() * sizeof(float)),
                  0)
            << "step " << i;
    }
    const auto stats = model_->graph_stats();
    EXPECT_GT(stats.launches, stats.captured);
    std::cout << "[gpu graphs] " << name_ << " " << ulie::dtype_name(model_->weight_dtype()) << ": "
              << eager.size() << " steps equal bit for bit, " << stats.captured << " graphs, "
              << stats.launches << " launches\n";
}

INSTANTIATE_TEST_SUITE_P(Graphs, GpuGraphGolden,
                         ::testing::Combine(::testing::Values("qwen3-0.6b", "tiny-qwen2.5"),
                                            ::testing::Values(ulie::DType::kF32,
                                                              ulie::DType::kBF16)),
                         [](const ::testing::TestParamInfo<GraphParam>& param) {
                             return param_name(std::get<0>(param.param)) + "_" +
                                    std::string(ulie::dtype_name(std::get<1>(param.param)));
                         });

// ST2 (#70): int8 KV against FP32 KV on the golden prompts. There is no quality bar yet (Santhosh
// sets it after these numbers), so this asserts only that the run works and every logit is
// finite, and prints what a bar would judge. Each prompt gets a greedy continuation with FP32 KV;
// the int8 run is fed the same tokens, so every step compares the same context.
using KvParam = std::tuple<std::string, ulie::DType>;

class GpuInt8KvGolden : public GoldenRun, public ::testing::WithParamInterface<KvParam> {
protected:
    static constexpr std::size_t kSteps = 128;

    // One prompt from an empty cache: the logits of every step. Decodes greedily when `ids` holds
    // only the prompt (and appends to it), else feeds the given tokens.
    std::vector<std::vector<float>> decode(const Prompt& p, std::vector<int32_t>& ids) {
        const auto vocab = static_cast<std::size_t>(model_->config().vocab_size);
        const bool greedy = ids.size() == p.input.size();
        std::vector<int32_t> blocks(kLimits.max_blocks_per_seq);
        for (std::size_t b = 0; b < blocks.size(); ++b) {
            blocks[b] = static_cast<int32_t>(b);
        }
        const std::vector<int32_t> indptr{0, static_cast<int32_t>(blocks.size())};
        std::vector<std::vector<float>> out;
        std::size_t done = 0;
        for (std::size_t s = 0; s < kSteps; ++s) {
            const std::size_t end = p.input.size() + s;
            const std::vector<int32_t> step(ids.begin() + static_cast<long>(done),
                                            ids.begin() + static_cast<long>(end));
            std::vector<int32_t> positions(step.size());
            for (std::size_t i = 0; i < step.size(); ++i) {
                positions[i] = static_cast<int32_t>(done + i);
            }
            const std::vector<int32_t> seq(step.size(), 0);
            const std::vector<int32_t> last{static_cast<int32_t>(step.size() - 1)};
            out.emplace_back(vocab);
            const ulie::Status status = model_->forward_paged({.token_ids = step,
                                                               .positions = positions,
                                                               .token_seq = seq,
                                                               .indptr = indptr,
                                                               .indices = blocks,
                                                               .logit_tokens = last},
                                                              out.back());
            EXPECT_TRUE(status.ok()) << status.to_string();
            done = end;
            if (greedy) {
                ids.push_back(argmax(out.back()));
            }
        }
        return out;
    }

    static int32_t argmax(const std::vector<float>& v) {
        return static_cast<int32_t>(std::max_element(v.begin(), v.end()) - v.begin());
    }

    // KL(p || q) in nats of the softmax of two logit rows.
    static double kl(const std::vector<float>& p, const std::vector<float>& q) {
        const auto log_sum = [](const std::vector<float>& v) {
            const double top = *std::max_element(v.begin(), v.end());
            double sum = 0.0;
            for (const float x : v) {
                sum += std::exp(static_cast<double>(x) - top);
            }
            return top + std::log(sum);
        };
        const double zp = log_sum(p);
        const double zq = log_sum(q);
        double out = 0.0;
        for (std::size_t i = 0; i < p.size(); ++i) {
            const double lp = static_cast<double>(p[i]) - zp;
            out += std::exp(lp) * (lp - (static_cast<double>(q[i]) - zq));
        }
        return out;
    }
};

TEST_P(GpuInt8KvGolden, ReportsDistanceToFp32Kv) {
    const auto& [name, weights] = GetParam();
    load(name, GpuKernelOptions{.weight_dtype = weights});
    if (IsSkipped() || HasFatalFailure()) {
        return;
    }
    const std::size_t fp32_bytes = model_->kv_bytes();
    std::vector<std::vector<int32_t>> ids;
    std::vector<std::vector<std::vector<float>>> want;
    for (const Prompt& p : prompts_) {
        ids.push_back(p.input);
        want.push_back(decode(p, ids.back()));
    }
    model_.reset();
    prompts_.clear();
    load(name, GpuKernelOptions{.weight_dtype = weights, .kv_dtype = ulie::DType::kI8});
    ASSERT_TRUE(model_ != nullptr);
    std::vector<double> kls;
    std::size_t same = 0;
    std::size_t prompts_full = 0;
    std::size_t golden_same = 0;
    std::size_t golden_steps = 0;
    double worst_logit = 0.0;
    double worst_gap = 0.0;  // FP32-KV top-1 to top-2 gap at a step where the top token changed
    for (std::size_t i = 0; i < prompts_.size(); ++i) {
        SCOPED_TRACE(prompts_[i].id);
        const auto got = decode(prompts_[i], ids[i]);
        std::size_t here = 0;
        for (std::size_t s = 0; s < got.size(); ++s) {
            ASSERT_TRUE(
                std::all_of(got[s].begin(), got[s].end(), [](float v) { return std::isfinite(v); }))
                << "step " << s;
            kls.push_back(kl(want[i][s], got[s]));
            for (std::size_t j = 0; j < got[s].size(); ++j) {
                worst_logit = std::max(worst_logit,
                                       static_cast<double>(std::fabs(got[s][j] - want[i][s][j])));
            }
            const int32_t top = argmax(want[i][s]);
            if (argmax(got[s]) == top) {
                ++here;
                continue;
            }
            std::vector<float> rest = want[i][s];
            rest[static_cast<std::size_t>(top)] = -INFINITY;
            const double gap = static_cast<double>(want[i][s][static_cast<std::size_t>(top)]) -
                               static_cast<double>(*std::max_element(rest.begin(), rest.end()));
            worst_gap = std::max(worst_gap, gap);
            std::cout << "[gpu int8 kv] " << name << " " << prompts_[i].id << ": step " << s
                      << " picks another token, FP32-KV top-1/top-2 gap " << gap << "\n";
        }
        same += here;
        prompts_full += here == got.size() ? 1U : 0U;
        // Free-running greedy ids against Hugging Face, up to the first difference.
        std::vector<int32_t> own = prompts_[i].input;
        decode(prompts_[i], own);
        const std::vector<int32_t>& hf = prompts_[i].want;
        golden_steps += hf.size();
        for (std::size_t s = 0; s < hf.size() && own[prompts_[i].input.size() + s] == hf[s]; ++s) {
            ++golden_same;
        }
    }
    std::sort(kls.begin(), kls.end());
    double sum = 0.0;
    for (const double x : kls) {
        sum += x;
    }
    std::cout << "[gpu int8 kv] " << name << " weights " << ulie::dtype_name(weights) << ": "
              << same << "/" << kls.size() << " steps pick the FP32-KV token, " << prompts_full
              << "/" << prompts_.size() << " prompts at every step; KL mean "
              << sum / static_cast<double>(kls.size()) << " p99 " << kls[kls.size() * 99 / 100]
              << " max " << kls.back() << " nats; max logit error " << worst_logit
              << "; largest gap flipped " << worst_gap << "; greedy ids equal HF for "
              << golden_same << "/" << golden_steps << " steps before divergence; KV bytes "
              << fp32_bytes << " -> " << model_->kv_bytes() << "\n";
}

INSTANTIATE_TEST_SUITE_P(Int8Kv, GpuInt8KvGolden,
                         ::testing::Combine(::testing::Values("qwen3-0.6b", "tiny-qwen3", "extra"),
                                            ::testing::Values(ulie::DType::kF32,
                                                              ulie::DType::kBF16)),
                         [](const ::testing::TestParamInfo<KvParam>& param) {
                             return param_name(std::get<0>(param.param)) + "_" +
                                    std::string(ulie::dtype_name(std::get<1>(param.param)));
                         });

// #59 (ST8): BF16 and FP16 weights, and INT8 (#50, T39). tolerances.json has no rule for them yet
// (D27: Santhosh sets it after these numbers), so this test asserts only that the run works and
// every logit is finite, and prints what a rule would judge: per prompt, how many greedy steps
// equal the golden ids before the first divergence, the golden top-1/top-2 gap at that step, and
// the top-k logit error over the matching steps as a multiple of the GPU FP32 limit.
using W16Param = std::tuple<std::string, ulie::DType>;

class GpuW16Golden : public GoldenRun, public ::testing::WithParamInterface<W16Param> {
protected:
    void SetUp() override {
        load(std::get<0>(GetParam()), GpuKernelOptions{.weight_dtype = std::get<1>(GetParam())});
    }
};

TEST_P(GpuW16Golden, ReportsAgreementWithHuggingFace) {
    ASSERT_EQ(model_->weight_dtype(), std::get<1>(GetParam()));
    const auto vocab = static_cast<std::size_t>(model_->config().vocab_size);
    std::size_t steps_total = 0;
    std::size_t steps_matched = 0;
    int prompts_full = 0;
    double worst_ratio = 0.0;
    for (const Prompt& p : prompts_) {
        SCOPED_TRACE(p.id);
        const std::size_t total = p.input.size() + p.want.size();
        std::vector<int32_t> blocks((total + kLimits.block_size - 1) / kLimits.block_size);
        for (std::size_t b = 0; b < blocks.size(); ++b) {
            blocks[b] = static_cast<int32_t>(b);
        }
        const std::vector<int32_t> indptr{0, static_cast<int32_t>(blocks.size())};
        std::vector<int32_t> ids = p.input;
        std::vector<float> logits(vocab);
        std::size_t done = 0;
        std::size_t matched = 0;
        double err_max = 0.0;
        double golden_max = 0.0;
        for (std::size_t s = 0; s < p.want.size(); ++s) {
            const std::vector<int32_t> step(ids.begin() + static_cast<long>(done), ids.end());
            std::vector<int32_t> positions(step.size());
            for (std::size_t i = 0; i < step.size(); ++i) {
                positions[i] = static_cast<int32_t>(done + i);
            }
            const std::vector<int32_t> token_seq(step.size(), 0);
            const std::vector<int32_t> logit_tokens{static_cast<int32_t>(step.size() - 1)};
            const ulie::models::cpu::PagedBatch batch{.token_ids = step,
                                                      .positions = positions,
                                                      .token_seq = token_seq,
                                                      .indptr = indptr,
                                                      .indices = blocks,
                                                      .logit_tokens = logit_tokens};
            ASSERT_TRUE(model_->forward_paged(batch, logits).ok());
            ASSERT_TRUE(
                std::all_of(logits.begin(), logits.end(), [](float v) { return std::isfinite(v); }))
                << "non-finite logit at step " << s;
            done = ids.size();
            for (std::size_t j = 0; j < p.k; ++j) {
                const float want = p.topk_values[(s * p.k) + j];
                const auto tok = static_cast<std::size_t>(p.topk_ids[(s * p.k) + j]);
                golden_max = std::max(golden_max, static_cast<double>(std::fabs(want)));
                err_max = std::max(err_max, static_cast<double>(std::fabs(logits[tok] - want)));
            }
            const auto top = static_cast<int32_t>(std::max_element(logits.begin(), logits.end()) -
                                                  logits.begin());
            if (top != p.want[s]) {
                std::cout << "[gpu w16] " << name_ << " "
                          << ulie::dtype_name(model_->weight_dtype()) << " " << p.id
                          << ": first divergence at step " << s << " of " << p.want.size()
                          << ", golden top-1/top-2 gap " << p.gap[s] << "\n";
                break;
            }
            ++matched;
            ids.push_back(top);
        }
        steps_total += p.want.size();
        steps_matched += matched;
        prompts_full += matched == p.want.size() ? 1 : 0;
        worst_ratio = std::max(worst_ratio, err_max / (logits_atol_ + (logits_rtol_ * golden_max)));
    }
    std::cout << "[gpu w16] " << name_ << " " << ulie::dtype_name(model_->weight_dtype()) << ": "
              << prompts_full << "/" << prompts_.size() << " prompts match every step, "
              << steps_matched << "/" << steps_total
              << " steps before divergence; top-k logit error over matching steps up to "
              << worst_ratio << " x the GPU FP32 limit (no 16-bit rule yet, D27)\n";
}

INSTANTIATE_TEST_SUITE_P(
    Weights, GpuW16Golden,
    ::testing::Combine(::testing::Values("qwen3-0.6b", "tiny-qwen3", "tiny-qwen2.5",
                                         "tiny-llama3.2", "extra"),
                       ::testing::Values(ulie::DType::kBF16, ulie::DType::kF16, ulie::DType::kI8)),
    [](const ::testing::TestParamInfo<W16Param>& param) {
        return param_name(std::get<0>(param.param)) + "_" +
               std::string(ulie::dtype_name(std::get<1>(param.param)));
    });

}  // namespace
