// SPDX-License-Identifier: Apache-2.0
// golden_forward_test.cpp: the CPU FP32 forward pass and greedy generation against the locked
// Hugging Face goldens (D27, tests/golden/<model>/), for every model and every corpus prompt.
//
// Per prompt: the manifest's input ids (tokenization is checked by the tokenizer goldens) are
// prefilled, then greedy decoding runs the golden's number of steps, EOS ignored. Checks:
// - generated ids exactly equal the golden's;
// - logits: the golden top-20 values at every step and the full logits where stored;
// - activations of the prefill: embedding, every decoder layer output, final norm, at the stored
//   positions.
// These run on the T11 contiguous KV cache. The same prompt then runs on the paged KV cache
// (T14, block size 16), which must give the same ids and bit-identical logits at every step and
// bit-identical prefill activations.
// Each tensor must satisfy tests/golden/tolerances.json: max|ulie - golden| <= atol +
// rtol * max|golden|. The largest error per tensor class is printed for every prompt and model,
// so the proposed tolerances can be judged. Weights come from the Hugging Face cache at the
// pinned revision; without them the model's test is skipped with the download command.

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <memory>
#include <span>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

#include <gtest/gtest.h>
#include <nlohmann/json.hpp>

#include "backends/cpu/cpu_kernels.h"
#include "engine/greedy_generate.h"
#include "models/cpu/llama_cpu_model.h"
#include "ulie/dtype.h"
#include "ulie/loader.h"
#include "ulie/status.h"

namespace {

namespace fs = std::filesystem;
using nlohmann::json;
using ulie::models::cpu::LlamaCpuModel;
using ulie::models::cpu::TracePoint;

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

// One golden tensor, copied out of the safetensors file as float (F32) or int32 (I32).
struct GoldenTensor {
    std::vector<int64_t> shape;
    std::vector<float> f32;
    std::vector<int32_t> i32;
};

// Every tensor of one golden file.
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
        } else {
            ADD_FAILURE() << file << ": unexpected dtype for " << info.name;
        }
        out.emplace(info.name, std::move(t));
    }
    return out;
}

struct Tolerance {
    double rtol = 0.0;
    double atol = 0.0;
};

// Largest error of a tensor class and the limit it was judged against.
struct ErrorStat {
    double max_abs = 0.0;      // max |ulie - golden|
    double max_golden = 0.0;   // max |golden| of the tensor with the largest error ratio
    double worst_ratio = 0.0;  // max over tensors of max_abs / limit (<= 1 passes)
    std::string worst_tensor;  // where the worst ratio was seen
    int tensors = 0;
};

// Compares one tensor; records it in `stat`; returns true when within the limit.
bool compare(const std::vector<float>& got, const float* want, std::size_t n, const Tolerance& tol,
             const std::string& name, ErrorStat& stat) {
    double max_abs = 0.0;
    double max_golden = 0.0;
    for (std::size_t i = 0; i < n; ++i) {
        max_golden = std::max(max_golden, std::fabs(static_cast<double>(want[i])));
        const double d = std::fabs(static_cast<double>(got[i]) - static_cast<double>(want[i]));
        max_abs = std::isnan(d) ? HUGE_VAL : std::max(max_abs, d);
    }
    const double limit = tol.atol + (tol.rtol * max_golden);
    const double ratio = max_abs / limit;
    ++stat.tensors;
    stat.max_abs = std::max(stat.max_abs, max_abs);
    if (ratio >= stat.worst_ratio) {
        stat.worst_ratio = ratio;
        stat.max_golden = max_golden;
        stat.worst_tensor = name;
    }
    return max_abs <= limit;
}

bool same_bits(const std::vector<float>& a, const std::vector<float>& b) {
    return a.size() == b.size() && std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0;
}

std::string format_stat(const ErrorStat& s) {
    if (s.tensors == 0) {
        return "-";
    }
    std::ostringstream text;
    text << std::setprecision(3) << "max_abs " << s.max_abs << " (worst " << s.worst_ratio
         << " of limit, at " << s.worst_tensor << ")";
    return text.str();
}

class GoldenForward : public ::testing::TestWithParam<std::string> {
protected:
    void SetUp() override {
        const fs::path dir = kGoldenDir / GetParam();
        manifest_ = read_json(dir / "manifest.json");
        ASSERT_TRUE(manifest_.is_object())
            << "missing or unreadable golden manifest " << dir / "manifest.json"
            << " (make goldens writes it; Santhosh locks it, D27)";
        const json tolerances = read_json(kGoldenDir / "tolerances.json");
        ASSERT_TRUE(tolerances.is_object()) << "missing " << kGoldenDir / "tolerances.json";
        const json& cpu = tolerances.at("cpu_fp32");
        logits_tol_ = {.rtol = cpu.at("logits").at("rtol").get<double>(),
                       .atol = cpu.at("logits").at("atol").get<double>()};
        hidden_tol_ = {.rtol = cpu.at("hidden_states").at("rtol").get<double>(),
                       .atol = cpu.at("hidden_states").at("atol").get<double>()};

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
        // ULIE_GOLDEN_GEMM=blocked runs the built-in blocked GEMM even when BLAS is linked.
        kernels_ = ulie::cpu::cpu_kernels();
        if (env_or_empty("ULIE_GOLDEN_GEMM") == "blocked") {
            kernels_.gemm = ulie::cpu::gemm_blocked;
        }
        std::cout << "[golden] gemm "
                  << (kernels_.gemm == ulie::cpu::gemm_blocked ? "blocked" : "blas") << "\n";
        fs::path model_dir = snapshot;
        if (manifest_.contains("config_overrides")) {
            // The golden was made with these config.json keys replaced (T37: a small sliding
            // window): a scratch folder holds the patched config.json and links to the rest.
            json config = read_json(snapshot / "config.json");
            ASSERT_TRUE(config.is_object());
            config.update(manifest_.at("config_overrides"));
            overridden_ = fs::temp_directory_path() / ("ulie_golden_" + GetParam());
            fs::remove_all(overridden_);
            fs::create_directories(overridden_);
            for (const auto& entry : fs::directory_iterator(snapshot)) {
                if (entry.path().filename() != "config.json") {
                    fs::create_symlink(fs::canonical(entry.path()),
                                       overridden_ / entry.path().filename());
                }
            }
            std::ofstream(overridden_ / "config.json") << config.dump(2);
            model_dir = overridden_;
        }
        auto model = LlamaCpuModel::load(model_dir, nullptr, kernels_);
        ASSERT_TRUE(model.ok()) << model.status().to_string();
        model_ = std::make_unique<LlamaCpuModel>(std::move(model).value());
    }

    void TearDown() override {
        if (!overridden_.empty()) {
            fs::remove_all(overridden_);
        }
    }

    fs::path overridden_;

    json manifest_;
    Tolerance logits_tol_;
    Tolerance hidden_tol_;
    ulie::cpu::CpuKernels kernels_;
    std::unique_ptr<LlamaCpuModel> model_;
};

TEST_P(GoldenForward, GreedyIdsLogitsAndLayersMatchHuggingFace) {
    const auto hidden = static_cast<std::size_t>(model_->config().hidden_size);
    const auto vocab = static_cast<std::size_t>(model_->config().vocab_size);
    const fs::path dir = kGoldenDir / GetParam();
    ErrorStat all_topk;
    ErrorStat all_full;
    ErrorStat all_embed;
    ErrorStat all_layers;
    ErrorStat all_norm;
    int prompts = 0;
    // ULIE_GOLDEN_VERBOSE=1 prints every layer's error (to find where a difference starts).
    const bool verbose = env_or_empty("ULIE_GOLDEN_VERBOSE") == "1";
    const auto merge = [](ErrorStat& into, const ErrorStat& from) {
        into.tensors += from.tensors;
        into.max_abs = std::max(into.max_abs, from.max_abs);
        if (from.tensors > 0 && from.worst_ratio >= into.worst_ratio) {
            into.worst_ratio = from.worst_ratio;
            into.max_golden = from.max_golden;
            into.worst_tensor = from.worst_tensor;
        }
    };
    std::cout << "\n[golden] model " << GetParam() << " (rtol/atol logits " << logits_tol_.rtol
              << "/" << logits_tol_.atol << ", hidden " << hidden_tol_.rtol << "/"
              << hidden_tol_.atol << ")\n";
    for (const json& p : manifest_.at("prompts")) {
        const std::string id = p.at("id").get<std::string>();
        SCOPED_TRACE("prompt " + id);
        auto golden = read_golden(dir / p.at("file").get<std::string>());
        ASSERT_TRUE(golden.contains("input_ids") && golden.contains("generated_ids"));
        const std::vector<int32_t>& input = golden.at("input_ids").i32;
        const std::vector<int32_t>& want_ids = golden.at("generated_ids").i32;
        ASSERT_EQ(input, p.at("input_ids").get<std::vector<int32_t>>());
        const std::size_t steps = want_ids.size();
        const GoldenTensor& topk_ids = golden.at("topk_ids");
        const GoldenTensor& topk_values = golden.at("topk_values");
        const auto k = static_cast<std::size_t>(topk_ids.shape.at(1));
        const GoldenTensor* full =
            golden.contains("logits_full") ? &golden.at("logits_full") : nullptr;

        // Prefill trace: keep every activation of every prompt position.
        std::vector<float> embed;
        std::vector<std::vector<float>> layers;
        std::vector<float> norm;
        const ulie::models::cpu::TraceFn trace = [&](TracePoint point, int layer,
                                                     std::span<const float> rows, std::size_t) {
            const std::vector<float> copy(rows.begin(), rows.end());
            if (point == TracePoint::kEmbedding) {
                embed = copy;
            } else if (point == TracePoint::kLayerOutput) {
                layers.resize(static_cast<std::size_t>(layer) + 1);
                layers[static_cast<std::size_t>(layer)] = copy;
            } else {
                norm = copy;
            }
        };
        std::vector<float> got_topk(steps * k);
        std::vector<std::vector<float>> got_full;
        std::vector<std::vector<float>> every_step;  // all logits, for the paged comparison
        ulie::engine::GreedyOptions options;
        options.max_new_tokens = steps;
        options.prefill_trace = &trace;
        options.kv_cache = ulie::engine::KvCacheKind::kContiguous;  // the T11 reference path
        auto result = ulie::engine::greedy_generate(
            *model_, input, options, [&](const ulie::engine::GreedyStep& s) {
                for (std::size_t j = 0; j < k; ++j) {
                    const auto tok = static_cast<std::size_t>(topk_ids.i32[(s.step * k) + j]);
                    got_topk[(s.step * k) + j] = s.logits[tok];
                }
                if (full != nullptr && std::cmp_less(s.step, full->shape.at(0))) {
                    got_full.emplace_back(s.logits.begin(), s.logits.end());
                }
                every_step.emplace_back(s.logits.begin(), s.logits.end());
                return ulie::Status{};
            });
        ASSERT_TRUE(result.ok()) << result.status().to_string();

        // T14: the paged KV path must give the same ids and bit-identical logits and prefill
        // activations as the contiguous path, so it inherits every golden check above.
        std::vector<std::vector<float>> paged_trace;
        const ulie::models::cpu::TraceFn paged_trace_fn =
            [&](TracePoint, int, std::span<const float> rows, std::size_t) {
                paged_trace.emplace_back(rows.begin(), rows.end());
            };
        std::vector<std::vector<float>> paged_steps;
        ulie::engine::GreedyOptions paged = options;
        paged.kv_cache = ulie::engine::KvCacheKind::kPaged;
        paged.block_size = 16;
        paged.prefill_trace = &paged_trace_fn;
        auto paged_result = ulie::engine::greedy_generate(
            *model_, input, paged, [&](const ulie::engine::GreedyStep& s) {
                paged_steps.emplace_back(s.logits.begin(), s.logits.end());
                return ulie::Status{};
            });
        ASSERT_TRUE(paged_result.ok()) << paged_result.status().to_string();
        EXPECT_EQ(paged_result->tokens, result->tokens) << "paged ids differ from contiguous";
        std::size_t paged_bit_diffs = 0;
        ASSERT_EQ(paged_steps.size(), every_step.size());
        for (std::size_t s = 0; s < every_step.size(); ++s) {
            paged_bit_diffs += same_bits(paged_steps[s], every_step[s]) ? 0U : 1U;
        }
        std::size_t trace_bit_diffs = 0;
        // Trace order: embedding, each layer, final norm (both runs call it the same way).
        std::vector<std::vector<float>> contiguous_points;
        contiguous_points.push_back(embed);
        contiguous_points.insert(contiguous_points.end(), layers.begin(), layers.end());
        contiguous_points.push_back(norm);
        ASSERT_EQ(paged_trace.size(), contiguous_points.size());
        for (std::size_t i = 0; i < paged_trace.size(); ++i) {
            trace_bit_diffs += same_bits(paged_trace[i], contiguous_points[i]) ? 0U : 1U;
        }
        EXPECT_EQ(paged_bit_diffs, 0U) << "logit steps not bit-identical to the contiguous path";
        EXPECT_EQ(trace_bit_diffs, 0U) << "activations not bit-identical to the contiguous path";
        EXPECT_EQ(result->tokens, want_ids) << "greedy ids differ from Hugging Face";
        // Steps after a wrong token see different inputs: compare logits up to the first one.
        std::size_t good_steps = steps;
        for (std::size_t s = 0; s < steps; ++s) {
            if (result->tokens[s] != want_ids[s]) {
                good_steps = s + 1;
                break;
            }
        }

        ErrorStat topk;
        ErrorStat full_stat;
        ErrorStat emb;
        ErrorStat lay;
        ErrorStat nrm;
        EXPECT_TRUE(compare(
            std::vector<float>(got_topk.begin(),
                               got_topk.begin() + static_cast<std::ptrdiff_t>(good_steps * k)),
            topk_values.f32.data(), good_steps * k, logits_tol_, id + ".topk_values", topk))
            << "top-20 logits: " << format_stat(topk);
        if (full != nullptr) {
            for (std::size_t s = 0; s < got_full.size() && s < good_steps; ++s) {
                EXPECT_TRUE(compare(got_full[s], full->f32.data() + (s * vocab), vocab, logits_tol_,
                                    id + ".logits_full[" + std::to_string(s) + "]", full_stat))
                    << "full logits step " << s << ": " << format_stat(full_stat);
            }
        }
        // Activations at the stored positions.
        const std::vector<int32_t>& positions = golden.at("hidden.positions").i32;
        auto pick = [&](const std::vector<float>& all) {
            std::vector<float> rows;
            for (const int32_t pos : positions) {
                const auto* row = all.data() + (static_cast<std::size_t>(pos) * hidden);
                rows.insert(rows.end(), row, row + hidden);
            }
            return rows;
        };
        const std::size_t kept = positions.size() * hidden;
        EXPECT_TRUE(compare(pick(embed), golden.at("hidden.embed").f32.data(), kept, hidden_tol_,
                            id + ".hidden.embed", emb))
            << "embedding: " << format_stat(emb);
        ASSERT_EQ(layers.size(), static_cast<std::size_t>(model_->config().num_hidden_layers));
        for (std::size_t l = 0; l < layers.size(); ++l) {
            std::string name = l < 10 ? "hidden.layers.0" : "hidden.layers.";
            name += std::to_string(l);
            ASSERT_TRUE(golden.contains(name)) << name;
            ErrorStat one;
            std::string label = id;
            label += ".";
            label += name;
            EXPECT_TRUE(
                compare(pick(layers[l]), golden.at(name).f32.data(), kept, hidden_tol_, label, one))
                << name << ": " << format_stat(one);
            if (verbose) {
                std::cout << std::setprecision(4) << "[golden]   " << id << " " << name
                          << ": max_abs " << one.max_abs << ", max|golden| " << one.max_golden
                          << ", " << one.worst_ratio << " of limit\n";
            }
            merge(lay, one);
        }
        EXPECT_TRUE(compare(pick(norm), golden.at("hidden.norm").f32.data(), kept, hidden_tol_,
                            id + ".hidden.norm", nrm))
            << "final norm: " << format_stat(nrm);

        std::cout << "[golden] " << std::left << std::setw(10) << id << std::right << " ids "
                  << (result->tokens == want_ids ? "exact" : "DIFFER") << " | paged "
                  << (paged_bit_diffs == 0 && trace_bit_diffs == 0 ? "bitwise" : "DIFFER")
                  << " | topk " << format_stat(topk) << " | full " << format_stat(full_stat)
                  << " | embed " << format_stat(emb) << " | layers " << format_stat(lay)
                  << " | norm " << format_stat(nrm) << "\n";
        merge(all_topk, topk);
        merge(all_full, full_stat);
        merge(all_embed, emb);
        merge(all_layers, lay);
        merge(all_norm, nrm);
        ++prompts;
    }
    EXPECT_EQ(prompts, 8);
    std::cout << "[golden] " << GetParam() << " summary over " << prompts << " prompts:\n"
              << "[golden]   topk_values   " << format_stat(all_topk) << "\n"
              << "[golden]   logits_full   " << format_stat(all_full) << "\n"
              << "[golden]   hidden.embed  " << format_stat(all_embed) << "\n"
              << "[golden]   hidden.layers " << format_stat(all_layers) << "\n"
              << "[golden]   hidden.norm   " << format_stat(all_norm) << "\n"
              << std::flush;
    RecordProperty("logits_max_abs", std::to_string(std::max(all_topk.max_abs, all_full.max_abs)));
    RecordProperty("layers_max_abs", std::to_string(all_layers.max_abs));
}

INSTANTIATE_TEST_SUITE_P(Models, GoldenForward,
                         ::testing::Values("qwen3-0.6b", "tiny-qwen3", "tiny-qwen2.5",
                                           "tiny-qwen2.5-swa", "tiny-llama3.2"),
                         [](const ::testing::TestParamInfo<std::string>& param) {
                             std::string name = param.param;
                             std::ranges::replace_if(
                                 name, [](char c) { return c == '-' || c == '.'; }, '_');
                             return name;
                         });

}  // namespace
