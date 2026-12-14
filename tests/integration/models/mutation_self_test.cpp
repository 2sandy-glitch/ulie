// SPDX-License-Identifier: Apache-2.0
// mutation_self_test.cpp: proof that the golden check catches real kernel bugs (T33). Five ops
// each get one planted bug of a kind that is easy to write and easy to miss in review:
//
//   op        planted bug
//   rms_norm  mean of squares over n - 1 instead of n
//   rope      neighbour pairs rotated (GPT-J layout) instead of the half split
//   silu_mul  gate and up swapped (silu(up) * gate)
//   softmax   the last visible key dropped (causal row one too short)
//   gemm      the last term of the inner dimension dropped (k - 1)
//
// The model reads its kernel table through a pointer, so one loaded model runs the correct table
// first and then each mutant table. The check is the golden check of golden_forward_test.cpp:
// exact greedy ids, the golden top-20 logits within the logits tolerance and every prefill layer
// within the hidden-state tolerance of tests/golden/tolerances.json (D27). The correct table must
// pass it and every mutant must fail it. Models without weights in the Hugging Face cache are
// skipped, as in the golden tests.

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <filesystem>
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
#include "engine/generate/greedy_generate.h"
#include "golden_files.h"
#include "models/cpu/llama_cpu_model.h"
#include "ulie/status.h"

namespace {

namespace fs = std::filesystem;
using nlohmann::json;
using ulie::cpu::CpuKernels;
using ulie::models::cpu::LlamaCpuModel;
using ulie::models::cpu::TracePoint;

const fs::path kGoldenDir = ULIE_GOLDEN_DIR;  // NOLINT(cert-err58-cpp): test constant

// The correct table the mutants call into. Function pointers cannot capture, so it is a global.
CpuKernels g_clean;  // NOLINT(cppcoreguidelines-avoid-non-const-global-variables)

void rms_norm_n_minus_1(const float* x, const float* w, float* y, size_t rows, size_t n,
                        float eps) {
    for (size_t r = 0; r < rows; ++r) {
        const float* xr = x + (r * n);
        float* yr = y + (r * n);
        double sum = 0.0;
        for (size_t i = 0; i < n; ++i) {
            sum += static_cast<double>(xr[i]) * static_cast<double>(xr[i]);
        }
        const double denom = n > 1 ? static_cast<double>(n - 1) : 1.0;
        const auto scale =
            static_cast<float>(1.0 / std::sqrt((sum / denom) + static_cast<double>(eps)));
        for (size_t i = 0; i < n; ++i) {
            yr[i] = xr[i] * scale * w[i];
        }
    }
}

// Rotates neighbour pairs (x[2i], x[2i + 1]) as GPT-J does, instead of the half split
// (x[i], x[i + head_dim / 2]) that Llama and Qwen use. (A shift of every position by one would be
// no bug: attention sees only the distance between positions, so the output does not change.)
void rope_interleaved(float* x, size_t n_tokens, size_t n_heads, size_t head_dim,
                      const int32_t* positions, const float* inv_freq) {
    for (size_t t = 0; t < n_tokens; ++t) {
        for (size_t h = 0; h < n_heads; ++h) {
            float* v = x + (((t * n_heads) + h) * head_dim);
            for (size_t i = 0; i < head_dim / 2; ++i) {
                const double angle =
                    static_cast<double>(positions[t]) * static_cast<double>(inv_freq[i]);
                const auto a = static_cast<double>(v[2 * i]);
                const auto b = static_cast<double>(v[(2 * i) + 1]);
                v[2 * i] = static_cast<float>((a * std::cos(angle)) - (b * std::sin(angle)));
                v[(2 * i) + 1] = static_cast<float>((a * std::sin(angle)) + (b * std::cos(angle)));
            }
        }
    }
}

void silu_mul_swapped(const float* gate, const float* up, float* out, size_t n) {
    g_clean.silu_mul(up, gate, out, n);
}

void softmax_drop_last(float* x, size_t n, size_t valid, const float* mask) {
    g_clean.softmax(x, n, valid > 0 ? valid - 1 : 0, mask);
}

void gemm_drop_last_k(const ulie::cpu::GemmArgs& args) {
    ulie::cpu::GemmArgs short_k = args;
    short_k.k = args.k > 1 ? args.k - 1 : args.k;
    g_clean.gemm(short_k);
}

struct Mutant {
    const char* name;
    void (*plant)(CpuKernels& table);
};

const Mutant kMutants[] = {
    {"rms_norm: mean over n - 1", [](CpuKernels& t) { t.rms_norm = rms_norm_n_minus_1; }},
    {"rope: neighbour pairs rotated", [](CpuKernels& t) { t.rope = rope_interleaved; }},
    {"silu_mul: gate and up swapped", [](CpuKernels& t) { t.silu_mul = silu_mul_swapped; }},
    {"softmax: last visible key dropped", [](CpuKernels& t) { t.softmax = softmax_drop_last; }},
    {"gemm: last k term dropped", [](CpuKernels& t) { t.gemm = gemm_drop_last_k; }},
};

// The golden check on one prompt: empty when it passes, else what failed first.
struct Verdict {
    bool pass = true;
    std::string why;
};

class MutationSelfTest : public ::testing::TestWithParam<std::string> {
protected:
    void SetUp() override {
        const fs::path dir = kGoldenDir / GetParam();
        manifest_ = ulie_golden::read_json(dir / "manifest.json");
        ASSERT_TRUE(manifest_.is_object()) << "missing golden manifest in " << dir;
        const json tolerances = ulie_golden::read_json(kGoldenDir / "tolerances.json");
        ASSERT_TRUE(tolerances.is_object()) << "missing " << kGoldenDir / "tolerances.json";
        logits_tol_ = ulie_golden::cpu_tolerance(tolerances, "logits");
        hidden_tol_ = ulie_golden::cpu_tolerance(tolerances, "hidden_states");
        const fs::path snapshot = ulie_golden::snapshot_dir(manifest_);
        if (!ulie_golden::has_weights(snapshot)) {
            GTEST_SKIP() << "weights of " << manifest_.at("repo").get<std::string>()
                         << " are not in " << snapshot << " (see golden_forward_test)";
        }
        g_clean = ulie::cpu::cpu_kernels();
        table_ = std::make_unique<CpuKernels>(g_clean);
        auto model = LlamaCpuModel::load(snapshot, nullptr, *table_);
        ASSERT_TRUE(model.ok()) << model.status().to_string();
        model_ = std::make_unique<LlamaCpuModel>(std::move(model).value());
        const json& prompt = manifest_.at("prompts").at(0);
        golden_ = ulie_golden::read_golden(dir / prompt.at("file").get<std::string>());
        ASSERT_TRUE(golden_.contains("input_ids") && golden_.contains("generated_ids"));
    }

    // Runs the first golden prompt with the current table and judges it like the golden test.
    Verdict golden_check() const {
        const auto hidden = static_cast<size_t>(model_->config().hidden_size);
        const std::vector<int32_t>& input = golden_.at("input_ids").i32;
        const std::vector<int32_t>& want_ids = golden_.at("generated_ids").i32;
        const auto& topk_ids = golden_.at("topk_ids");
        const auto& topk_values = golden_.at("topk_values");
        const auto k = static_cast<size_t>(topk_ids.shape.at(1));

        std::vector<std::vector<float>> layers;
        const ulie::models::cpu::TraceFn trace = [&](TracePoint point, int layer,
                                                     std::span<const float> rows, size_t) {
            if (point == TracePoint::kLayerOutput) {
                layers.resize(static_cast<size_t>(layer) + 1);
                layers[static_cast<size_t>(layer)].assign(rows.begin(), rows.end());
            }
        };
        std::vector<float> got_topk(want_ids.size() * k);
        ulie::engine::GreedyOptions options;
        options.max_new_tokens = want_ids.size();
        options.prefill_trace = &trace;
        auto result = ulie::engine::greedy_generate(
            *model_, input, options, [&](const ulie::engine::GreedyStep& s) {
                for (size_t j = 0; j < k; ++j) {
                    const auto tok = static_cast<size_t>(topk_ids.i32[(s.step * k) + j]);
                    got_topk[(s.step * k) + j] = s.logits[tok];
                }
                return ulie::Status{};
            });
        if (!result.ok()) {
            return {.pass = false, .why = "generation failed: " + result.status().to_string()};
        }
        std::ostringstream why;
        const std::vector<int32_t>& positions = golden_.at("hidden.positions").i32;
        for (size_t l = 0; l < layers.size(); ++l) {
            std::string name = l < 10 ? "hidden.layers.0" : "hidden.layers.";
            name += std::to_string(l);
            std::vector<float> rows;
            for (const int32_t pos : positions) {
                const float* row = layers[l].data() + (static_cast<size_t>(pos) * hidden);
                rows.insert(rows.end(), row, row + hidden);
            }
            const auto e = ulie_golden::tensor_error(rows.data(), golden_.at(name).f32.data(),
                                                     rows.size(), hidden_tol_);
            if (!e.within()) {
                why << name << " max_abs " << e.max_abs << " > limit " << e.limit;
                return {.pass = false, .why = why.str()};
            }
        }
        size_t good_steps = 0;
        while (good_steps < want_ids.size() && result->tokens[good_steps] == want_ids[good_steps]) {
            ++good_steps;
        }
        const auto e =
            ulie_golden::tensor_error(got_topk.data(), topk_values.f32.data(),
                                      std::min(good_steps + 1, want_ids.size()) * k, logits_tol_);
        if (!e.within()) {
            why << "top-20 logits max_abs " << e.max_abs << " > limit " << e.limit;
            return {.pass = false, .why = why.str()};
        }
        if (good_steps != want_ids.size()) {
            why << "greedy id differs at step " << good_steps;
            return {.pass = false, .why = why.str()};
        }
        return {};
    }

    json manifest_;
    ulie_golden::Tolerance logits_tol_;
    ulie_golden::Tolerance hidden_tol_;
    std::unique_ptr<CpuKernels> table_;  // the model points at it; mutants are planted here
    std::unique_ptr<LlamaCpuModel> model_;
    std::map<std::string, ulie_golden::GoldenTensor> golden_;
};

TEST_P(MutationSelfTest, GoldenCheckPassesCleanAndCatchesEveryPlantedBug) {
    const Verdict clean = golden_check();
    ASSERT_TRUE(clean.pass) << "the correct kernels fail the golden check: " << clean.why;
    for (const Mutant& m : kMutants) {
        *table_ = g_clean;
        m.plant(*table_);
        const Verdict v = golden_check();
        EXPECT_FALSE(v.pass) << "planted bug not caught: " << m.name;
        std::cout << "[mutation] " << GetParam() << " " << m.name << ": "
                  << (v.pass ? "NOT caught" : "caught (" + v.why + ")") << "\n";
    }
    *table_ = g_clean;
    EXPECT_TRUE(golden_check().pass) << "the correct table does not pass again after the mutants";
}

INSTANTIATE_TEST_SUITE_P(Models, MutationSelfTest,
                         ::testing::Values("tiny-llama3.2", "tiny-qwen2.5", "tiny-qwen3",
                                           "qwen3-0.6b"),
                         [](const ::testing::TestParamInfo<std::string>& param) {
                             std::string name = param.param;
                             for (char& c : name) {
                                 c = (c == '-' || c == '.') ? '_' : c;
                             }
                             return name;
                         });

}  // namespace
