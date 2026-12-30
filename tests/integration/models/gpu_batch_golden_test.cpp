// SPDX-License-Identifier: Apache-2.0
// gpu_batch_golden_test.cpp: what the prompts beside a prompt do to its logits (#70). The golden
// prompts run on the GPU alone, then all in one batch, then one new prompt per step, so that steps
// hold decode tokens and prefills together. The batches are fed the greedy tokens of the prompt
// alone, so every step compares the same context.
//
// A row of a step must never depend on another row's data. It may depend on how many rows there
// are: the vendor GEMM sums in another order for another number of rows, which changes the last
// bits of every row, and int8 KV and 16-bit weights round those bits up or down, which makes the
// difference larger. The two tests keep these cases apart:
//   - with kernels whose rows do not depend on the batch shape, every logit has the same bits;
//   - with the fastest kernels the size of the difference is printed. It has no limit yet (Santhosh
//     sets it, D27), so only finite logits are asserted.
// Skips without a GPU or without the weights.

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <iostream>
#include <memory>
#include <numeric>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include <gtest/gtest.h>
#include <nlohmann/json.hpp>

#include "golden_files.h"
#include "gpu_device.h"
#include "models/gpu/gpu_llama_model.h"
#include "ops/device.h"
#include "ops/ops_registry.h"
#include "ulie/dtype.h"
#include "ulie/status.h"

namespace {

namespace fs = std::filesystem;
using ulie::DType;
using ulie::models::gpu::DecodeGraphs;
using ulie::models::gpu::GpuKernelOptions;
using ulie::models::gpu::GpuLlamaModel;
using ulie::models::gpu::GpuModelLimits;

const ulie::ops::ForcedImpl kGenericGemm[] = {{.op = ulie::ops::OpKind::kGemm, .impl = "generic"}};

// A golden prompt in KV blocks of its own. The first run (alone) appends its greedy tokens to ids.
struct Sequence {
    std::vector<int32_t> ids;
    std::size_t prompt = 0;  // tokens of the prompt
    std::vector<int32_t> blocks;
};

// logits[i][s] is the row prompt i got at its own step s; step 0 is its prefill.
using Logits = std::vector<std::vector<std::vector<float>>>;

std::vector<double> log_softmax(const std::vector<float>& row) {
    const double top = *std::max_element(row.begin(), row.end());
    double sum = 0.0;
    for (const float x : row) {
        sum += std::exp(static_cast<double>(x) - top);
    }
    std::vector<double> out(row.size());
    for (std::size_t i = 0; i < row.size(); ++i) {
        out[i] = static_cast<double>(row[i]) - top - std::log(sum);
    }
    return out;
}

// The distance between the rows of two runs, over every prompt and step.
struct Distance {
    std::size_t rows = 0;
    std::size_t equal = 0;    // rows with the same bits
    double max_change = 0.0;  // of a log-probability of the first run's 20 best tokens
    double kl_sum = 0.0;      // KL(first || second), nats
    double kl_max = 0.0;
    std::size_t other_best = 0;  // rows whose best token changed
    double largest_gap = 0.0;    // the first run's top-1/top-2 gap at such a row

    void add(const std::vector<float>& a, const std::vector<float>& b) {
        ++rows;
        if (std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0) {
            ++equal;
            return;
        }
        const std::vector<double> p = log_softmax(a);
        const std::vector<double> q = log_softmax(b);
        std::vector<std::size_t> best(p.size());
        std::iota(best.begin(), best.end(), std::size_t{0});
        std::partial_sort(best.begin(), best.begin() + 20, best.end(),
                          [&p](std::size_t x, std::size_t y) { return p[x] > p[y]; });
        for (std::size_t i = 0; i < 20; ++i) {
            max_change = std::max(max_change, std::fabs(p[best[i]] - q[best[i]]));
        }
        double kl = 0.0;
        for (std::size_t i = 0; i < p.size(); ++i) {
            kl += std::exp(p[i]) * (p[i] - q[i]);
        }
        kl_sum += kl;
        kl_max = std::max(kl_max, kl);
        if (static_cast<std::size_t>(std::max_element(q.begin(), q.end()) - q.begin()) != best[0]) {
            ++other_best;
            largest_gap = std::max(largest_gap, p[best[0]] - p[best[1]]);
        }
    }
};

// Golden folder, weight storage, KV storage.
using BatchParam = std::tuple<std::string, DType, DType>;

class GpuBatchGolden : public ::testing::TestWithParam<BatchParam> {
protected:
    // Logit rows per prompt: its prefill's, then one per decode step.
    static constexpr std::size_t kExactSteps = 24;
    static constexpr std::size_t kReportSteps = 64;
    // The golden prompts together (about 430 tokens) fit one step.
    static constexpr GpuModelLimits kLimits{.max_tokens = 768,
                                            .max_seqs = 8,
                                            .max_blocks_per_seq = 32,
                                            .num_blocks = 128,
                                            .block_size = 16};

    void load(std::size_t steps, GpuKernelOptions kernels) {
        steps_ = steps;
        kernels.weight_dtype = std::get<1>(GetParam());
        kernels.kv_dtype = std::get<2>(GetParam());
        auto probe = ulie::gpu::device_probe().probe();
        if (!probe.ok() || probe->devices.empty()) {
            GTEST_SKIP() << "no GPU";
        }
        device_ = std::move(probe->devices.front());
        const fs::path dir = fs::path(ULIE_GOLDEN_DIR) / std::get<0>(GetParam());
        const nlohmann::json manifest = ulie_golden::read_json(dir / "manifest.json");
        ASSERT_TRUE(manifest.is_object()) << "missing golden manifest in " << dir;
        const fs::path snapshot = ulie_golden::snapshot_dir(manifest);
        if (!ulie_golden::has_weights(snapshot)) {
            GTEST_SKIP() << "no weights in " << snapshot;
        }
        auto model = GpuLlamaModel::load(snapshot, *device_, kLimits, nullptr, kernels);
        ASSERT_TRUE(model.ok()) << model.status().to_string();
        model_ = std::move(model).value();
        int32_t block = 0;
        for (const nlohmann::json& p : manifest.at("prompts")) {
            const auto golden = ulie_golden::read_golden(dir / p.at("file").get<std::string>());
            Sequence s{.ids = golden.at("input_ids").i32, .prompt = 0, .blocks = {}};
            s.prompt = s.ids.size();
            s.blocks.resize((s.prompt + steps_ + kLimits.block_size - 1) / kLimits.block_size);
            std::iota(s.blocks.begin(), s.blocks.end(), block);
            block += static_cast<int32_t>(s.blocks.size());
            sequences_.push_back(std::move(s));
        }
        ASSERT_LE(static_cast<std::size_t>(block), kLimits.num_blocks);
        ASSERT_LE(sequences_.size(), kLimits.max_seqs);
    }

    // Runs the prompts of `order` through the model; the r-th is prefilled in step r * stagger. As
    // the scheduler does, a step holds one token of every running prompt, then the new prompts.
    void run(const std::vector<std::size_t>& order, std::size_t stagger, Logits& out) {
        out.resize(sequences_.size());
        const auto vocab = static_cast<std::size_t>(model_->config().vocab_size);
        const std::size_t steps = steps_ + ((order.size() - 1) * stagger);
        for (std::size_t step = 0; step < steps; ++step) {
            std::vector<int32_t> ids;
            std::vector<int32_t> positions;
            std::vector<int32_t> token_seq;
            std::vector<int32_t> indptr{0};
            std::vector<int32_t> indices;
            std::vector<int32_t> last;
            std::vector<std::size_t> members;
            for (const bool prefill : {false, true}) {
                for (std::size_t r = 0; r < order.size(); ++r) {
                    const std::size_t start = r * stagger;
                    if (step < start || step >= start + steps_ || (step == start) != prefill) {
                        continue;
                    }
                    const Sequence& s = sequences_[order[r]];
                    const std::size_t end = s.prompt + (step - start);
                    for (std::size_t p = prefill ? 0 : end - 1; p < end; ++p) {
                        ids.push_back(s.ids[p]);
                        positions.push_back(static_cast<int32_t>(p));
                        token_seq.push_back(static_cast<int32_t>(members.size()));
                    }
                    indices.insert(indices.end(), s.blocks.begin(), s.blocks.end());
                    indptr.push_back(static_cast<int32_t>(indices.size()));
                    last.push_back(static_cast<int32_t>(ids.size() - 1));
                    members.push_back(order[r]);
                }
            }
            std::vector<float> logits(members.size() * vocab);
            const ulie::Status status = model_->forward_paged({.token_ids = ids,
                                                               .positions = positions,
                                                               .token_seq = token_seq,
                                                               .indptr = indptr,
                                                               .indices = indices,
                                                               .logit_tokens = last},
                                                              logits);
            ASSERT_TRUE(status.ok()) << status.to_string();
            ASSERT_TRUE(
                std::all_of(logits.begin(), logits.end(), [](float v) { return std::isfinite(v); }))
                << "step " << step;
            for (std::size_t m = 0; m < members.size(); ++m) {
                const auto row = logits.begin() + static_cast<std::ptrdiff_t>(m * vocab);
                const auto end = row + static_cast<std::ptrdiff_t>(vocab);
                std::vector<std::vector<float>>& rows = out[members[m]];
                rows.emplace_back(row, end);
                Sequence& s = sequences_[members[m]];
                if (s.ids.size() == s.prompt + rows.size() - 1) {  // the first run of this prompt
                    s.ids.push_back(static_cast<int32_t>(std::max_element(row, end) - row));
                }
            }
        }
    }

    // Every prompt alone, then in two kinds of batch: all prompts in one step, and in reverse order
    // with a new one in every step. Returns the two distances from alone.
    void compare(Distance& together, Distance& staggered) {
        std::vector<std::size_t> order(sequences_.size());
        std::iota(order.begin(), order.end(), std::size_t{0});
        Logits alone;
        for (const std::size_t i : order) {
            run({i}, 0, alone);
        }
        const auto against_alone = [&](const std::vector<std::size_t>& members, std::size_t stagger,
                                       Distance& d) {
            Logits batch;
            run(members, stagger, batch);
            for (std::size_t i = 0; i < alone.size() && !HasFatalFailure(); ++i) {
                ASSERT_EQ(batch[i].size(), alone[i].size());
                for (std::size_t s = 0; s < alone[i].size(); ++s) {
                    d.add(alone[i][s], batch[i][s]);
                }
            }
        };
        against_alone(order, 0, together);
        against_alone({order.rbegin(), order.rend()}, 1, staggered);
    }

    void print(const char* kernels, const char* batch, const Distance& d) const {
        const auto rows = static_cast<double>(d.rows);
        std::cout << "[gpu batch] " << std::get<0>(GetParam()) << ", weights "
                  << ulie::dtype_name(model_->weight_dtype()) << ", KV "
                  << ulie::dtype_name(model_->kv_dtype()) << ", " << kernels << ", alone against "
                  << batch << ": " << d.equal << "/" << d.rows << " logit rows have the same bits; "
                  << "largest change of a top-20 log-probability " << d.max_change << ", KL mean "
                  << d.kl_sum / rows << " max " << d.kl_max << " nats; the best token changes in "
                  << d.other_best << " rows, largest top-2 gap there " << d.largest_gap << "\n";
    }

    std::unique_ptr<ulie::ops::Device> device_;
    std::unique_ptr<GpuLlamaModel> model_;
    std::vector<Sequence> sequences_;
    std::size_t steps_ = 0;  // logit rows per prompt and run
};

TEST_P(GpuBatchGolden, BatchInvariantKernelsGiveTheSameBits) {
    load(kExactSteps, {.forced_impls = kGenericGemm,
                       .decode_kernel = false,
                       .decode_graphs = DecodeGraphs::kOff});
    if (IsSkipped() || HasFatalFailure()) {
        return;
    }
    ASSERT_EQ(model_->gemm_name(), "generic");
    Distance together;
    Distance staggered;
    compare(together, staggered);
    print("batch-invariant kernels", "all together", together);
    print("batch-invariant kernels", "one new prompt per step", staggered);
    EXPECT_EQ(together.rows, sequences_.size() * steps_);
    EXPECT_EQ(together.equal, together.rows);
    EXPECT_EQ(staggered.rows, sequences_.size() * steps_);
    EXPECT_EQ(staggered.equal, staggered.rows);
}

TEST_P(GpuBatchGolden, ReportsTheEffectOfTheBatchWithTheFastKernels) {
    load(kReportSteps, {});
    if (IsSkipped() || HasFatalFailure()) {
        return;
    }
    Distance together;
    Distance staggered;
    compare(together, staggered);
    print("fast kernels", "all together", together);
    print("fast kernels", "one new prompt per step", staggered);
    EXPECT_EQ(together.rows, sequences_.size() * steps_);
    EXPECT_EQ(staggered.rows, sequences_.size() * steps_);
}

INSTANTIATE_TEST_SUITE_P(Batches, GpuBatchGolden,
                         ::testing::Combine(::testing::Values("qwen3-0.6b", "tiny-qwen3"),
                                            ::testing::Values(DType::kF32, DType::kBF16),
                                            ::testing::Values(DType::kF32, DType::kI8)),
                         [](const ::testing::TestParamInfo<BatchParam>& param) {
                             std::string name = std::get<0>(param.param);
                             std::replace(name.begin(), name.end(), '-', '_');
                             std::replace(name.begin(), name.end(), '.', '_');
                             return name + "_" +
                                    std::string(ulie::dtype_name(std::get<1>(param.param))) +
                                    "_weights_" +
                                    std::string(ulie::dtype_name(std::get<2>(param.param))) + "_kv";
                         });

}  // namespace
