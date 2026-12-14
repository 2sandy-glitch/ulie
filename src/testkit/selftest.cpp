// SPDX-License-Identifier: Apache-2.0
// testkit/selftest.cpp: run the selftest checks and build the results section.

#include "testkit/selftest.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <utility>

#include "backends/cpu/attention/paged_kv.h"
#include "backends/cpu/cpu_features.h"
#include "backends/cpu/cpu_kernels.h"
#include "models/cpu/llama_cpu_model.h"
#include "testkit/cpu_checks.h"
#include "testkit/golden_check.h"

#if defined(ULIE_WITH_CUDA) || defined(ULIE_WITH_HIP)
#include "testkit/gpu_checks.h"
#endif

namespace ulie::testkit {

namespace {

Check failed(const std::string& name, const std::string& device, const std::string& why) {
    return {
        .name = name, .device = device, .status = "fail", .detail = why, .max_error = std::nullopt};
}

}  // namespace

SelftestOutcome run_selftest(std::span<const std::unique_ptr<ops::Device>> devices,
                             const SelftestOptions& options) {
    SelftestOutcome out;
    const bool full = options.suite == "full";
    const std::size_t max_prompts = full ? SIZE_MAX : 2;
    const cpu::CpuKernels kernels = cpu::select_cpu_kernels(
        cpu::detect_cpu_features(), cpu::CpuKernelOptions{.simd_request = options.simd_request,
                                                          .forced_impls = options.forced_impls,
                                                          .logger = nullptr});

    for (const std::unique_ptr<ops::Device>& d : devices) {
        if (d->kind() == ops::DeviceKind::kCpu) {
            auto c = cpu_kernel_checks(kernels, full);
            out.checks.insert(out.checks.end(), c.begin(), c.end());
        } else {
#if defined(ULIE_WITH_CUDA) || defined(ULIE_WITH_HIP)
            auto c = gpu_kernel_checks(*d, full);
            out.checks.insert(out.checks.end(), c.begin(), c.end());
#endif
        }
    }

    std::vector<std::string> models;
    for (const std::filesystem::path& dir : options.goldens) {
        auto set = load_golden(dir);
        if (!set.ok()) {
            out.checks.push_back(
                failed("golden." + dir.filename().string(), "cpu", set.status().to_string()));
            out.model_missing = true;
            continue;
        }
        const std::filesystem::path weights = hf_snapshot(*set);
        models.push_back(set->repo + "@" + set->revision);
        if (!std::filesystem::exists(weights / "config.json")) {
            out.checks.push_back(failed("golden." + set->model, "cpu",
                                        "weights not found at " + weights.string() +
                                            "; download them with `hf download " + set->repo +
                                            " --revision " + set->revision + "`"));
            out.model_missing = true;
            continue;
        }
        auto host = models::cpu::LlamaCpuModel::load(weights, options.logger, kernels);
        if (!host.ok()) {
            out.checks.push_back(failed("golden." + set->model, "cpu", host.status().to_string()));
            out.model_missing = true;
            continue;
        }
        const auto vocab = static_cast<std::size_t>(host->config().vocab_size);
        for (const std::unique_ptr<ops::Device>& d : devices) {
            if (d->kind() == ops::DeviceKind::kCpu) {
                constexpr std::size_t kBlock = 16;
                std::size_t longest = 0;
                for (const GoldenPrompt& p : set->prompts) {
                    longest = std::max(longest, p.input.size() + p.want.size());
                }
                const std::size_t blocks = (longest + kBlock - 1) / kBlock;
                std::unique_ptr<cpu::CpuPagedKvCache> cache;
                run_golden(
                    *set, max_prompts, vocab, kBlock,
                    [&]() -> Status {
                        ULIE_ASSIGN_OR_RETURN(cpu::CpuPagedKvCache c,
                                              host->new_paged_cache(blocks, kBlock));
                        cache = std::make_unique<cpu::CpuPagedKvCache>(std::move(c));
                        return {};
                    },
                    [&](const models::cpu::PagedBatch& batch, std::span<float> logits) {
                        return host->forward_paged(batch, *cache, logits);
                    },
                    d->id(), /*allow_near_ties=*/false, out.checks);
            } else {
#if defined(ULIE_WITH_CUDA) || defined(ULIE_WITH_HIP)
                gpu_golden_checks(*set, *host, *d, max_prompts, out.checks);
#endif
            }
        }
    }

    nlohmann::json checks = nlohmann::json::array();
    for (const Check& c : out.checks) {
        out.passed += c.status == "pass" ? 1 : 0;
        out.failed += c.status == "fail" ? 1 : 0;
        out.skipped += c.status == "skipped" ? 1 : 0;
        checks.push_back(c.to_json());
    }
    std::string model_text;
    for (const std::string& m : models) {
        model_text += (model_text.empty() ? "" : ", ") + m;
    }
    out.section = {
        {"suite", options.suite},
        {"model", model_text.empty() ? nlohmann::json(nullptr) : nlohmann::json(model_text)},
        {"passed", out.passed},
        {"failed", out.failed},
        {"skipped", out.skipped},
        {"checks", checks},
        {"mutants", nullptr}};
    return out;
}

}  // namespace ulie::testkit
