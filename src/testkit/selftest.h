// SPDX-License-Identifier: Apache-2.0
// testkit/selftest.h: `ulie selftest` without the command line: kernel checks on every device
// and the golden subset (docs/developer-guide/test-kit.md section 2).
#pragma once

#include <filesystem>
#include <memory>
#include <span>
#include <string>
#include <vector>

#include <nlohmann/json.hpp>

#include "ops/device.h"
#include "ops/ops_registry.h"
#include "testkit/checks.h"
#include "ulie/log.h"

namespace ulie::testkit {

struct SelftestOptions {
    std::string suite = "quick";                   // "quick": small grids, 2 prompts; "full": all
    std::vector<std::filesystem::path> goldens{};  // golden folders (manifest.json each)
    // The model of the golden, when there is one golden: a folder or a GGUF file. Empty: the pinned
    // revision in the Hugging Face cache.
    std::filesystem::path model{};
    std::string simd_request{};                       // cpu-simd setting
    std::span<const ops::ForcedImpl> forced_impls{};  // force-impl setting (CPU kernels)
    Logger* logger = nullptr;
};

struct SelftestOutcome {
    std::vector<Check> checks;
    int passed = 0;
    int failed = 0;
    int skipped = 0;
    bool model_missing = false;  // a requested golden's manifest or weights could not be loaded
    nlohmann::json section;      // the results file's "selftest" object
};

// Runs every check on every device in `devices` (the CPU device and any GPUs) and summarises.
// A golden whose weights are not in the Hugging Face cache adds a failed check and sets
// model_missing (the command exits 4).
SelftestOutcome run_selftest(std::span<const std::unique_ptr<ops::Device>> devices,
                             const SelftestOptions& options);

}  // namespace ulie::testkit
