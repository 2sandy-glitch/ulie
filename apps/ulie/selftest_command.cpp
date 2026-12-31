// SPDX-License-Identifier: Apache-2.0
// selftest_command.cpp: `ulie selftest`: probe the devices, run the testkit checks, report.

#include "selftest_command.h"

#include <filesystem>
#include <memory>
#include <ostream>
#include <string>
#include <vector>

#include <nlohmann/json.hpp>

#include "backends/cpu/cpu_device.h"
#include "commands.h"
#include "ops/device.h"
#include "ops/device_registry.h"
#include "ops/ops_registry.h"
#include "testkit/results.h"
#include "testkit/selftest.h"
#include "ulie/log.h"

#if defined(ULIE_WITH_CUDA) || defined(ULIE_WITH_HIP)
#include "gpu_device.h"
#endif

namespace ulie::app {

int run_selftest(const Config& config, const SelftestArgs& args, std::ostream& out,
                 std::ostream& err) {
    if (args.suite != "quick" && args.suite != "full") {
        err << "ulie selftest: error: --suite must be quick or full, not \"" << args.suite
            << "\"\n";
        return kExitUsage;
    }
    if (!args.model.empty() && args.goldens.size() != 1) {
        err << "ulie selftest: error: --model is the model of one --golden, and there are "
            << args.goldens.size() << '\n';
        return kExitUsage;
    }
    const Result<std::vector<ops::ForcedImpl>> forced = ops::parse_force_impl(config.force_impl);
    if (!forced.ok()) {
        err << "ulie selftest: error: " << forced.status().message() << '\n';
        return kExitUsage;
    }
    std::vector<ops::DeviceProbe> probes = {cpu::device_probe()};
#if defined(ULIE_WITH_CUDA) || defined(ULIE_WITH_HIP)
    probes.push_back(gpu::device_probe());
#endif
    const ops::DeviceRegistry registry = ops::DeviceRegistry::create(probes, &global_logger());
    if (registry.devices().empty()) {
        err << "ulie selftest: error: no usable device\n";
        return kExitUnsupported;
    }
    testkit::SelftestOptions options;
    options.suite = args.suite;
    for (const std::string& g : args.goldens) {
        options.goldens.emplace_back(g);
    }
    options.model = args.model;
    options.simd_request = config.cpu_simd;
    options.forced_impls = *forced;
    const testkit::SelftestOutcome outcome = testkit::run_selftest(registry.devices(), options);

    if (args.json) {
        out << outcome.section.dump(2) << '\n';
    } else {
        for (const testkit::Check& c : outcome.checks) {
            out << (c.status == "pass"   ? "PASS "
                    : c.status == "fail" ? "FAIL "
                                         : "SKIP ")
                << c.device << "  " << c.name << "  " << c.detail << '\n';
        }
        out << "selftest " << args.suite << ": " << outcome.passed << " passed, " << outcome.failed
            << " failed, " << outcome.skipped << " skipped\n";
    }
    if (!args.output.empty()) {
        auto results = testkit::open_results(args.output, args.label, config.cpu_simd);
        if (!results.ok()) {
            err << "ulie selftest: error: " << results.status().message() << '\n';
            return kExitUsage;
        }
        (*results)["selftest"] = outcome.section;
        if (const Status s = testkit::write_results(args.output, *results); !s.ok()) {
            err << "ulie selftest: error: " << s.message() << '\n';
            return kExitRuntimeError;
        }
    }
    if (outcome.model_missing) {
        return kExitModelLoad;
    }
    if (outcome.out_of_memory) {
        return kExitOutOfMemory;
    }
    return outcome.failed > 0 ? kExitCheckFailed : kExitOk;
}

}  // namespace ulie::app
