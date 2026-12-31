// SPDX-License-Identifier: Apache-2.0
// bench_command.cpp: `ulie bench` (T29).

#include "bench_command.h"

#include <memory>
#include <ostream>
#include <string>
#include <vector>

#include "backends/cpu/cpu_device.h"
#include "commands.h"
#include "model_start.h"
#include "models/model_files.h"
#include "ops/device.h"
#include "ops/ops_registry.h"
#include "testkit/bench.h"
#include "testkit/golden_check.h"
#include "testkit/golden_model.h"
#include "testkit/results.h"
#include "ulie/log.h"
#include "ulie/status.h"

#if defined(ULIE_WITH_CUDA) || defined(ULIE_WITH_HIP)
#include "gpu_device.h"
#endif

namespace ulie::app {

namespace {

// The `device` setting: "auto" takes the first GPU when there is one, else the CPU.
ops::Device* pick(const ops::DeviceRegistry& registry, const std::string& wanted) {
    ops::Device* cpu = nullptr;
    for (const std::unique_ptr<ops::Device>& d : registry.devices()) {
        if (d->id() == wanted) {
            return d.get();
        }
        if (d->kind() == ops::DeviceKind::kCpu) {
            cpu = d.get();
        }
    }
    if (wanted == "auto" || wanted.empty()) {
        for (const std::unique_ptr<ops::Device>& d : registry.devices()) {
            if (d->kind() != ops::DeviceKind::kCpu) {
                return d.get();
            }
        }
        return cpu;
    }
    return nullptr;
}

}  // namespace

int run_bench(const Config& config, const BenchArgs& args, std::ostream& out, std::ostream& err) {
    if (args.golden.empty()) {
        err << "ulie bench: error: --golden DIR is required (the correctness gate)\n";
        return kExitUsage;
    }
    if (args.repetitions < 1 || args.decode_tokens < 2) {
        err << "ulie bench: error: --repetitions must be >= 1 and --decode-tokens >= 2\n";
        return kExitUsage;
    }
    const Result<std::vector<ops::ForcedImpl>> forced = ops::parse_force_impl(config.force_impl);
    if (!forced.ok()) {
        err << "ulie bench: error: " << forced.status().message() << '\n';
        return kExitUsage;
    }
    const Result<testkit::GoldenSet> golden = testkit::load_golden(args.golden);
    if (!golden.ok()) {
        err << "ulie bench: error: " << golden.status().to_string() << '\n';
        return kExitModelLoad;
    }
    const Result<models::ModelFiles> files = testkit::golden_model_files(*golden, args.model);
    if (!files.ok()) {
        err << "ulie bench: error: " << files.status().to_string() << '\n';
        return kExitModelLoad;
    }
    std::string wanted = config.device;
    if (files->format == models::WeightFormat::kGguf) {
        if (const Status s = check_gguf_device(wanted, gpu_probe(), global_logger()); !s.ok()) {
            err << "ulie bench: error: " << s.message() << '\n';
            return kExitUnsupported;
        }
        wanted = "cpu";
    }
    std::vector<ops::DeviceProbe> probes = {cpu::device_probe()};
#if defined(ULIE_WITH_CUDA) || defined(ULIE_WITH_HIP)
    probes.push_back(gpu::device_probe());
#endif
    const ops::DeviceRegistry registry = ops::DeviceRegistry::create(probes, &global_logger());
    ops::Device* device = pick(registry, wanted);
    if (device == nullptr) {
        err << "ulie bench: error: device " << config.device << " is not present in this build\n";
        return kExitUnsupported;
    }

    testkit::BenchOptions options;
    options.golden = *golden;
    options.files = *files;
    options.repetitions = args.repetitions;
    options.decode_tokens = args.decode_tokens;
    options.simd_request = config.cpu_simd;
    options.forced_impls = *forced;
    options.gpu_weight_dtype = config.gpu_weight_dtype;
    options.decode_graphs = config.decode_graphs;
    options.gpu_kv_dtype = config.gpu_kv_dtype;
    options.logger = &global_logger();
    const testkit::BenchOutcome outcome = testkit::run_bench(*device, options);
    if (outcome.section.is_null()) {
        err << "ulie bench: error: " << outcome.error << '\n';
        return outcome.out_of_memory   ? kExitOutOfMemory
               : outcome.model_missing ? kExitModelLoad
                                       : kExitRuntimeError;
    }

    if (args.json) {
        out << outcome.section.dump(2) << '\n';
    } else {
        const nlohmann::json& limits = outcome.section["device_limits"];
        out << "device " << device->id() << ": " << limits["measured_bandwidth_gbps"].get<double>()
            << " GB/s, " << limits["measured_tflops"].get<double>() << " TFLOP/s ("
            << limits["method"].get<std::string>() << ")\n";
        for (const nlohmann::json& s : outcome.section["scenarios"]) {
            out << (s["correctness_gate"] == "pass" ? "PASS " : "FAIL ")
                << s["id"].get<std::string>();
            for (const auto& [name, m] : s["metrics"].items()) {
                out << "  " << name << " " << m["median"].get<double>() << " "
                    << m["unit"].get<std::string>();
            }
            if (s["roofline_pct"].is_number()) {
                out << "  roofline " << s["roofline_pct"].get<double>() << "%";
            }
            if (s.contains("note")) {
                out << "  (" << s["note"].get<std::string>() << ")";
            }
            out << '\n';
        }
    }
    if (!args.output.empty()) {
        auto results = testkit::open_results(args.output, args.label, config.cpu_simd);
        if (!results.ok()) {
            err << "ulie bench: error: " << results.status().message() << '\n';
            return kExitUsage;
        }
        (*results)["bench"] = outcome.section;
        if (const Status s = testkit::write_results(args.output, *results); !s.ok()) {
            err << "ulie bench: error: " << s.message() << '\n';
            return kExitRuntimeError;
        }
    }
    return outcome.failed_gates > 0 ? kExitCheckFailed : kExitOk;
}

}  // namespace ulie::app
