// SPDX-License-Identifier: Apache-2.0
// doctor_command.cpp: `ulie doctor`: device discovery through the device registry, caps, the
// dtype check and the ops registry's choice per op per device, as text or JSON.

#include "doctor_command.h"

#include <cstddef>
#include <cstdint>
#include <iomanip>
#include <memory>
#include <ostream>
#include <span>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

#include <nlohmann/json.hpp>

#include "backends/cpu/cpu_device.h"
#include "backends/cpu/cpu_features.h"
#include "backends/cpu/cpu_kernels.h"
#include "commands.h"
#include "ops/device.h"
#include "ops/device_registry.h"
#include "ops/op_kind.h"
#include "ops/ops_registry.h"
#include "ops/simd_level.h"
#include "testkit/results.h"
#include "ulie/config.h"
#include "ulie/dtype.h"
#include "ulie/log.h"
#include "ulie/status.h"
#include "ulie/version.h"

#if defined(ULIE_WITH_CUDA) || defined(ULIE_WITH_HIP)
#include "gpu_device.h"
#include "gpu_ops.h"
#endif

#if !defined(_WIN32) && (defined(__unix__) || defined(__APPLE__))
#include <sys/utsname.h>
#endif

namespace ulie::app {

namespace {

using nlohmann::json;

json os_info() {
#ifdef _WIN32
    return {{"name", "Windows"}, {"release", ""}, {"machine", ""}};
#elif defined(__unix__) || defined(__APPLE__)
    struct utsname u{};
    if (uname(&u) == 0) {
        return {{"name", u.sysname}, {"release", u.release}, {"machine", u.machine}};
    }
    return {{"name", "unknown"}, {"release", ""}, {"machine", ""}};
#else
    return {{"name", "unknown"}, {"release", ""}, {"machine", ""}};
#endif
}

std::vector<std::string> built_backends() {
    std::vector<std::string> out = {"cpu"};
#ifdef ULIE_WITH_CUDA
    out.emplace_back("cuda");
#endif
#ifdef ULIE_WITH_HIP
    out.emplace_back("hip");
#endif
    return out;
}

json caps_json(const ops::DeviceCaps& c) {
    json j = {{"kind", ops::device_kind_name(c.kind)},
              {"vendor", c.vendor},
              {"name", c.name},
              {"arch", c.arch},
              {"family", c.family},
              {"warp_size", c.warp_size},
              {"compute_units", c.compute_units},
              {"mem_total_bytes", c.mem_total},
              {"mem_free_bytes", c.mem_free},
              {"fp16", c.fp16},
              {"bf16", c.bf16},
              {"int8_dot", c.int8_dot},
              {"fp8", c.fp8},
              {"tensor_cores", c.tensor_cores},
              {"ulie_target", c.ulie_target},
              {"code_for_device", c.code_for_device},
              {"note", c.note}};
    if (c.kind == ops::DeviceKind::kCpu) {
        j["simd_levels"] = c.simd.to_string();
        j["cpu_features"] = c.cpu_features;
    } else {
        j["compute_capability"] = std::to_string(c.cc_major) + "." + std::to_string(c.cc_minor);
        j["smem_per_block_bytes"] = c.smem_per_block;
        j["warp_matches_build"] = c.warp_matches;
        j["driver_version"] = c.driver_version;
        j["runtime_version"] = c.runtime_version;
        j["pci_bus_id"] = c.pci_bus_id;
    }
    return j;
}

// One device: dtype, kernels per op, verdict.
// The ops a device must run: all of them on the CPU, the GPU forward's own list on a GPU.
std::span<const ops::OpKind> device_ops(const ops::DeviceCaps& caps) {
    if (caps.kind == ops::DeviceKind::kCpu) {
        return ops::kAllOpKinds;
    }
#if defined(ULIE_WITH_CUDA) || defined(ULIE_WITH_HIP)
    return gpu::kForwardOps;
#else
    return ops::kAllOpKinds;  // no GPU backend in this build
#endif
}

json device_json(const ops::Device& device, const ops::OpsRegistry& registry, const Config& config,
                 const ops::SelectOptions& options) {
    const ops::DeviceCaps& caps = device.caps();
    json j = {{"id", device.id()}, {"caps", caps_json(caps)}};
    std::string verdict = "usable";
    std::string reason;
    if (!caps.warp_matches || !caps.code_for_device) {
        verdict = "unusable";
        reason = caps.note;
    } else if (const Status sticky = device.last_error(); !sticky.ok()) {
        verdict = "unusable";
        reason = std::string(sticky.message());
    }
    const Result<DType> dtype =
        ops::resolve_dtype(registry, caps, device.id(), config.dtype, device_ops(caps), nullptr);
    json kernels = json::array();
    if (!dtype.ok()) {
        j["dtype"] = nullptr;
        if (verdict == "usable") {
            verdict = "unusable";
            reason = std::string(dtype.status().message());
        }
    } else {
        j["dtype"] = dtype_name(*dtype);
        ops::SelectOptions per_device = options;
        if (caps.kind != ops::DeviceKind::kCpu) {
            per_device.forced_simd.reset();
        }
        bool fell_back = false;
        for (const ops::OpKind op : device_ops(caps)) {
            const Result<ops::Selection> s = registry.select(op, *dtype, device, per_device);
            json k = {{"op", ops::op_kind_name(op)}};
            if (!s.ok()) {
                k["impl"] = nullptr;
                k["error"] = std::string(s.status().message());
                verdict = "unusable";
                reason = std::string(s.status().message());
            } else {
                json skipped = json::array();
                for (const ops::SkippedImpl& sk : s->skipped) {
                    skipped.push_back({{"impl", sk.impl}, {"reason", sk.reason}});
                }
                k["impl"] = s->impl;
                k["wanted"] = s->wanted;
                k["fell_back"] = s->fell_back;
                k["reason"] = s->reason;
                k["skipped"] = skipped;
                fell_back = fell_back || s->fell_back;
            }
            kernels.push_back(k);
        }
        if (verdict == "usable" && (fell_back || !caps.note.empty())) {
            verdict = "usable-with-fallbacks";
            reason = caps.note.empty() ? "a forced implementation could not run; see kernels"
                                       : caps.note;
        }
    }
    j["kernels"] = kernels;
    j["verdict"] = verdict;
    j["verdict_reason"] = reason;
    return j;
}

// One device of doctor's report in the results-file shape (test-kit.md section 4, devices[]).
json results_device(const json& d) {
    const json& c = d["caps"];
    const bool cpu = c.value("kind", "") == "cpu";
    json kernels = json::array();
    for (const json& k : d["kernels"]) {
        json fallbacks = json::array();
        if (k.contains("skipped")) {
            for (const json& s : k["skipped"]) {
                fallbacks.push_back(
                    {{"wanted", s.value("impl", "")}, {"reason", s.value("reason", "")}});
            }
        }
        if (k.value("fell_back", false)) {
            fallbacks.push_back(
                {{"wanted", k.value("wanted", "")}, {"reason", k.value("reason", "")}});
        }
        kernels.push_back({{"op", k.value("op", "")},
                           {"chosen", k["impl"].is_string() ? k["impl"].get<std::string>() : ""},
                           {"fallbacks", fallbacks}});
    }
    return {{"id", d["id"]},
            {"vendor", c.value("vendor", "")},
            {"name", c.value("name", "")},
            {"arch", c.value("arch", "")},
            {"memory_total_bytes", c.value("mem_total_bytes", uint64_t{0})},
            {"memory_free_bytes", c.value("mem_free_bytes", uint64_t{0})},
            {"warp_size", c.value("warp_size", 0)},
            {"compute_units", c.value("compute_units", 0)},
            {"shared_mem_per_block_bytes",
             cpu ? uint64_t{0} : c.value("smem_per_block_bytes", uint64_t{0})},
            {"features",
             {{"fp16", c.value("fp16", false)},
              {"bf16", c.value("bf16", false)},
              {"fp8", c.value("fp8", false)},
              {"int8", c.value("int8_dot", false)},
              {"tensor_cores", c.value("tensor_cores", false)}}},
            {"driver_version", cpu ? "" : c.value("driver_version", "")},
            {"runtime_version", cpu ? "" : c.value("runtime_version", "")},
            {"verdict", d["verdict"]},
            {"verdict_reason", d["verdict_reason"]},
            {"kernels", kernels}};
}

std::string gib(uint64_t bytes) {
    std::ostringstream s;
    s << std::fixed << std::setprecision(1) << static_cast<double>(bytes) / (1024.0 * 1024 * 1024)
      << " GiB";
    return s.str();
}

std::string yes_no(const json& v) {
    return v.get<bool>() ? "yes" : "no";
}

void print_text(const json& r, std::ostream& out) {
    std::string backends;
    for (const json& b : r["ulie"]["backends_built"]) {
        backends += backends.empty() ? "" : ", ";
        backends += b.get<std::string>();
    }
    out << "ULIE " << r["ulie"]["version"].get<std::string>() << " (backends built: " << backends
        << ")\n";
    out << "OS       " << r["os"]["name"].get<std::string>() << ' '
        << r["os"]["release"].get<std::string>() << ' ' << r["os"]["machine"].get<std::string>()
        << '\n';
    out << "RAM      " << gib(r["memory"]["total_bytes"].get<uint64_t>()) << " total, "
        << gib(r["memory"]["available_bytes"].get<uint64_t>()) << " available\n\n";

    out << "Backends\n";
    for (const json& b : r["backends"]) {
        out << "  " << std::left << std::setw(6) << b["backend"].get<std::string>()
            << (b["available"].get<bool>() ? "" : "unavailable, ") << b["devices"].get<size_t>()
            << " device(s)";
        if (!b["note"].get<std::string>().empty()) {
            out << ": " << b["note"].get<std::string>();
        }
        out << '\n';
    }

    for (const json& d : r["devices"]) {
        const json& c = d["caps"];
        out << "\nDevice " << d["id"].get<std::string>() << ": " << d["verdict"].get<std::string>();
        if (!d["verdict_reason"].get<std::string>().empty()) {
            out << " (" << d["verdict_reason"].get<std::string>() << ")";
        }
        out << "\n  name           " << c["name"].get<std::string>() << "\n  arch           "
            << c["arch"].get<std::string>();
        if (!c["family"].get<std::string>().empty()) {
            out << " (" << c["family"].get<std::string>() << ")";
        }
        out << "\n  compute units  " << c["compute_units"].get<uint32_t>() << "\n  warp size      "
            << c["warp_size"].get<uint32_t>() << "\n  memory         "
            << gib(c["mem_total_bytes"].get<uint64_t>()) << " total, "
            << gib(c["mem_free_bytes"].get<uint64_t>()) << " free\n";
        if (c["kind"] == "cpu") {
            out << "  simd levels    " << c["simd_levels"].get<std::string>()
                << "\n  cpu features   " << c["cpu_features"].get<std::string>() << '\n';
        } else {
            out << "  compute cap.   " << c["compute_capability"].get<std::string>()
                << "\n  smem / block   " << c["smem_per_block_bytes"].get<uint64_t>() / 1024
                << " KiB\n  driver         " << c["driver_version"].get<std::string>()
                << "\n  runtime        " << c["runtime_version"].get<std::string>()
                << "\n  pci bus        " << c["pci_bus_id"].get<std::string>() << '\n';
        }
        out << "  fp16 " << yes_no(c["fp16"]) << ", bf16 " << yes_no(c["bf16"]) << ", int8 dot "
            << yes_no(c["int8_dot"]) << ", fp8 " << yes_no(c["fp8"]) << ", tensor cores "
            << yes_no(c["tensor_cores"]) << '\n';
        out << "  dtype          "
            << (d["dtype"].is_null() ? std::string("none") : d["dtype"].get<std::string>()) << '\n';
        if (d["kernels"].empty()) {
            continue;
        }
        out << "  kernels\n";
        for (const json& k : d["kernels"]) {
            out << "    " << std::left << std::setw(10) << k["op"].get<std::string>();
            if (k["impl"].is_null()) {
                out << "none: " << k["error"].get<std::string>() << '\n';
                continue;
            }
            std::string detail;
            if (k["fell_back"].get<bool>() || k["wanted"] != "auto") {
                detail = k["reason"].get<std::string>();
            }
            for (const json& s : k["skipped"]) {
                detail += detail.empty() ? "skipped " : "; skipped ";
                detail +=
                    s["impl"].get<std::string>() + " (" + s["reason"].get<std::string>() + ")";
            }
            if (detail.empty()) {
                out << k["impl"].get<std::string>() << '\n';
            } else {
                out << std::setw(9) << k["impl"].get<std::string>() << detail << '\n';
            }
        }
    }
}

}  // namespace

int run_doctor(const Config& config, const DoctorArgs& args, std::ostream& out, std::ostream& err) {
    const Result<std::vector<ops::ForcedImpl>> forced = ops::parse_force_impl(config.force_impl);
    if (!forced.ok()) {
        err << "ulie doctor: error: " << forced.status().message() << '\n';
        return kExitUsage;
    }
    ops::SelectOptions options;
    options.forced_impls = *forced;
    if (const auto simd = ops::parse_simd_request(config.cpu_simd); simd.ok()) {
        options.forced_simd = *simd;
    }

    std::vector<ops::DeviceProbe> probes = {cpu::device_probe()};
#if defined(ULIE_WITH_CUDA) || defined(ULIE_WITH_HIP)
    probes.push_back(gpu::device_probe());
#endif
    const ops::DeviceRegistry devices = ops::DeviceRegistry::create(probes, &global_logger());
    ops::OpsRegistry registry;
    cpu::register_cpu_ops(registry);
#if defined(ULIE_WITH_CUDA) || defined(ULIE_WITH_HIP)
    gpu::register_gpu_ops(registry);
#endif

    const cpu::HostMemory mem = cpu::read_host_memory();
    json report = {
        {"schema_version", 1},
        {"ulie", {{"version", std::string(version())}, {"backends_built", built_backends()}}},
        {"os", os_info()},
        {"memory", {{"total_bytes", mem.total}, {"available_bytes", mem.available}}},
        {"settings",
         {{"dtype", config.dtype ? std::string(dtype_name(*config.dtype)) : "auto"},
          {"cpu_simd", config.cpu_simd},
          {"force_impl", config.force_impl}}}};
    json backends = json::array();
    for (const ops::BackendReport& b : devices.backends()) {
        backends.push_back({{"backend", b.backend},
                            {"available", b.available},
                            {"devices", b.devices},
                            {"note", b.note}});
    }
    report["backends"] = backends;
    json list = json::array();
    bool any_usable = false;
    for (const std::unique_ptr<ops::Device>& d : devices.devices()) {
        json dj = device_json(*d, registry, config, options);
        any_usable = any_usable || dj["verdict"] != "unusable";
        list.push_back(std::move(dj));
    }
    report["devices"] = list;

    if (args.json) {
        out << report.dump(2) << '\n';
    } else {
        print_text(report, out);
    }
    if (!args.output.empty()) {
        auto results = testkit::open_results(args.output, args.label, config.cpu_simd);
        if (!results.ok()) {
            err << "ulie doctor: error: " << results.status().message() << '\n';
            return kExitUsage;
        }
        json devices_out = json::array();
        for (const json& d : report["devices"]) {
            devices_out.push_back(results_device(d));
        }
        (*results)["devices"] = devices_out;
        if (const Status s = testkit::write_results(args.output, *results); !s.ok()) {
            err << "ulie doctor: error: " << s.message() << '\n';
            return kExitRuntimeError;
        }
    }
    return any_usable ? kExitOk : kExitUnsupported;
}

}  // namespace ulie::app
