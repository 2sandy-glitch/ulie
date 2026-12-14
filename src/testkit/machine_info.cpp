// SPDX-License-Identifier: Apache-2.0
// testkit/machine_info.cpp: build, OS, CPU and memory facts for the results file.

#include "testkit/machine_info.h"

#include <cstdint>
#include <fstream>
#include <set>
#include <sstream>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include "backends/cpu/cpu_device.h"
#include "backends/cpu/cpu_features.h"
#include "backends/cpu/cpu_kernels.h"
#include "ops/op_kind.h"
#include "ulie/version.h"

#if !defined(_WIN32) && (defined(__unix__) || defined(__APPLE__))
#include <sys/utsname.h>
#endif

#ifndef ULIE_GIT_COMMIT
#define ULIE_GIT_COMMIT "unknown"
#endif
#ifndef ULIE_BUILD_TYPE
#define ULIE_BUILD_TYPE "unknown"
#endif
#ifndef ULIE_GPU_TARGETS
#define ULIE_GPU_TARGETS ""
#endif

namespace ulie::testkit {

namespace {

using nlohmann::json;

std::vector<std::string> split(std::string_view text, char sep) {
    std::vector<std::string> out;
    std::string cur;
    for (const char c : text) {
        if (c == sep) {
            if (!cur.empty()) {
                out.push_back(cur);
            }
            cur.clear();
        } else {
            cur.push_back(c);
        }
    }
    if (!cur.empty()) {
        out.push_back(cur);
    }
    return out;
}

std::string compiler() {
#if defined(__clang__)
    return "clang " + std::to_string(__clang_major__) + "." + std::to_string(__clang_minor__);
#elif defined(__GNUC__)
    return "gcc " + std::to_string(__GNUC__) + "." + std::to_string(__GNUC_MINOR__);
#elif defined(_MSC_VER)
    return "msvc " + std::to_string(_MSC_VER);
#else
    return "unknown";
#endif
}

// The text after "key=" in an os-release file, without quotes; "" when absent.
std::string os_release_value(const std::string& text, std::string_view key) {
    std::istringstream in(text);
    std::string line;
    while (std::getline(in, line)) {
        if (line.size() > key.size() && line.compare(0, key.size(), key) == 0 &&
            line[key.size()] == '=') {
            std::string v = line.substr(key.size() + 1);
            if (v.size() >= 2 && (v.front() == '"' || v.front() == '\'')) {
                v = v.substr(1, v.size() - 2);
            }
            return v;
        }
    }
    return {};
}

std::string read_file(const char* path) {
    const std::ifstream in(path);
    if (!in) {
        return {};
    }
    std::ostringstream s;
    s << in.rdbuf();
    return s.str();
}

}  // namespace

json build_facts() {
    std::vector<std::string> backends = {"cpu"};
#ifdef ULIE_WITH_CUDA
    backends.emplace_back("cuda");
#endif
#ifdef ULIE_WITH_HIP
    backends.emplace_back("hip");
#endif
    return {{"version", std::string(version())},
            {"git_commit", ULIE_GIT_COMMIT},
            {"build",
             {{"type", ULIE_BUILD_TYPE},
              {"compiler", compiler()},
              {"backends", backends},
              {"gpu_targets", split(ULIE_GPU_TARGETS, ';')}}}};
}

json os_facts() {
    json j = {{"name", "unknown"}, {"version", ""}, {"kernel", ""}, {"wsl2", false}};
#ifdef _WIN32
    j["name"] = "Windows";
#elif defined(__unix__) || defined(__APPLE__)
    struct utsname u{};
    if (uname(&u) == 0) {
        j["name"] = u.sysname;
        j["kernel"] = u.release;
    }
    const std::string release = read_file("/etc/os-release");
    if (const std::string name = os_release_value(release, "NAME"); !name.empty()) {
        j["name"] = name;
    }
    j["version"] = os_release_value(release, "VERSION_ID");
    const std::string proc = read_file("/proc/version");
    j["wsl2"] =
        proc.find("microsoft") != std::string::npos || proc.find("Microsoft") != std::string::npos;
#endif
    return j;
}

json cpu_facts(std::string_view simd_request) {
    const cpu::CpuFeatures features = cpu::detect_cpu_features();
    std::string model = "unknown";
    const unsigned threads = std::thread::hardware_concurrency();
    unsigned cores = threads;
    // Linux: the model name and the distinct (physical id, core id) pairs from /proc/cpuinfo.
    const std::string info = read_file("/proc/cpuinfo");
    if (!info.empty()) {
        std::istringstream in(info);
        std::string line;
        std::string physical = "0";
        std::set<std::pair<std::string, std::string>> core_ids;
        auto value = [](const std::string& l) {
            const auto colon = l.find(':');
            std::string v = colon == std::string::npos ? std::string() : l.substr(colon + 1);
            const auto first = v.find_first_not_of(" \t");
            return first == std::string::npos ? std::string() : v.substr(first);
        };
        while (std::getline(in, line)) {
            if (line.rfind("model name", 0) == 0 && model == "unknown") {
                model = value(line);
            } else if (line.rfind("physical id", 0) == 0) {
                physical = value(line);
            } else if (line.rfind("core id", 0) == 0) {
                core_ids.emplace(physical, value(line));
            }
        }
        if (!core_ids.empty()) {
            cores = static_cast<unsigned>(core_ids.size());
        }
    }
    std::vector<std::string> detected;
    for (const auto& [on, name] :
         {std::pair{features.avx, "avx"}, std::pair{features.avx2, "avx2"},
          std::pair{features.fma, "fma"}, std::pair{features.f16c, "f16c"},
          std::pair{features.avx512f, "avx512f"}, std::pair{features.neon, "neon"}}) {
        if (on) {
            detected.emplace_back(name);
        }
    }
    const cpu::CpuKernels kernels = cpu::select_cpu_kernels(features, simd_request, nullptr);
    return {{"model", model},
            {"arch", std::string(features.arch)},
            {"cores", cores},
            {"threads", threads},
            {"simd_detected", detected},
            {"simd_chosen", std::string(kernels.variant(ops::OpKind::kAdd))}};
}

json memory_facts() {
    const cpu::HostMemory mem = cpu::read_host_memory();
    return {{"ram_total_bytes", mem.total}, {"ram_free_bytes", mem.available}};
}

}  // namespace ulie::testkit
