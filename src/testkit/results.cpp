// SPDX-License-Identifier: Apache-2.0
// testkit/results.cpp: open, update and write the results file.

#include "testkit/results.h"

#include <chrono>
#include <cstdint>
#include <cstdio>
#include <ctime>
#include <fstream>
#include <random>
#include <sstream>
#include <string>
#include <system_error>

#include "testkit/machine_info.h"

namespace ulie::testkit {

using nlohmann::json;

std::string new_run_id() {
    std::random_device rd;
    std::mt19937_64 gen((static_cast<uint64_t>(rd()) << 32U) ^ rd());
    const uint64_t hi = (gen() & 0xFFFFFFFFFFFF0FFFULL) | 0x0000000000004000ULL;  // version 4
    const uint64_t lo = (gen() & 0x3FFFFFFFFFFFFFFFULL) | 0x8000000000000000ULL;  // variant 10
    char buf[37];
    std::snprintf(buf, sizeof(buf), "%08x-%04x-%04x-%04x-%012llx", static_cast<unsigned>(hi >> 32U),
                  static_cast<unsigned>((hi >> 16U) & 0xFFFFU), static_cast<unsigned>(hi & 0xFFFFU),
                  static_cast<unsigned>(lo >> 48U),
                  static_cast<unsigned long long>(lo & 0xFFFFFFFFFFFFULL));
    return buf;
}

std::string utc_now() {
    const std::time_t now = std::chrono::system_clock::to_time_t(std::chrono::system_clock::now());
    std::tm tm{};
#ifdef _WIN32
    gmtime_s(&tm, &now);
#else
    gmtime_r(&now, &tm);
#endif
    char buf[32];
    std::strftime(buf, sizeof(buf), "%Y-%m-%dT%H:%M:%SZ", &tm);
    return buf;
}

Result<json> open_results(const std::filesystem::path& path, std::string_view label,
                          std::string_view simd_request) {
    json r;
    std::error_code ec;
    if (std::filesystem::exists(path, ec)) {
        std::ifstream in(path, std::ios::binary);
        std::stringstream text;
        text << in.rdbuf();
        r = json::parse(text.str(), nullptr, /*allow_exceptions=*/false);
        if (!r.is_object() || r.value("schema_version", 0) != kSchemaVersion) {
            return Status::invalid_argument(path.string() +
                                            " is not a schema version 1 results file; give "
                                            "another --output or remove it");
        }
    } else {
        r = {{"schema_version", kSchemaVersion},
             {"run_id", new_run_id()},
             {"created_at", utc_now()},
             {"machine_label", ""},
             {"devices", json::array()},
             {"selftest", nullptr},
             {"bench", nullptr}};
    }
    if (!label.empty()) {
        r["machine_label"] = std::string(label);
    }
    r["ulie"] = build_facts();
    r["os"] = os_facts();
    r["cpu"] = cpu_facts(simd_request);
    r["memory"] = memory_facts();
    return r;
}

Status write_results(const std::filesystem::path& path, const json& results) {
    std::filesystem::path tmp = path;
    tmp += ".tmp";
    {
        std::ofstream out(tmp, std::ios::binary | std::ios::trunc);
        if (!out) {
            return Status::io_error("cannot write " + tmp.string());
        }
        out << results.dump(2) << '\n';
        if (!out.flush()) {
            return Status::io_error("cannot write " + tmp.string());
        }
    }
    std::error_code ec;
    std::filesystem::rename(tmp, path, ec);
    if (ec) {
        std::filesystem::remove(tmp, ec);
        return Status::io_error("cannot replace " + path.string() + ": " + ec.message());
    }
    return {};
}

}  // namespace ulie::testkit
