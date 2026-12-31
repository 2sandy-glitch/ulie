// SPDX-License-Identifier: Apache-2.0
// usable_memory.cpp: the free memory of the machine and the limit of the control group.

#include "backends/cpu/usable_memory.h"

#include <algorithm>
#include <charconv>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <optional>
#include <sstream>
#include <string>
#include <string_view>
#include <system_error>

#include "backends/cpu/cpu_device.h"

namespace ulie::cpu {

namespace {

namespace fs = std::filesystem;

// The files of one group, by version.
struct GroupFiles {
    std::string_view limit;
    std::string_view used;
    std::string_view inactive_cache;  // keys of memory.stat
    std::string_view active_cache;
};

constexpr GroupFiles kVersion2{.limit = "memory.max",
                               .used = "memory.current",
                               .inactive_cache = "inactive_file",
                               .active_cache = "active_file"};
constexpr GroupFiles kVersion1{.limit = "memory.limit_in_bytes",
                               .used = "memory.usage_in_bytes",
                               .inactive_cache = "total_inactive_file",
                               .active_cache = "total_active_file"};

// "" when the file cannot be read.
std::string read_text(const fs::path& path) {
    const std::ifstream in(path);
    std::ostringstream text;
    text << in.rdbuf();
    return text.str();
}

// The number at the start of `text`; nullopt for "max" (no limit) and anything else.
std::optional<uint64_t> number(std::string_view text) {
    uint64_t n = 0;
    const auto [end, ec] = std::from_chars(text.data(), text.data() + text.size(), n);
    return ec == std::errc() ? std::optional(n) : std::nullopt;
}

// The value of the line "key value"; 0 without such a line.
uint64_t stat(const std::string& text, std::string_view key) {
    std::istringstream lines(text);
    for (std::string line; std::getline(lines, line);) {
        if (line.size() > key.size() && line.starts_with(key) && line[key.size()] == ' ') {
            return number(std::string_view(line).substr(key.size() + 1)).value_or(0);
        }
    }
    return 0;
}

std::optional<CgroupMemory> read_group(const fs::path& dir, const GroupFiles& files) {
    const std::optional<uint64_t> limit = number(read_text(dir / files.limit));
    const std::optional<uint64_t> used = number(read_text(dir / files.used));
    if (!limit || !used) {
        return std::nullopt;
    }
    const std::string stats = read_text(dir / "memory.stat");
    const uint64_t cache = stat(stats, files.inactive_cache) + stat(stats, files.active_cache);
    const uint64_t kept = *used - std::min(*used, cache);
    return CgroupMemory{.limit = *limit, .free = *limit - std::min(*limit, kept)};
}

// Whether "cpu,memory" names the memory controller.
bool has_memory(std::string_view controllers) {
    while (!controllers.empty()) {
        const std::size_t comma = controllers.find(',');
        if (controllers.substr(0, comma) == "memory") {
            return true;
        }
        controllers = comma == std::string_view::npos ? "" : controllers.substr(comma + 1);
    }
    return false;
}

}  // namespace

std::optional<CgroupMemory> read_cgroup_memory(const fs::path& self, const fs::path& mount) {
    std::optional<CgroupMemory> least;
    std::istringstream lines(read_text(self));
    // "0::/a/b" for version 2, "5:memory:/a/b" for version 1.
    for (std::string line; std::getline(lines, line);) {
        const std::size_t first = line.find(':');
        const std::size_t second =
            first == std::string::npos ? std::string::npos : line.find(':', first + 1);
        if (second == std::string::npos) {
            continue;
        }
        const std::string controllers = line.substr(first + 1, second - first - 1);
        const bool version1 = has_memory(controllers);
        if (!version1 && !controllers.empty()) {
            continue;
        }
        const fs::path root = version1 ? mount / "memory" : mount;
        fs::path group = fs::path(line.substr(second + 1)).lexically_normal().relative_path();
        for (;; group = group.parent_path()) {
            const std::optional<CgroupMemory> found =
                read_group(root / group, version1 ? kVersion1 : kVersion2);
            if (found && (!least || found->free < least->free)) {
                least = found;
            }
            if (group.empty()) {
                break;
            }
        }
    }
    return least;
}

UsableMemory usable_memory(const HostMemory& machine, const std::optional<CgroupMemory>& group) {
    if (group && (machine.available == 0 || group->free < machine.available)) {
        return {.total = group->limit,
                .available = std::max<uint64_t>(group->free, 1),  // 0 would mean unknown
                .in_cgroup = true};
    }
    return {.total = machine.total, .available = machine.available};
}

UsableMemory read_usable_memory() {
    return usable_memory(read_host_memory(),
                         read_cgroup_memory("/proc/self/cgroup", "/sys/fs/cgroup"));
}

}  // namespace ulie::cpu
