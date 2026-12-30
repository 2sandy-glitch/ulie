// SPDX-License-Identifier: Apache-2.0
// usable_memory.cpp: the free memory of the machine and the limit of the control group.

#include "backends/cpu/usable_memory.h"

#include <filesystem>
#include <optional>

#include "backends/cpu/cpu_device.h"

namespace ulie::cpu {

std::optional<CgroupMemory> read_cgroup_memory(const std::filesystem::path& /*self*/,
                                               const std::filesystem::path& /*mount*/) {
    return std::nullopt;  // not built yet
}

UsableMemory usable_memory(const HostMemory& machine,
                           const std::optional<CgroupMemory>& /*group*/) {
    return {.total = machine.total, .available = machine.available};
}

UsableMemory read_usable_memory() {
    return usable_memory(read_host_memory(), std::nullopt);
}

}  // namespace ulie::cpu
