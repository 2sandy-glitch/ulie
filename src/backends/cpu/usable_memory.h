// SPDX-License-Identifier: Apache-2.0
// backends/cpu/usable_memory.h: how much memory this process may still take. In a container or a
// systemd service that can be far less than the machine has free.
#pragma once

#include <cstdint>
#include <filesystem>
#include <optional>

#include "backends/cpu/cpu_device.h"

namespace ulie::cpu {

// The memory limit of a Linux control group (cgroup).
struct CgroupMemory {
    uint64_t limit = 0;  // bytes
    uint64_t free = 0;   // bytes the group may still take; its page cache counts as free
};

// Of the control group of this process and the groups above it, whose limits hold too, the one with
// the least free memory. nullopt when none has a limit, and where there are no control groups.
// `self` is /proc/self/cgroup, `mount` is /sys/fs/cgroup. Reads version 2
// (docs.kernel.org/admin-guide/cgroup-v2.html) and version 1 (.../cgroup-v1/memory.html).
std::optional<CgroupMemory> read_cgroup_memory(const std::filesystem::path& self,
                                               const std::filesystem::path& mount);

// The memory this process may use.
struct UsableMemory {
    uint64_t total = 0;      // bytes: the RAM, or the limit of the control group
    uint64_t available = 0;  // bytes; 0: the OS does not tell (macOS)
    bool in_cgroup = false;  // the control group has less left than the machine
};

UsableMemory usable_memory(const HostMemory& machine, const std::optional<CgroupMemory>& group);

// The same for this process, read now.
UsableMemory read_usable_memory();

}  // namespace ulie::cpu
