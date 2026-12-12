// SPDX-License-Identifier: Apache-2.0
// testkit/machine_info.h: the machine and build facts every results file starts with (the
// "ulie", "os", "cpu" and "memory" sections of docs/developer-guide/test-kit.md section 4).
// Hardware and software facts only: no user name, host name or address.
#pragma once

#include <string_view>

#include <nlohmann/json.hpp>

namespace ulie::testkit {

// {"version", "git_commit", "build": {"type", "compiler", "backends", "gpu_targets"}}. The commit
// and targets are fixed at configure time; "unknown" when the source had no git checkout.
nlohmann::json build_facts();

// {"name", "version", "kernel", "wsl2"}: the OS name and release (/etc/os-release on Linux), the
// kernel release, and whether this is Windows Subsystem for Linux 2.
nlohmann::json os_facts();

// {"model", "cores", "threads", "simd_detected", "simd_chosen"}. simd_chosen is the level the CPU
// kernels run at with `simd_request` (the cpu-simd setting; "" or "auto" for the best).
nlohmann::json cpu_facts(std::string_view simd_request);

// {"ram_total_bytes", "ram_free_bytes"}.
nlohmann::json memory_facts();

}  // namespace ulie::testkit
