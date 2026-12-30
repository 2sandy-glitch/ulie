// SPDX-License-Identifier: Apache-2.0
// host_memory_fit.cpp: the memory check of the CPU path before loading.

#include "models/cpu/host_memory_fit.h"

#include <cstdint>

#include "backends/cpu/usable_memory.h"
#include "ulie/log.h"
#include "ulie/model_config.h"
#include "ulie/status.h"

namespace ulie::models::cpu {

uint64_t f32_kv_bytes(const ModelConfig& /*config*/, uint64_t /*tokens*/) {
    return 0;  // not built yet
}

Status check_host_memory(const HostMemoryPlan& /*plan*/, const ulie::cpu::UsableMemory& /*memory*/,
                         const KvSetting& /*setting*/, Logger& /*log*/) {
    return {};  // not built yet
}

}  // namespace ulie::models::cpu
