// SPDX-License-Identifier: Apache-2.0
// memory_fit.cpp: check_memory_fit (stub: the tests come first).

#include "memory_fit.h"

#include <cstdint>
#include <vector>

#include "memory_plan.h"
#include "ulie/log.h"
#include "ulie/model_config.h"
#include "ulie/status.h"

namespace ulie::models {

MemorySettings with_kv_cache(const ModelConfig& /*config*/, MemorySettings settings,
                             uint64_t /*mib*/) {
    return settings;
}

Result<uint64_t> largest_kv_cache_mib(const ModelConfig& /*config*/,
                                      const MemorySettings& /*settings*/, uint64_t /*free*/) {
    return Status::internal("largest_kv_cache_mib is not built yet");
}

Result<std::vector<FitOption>> options_that_fit(const ModelConfig& /*config*/,
                                                const MemorySettings& /*wanted*/,
                                                uint64_t /*free*/) {
    return Status::internal("options_that_fit is not built yet");
}

Status check_memory_fit(const ModelConfig& /*config*/, const MemorySettings& /*settings*/,
                        const DeviceMemory& /*memory*/, Logger* /*logger*/) {
    return Status::internal("check_memory_fit is not built yet");
}

Status explain_out_of_memory(Status status, const ModelConfig& /*config*/,
                             const MemorySettings& /*settings*/, const DeviceMemory& /*memory*/) {
    return status;
}

}  // namespace ulie::models
