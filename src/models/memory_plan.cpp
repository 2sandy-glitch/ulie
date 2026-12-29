// SPDX-License-Identifier: Apache-2.0
// memory_plan.cpp: plan_memory (stub: the tests come first).

#include "memory_plan.h"

#include <cstddef>
#include <cstdint>

#include "ulie/dtype.h"
#include "ulie/model_config.h"
#include "ulie/status.h"

namespace ulie::models {

void BufferSum::add(uint64_t bytes) noexcept {
    large_ += bytes;
}

uint64_t BufferSum::in_pages() const noexcept {
    return pages_;
}

uint64_t kv_block_bytes(const ModelConfig& /*config*/, DType /*kv_dtype*/,
                        std::size_t /*block_size*/) {
    return 0;
}

Result<MemoryPlan> plan_memory(const ModelConfig& /*config*/, const MemorySettings& /*settings*/) {
    return Status::internal("plan_memory is not built yet");
}

}  // namespace ulie::models
