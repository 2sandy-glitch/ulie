// SPDX-License-Identifier: Apache-2.0
// gpu_memory_check.cpp: GpuMemoryCheck, the memory check of GpuLlamaModel.

#include "models/gpu/gpu_memory_check.h"

#include <cstddef>
#include <cstdint>
#include <utility>

#include "models/gpu/gpu_llama_model.h"
#include "models/memory_fit.h"
#include "models/memory_plan.h"
#include "ops/device.h"
#include "ulie/log.h"
#include "ulie/model_config.h"
#include "ulie/status.h"

namespace ulie::models::gpu {

MemorySettings memory_settings(const GpuModelLimits& limits, const GpuKernelOptions& kernels) {
    return {.weight_dtype = kernels.weight_dtype,
            .kv_dtype = kernels.kv_dtype,
            .max_tokens = limits.max_tokens,
            .max_seqs = limits.max_seqs,
            .max_blocks_per_seq = limits.max_blocks_per_seq,
            .num_blocks = limits.num_blocks,
            .block_size = limits.block_size,
            .split_kv_chunk = kernels.decode_kernel ? kernels.split_kv_chunk : 0};
}

GpuMemoryCheck::GpuMemoryCheck(const GpuModelLimits& limits, const GpuKernelOptions& kernels,
                               ops::Device& device)
    : settings_(memory_settings(limits, kernels)) {
    const ops::MemoryStats now = device.memory_stats();
    memory_ = {.device = device.id(),
               .free = now.free,
               .total = now.total,
               .try_alloc = [&device](uint64_t bytes) {
                   return device.alloc(static_cast<std::size_t>(bytes)).ok();
               }};
}

Status GpuMemoryCheck::check(const ModelConfig& config, Logger* logger) const {
    return check_memory_fit(config, settings_, memory_, logger);
}

Status GpuMemoryCheck::explain(Status status, const ModelConfig& config) const {
    return explain_out_of_memory(std::move(status), config, settings_, memory_);
}

}  // namespace ulie::models::gpu
