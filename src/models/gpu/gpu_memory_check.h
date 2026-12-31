// SPDX-License-Identifier: Apache-2.0
// models/gpu/gpu_memory_check.h: the memory check of models/memory_fit.h for GpuLlamaModel: its
// limits and kernel options as MemorySettings, and an ops::Device as DeviceMemory (T49, D32).
#pragma once

#include "models/gpu/gpu_llama_model.h"
#include "models/memory_fit.h"
#include "models/memory_plan.h"
#include "ops/device.h"
#include "ulie/log.h"
#include "ulie/model_config.h"
#include "ulie/status.h"

namespace ulie::models::gpu {

// What decides the memory of a GpuLlamaModel with these limits and options. For INT4 weights the
// caller adds the layout of the checkpoint and the kernels that were chosen (int4, the *_over
// limits).
MemorySettings memory_settings(const GpuModelLimits& limits, const GpuKernelOptions& kernels);

class GpuMemoryCheck {
public:
    // Reads the free memory of `device`, which must outlive this object.
    GpuMemoryCheck(MemorySettings settings, ops::Device& device);

    // check_memory_fit: call it before anything large is allocated.
    [[nodiscard]] Status check(const ModelConfig& config, Logger* logger) const;

    // explain_out_of_memory: for the status of an allocation after check() passed.
    [[nodiscard]] Status explain(Status status, const ModelConfig& config) const;

private:
    MemorySettings settings_;
    DeviceMemory memory_;
};

}  // namespace ulie::models::gpu
