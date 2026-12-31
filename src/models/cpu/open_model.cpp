// SPDX-License-Identifier: Apache-2.0
// open_model.cpp: open_model and load_model.

#include "models/cpu/open_model.h"

#include <utility>

#include "backends/cpu/cpu_kernels.h"
#include "backends/cpu/usable_memory.h"
#include "models/cpu/host_memory_fit.h"
#include "models/cpu/llama_cpu_model.h"
#include "models/cpu/weight_store.h"
#include "models/int4_checkpoint.h"
#include "models/model_files.h"
#include "ulie/log.h"
#include "ulie/model_config.h"
#include "ulie/status.h"

namespace ulie::models::cpu {

Result<OpenModel> open_model(const ModelFiles& files) {
    OpenModel model;
    model.files = files;
    if (files.format == WeightFormat::kSafetensors) {
        ULIE_ASSIGN_OR_RETURN(CheckpointConfig checkpoint, load_checkpoint_config(files.weights));
        model.config = std::move(checkpoint.model);
        model.int4 = checkpoint.int4.has_value();
        return model;
    }
    ULIE_ASSIGN_OR_RETURN(OpenGguf gguf, open_gguf_model(files.weights));
    model.config = std::move(gguf.config);
    model.gguf = std::move(gguf.file);
    return model;
}

Result<LlamaCpuModel> load_model(const OpenModel& model, const KvNeed& kv,
                                 const ulie::cpu::CpuKernels& kernels, Logger* logger) {
    ULIE_RETURN_IF_ERROR(
        check_host_memory({.weights = f32_weight_bytes(model.config), .kv = kv.bytes},
                          ulie::cpu::read_usable_memory(), kv.setting, logger));
    if (model.gguf) {
        return LlamaCpuModel::load_gguf(*model.gguf, model.config, logger, kernels);
    }
    return LlamaCpuModel::load(model.files.weights, logger, kernels);
}

}  // namespace ulie::models::cpu
