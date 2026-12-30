// SPDX-License-Identifier: Apache-2.0
// open_model.cpp: open_model and load_model.

#include "models/cpu/open_model.h"

#include <utility>

#include "backends/cpu/cpu_kernels.h"
#include "models/cpu/llama_cpu_model.h"
#include "models/model_files.h"
#include "ulie/log.h"
#include "ulie/model_config.h"
#include "ulie/status.h"

namespace ulie::models::cpu {

Result<OpenModel> open_model(const ModelFiles& files) {
    OpenModel model;
    model.files = files;
    if (files.format == WeightFormat::kSafetensors) {
        ULIE_ASSIGN_OR_RETURN(model.config, load_model_config(files.weights));
        return model;
    }
    ULIE_ASSIGN_OR_RETURN(OpenGguf gguf, open_gguf_model(files.weights));
    model.config = std::move(gguf.config);
    model.gguf = std::move(gguf.file);
    return model;
}

Result<LlamaCpuModel> load_model(const OpenModel& model, const ulie::cpu::CpuKernels& kernels,
                                 Logger* logger) {
    if (model.gguf) {
        return LlamaCpuModel::load_gguf(*model.gguf, model.config, logger, kernels);
    }
    return LlamaCpuModel::load(model.files.weights, logger, kernels);
}

}  // namespace ulie::models::cpu
