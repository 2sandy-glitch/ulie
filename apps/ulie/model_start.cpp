// SPDX-License-Identifier: Apache-2.0
// model_start.cpp: files, config, text and weights of a CPU model, in that order.

#include "model_start.h"

#include "commands.h"
#include "models/model_files.h"
#include "ulie/log.h"
#include "ulie/status.h"
#include "ulie/tokenizer.h"

namespace ulie::app {

int files_exit_code(const Status& /*status*/) noexcept {
    return kExitModelLoad;
}

Result<ModelStart> open_model(const models::ModelFiles& /*files*/) {
    return Status::internal("open_model: not built yet");
}

Status check_text(ModelStart& /*model*/, const tokenizer::Tokenizer& /*tok*/, Logger& /*log*/) {
    return Status::internal("check_text: not built yet");
}

Result<models::cpu::LlamaCpuModel> load_cpu_model(const ModelStart& /*model*/,
                                                  const cpu::CpuKernels& /*kernels*/,
                                                  Logger& /*log*/) {
    return Status::internal("load_cpu_model: not built yet");
}

}  // namespace ulie::app
