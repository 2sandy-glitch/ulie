// SPDX-License-Identifier: Apache-2.0
// models/cpu/open_model.h: starts a CPU model in two steps, the same for both weight formats: open
// it and read its config, which is cheap, then check the memory and read the weights (RFC-0009).
#pragma once

#include <memory>

#include "backends/cpu/cpu_kernels.h"
#include "models/cpu/host_memory_fit.h"
#include "models/cpu/llama_cpu_model.h"
#include "models/model_files.h"
#include "ulie/gguf.h"
#include "ulie/log.h"
#include "ulie/model_config.h"
#include "ulie/status.h"

namespace ulie::models::cpu {

// A model whose weights are not read yet.
struct OpenModel {
    ModelFiles files;
    ModelConfig config;
    std::unique_ptr<loader::GgufFile> gguf;  // the open file; empty for a safetensors folder
    bool int4 = false;                       // a GPTQ or AWQ checkpoint
};

// Reads the config: config.json, or the metadata of a GGUF file. Errors as load_checkpoint_config
// and open_gguf_model.
Result<OpenModel> open_model(const ModelFiles& files);

// Checks that the FP32 weights and the KV cache fit in the free memory (check_host_memory:
// kResourceExhausted, exit code 5), then reads the weights and widens them. `kernels` must outlive
// the model.
Result<LlamaCpuModel> load_model(const OpenModel& model, const KvNeed& kv,
                                 const ulie::cpu::CpuKernels& kernels, Logger* logger);

}  // namespace ulie::models::cpu
