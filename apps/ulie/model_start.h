// SPDX-License-Identifier: Apache-2.0
// model_start.h: the start of a CPU model for `ulie generate` and `ulie serve`, in the order cheap
// checks first: files, config, text, and the weights last (RFC-0009).
#pragma once

#include <memory>
#include <string>

#include "backends/cpu/cpu_kernels.h"
#include "models/cpu/llama_cpu_model.h"
#include "models/model_files.h"
#include "ops/device_registry.h"
#include "ulie/gguf.h"
#include "ulie/log.h"
#include "ulie/model_config.h"
#include "ulie/status.h"
#include "ulie/tokenizer.h"

namespace ulie::app {

// The exit code of an error of models::find_model_files: kExitUsage for a --tokenizer that does not
// go with the model, else kExitModelLoad.
int files_exit_code(const Status& status) noexcept;

// The GPU probe of this build; without a GPU backend its `probe` is nullptr.
ops::DeviceProbe gpu_probe() noexcept;

// The device rule of a GGUF model: it runs on the CPU for now. kUnsupported for a named GPU. With
// "auto" (or "") a warning names the GPU that `gpu` finds, because the user may count on it.
Status check_gguf_device(const std::string& device, const ops::DeviceProbe& gpu, Logger& log);

// A model whose weights are not read yet.
struct ModelStart {
    models::ModelFiles files;
    models::ModelConfig config;
    std::unique_ptr<loader::GgufFile> gguf;  // the open file; empty for a safetensors folder
};

// Reads the config: config.json, or the metadata of a GGUF file, which must have its text files in
// place. Errors as models::load_model_config, or check_text_files and models::cpu::open_gguf_model.
Result<ModelStart> open_model(const models::ModelFiles& files);

// For a GGUF model: checks that it belongs to `tok`, the tokenizer of its text folder, puts the
// stop ids in use into model.config, and logs one line with the files, the stop ids and their
// source, and the size of the FP32 weights. Warns when the file's own eos id does not stop the
// text; says when the file's own chat template is another one, because it is not used. Nothing to
// do for a safetensors model. Errors as models::check_token_list and models::read_stop_ids.
Status check_text(ModelStart& model, const tokenizer::Tokenizer& tok, Logger& log);

// Reads the weights and widens them to FP32. `kernels` must outlive the model.
Result<models::cpu::LlamaCpuModel> load_cpu_model(const ModelStart& model,
                                                  const cpu::CpuKernels& kernels, Logger& log);

}  // namespace ulie::app
