// SPDX-License-Identifier: Apache-2.0
// testkit/golden_model.h: the model that a golden checks: where its files are, whether they are the
// right ones, and its FP32 copy on the CPU. For `ulie selftest` and `ulie bench`.
#pragma once

#include <cstdint>
#include <filesystem>

#include <nlohmann/json.hpp>

#include "backends/cpu/cpu_kernels.h"
#include "models/cpu/llama_cpu_model.h"
#include "models/model_files.h"
#include "testkit/golden_check.h"
#include "ulie/log.h"
#include "ulie/status.h"

namespace ulie::testkit {

// The files of the model that `set` checks: `model`, a folder or a GGUF file, or when that is empty
// the pinned revision in the Hugging Face cache. A golden goes with the format it was made from,
// because other weights give other tokens (RFC-0009 section 8). Errors: kNotFound when the model is
// not there, with the command that downloads it; kInvalidArgument for the other format; those of
// models::find_model_files.
Result<models::ModelFiles> golden_model_files(const GoldenSet& set,
                                              const std::filesystem::path& model);

// The FP32 copy of a model in the CPU's memory, and what it was read from.
struct HostModel {
    models::cpu::LlamaCpuModel model;
    // The results file's "weights" object: format, file and sha256 (null for a folder),
    // tensor_types (tensors of each type in the file).
    nlohmann::json weights;
};

// Checks a GGUF file against the SHA-256 of its golden, then that the FP32 weights and a KV cache
// of `kv_tokens` tokens fit in the free memory (kResourceExhausted), and loads the model. `kernels`
// must outlive it.
Result<HostModel> load_golden_model(const GoldenSet& set, const models::ModelFiles& files,
                                    uint64_t kv_tokens, const cpu::CpuKernels& kernels,
                                    Logger* logger);

}  // namespace ulie::testkit
