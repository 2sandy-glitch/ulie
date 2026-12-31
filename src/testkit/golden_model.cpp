// SPDX-License-Identifier: Apache-2.0
// testkit/golden_model.cpp: finds, checks and loads the model of a golden.

#include "testkit/golden_model.h"

#include <cstdint>
#include <filesystem>
#include <memory>
#include <string>
#include <system_error>
#include <utility>

#include <nlohmann/json.hpp>

#include "backends/cpu/cpu_kernels.h"
#include "models/cpu/host_memory_fit.h"
#include "models/cpu/llama_cpu_model.h"
#include "models/cpu/open_model.h"
#include "models/gguf_model.h"
#include "models/model_files.h"
#include "testkit/golden_check.h"
#include "ulie/dtype.h"
#include "ulie/loader.h"
#include "ulie/log.h"
#include "ulie/status.h"

namespace ulie::testkit {

namespace {

namespace fs = std::filesystem;
using nlohmann::json;

// {"F32": 113, "Q8_0": 197}: the tensors of each type, as the file stores them.
Result<json> tensor_types(const models::cpu::OpenModel& model) {
    json out = json::object();
    if (model.gguf) {
        for (const auto& [type, tensors] : models::count_tensor_types(*model.gguf)) {
            out[type] = tensors;
        }
        return out;
    }
    ULIE_ASSIGN_OR_RETURN(const std::unique_ptr<loader::WeightSource> source,
                          loader::WeightSource::open_safetensors(model.files.weights));
    for (const loader::TensorInfo& t : source->tensors()) {
        json& tensors = out[std::string(dtype_name(t.dtype))];
        tensors = tensors.is_null() ? 1 : tensors.get<int64_t>() + 1;
    }
    return out;
}

}  // namespace

Result<models::ModelFiles> golden_model_files(const GoldenSet& set, const fs::path& model) {
    fs::path path = model;
    if (path.empty()) {
        path = set.is_gguf() ? hf_snapshot(set) / set.file : hf_snapshot(set);
        std::error_code ec;
        if (!fs::exists(set.is_gguf() ? path : path / "config.json", ec)) {
            return Status::not_found("weights not found at " + path.string() +
                                     "; download them with `hf download " + set.repo +
                                     (set.is_gguf() ? " " + set.file : "") + " --revision " +
                                     set.revision + "`");
        }
    }
    ULIE_ASSIGN_OR_RETURN(models::ModelFiles files, models::find_model_files(path, {}));
    if (set.is_gguf() && files.format != models::WeightFormat::kGguf) {
        return Status::invalid_argument("the golden " + set.model + " is for the GGUF file " +
                                        set.file + ", and " + path.string() +
                                        " is a safetensors model");
    }
    if (!set.is_gguf() && files.format == models::WeightFormat::kGguf) {
        return Status::invalid_argument(
            "the golden " + set.model + " is for the safetensors model " + set.repo + ", and " +
            path.string() +
            " is a GGUF file; it needs a golden of its own, with \"file\" and \"sha256\" in the "
            "manifest");
    }
    return files;
}

Result<HostModel> load_golden_model(const GoldenSet& set, const models::ModelFiles& files,
                                    uint64_t kv_tokens, const cpu::CpuKernels& kernels,
                                    Logger* logger) {
    json weights = {{"format", std::string(models::weight_format_name(files.format))},
                    {"file", nullptr},
                    {"sha256", nullptr}};
    if (files.format == models::WeightFormat::kGguf) {
        ULIE_RETURN_IF_ERROR(loader::verify_file(files.weights, set.sha256));
        weights["file"] = files.weights.filename().string();
        weights["sha256"] = set.sha256;
    }
    ULIE_ASSIGN_OR_RETURN(const models::cpu::OpenModel open, models::cpu::open_model(files));
    ULIE_ASSIGN_OR_RETURN(weights["tensor_types"], tensor_types(open));
    const models::cpu::KvNeed kv{.bytes = models::cpu::f32_kv_bytes(open.config, kv_tokens),
                                 .setting = {}};
    ULIE_ASSIGN_OR_RETURN(models::cpu::LlamaCpuModel model,
                          models::cpu::load_model(open, kv, kernels, logger));
    return HostModel{.model = std::move(model), .weights = std::move(weights)};
}

}  // namespace ulie::testkit
