// SPDX-License-Identifier: Apache-2.0
// model_start.cpp: files, config, text and weights of a CPU model, in that order.

#include "model_start.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <span>
#include <string>
#include <system_error>

#include "commands.h"
#include "models/cpu/host_memory_fit.h"
#include "models/cpu/open_model.h"
#include "models/cpu/weight_store.h"
#include "models/gguf_model.h"
#include "models/gguf_text.h"
#include "models/model_files.h"
#include "ops/device_registry.h"
#include "ulie/chat_template.h"
#include "ulie/gguf.h"
#include "ulie/log.h"
#include "ulie/model_config.h"
#include "ulie/status.h"
#include "ulie/tokenizer.h"

#if defined(ULIE_WITH_CUDA) || defined(ULIE_WITH_HIP)
#include "gpu_device.h"
#endif

namespace ulie::app {

namespace {

constexpr uint64_t kMiB = uint64_t{1} << 20U;
constexpr uint64_t kKvBlock = 16;        // tokens of a KV block in both commands
constexpr uint64_t kUsefulTokens = 512;  // serve offers no smaller context than this

uint64_t kv_block_bytes(const models::ModelConfig& config) {
    return std::max<uint64_t>(models::cpu::f32_kv_bytes(config, kKvBlock), 1);
}

// "151645, 151643".
std::string id_list(std::span<const int64_t> ids) {
    std::string out;
    for (const int64_t id : ids) {
        out += (out.empty() ? "" : ", ") + std::to_string(id);
    }
    return out.empty() ? "none" : out;
}

// "F32: 113, Q8_0: 197".
std::string type_list(const loader::GgufFile& file) {
    std::string out;
    for (const auto& [type, tensors] : models::count_tensor_types(file)) {
        out += (out.empty() ? "" : ", ") + type + ": " + std::to_string(tensors);
    }
    return out;
}

// Only the folder's chat template is ever used, so a user who expects the one in the file is told.
void compare_templates(const loader::GgufFile& file, const std::filesystem::path& text_dir,
                       Logger& log) {
    const Result<std::string> own = file.get_string("tokenizer.chat_template");
    if (!own.ok()) {
        return;
    }
    const Result<tokenizer::ChatTemplate> used = tokenizer::ChatTemplate::from_model_dir(text_dir);
    if (used.ok() && used->source() != *own) {
        log.info("models", "the GGUF file's own chat template differs and is not used",
                 {{"used_from", text_dir.string()}});
    } else if (!used.ok() && used.status().code() == ErrorCode::kNotFound) {
        log.warn("models", "no chat template: the GGUF file has one, which is not used",
                 {{"tokenizer", text_dir.string()},
                  {"hint", "add the model's tokenizer_config.json or chat_template.jinja"}});
    }
}

}  // namespace

int files_exit_code(const Status& status) noexcept {
    return status.code() == ErrorCode::kInvalidArgument ? kExitUsage : kExitModelLoad;
}

ops::DeviceProbe gpu_probe() noexcept {
#if defined(ULIE_WITH_CUDA) || defined(ULIE_WITH_HIP)
    return gpu::device_probe();
#else
    return {};
#endif
}

Status check_gguf_device(const std::string& device, const ops::DeviceProbe& gpu, Logger& log) {
    constexpr const char* kOnGpu = "for a GPU, use ulie serve with the model's safetensors folder";
    if (device == "cpu") {
        return {};
    }
    if (!device.empty() && device != "auto") {
        return Status::unsupported("--device " + device +
                                   ": a GGUF model runs on the CPU only for now; use --device cpu, "
                                   "or " +
                                   kOnGpu);
    }
    if (gpu.probe == nullptr) {
        return {};
    }
    const Result<ops::ProbeResult> found = gpu.probe();
    if (found.ok() && !found->devices.empty()) {
        log.warn("models", "a GGUF model runs on the CPU for now; the GPU is not used",
                 {{"gpu", found->devices.front()->id()}, {"hint", std::string(kOnGpu)}});
    }
    return {};
}

Result<models::cpu::OpenModel> open_text_model(const models::ModelFiles& files) {
    ULIE_RETURN_IF_ERROR(models::check_text_files(files));
    return models::cpu::open_model(files);
}

Status check_text(models::cpu::OpenModel& model, const tokenizer::Tokenizer& tok, Logger& log) {
    if (!model.gguf) {
        return {};
    }
    const loader::GgufFile& file = *model.gguf;
    const std::filesystem::path& text_dir = model.files.text_dir;
    ULIE_RETURN_IF_ERROR(
        models::check_token_list(file, model.config.vocab_size, tok.vocab_size(),
                                 [&tok](int32_t id) { return tok.id_to_token(id); }));
    ULIE_ASSIGN_OR_RETURN(const models::StopIds stop,
                          models::read_stop_ids(file, text_dir, model.config));
    const std::string stop_ids = id_list(model.config.stop_token_ids());
    std::error_code ec;
    const auto file_bytes = static_cast<int64_t>(std::filesystem::file_size(file.path(), ec));
    log.info(
        "models", "gguf model",
        {{"file", file.path().string()},
         {"tensor_types", type_list(file)},
         {"tokenizer", text_dir.string()},
         {"stop_ids", stop_ids},
         {"stop_ids_from", std::string(stop.source)},
         {"file_bytes", file_bytes},
         {"f32_weights_bytes", static_cast<int64_t>(models::cpu::f32_weight_bytes(model.config))},
         {"note", "runs as f32 on the CPU: exact, but large and slow"}});
    if (stop.missing_eos) {
        log.warn("models", "the GGUF file's eos id does not stop the text",
                 {{"eos", *stop.missing_eos},
                  {"stop_ids", stop_ids},
                  {"stop_ids_from", std::string(stop.source)}});
    }
    compare_templates(file, text_dir, log);
    return {};
}

models::cpu::KvNeed serve_kv(const models::ModelConfig& config, int64_t kv_cache_mib) {
    const uint64_t block_bytes = kv_block_bytes(config);
    const auto tokens = [block_bytes](uint64_t bytes) {
        return bytes / block_bytes * kKvBlock;
    };
    const uint64_t wanted = static_cast<uint64_t>(kv_cache_mib) * kMiB;
    const uint64_t least = std::clamp<uint64_t>(tokens(wanted), 1, kUsefulTokens);
    return {.bytes = wanted, .setting = [tokens, least](uint64_t bytes) -> std::string {
                const uint64_t mib = bytes / kMiB;
                const uint64_t fits = tokens(mib * kMiB);
                return fits < least ? ""
                                    : "kv-cache-mib " + std::to_string(mib) + " (" +
                                          std::to_string(fits) + " tokens)";
            }};
}

models::cpu::KvNeed generate_kv(const models::ModelConfig& config, std::size_t prompt_tokens,
                                int64_t new_tokens) {
    const uint64_t block_bytes = kv_block_bytes(config);
    const uint64_t prompt = prompt_tokens;
    // The last new token is never read again, so it needs no room.
    const uint64_t tokens = prompt + static_cast<uint64_t>(new_tokens) - 1;
    const uint64_t rounded = (tokens + kKvBlock - 1) / kKvBlock * kKvBlock;
    return {.bytes = models::cpu::f32_kv_bytes(config, rounded),
            .setting = [block_bytes, prompt](uint64_t bytes) -> std::string {
                const uint64_t fits = bytes / block_bytes * kKvBlock;
                return fits < prompt ? "" : "max-new-tokens " + std::to_string(fits - prompt + 1);
            }};
}

}  // namespace ulie::app
