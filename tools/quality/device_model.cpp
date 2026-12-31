// SPDX-License-Identifier: Apache-2.0
// device_model.cpp: the CPU and GPU models behind DeviceModel, and the walk over the chunks.

#include "device_model.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <map>
#include <memory>
#include <numeric>
#include <span>
#include <string>
#include <system_error>
#include <utility>
#include <vector>

#include "backends/cpu/attention/paged_kv.h"
#include "backends/cpu/cpu_features.h"
#include "backends/cpu/cpu_kernels.h"
#include "models/cpu/weight_store.h"
#include "models/gguf_model.h"
#include "models/int4_checkpoint.h"
#include "ops/op_kind.h"
#include "ops/ops_registry.h"
#include "rounded_weights.h"
#include "testkit/machine_info.h"
#include "ulie/env.h"
#include "ulie/gguf.h"
#include "ulie/loader.h"

#if defined(ULIE_WITH_CUDA) || defined(ULIE_WITH_HIP)
#include "gpu_device.h"
#include "models/gpu/gpu_llama_model.h"
#include "ops/device_registry.h"
#endif

namespace ulie::quality {

namespace {

using models::cpu::LlamaCpuModel;
using nlohmann::json;

constexpr std::size_t kBlockSize = 16;  // tokens per KV block

std::size_t blocks_for(std::size_t tokens) {
    return (tokens + kBlockSize - 1) / kBlockSize;
}

class CpuDeviceModel final : public DeviceModel {
public:
    static Result<std::unique_ptr<DeviceModel>> load(const DeviceModelOptions& o,
                                                     std::span<const ops::ForcedImpl> forced) {
        const EnvVars env = process_env();
        auto kernels = std::make_unique<const ulie::cpu::CpuKernels>(
            ulie::cpu::select_cpu_kernels(ulie::cpu::detect_cpu_features(),
                                          {.simd_request = ulie::cpu::simd_request_from_env(env),
                                           .forced_impls = forced,
                                           .logger = o.logger}));
        ULIE_ASSIGN_OR_RETURN(LlamaCpuModel model, load_model(o, *kernels));
        ULIE_ASSIGN_OR_RETURN(ulie::cpu::CpuPagedKvCache kv,
                              model.new_paged_cache(blocks_for(o.chunk_tokens), kBlockSize));
        auto m = std::unique_ptr<CpuDeviceModel>(
            new CpuDeviceModel(std::move(kernels), std::move(model), std::move(kv)));
        m->about_["device"] = {{"id", "cpu"}, {"cpu", testkit::cpu_facts("")}};
        m->about_["gemm"] = m->model_.kernels().variant(ops::OpKind::kGemm);
        return std::unique_ptr<DeviceModel>(std::move(m));
    }

    [[nodiscard]] const models::ModelConfig& config() const override { return model_.config(); }

    Status forward(const models::cpu::PagedBatch& batch, std::span<float> logits) override {
        return model_.forward_paged(batch, kv_, logits);
    }

private:
    CpuDeviceModel(std::unique_ptr<const ulie::cpu::CpuKernels> kernels, LlamaCpuModel model,
                   ulie::cpu::CpuPagedKvCache kv)
        : kernels_(std::move(kernels)), model_(std::move(model)), kv_(std::move(kv)) {}

    static Result<LlamaCpuModel> load_model(const DeviceModelOptions& o,
                                            const ulie::cpu::CpuKernels& kernels) {
        if (!o.weights) {
            return LlamaCpuModel::load_gguf(o.model, o.logger, kernels);
        }
        if (*o.weights == DType::kF32) {
            return LlamaCpuModel::load(o.model, o.logger, kernels);
        }
        ULIE_ASSIGN_OR_RETURN(models::CheckpointConfig config,
                              models::load_checkpoint_config(o.model));
        ULIE_ASSIGN_OR_RETURN(std::unique_ptr<loader::WeightSource> file,
                              loader::WeightSource::open_safetensors(o.model));
        ULIE_ASSIGN_OR_RETURN(const std::unique_ptr<RoundedWeights> rounded,
                              RoundedWeights::create(std::move(file), *o.weights));
        Result<models::cpu::WeightStore> store = models::cpu::WeightStore::load(
            config.model, *rounded, config.int4 ? &*config.int4 : nullptr, o.logger);
        ULIE_RETURN_IF_ERROR(rounded->error());
        ULIE_RETURN_IF_ERROR(store.status());
        return LlamaCpuModel::from_parts(std::move(config.model), std::move(store).value(),
                                         kernels);
    }

    std::unique_ptr<const ulie::cpu::CpuKernels> kernels_;  // the model keeps a pointer to it
    LlamaCpuModel model_;
    ulie::cpu::CpuPagedKvCache kv_;
};

#if defined(ULIE_WITH_CUDA) || defined(ULIE_WITH_HIP)
class GpuDeviceModel final : public DeviceModel {
public:
    static Result<std::unique_ptr<DeviceModel>> load(const DeviceModelOptions& o, DType weights,
                                                     std::span<const ops::ForcedImpl> forced) {
        const std::vector<ops::DeviceProbe> probes{ulie::gpu::device_probe()};
        auto m = std::unique_ptr<GpuDeviceModel>(
            new GpuDeviceModel(ops::DeviceRegistry::create(probes, o.logger)));
        ops::Device* device = m->registry_.find(o.device);
        if (device == nullptr) {
            return Status::unsupported("there is no device " + o.device + " on this machine");
        }
        const std::size_t blocks = blocks_for(o.chunk_tokens);
        // Every token of a step may want its row of logits, and a row counts as a sequence.
        const models::gpu::GpuModelLimits limits{.max_tokens = o.batch,
                                                 .max_seqs = o.batch,
                                                 .max_blocks_per_seq = blocks,
                                                 .num_blocks = blocks,
                                                 .block_size = kBlockSize};
        ULIE_ASSIGN_OR_RETURN(m->model_, models::gpu::GpuLlamaModel::load(
                                             o.model, *device, limits, o.logger,
                                             {.forced_impls = forced,
                                              .weight_dtype = weights,
                                              .split_kv_chunk = 0,
                                              .decode_graphs = models::gpu::DecodeGraphs::kOff}));
        const ops::DeviceCaps& caps = device->caps();
        m->about_["device"] = {{"id", o.device},
                               {"name", caps.name},
                               {"arch", caps.arch},
                               {"memory_bytes", device->memory_stats().total},
                               {"used_bytes", device->memory_stats().allocated}};
        m->about_["gemm"] = m->model_->gemm_name();
        return std::unique_ptr<DeviceModel>(std::move(m));
    }

    [[nodiscard]] const models::ModelConfig& config() const override { return model_->config(); }

    Status forward(const models::cpu::PagedBatch& batch, std::span<float> logits) override {
        return model_->forward_paged(batch, logits);
    }

private:
    explicit GpuDeviceModel(ops::DeviceRegistry registry) : registry_(std::move(registry)) {}

    ops::DeviceRegistry registry_;  // owns the device; destroyed after the model
    std::unique_ptr<models::gpu::GpuLlamaModel> model_;
};
#endif

Result<std::unique_ptr<DeviceModel>> load_on(const DeviceModelOptions& o) {
    ULIE_ASSIGN_OR_RETURN(const std::vector<ops::ForcedImpl> forced,
                          ops::parse_force_impl(o.force_impl));
    if (o.device == "cpu") {
        return CpuDeviceModel::load(o, forced);
    }
    if (!o.weights) {
        return Status::unsupported("device " + o.device + ": a GGUF file runs on the CPU only");
    }
#if defined(ULIE_WITH_CUDA) || defined(ULIE_WITH_HIP)
    return GpuDeviceModel::load(o, *o.weights, forced);
#else
    return Status::unsupported("device " + o.device + ": this build runs on the CPU only");
#endif
}

bool is_file(const std::filesystem::path& path) {
    std::error_code ec;
    return std::filesystem::is_regular_file(path, ec);
}

// What a model says about itself before its weights are read.
struct Stored {
    models::ModelConfig config;
    std::string weights;  // their type, for the report
};

Result<Stored> open_folder(const std::filesystem::path& dir, DType weights) {
    ULIE_ASSIGN_OR_RETURN(models::CheckpointConfig c, models::load_checkpoint_config(dir));
    if (c.int4 && weights != DType::kI4) {
        return Status::invalid_argument(
            "the checkpoint holds INT4 weights (GPTQ or AWQ); use --weights int4");
    }
    if (!c.int4 && weights == DType::kI4) {
        return Status::invalid_argument(
            "--weights int4 needs a GPTQ or AWQ checkpoint; this one holds float weights");
    }
    std::string name(dtype_name(weights));
    if (weights == DType::kI8 || weights == DType::kI4) {
        name = weights == DType::kI8 ? "int8" : "int4";
    }
    return Stored{.config = std::move(c.model), .weights = std::move(name)};
}

Result<Stored> open_gguf(const std::filesystem::path& path) {
    ULIE_ASSIGN_OR_RETURN(const std::unique_ptr<loader::GgufFile> file,
                          loader::GgufFile::open(path));
    ULIE_ASSIGN_OR_RETURN(models::ModelConfig config, models::gguf_model_config(*file));
    std::map<uint32_t, std::size_t> types;
    for (const loader::GgufTensorInfo& t : file->tensors()) {
        ++types[static_cast<uint32_t>(t.type)];
    }
    std::string names;
    for (const auto& [type, tensors] : types) {
        names += (names.empty() ? "" : ", ") + std::to_string(tensors) + " " +
                 std::string(loader::ggml_type_name(type));
    }
    return Stored{.config = std::move(config), .weights = "gguf (" + names + ")"};
}

Result<Stored> open_model(const DeviceModelOptions& o) {
    if (is_file(o.model)) {
        if (o.weights) {
            return Status::invalid_argument(
                "a file as the model must be a GGUF file, with --weights gguf; for safetensors "
                "name the folder");
        }
        return open_gguf(o.model);
    }
    if (!o.weights) {
        return Status::invalid_argument("--weights gguf needs a GGUF file, and " +
                                        o.model.string() + " is not a file");
    }
    return open_folder(o.model, *o.weights);
}

}  // namespace

Result<json> describe_model(const std::filesystem::path& model, const std::string& id,
                            const models::ModelConfig& config) {
    // .../models--<org>--<name>/snapshots/<revision>, and in it a GGUF file
    const bool gguf = is_file(model);
    std::filesystem::path folder = model.lexically_normal();
    if (gguf || !folder.has_filename()) {
        folder = folder.parent_path();  // the file, or the path ended in a slash
    }
    const std::string repo = folder.parent_path().parent_path().filename().string();
    json about = {{"id", id}, {"revision", nullptr}};
    constexpr std::string_view kPrefix = "models--";
    if (folder.parent_path().filename() == "snapshots" && repo.starts_with(kPrefix)) {
        std::string name = repo.substr(kPrefix.size());
        if (const std::size_t at = name.find("--"); at != std::string::npos) {
            name.replace(at, 2, "/");
        }
        about["revision"] = folder.filename().string();
        if (id.empty()) {
            about["id"] = gguf ? name + "/" + model.filename().string() : name;
        }
    } else if (id.empty()) {
        about["id"] = (gguf ? model : folder).filename().string();
    }
    if (gguf) {
        ULIE_ASSIGN_OR_RETURN(about["file_sha256"], loader::sha256_file(model));
    } else {
        ULIE_ASSIGN_OR_RETURN(about["config_sha256"], loader::sha256_file(model / "config.json"));
        const Result<std::string> tokenizer = loader::sha256_file(model / "tokenizer.json");
        about["tokenizer_sha256"] = tokenizer.ok() ? json(*tokenizer) : json();
    }
    about["shape"] = {{"architecture", config.architecture},
                      {"layers", config.num_hidden_layers},
                      {"hidden", config.hidden_size},
                      {"heads", config.num_attention_heads},
                      {"vocab", config.vocab_size}};
    return about;
}

Result<std::unique_ptr<DeviceModel>> DeviceModel::load(const DeviceModelOptions& options) {
    if (options.batch < 1 || options.chunk_tokens < 1) {
        return Status::invalid_argument("the batch and the chunk length must be at least 1");
    }
    ULIE_ASSIGN_OR_RETURN(const Stored stored, open_model(options));
    if (std::cmp_greater(options.chunk_tokens, stored.config.max_position_embeddings)) {
        return Status::invalid_argument("the chunks are longer than the model's " +
                                        std::to_string(stored.config.max_position_embeddings) +
                                        " positions");
    }
    ULIE_ASSIGN_OR_RETURN(std::unique_ptr<DeviceModel> m, load_on(options));
    ULIE_ASSIGN_OR_RETURN(m->about_["model"],
                          describe_model(options.model, options.model_id, stored.config));
    m->about_["weights"] = stored.weights;
    m->about_["batch"] = options.batch;
    m->about_["ulie"] = testkit::build_facts();
    return m;
}

Status for_each_row(DeviceModel& model, const ChunkPlan& plan, std::size_t batch, const RowFn& row,
                    const std::function<void(std::size_t done)>& on_chunk) {
    const std::size_t vocab = plan.vocab;
    if (std::cmp_not_equal(vocab, model.config().vocab_size)) {
        return Status::invalid_argument("the text was cut for a vocabulary of " +
                                        std::to_string(vocab) + ", the model has " +
                                        std::to_string(model.config().vocab_size));
    }
    std::vector<int32_t> blocks(blocks_for(plan.chunk_tokens));
    std::iota(blocks.begin(), blocks.end(), 0);
    const std::vector<int32_t> indptr{0, static_cast<int32_t>(blocks.size())};
    std::vector<int32_t> positions(plan.chunk_tokens);
    std::iota(positions.begin(), positions.end(), 0);
    const std::vector<int32_t> token_seq(batch, 0);
    std::vector<float> logits;
    // The last token of a chunk predicts nothing that the chunk holds, so it is not run.
    const std::size_t run = plan.chunk_tokens - 1;
    for (std::size_t c = 0; c < plan.chunks(); ++c) {
        const std::span<const int32_t> tokens = plan.chunk(c);
        for (std::size_t at = 0; at < run; at += batch) {
            const std::size_t n = std::min(batch, run - at);
            std::vector<int32_t> wanted;  // token i predicts token i + 1
            for (std::size_t i = std::max(at, plan.first_scored - 1); i < at + n; ++i) {
                wanted.push_back(static_cast<int32_t>(i - at));
            }
            logits.resize(wanted.size() * vocab);
            ULIE_RETURN_IF_ERROR(model.forward({.token_ids = tokens.subspan(at, n),
                                                .positions = std::span(positions).subspan(at, n),
                                                .token_seq = std::span(token_seq).first(n),
                                                .indptr = indptr,
                                                .indices = blocks,
                                                .logit_tokens = wanted},
                                               logits));
            for (std::size_t r = 0; r < wanted.size(); ++r) {
                const std::size_t next = at + static_cast<std::size_t>(wanted[r]) + 1;
                const Status s = row(std::span(logits).subspan(r * vocab, vocab), tokens[next]);
                if (!s.ok()) {
                    return {s.code(), "chunk " + std::to_string(c) + ", token " +
                                          std::to_string(next) + ": " + std::string(s.message())};
                }
            }
        }
        if (on_chunk) {
            on_chunk(c + 1);
        }
    }
    return {};
}

}  // namespace ulie::quality
