// SPDX-License-Identifier: Apache-2.0
// gpu_llama_model.cpp: the Llama-layout forward pass on one GPU (T25), op for op the CPU
// reference of models/cpu/decoder_layer.cpp and models/cpu/llama_cpu_model.cpp.

#include "models/gpu/gpu_llama_model.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "backends/cpu/attention/paged_kv.h"
#include "backends/cpu/attention/paged_kv_int8.h"
#include "gpu_ops.h"
#include "models/attention_window.h"
#include "models/cpu/decoder_layer.h"
#include "models/cpu/llama_cpu_model.h"
#include "models/cpu/weight_store.h"
#include "models/gpu/gpu_memory_check.h"
#include "models/int4_checkpoint.h"
#include "models/int4_config.h"
#include "models/memory_plan.h"
#include "models/memory_plan_int4.h"
#include "models/pack_q4.h"
#include "models/quantize_q8.h"
#include "models/weight_dtype.h"
#include "ops/device.h"
#include "ops/gemm_args.h"
#include "ops/ops_registry.h"
#include "ops/q4_pick.h"
#include "ulie/dtype.h"
#include "ulie/loader.h"
#include "ulie/model_config.h"
#include "ulie/model_weights.h"
#include "ulie/status.h"

namespace ulie::models::gpu {

namespace {

constexpr std::size_t kAlign = 256;  // every input section starts on a 256-byte boundary

std::size_t align_up(std::size_t n) {
    return (n + kAlign - 1) / kAlign * kAlign;
}

constexpr std::size_t kCounters = 3;  // bad ids, bad slots, bad tokens

constexpr std::size_t kUploadChunk = std::size_t{1} << 22;  // elements converted per copy

// Decode graphs (ST1). A capture costs about as much host time as one or two eager steps, and a
// graph of a 28-layer model holds 4-6 MiB of GPU memory, so a step shape gets a graph only when it
// comes back, and the least recently used graph goes when there are too many.
constexpr std::size_t kCaptureAtUse = 3;  // the first two steps of a shape run eagerly
constexpr std::size_t kMaxGraphs = 16;
constexpr std::size_t kMaxShapes = 64;  // step shapes whose uses are counted

static_assert(kQ8GroupSize == ulie::gpu::kQ8Group);
// INT8 weights: steps of up to this many tokens multiply straight from the packed weights, which
// are read once per 8 tokens; larger ones widen the weights to FP32 first.
constexpr std::size_t kQ8DirectTokens = 32;

}  // namespace

// One tensor on the host: its bytes and dtype, and the checkpoint they are mapped from (nullptr for
// an FP32 host copy).
struct GpuLlamaModel::HostTensor {
    loader::TensorInfo info;  // name, dtype
    std::span<const std::byte> bytes;
    const loader::WeightSource* source = nullptr;
    std::optional<PackedQ4> q4{};  // an INT4 projection; the other members are then not used

    // `n` elements from `at` on.
    [[nodiscard]] std::span<const std::byte> part(std::size_t at, std::size_t n) const {
        const std::size_t elem = dtype_size(info.dtype);
        return bytes.subspan(at * elem, n * elem);
    }

    // Lets the pages read so far leave host memory.
    void release() const {
        if (source != nullptr) {
            source->release(info);
        }
    }
};

Result<DType> pick_weight_dtype(std::string_view setting, bool int4_checkpoint,
                                const ops::Device& device, Logger* logger) {
    ULIE_ASSIGN_OR_RETURN(const WeightDtypeRequest request, parse_weight_dtype(setting));
    ULIE_RETURN_IF_ERROR(check_weight_dtype(request, int4_checkpoint));
    const ops::DeviceCaps& caps = device.caps();
    const WeightDtypeChoice choice = resolve_weight_dtype(
        int4_checkpoint ? WeightDtypeRequest::kInt4 : request, caps.bf16, caps.fp16);
    if (logger != nullptr) {
        logger->info("models", "weights dtype selected",
                     {{"device", device.id()},
                      {"wanted", std::string(weight_dtype_request_name(request))},
                      {"dtype", std::string(dtype_name(choice.dtype))},
                      {"reason", choice.reason}});
    }
    return choice.dtype;
}

Result<DecodeGraphs> parse_decode_graphs(std::string_view setting) {
    if (setting == "auto") {
        return DecodeGraphs::kAuto;
    }
    if (setting == "on") {
        return DecodeGraphs::kOn;
    }
    if (setting == "off") {
        return DecodeGraphs::kOff;
    }
    return Status::invalid_argument("decode-graphs must be auto, on or off; got \"" +
                                    std::string(setting) + "\"");
}

Result<DType> parse_kv_dtype(std::string_view setting) {
    if (setting == "f32") {
        return DType::kF32;
    }
    if (setting == "int8") {
        return DType::kI8;
    }
    return Status::invalid_argument("gpu-kv-dtype must be f32 or int8; got \"" +
                                    std::string(setting) + "\"");
}

GpuLlamaModel::GpuLlamaModel(ModelConfig config, cpu::LayerShape shape, ops::Device& device,
                             const GpuModelLimits& limits)
    : config_(std::move(config)), shape_(shape), device_(&device), limits_(limits) {
    windows_.resize(static_cast<std::size_t>(config_.num_hidden_layers));
    for (std::size_t i = 0; i < windows_.size(); ++i) {
        windows_[i] = static_cast<std::size_t>(attention_window(config_, static_cast<int64_t>(i)));
    }
}

GpuLlamaModel::~GpuLlamaModel() {
    if (stream_) {
        (void)stream_->synchronize();  // no queued work may outlive the buffers
    }
}

Result<std::unique_ptr<GpuLlamaModel>> GpuLlamaModel::create(const cpu::LlamaCpuModel& host,
                                                             ops::Device& device,
                                                             const GpuModelLimits& limits,
                                                             Logger* logger,
                                                             const GpuKernelOptions& kernels) {
    if (kernels.weight_dtype == DType::kI4) {
        return Status::invalid_argument(
            "gpu model: INT4 weights come from a checkpoint, not from an FP32 host model");
    }
    const cpu::WeightStore& store = host.weights();
    const TensorReader read = [&store](const std::string& name, std::size_t rows,
                                       std::size_t cols) -> Result<HostTensor> {
        const float* p = store.find(name);
        if (p == nullptr) {
            return Status::internal(name + ": not in the host model");
        }
        HostTensor t;
        t.info.name = name;
        t.bytes = std::as_bytes(std::span(p, rows * cols));
        return t;
    };
    return create_from(host.config(), read, "f32 host copy", device, limits, logger, kernels);
}

Result<std::unique_ptr<GpuLlamaModel>> GpuLlamaModel::load(const std::filesystem::path& model_dir,
                                                           ops::Device& device,
                                                           const GpuModelLimits& limits,
                                                           Logger* logger,
                                                           const GpuKernelOptions& kernels) {
    ULIE_ASSIGN_OR_RETURN(CheckpointConfig checkpoint, load_checkpoint_config(model_dir));
    const Int4Config* int4 = checkpoint.int4 ? &*checkpoint.int4 : nullptr;
    if ((int4 != nullptr) != (kernels.weight_dtype == DType::kI4)) {
        return Status::invalid_argument(
            int4 != nullptr ? "gpu model: a GPTQ or AWQ checkpoint needs weight dtype i4, not " +
                                  std::string(dtype_name(kernels.weight_dtype))
                            : "gpu model: weight dtype i4 needs a GPTQ or AWQ checkpoint");
    }
    if (kernels.weight_dtype == DType::kF32) {
        // create() checks and logs the memory plan; this one only saves making the host copy.
        ULIE_RETURN_IF_ERROR(GpuMemoryCheck(memory_settings(limits, kernels), device)
                                 .check(checkpoint.model, nullptr));
        ULIE_ASSIGN_OR_RETURN(const cpu::LlamaCpuModel host,
                              cpu::LlamaCpuModel::load(model_dir, logger));
        return create(host, device, limits, logger, kernels);
    }
    ULIE_ASSIGN_OR_RETURN(const std::unique_ptr<loader::WeightSource> source,
                          loader::WeightSource::open_safetensors(model_dir));
    ULIE_RETURN_IF_ERROR(int4 != nullptr
                             ? validate_int4_weights(checkpoint.model, *int4, *source, logger)
                             : validate_weights(checkpoint.model, *source));
    const TensorReader read = [&source, int4](const std::string& name, std::size_t rows,
                                              std::size_t cols) -> Result<HostTensor> {
        if (const std::string module = int4 != nullptr ? int4_module(name, *source) : std::string();
            !module.empty()) {
            HostTensor packed;
            ULIE_ASSIGN_OR_RETURN(packed.q4, load_packed_q4(*int4, *source, module, rows, cols));
            return packed;
        }
        const loader::TensorInfo* info = source->find(name);
        if (info == nullptr) {
            return Status::internal(name + ": missing after validation");
        }
        HostTensor t{.info = *info, .bytes = source->bytes(*info), .source = source.get()};
        if (t.bytes.size() != rows * cols * dtype_size(info->dtype)) {
            return Status::internal(name + ": unexpected size after validation");
        }
        return t;
    };
    std::optional<Int4Layout> layout;
    if (int4 != nullptr) {
        layout = int4_layout(checkpoint.model, *int4, *source);
    }
    return create_from(std::move(checkpoint.model), read, "checkpoint", device, limits, logger,
                       kernels, std::move(layout));
}

Result<std::unique_ptr<GpuLlamaModel>> GpuLlamaModel::create_from(
    ModelConfig config, const TensorReader& read, std::string_view weights_from,
    ops::Device& device, const GpuModelLimits& limits, Logger* logger,
    const GpuKernelOptions& kernels, std::optional<Int4Layout> int4) {
    if (limits.max_tokens == 0 || limits.max_seqs == 0 || limits.max_blocks_per_seq == 0 ||
        limits.num_blocks == 0 || limits.block_size == 0) {
        return Status::invalid_argument("gpu model: every limit must be at least 1");
    }
    const cpu::LayerShape shape = cpu::make_layer_shape(config);
    ULIE_ASSIGN_OR_RETURN(const std::vector<float> inv_freq, cpu::make_inv_freq(config));
    if (shape.head_dim > ulie::gpu::kMaxPagedHeadDim) {
        return Status::invalid_argument("gpu model: head_dim " + std::to_string(shape.head_dim) +
                                        " is over the paged attention limit of " +
                                        std::to_string(ulie::gpu::kMaxPagedHeadDim));
    }
    const bool packed = kernels.weight_dtype == DType::kI8 || kernels.weight_dtype == DType::kI4;
    if (!packed && kernels.weight_dtype != DType::kF32 && kernels.weight_dtype != DType::kBF16 &&
        kernels.weight_dtype != DType::kF16) {
        return Status::invalid_argument(
            "gpu model: weight dtype must be f32, bf16, f16, i8 or i4, not " +
            std::string(dtype_name(kernels.weight_dtype)));
    }
    if (kernels.kv_dtype != DType::kF32 && kernels.kv_dtype != DType::kI8) {
        return Status::invalid_argument("gpu model: KV dtype must be f32 or i8, not " +
                                        std::string(dtype_name(kernels.kv_dtype)));
    }
    std::unique_ptr<GpuLlamaModel> m(new GpuLlamaModel(std::move(config), shape, device, limits));
    m->weight_dtype_ = kernels.weight_dtype;
    m->kv_dtype_ = kernels.kv_dtype;
    if (!packed) {
        m->half_dtype_ = kernels.weight_dtype;
    } else if (!device.caps().bf16 && device.caps().fp16) {
        m->half_dtype_ = DType::kF16;  // embedding and LM head, as "auto" picks
    }
    ops::OpsRegistry registry;
    ulie::gpu::register_gpu_ops(registry);
    const ops::SelectOptions select{.forced_impls = kernels.forced_impls, .logger = logger};
    MemorySettings needs = memory_settings(limits, kernels);
    if (m->weight_dtype_ == DType::kI4) {
        ULIE_RETURN_IF_ERROR(m->select_q4(registry, select));
        needs.int4 = std::move(int4);
        needs.widen_over = std::min(m->q4_.over(ops::kQ4Widen), m->q4_.over(ops::kQ4WidenBf16));
        needs.q4_tiles_over = m->q4_.over(ops::kQ4TensorCore);
        needs.q4_bf16_over = m->q4_.over(ops::kQ4WidenBf16);
    }
    const GpuMemoryCheck memory(std::move(needs), device);
    ULIE_RETURN_IF_ERROR(memory.check(m->config_, logger));
    const auto start = std::chrono::steady_clock::now();
    ULIE_ASSIGN_OR_RETURN(m->stream_, device.create_stream());
    ULIE_RETURN_IF_ERROR(memory.explain(m->upload_weights(read, inv_freq), m->config_));
    ULIE_RETURN_IF_ERROR(memory.explain(m->allocate_step_buffers(), m->config_));

    // One kernel per op from the registry's fallback chain (vendor BLAS, then generic), with
    // force-impl applied; each choice is logged by the walk.
    std::string_view gemm = "generic";
    for (const ops::OpKind op : ulie::gpu::kForwardOps) {
        ULIE_ASSIGN_OR_RETURN(const ops::Selection chosen,
                              registry.select(op, DType::kF32, device, select));
        if (op == ops::OpKind::kGemm) {
            gemm = chosen.impl;
        }
    }
    if (gemm != "generic") {
        // The vendor entry exists only when the library loaded; a 1x1x1 product checks that it
        // also runs on this device.
        ops::GemmArgs probe{.m = 1,
                            .n = 1,
                            .k = 1,
                            .a = m->hidden_,
                            .lda = 1,
                            .b = m->hidden_,
                            .ldb = 1,
                            .c = m->proj_,
                            .ldc = 1};
        const Status vendor = ulie::gpu::gemm_vendor(device, probe, *m->stream_);
        if (vendor.ok()) {
            m->vendor_gemm_ = true;
            m->vendor_gemm_name_ = std::string(gemm);
        } else if (vendor.code() != ErrorCode::kUnsupported) {
            return vendor;
        } else if (logger != nullptr) {
            logger->warn("models", "vendor GEMM failed its probe; using the generic GPU GEMM",
                         {{"device", device.id()},
                          {"variant", std::string(gemm)},
                          {"reason", std::string(vendor.message())}});
        }
    }
    if (m->weight_dtype_ != DType::kF32) {
        // 16-bit weights: the projections and the LM head use the 16-bit GEMM chain (vendor
        // GemmEx, then generic) and the token embedding the 16-bit table lookup. With INT8 and INT4
        // weights that holds for the LM head and the embedding; the projections use the INT8 GEMM
        // or the INT4 kernels chosen above.
        if (m->weight_dtype_ == DType::kI8) {
            ULIE_RETURN_IF_ERROR(
                registry.select(ops::OpKind::kGemm, DType::kI8, device, select).status());
        }
        ULIE_ASSIGN_OR_RETURN(const ops::Selection chosen16,
                              registry.select(ops::OpKind::kGemm, m->half_dtype_, device, select));
        ULIE_RETURN_IF_ERROR(
            registry.select(ops::OpKind::kEmbedding, m->half_dtype_, device, select).status());
        if (chosen16.impl != "generic") {
            const ulie::gpu::GemmW16Args probe{.m = 1,
                                               .n = 1,
                                               .k = 1,
                                               .a = m->hidden_,
                                               .lda = 1,
                                               .w = m->embed_.half,
                                               .ldw = 1,
                                               .w_dtype = m->half_dtype_,
                                               .c = m->proj_,
                                               .ldc = 1,
                                               .a16 = m->a16_};
            const Status vendor = ulie::gpu::gemm_w16_vendor(device, probe, *m->stream_);
            if (vendor.ok()) {
                m->vendor_gemm16_ = true;
                m->vendor_gemm_name_ = std::string(chosen16.impl);
            } else if (vendor.code() != ErrorCode::kUnsupported) {
                return vendor;
            } else if (logger != nullptr) {
                logger->warn("models", "vendor 16-bit GEMM failed its probe; using the generic one",
                             {{"device", device.id()},
                              {"variant", std::string(chosen16.impl)},
                              {"reason", std::string(vendor.message())}});
            }
        }
    }
    m->decode_kernel_ = kernels.decode_kernel;
    if (kernels.split_kv_chunk > 0 && m->decode_kernel_) {
        // Split-KV workspace for a decode step of max_seqs tokens, as many ranges as the longest
        // context needs (capped: past the cap the ranges grow instead).
        constexpr std::size_t kMaxSplits = 64;
        const std::size_t max_context = limits.max_blocks_per_seq * limits.block_size;
        const std::size_t splits = std::min(
            kMaxSplits, (max_context + kernels.split_kv_chunk - 1) / kernels.split_kv_chunk);
        if (splits > 1) {
            const cpu::LayerShape& s = m->shape_;
            const std::size_t floats = limits.max_seqs * s.heads * splits * (s.head_dim + 2);
            const Result<float*> work = m->alloc_floats(floats);
            ULIE_RETURN_IF_ERROR(memory.explain(work.status(), m->config_));
            m->split_ = {.partial = *work,
                         .capacity = floats,
                         .max_splits = splits,
                         .chunk = kernels.split_kv_chunk};
        }
    }
    m->select_decode_graphs(kernels.decode_graphs, logger);
    ULIE_RETURN_IF_ERROR(m->stream_->synchronize());
    if (logger != nullptr) {
        const std::chrono::duration<double, std::milli> ms =
            std::chrono::steady_clock::now() - start;
        const ops::MemoryStats now = device.memory_stats();
        logger->info("models", "model on gpu",
                     {{"device", device.id()},
                      {"gemm", std::string(m->gemm_name())},
                      {"weights_dtype", std::string(dtype_name(m->weight_dtype_))},
                      {"weights_from", std::string(weights_from)},
                      {"weights_bytes", static_cast<int64_t>(m->weight_bytes_)},
                      {"kv_dtype", std::string(dtype_name(m->kv_dtype_))},
                      {"kv_bytes", static_cast<int64_t>(m->kv_bytes_)},
                      {"allocated_bytes", static_cast<int64_t>(now.allocated)},
                      {"free_bytes", static_cast<int64_t>(now.free)},
                      {"max_tokens", static_cast<int64_t>(limits.max_tokens)},
                      {"upload_ms", ms.count()}});
        logger->info("models", "attention selected",
                     {{"device", device.id()},
                      {"decode", m->decode_kernel_ ? "decode" : "tiled"},
                      {"split_kv_chunk", static_cast<int64_t>(m->split_.chunk)},
                      {"split_kv_max_splits", static_cast<int64_t>(m->split_.max_splits)},
                      {"prefill", "tiled"},
                      {"wanted", m->decode_kernel_ ? "auto" : "tiled"}});
    }
    return m;
}

// Chooses the INT4 kernels before the memory plan is made: the scratch memory depends on them.
Status GpuLlamaModel::select_q4(const ops::OpsRegistry& registry,
                                const ops::SelectOptions& options) {
    ULIE_ASSIGN_OR_RETURN(q4_, ops::choose_q4(registry, device_->caps(), device_->id(), options));
    if (options.logger != nullptr) {
        options.logger->info("models", "INT4 kernels selected",
                             {{"device", device_->id()},
                              {"few_rows", std::string(q4_.kernel(1))},
                              {"many_rows", std::string(q4_.many)},
                              {"few_rows_max", static_cast<int64_t>(q4_.direct_rows)},
                              {"most_rows", std::string(q4_.kernel(ops::kQ4NoLimit))}});
    }
    return {};
}

// Decides whether decode steps use graphs, and logs it with the reason.
void GpuLlamaModel::select_decode_graphs(DecodeGraphs wanted, Logger* logger) {
    logger_ = logger;
    break_capture_ = wanted == DecodeGraphs::kBrokenCapture;
    const bool hip = device_->kind() == ops::DeviceKind::kHip;
    const char* reason = "asked for";
    graph_stats_.enabled = wanted != DecodeGraphs::kOff;
    if (!decode_kernel_) {
        graph_stats_.enabled = false;
        reason = "the decode attention kernel is off";
    } else if (wanted == DecodeGraphs::kAuto) {
        graph_stats_.enabled = !hip;
        reason = hip ? "not tested on an AMD card yet" : "default";
    }
    if (logger != nullptr) {
        logger->info("models", "decode graphs selected",
                     {{"device", device_->id()},
                      {"graphs", graph_stats_.enabled ? "on" : "off"},
                      {"reason", reason}});
    }
}

Result<float*> GpuLlamaModel::alloc_floats(std::size_t floats) {
    ULIE_ASSIGN_OR_RETURN(ops::Buffer b, device_->alloc(std::max<std::size_t>(floats, 1) * 4));
    auto* p = static_cast<float*>(b.data());
    buffers_.push_back(std::move(b));
    return p;
}

// Copies a tensor to a new device buffer as FP32.
Result<const float*> GpuLlamaModel::upload(const HostTensor& t, std::size_t floats) {
    ULIE_ASSIGN_OR_RETURN(float* p, alloc_floats(floats));
    if (t.info.dtype == DType::kF32) {
        ULIE_RETURN_IF_ERROR(device_->copy_to_device(buffers_.back(), 0, t.bytes.data(),
                                                     floats * sizeof(float), nullptr));
    } else {
        std::vector<float> wide(floats);
        ULIE_RETURN_IF_ERROR(cpu::convert_tensor_to_f32(t.info, t.bytes, wide));
        ULIE_RETURN_IF_ERROR(device_->copy_to_device(buffers_.back(), 0, wide.data(),
                                                     floats * sizeof(float), nullptr));
    }
    t.release();
    weight_bytes_ += floats * sizeof(float);
    return static_cast<const float*>(p);
}

// Converts a tensor to the 16-bit weight type in chunks and copies them to a new device buffer.
// FP16 refuses a finite value that would become infinity.
Result<const uint16_t*> GpuLlamaModel::upload16(const HostTensor& t, std::size_t floats) {
    ULIE_ASSIGN_OR_RETURN(ops::Buffer b,
                          device_->alloc(std::max<std::size_t>(floats, 1) * sizeof(uint16_t)));
    const auto* p = static_cast<const uint16_t*>(b.data());
    buffers_.push_back(std::move(b));
    std::vector<uint16_t> bits(std::min(floats, kUploadChunk));
    for (std::size_t at = 0; at < floats; at += kUploadChunk) {
        const std::size_t len = std::min(kUploadChunk, floats - at);
        ULIE_RETURN_IF_ERROR(cpu::convert_tensor_to_half(t.info, t.part(at, len), half_dtype_,
                                                         std::span(bits).first(len)));
        ULIE_RETURN_IF_ERROR(device_->copy_to_device(buffers_.back(), at * sizeof(uint16_t),
                                                     bits.data(), len * sizeof(uint16_t), nullptr));
        t.release();
    }
    weight_bytes_ += floats * sizeof(uint16_t);
    return p;
}

// Quantises a [rows, cols] tensor to INT8 groups, some rows at a time, and copies it to new device
// buffers.
Result<GpuLlamaModel::Weight> GpuLlamaModel::upload_q8(const HostTensor& t, std::size_t rows,
                                                       std::size_t cols) {
    const std::size_t stride = q8_stride(cols);
    const std::size_t groups = stride / kQ8GroupSize;
    ULIE_ASSIGN_OR_RETURN(ops::Buffer q, device_->alloc(rows * stride));
    ULIE_ASSIGN_OR_RETURN(ops::Buffer scale, device_->alloc(rows * groups * sizeof(uint16_t)));
    const std::size_t step = std::clamp<std::size_t>(kUploadChunk / cols, 1, rows);
    std::vector<float> wide(step * cols);
    std::vector<int8_t> q_host(step * stride);
    std::vector<uint16_t> scale_host(step * groups);
    for (std::size_t at = 0; at < rows; at += step) {
        const std::size_t n = std::min(step, rows - at);
        const auto x = std::span(wide).first(n * cols);
        const auto qs = std::span(q_host).first(n * stride);
        const auto ss = std::span(scale_host).first(n * groups);
        ULIE_RETURN_IF_ERROR(cpu::convert_tensor_to_f32(t.info, t.part(at * cols, n * cols), x));
        if (const Status s = quantize_q8(x, n, cols, qs, ss); !s.ok()) {
            return Status(s.code(), t.info.name + ": " + std::string(s.message()));
        }
        ULIE_RETURN_IF_ERROR(
            device_->copy_to_device(q, at * stride, qs.data(), qs.size_bytes(), nullptr));
        ULIE_RETURN_IF_ERROR(device_->copy_to_device(scale, at * groups * sizeof(uint16_t),
                                                     ss.data(), ss.size_bytes(), nullptr));
        t.release();
    }
    Weight w;
    w.q8 = static_cast<const int8_t*>(q.data());
    w.q8_scale = static_cast<const uint16_t*>(scale.data());
    weight_bytes_ += (rows * stride) + (rows * groups * sizeof(uint16_t));
    buffers_.push_back(std::move(q));
    buffers_.push_back(std::move(scale));
    return w;
}

// Copies an INT4 weight to one new device buffer: the codes, the scales, the zero points.
Result<GpuLlamaModel::Weight> GpuLlamaModel::upload_q4(const PackedQ4& p) {
    const std::size_t codes = p.codes.size();  // whole units of 16 bytes, so the scales are aligned
    const std::size_t scales = p.scales.size() * sizeof(uint16_t);
    ULIE_ASSIGN_OR_RETURN(ops::Buffer b, device_->alloc(codes + scales + p.zeros.size()));
    ULIE_RETURN_IF_ERROR(device_->copy_to_device(b, 0, p.codes.data(), codes, nullptr));
    ULIE_RETURN_IF_ERROR(device_->copy_to_device(b, codes, p.scales.data(), scales, nullptr));
    if (!p.zeros.empty()) {
        ULIE_RETURN_IF_ERROR(
            device_->copy_to_device(b, codes + scales, p.zeros.data(), p.zeros.size(), nullptr));
    }
    const auto* at = static_cast<const uint8_t*>(b.data());
    Weight w;
    w.q4 = {.codes = at,
            .scales = reinterpret_cast<const uint16_t*>(at + codes),
            .zeros = p.zeros.empty() ? nullptr : at + codes + scales,
            .scale_type = p.scale_type,
            .n = p.rows,
            .k = p.cols,
            .stride = p.stride,
            .group = p.group};
    weight_bytes_ += b.size();
    buffers_.push_back(std::move(b));
    return w;
}

Status GpuLlamaModel::upload_weights(const TensorReader& read, std::span<const float> inv_freq) {
    const cpu::LayerShape& s = shape_;
    const auto vocab = static_cast<std::size_t>(config_.vocab_size);
    const std::size_t q_dim = s.heads * s.head_dim;
    const std::size_t kv_dim = s.kv_heads * s.head_dim;
    // A norm or bias: always FP32.
    const auto small = [&](const std::string& name, std::size_t n) -> Result<const float*> {
        ULIE_ASSIGN_OR_RETURN(const HostTensor t, read(name, 1, n));
        return upload(t, n);
    };
    // A projection, embedding or LM head [rows, cols] in storage type `dtype`.
    const auto large = [&](const std::string& name, std::size_t rows, std::size_t cols,
                           DType dtype) -> Result<Weight> {
        ULIE_ASSIGN_OR_RETURN(const HostTensor t, read(name, rows, cols));
        if (t.q4) {
            return upload_q4(*t.q4);
        }
        if (dtype == DType::kI8) {
            return upload_q8(t, rows, cols);
        }
        Weight w;
        if (dtype == DType::kF32) {
            ULIE_ASSIGN_OR_RETURN(w.f32, upload(t, rows * cols));
        } else {  // with kI4: a projection that the checkpoint left unquantised
            ULIE_ASSIGN_OR_RETURN(w.half, upload16(t, rows * cols));
        }
        return w;
    };
    const DType table =
        weight_dtype_ == DType::kI8 || weight_dtype_ == DType::kI4 ? half_dtype_ : weight_dtype_;
    ULIE_ASSIGN_OR_RETURN(embed_, large("model.embed_tokens.weight", vocab, s.hidden, table));
    if (config_.tie_word_embeddings) {
        lm_head_ = embed_;  // tied embeddings: one copy
    } else {
        ULIE_ASSIGN_OR_RETURN(lm_head_, large("lm_head.weight", vocab, s.hidden, table));
    }
    ULIE_ASSIGN_OR_RETURN(final_norm_, small("model.norm.weight", s.hidden));
    HostTensor freq;
    freq.bytes = std::as_bytes(inv_freq);
    ULIE_ASSIGN_OR_RETURN(inv_freq_, upload(freq, inv_freq.size()));
    for (int64_t i = 0; i < config_.num_hidden_layers; ++i) {
        const std::string layer = "model.layers." + std::to_string(i) + ".";
        const std::string attn = layer + "self_attn.";
        const std::string mlp = layer + "mlp.";
        cpu::LayerWeights d;
        Projections p;
        ULIE_ASSIGN_OR_RETURN(d.input_norm, small(layer + "input_layernorm.weight", s.hidden));
        ULIE_ASSIGN_OR_RETURN(p.q, large(attn + "q_proj.weight", q_dim, s.hidden, weight_dtype_));
        ULIE_ASSIGN_OR_RETURN(p.k, large(attn + "k_proj.weight", kv_dim, s.hidden, weight_dtype_));
        ULIE_ASSIGN_OR_RETURN(p.v, large(attn + "v_proj.weight", kv_dim, s.hidden, weight_dtype_));
        ULIE_ASSIGN_OR_RETURN(p.o, large(attn + "o_proj.weight", s.hidden, q_dim, weight_dtype_));
        if (config_.attention_bias) {
            ULIE_ASSIGN_OR_RETURN(d.q_bias, small(attn + "q_proj.bias", q_dim));
            ULIE_ASSIGN_OR_RETURN(d.k_bias, small(attn + "k_proj.bias", kv_dim));
            ULIE_ASSIGN_OR_RETURN(d.v_bias, small(attn + "v_proj.bias", kv_dim));
        }
        if (config_.o_proj_bias) {
            ULIE_ASSIGN_OR_RETURN(d.o_bias, small(attn + "o_proj.bias", s.hidden));
        }
        if (config_.qk_norm) {
            ULIE_ASSIGN_OR_RETURN(d.q_norm, small(attn + "q_norm.weight", s.head_dim));
            ULIE_ASSIGN_OR_RETURN(d.k_norm, small(attn + "k_norm.weight", s.head_dim));
        }
        ULIE_ASSIGN_OR_RETURN(d.post_norm,
                              small(layer + "post_attention_layernorm.weight", s.hidden));
        ULIE_ASSIGN_OR_RETURN(
            p.gate, large(mlp + "gate_proj.weight", s.intermediate, s.hidden, weight_dtype_));
        ULIE_ASSIGN_OR_RETURN(
            p.up, large(mlp + "up_proj.weight", s.intermediate, s.hidden, weight_dtype_));
        ULIE_ASSIGN_OR_RETURN(
            p.down, large(mlp + "down_proj.weight", s.hidden, s.intermediate, weight_dtype_));
        layers_.push_back(d);
        projections_.push_back(p);
    }
    return {};
}

template <typename T>
Result<T*> GpuLlamaModel::alloc_raw(std::size_t n) {
    ULIE_ASSIGN_OR_RETURN(ops::Buffer b, device_->alloc(n * sizeof(T)));
    auto* p = static_cast<T*>(b.data());
    buffers_.push_back(std::move(b));
    return p;
}

// The paged KV pool, the CPU layout (D30) per layer, in FP32 or int8 (ST2).
Status GpuLlamaModel::allocate_kv() {
    const cpu::LayerShape& s = shape_;
    const std::size_t rows = limits_.num_blocks * limits_.block_size * s.kv_heads;
    for (std::size_t layer = 0; layer < layers_.size(); ++layer) {
        ulie::gpu::PagedKvView view{.num_blocks = limits_.num_blocks,
                                    .block_size = limits_.block_size,
                                    .kv_heads = s.kv_heads,
                                    .head_dim = s.head_dim};
        if (kv_dtype_ == DType::kI8) {
            ULIE_ASSIGN_OR_RETURN(view.k16, alloc_raw<uint16_t>(rows * s.head_dim));
            ULIE_ASSIGN_OR_RETURN(view.v8, alloc_raw<int8_t>(rows * s.head_dim));
            ULIE_ASSIGN_OR_RETURN(view.v_scale, alloc_floats(rows));
            kv_bytes_ += limits_.num_blocks * limits_.block_size *
                         ulie::cpu::PagedKvInt8Layer::token_bytes(s.kv_heads, s.head_dim);
        } else {
            ULIE_ASSIGN_OR_RETURN(view.k, alloc_floats(rows * s.head_dim));
            ULIE_ASSIGN_OR_RETURN(view.v, alloc_floats(rows * s.head_dim));
            kv_bytes_ += 2 * rows * s.head_dim * sizeof(float);
        }
        kv_.push_back(view);
    }
    return {};
}

// Whether some projection is stored in 16 bits, so that its input is rounded for GemmEx.
bool GpuLlamaModel::has_half_projection() const noexcept {
    return std::ranges::any_of(projections_, [](const Projections& p) {
        return std::ranges::any_of(std::array{&p.q, &p.k, &p.v, &p.o, &p.gate, &p.up, &p.down},
                                   [](const Weight* w) { return w->half != nullptr; });
    });
}

// The memory plan has its own copy of this formula, because it builds without a GPU.
static_assert(int4_tile_values(33, 9728) == ulie::gpu::q4_tile_values(33, 9728) &&
              int4_tile_values(1, 1) == ulie::gpu::q4_tile_values(1, 1) &&
              int4_tile_values(2048, 4865) == ulie::gpu::q4_tile_values(2048, 4865));

Status GpuLlamaModel::allocate_step_buffers() {
    const cpu::LayerShape& s = shape_;
    const GpuModelLimits& lim = limits_;
    const std::size_t t = lim.max_tokens;
    const auto vocab = static_cast<std::size_t>(config_.vocab_size);

    ULIE_RETURN_IF_ERROR(allocate_kv());
    hidden_buffer_ = buffers_.size();
    ULIE_ASSIGN_OR_RETURN(hidden_, alloc_floats(t * s.hidden));
    ULIE_ASSIGN_OR_RETURN(normed_, alloc_floats(t * s.hidden));
    ULIE_ASSIGN_OR_RETURN(q_, alloc_floats(t * s.heads * s.head_dim));
    ULIE_ASSIGN_OR_RETURN(k_, alloc_floats(t * s.kv_heads * s.head_dim));
    ULIE_ASSIGN_OR_RETURN(v_, alloc_floats(t * s.kv_heads * s.head_dim));
    ULIE_ASSIGN_OR_RETURN(attn_, alloc_floats(t * s.heads * s.head_dim));
    ULIE_ASSIGN_OR_RETURN(proj_, alloc_floats(t * s.hidden));
    ULIE_ASSIGN_OR_RETURN(gate_, alloc_floats(t * s.intermediate));
    ULIE_ASSIGN_OR_RETURN(up_, alloc_floats(t * s.intermediate));
    ULIE_ASSIGN_OR_RETURN(picked_, alloc_floats(lim.max_seqs * s.hidden));
    // The widest input of a projection.
    const std::size_t widest = std::max({s.hidden, s.heads * s.head_dim, s.intermediate});
    if (weight_dtype_ != DType::kF32) {
        // Activations in 16 bits: the LM-head rows and the inputs of 16-bit projections for GemmEx,
        // the inputs of INT4 projections for q4_tensor_core, which wants whole tiles.
        a16_values_ = std::max(has_half_projection() ? t * widest : 0, lim.max_seqs * s.hidden);
        if (weight_dtype_ == DType::kI4 && q4_.uses(ops::kQ4TensorCore, t)) {
            a16_values_ = std::max(a16_values_, ulie::gpu::q4_tile_values(t, widest));
        }
        if (weight_dtype_ == DType::kI4 && q4_.uses(ops::kQ4WidenBf16, t)) {
            a16_values_ = std::max(a16_values_, t * widest);
        }
        ULIE_ASSIGN_OR_RETURN(a16_, alloc_raw<uint16_t>(a16_values_));
    }
    if ((weight_dtype_ == DType::kI8 && t > kQ8DirectTokens) ||
        (weight_dtype_ == DType::kI4 &&
         (q4_.uses(ops::kQ4Widen, t) || q4_.uses(ops::kQ4WidenBf16, t)))) {
        wide_floats_ = std::max(ulie::gpu::kWidenFloats, widest);
        ULIE_ASSIGN_OR_RETURN(wide_, alloc_floats(wide_floats_));
    }
    logits_buffer_ = buffers_.size();
    ULIE_ASSIGN_OR_RETURN(logits_, alloc_floats(lim.max_seqs * vocab));
    {
        ULIE_ASSIGN_OR_RETURN(float* z, alloc_floats(t));  // int32 zeros, same size as floats
        const std::vector<int32_t> zeros(t, 0);
        ULIE_RETURN_IF_ERROR(device_->copy_to_device(buffers_.back(), 0, zeros.data(),
                                                     t * sizeof(int32_t), nullptr));
        zero_ids_ = reinterpret_cast<int32_t*>(z);
    }

    // Step inputs: one block, fixed offsets, filled by one copy per step.
    InputLayout& L = layout_;
    std::size_t at = 0;
    const auto section = [&at](std::size_t bytes) {
        const std::size_t here = at;
        at = align_up(at + bytes);
        return here;
    };
    L.ids = section(t * sizeof(int32_t));
    L.positions = section(t * sizeof(int32_t));
    L.token_seq = section(t * sizeof(int32_t));
    L.logit_tokens = section(lim.max_seqs * sizeof(int32_t));
    L.indptr = section((lim.max_seqs + 1) * sizeof(int32_t));
    L.indices = section(lim.max_seqs * lim.max_blocks_per_seq * sizeof(int32_t));
    L.slots = section(t * sizeof(int64_t));
    L.tiles = section(t * sizeof(ulie::gpu::PrefillTile));
    L.split_len = section(layers_.size() * sizeof(uint32_t));
    L.counters = section(kCounters * sizeof(unsigned));
    L.total = at;
    ULIE_ASSIGN_OR_RETURN(inputs_, device_->alloc(L.total));
    ULIE_ASSIGN_OR_RETURN(staging_, device_->alloc_host(L.total));
    // Logits, then the counters read back after them.
    host_counters_ = lim.max_seqs * vocab * sizeof(float);
    ULIE_ASSIGN_OR_RETURN(host_logits_,
                          device_->alloc_host(host_counters_ + (kCounters * sizeof(unsigned))));
    return {};
}

// Fills the pinned staging block from `batch` after the same checks as the CPU forward_paged,
// and cuts the tokens into prefill tiles: runs of one sequence, at most ulie::gpu::kPrefillTile
// long.
Status GpuLlamaModel::stage_inputs(const cpu::PagedBatch& batch, std::size_t& n_tiles) {
    const std::size_t n = batch.token_ids.size();
    const GpuModelLimits& lim = limits_;
    if (n == 0) {
        return Status::invalid_argument("gpu forward_paged: no tokens");
    }
    if (batch.positions.size() != n || batch.token_seq.size() != n || batch.indptr.empty()) {
        return Status::invalid_argument(
            "gpu forward_paged: token_ids, positions and token_seq differ in length, or no indptr");
    }
    const std::size_t n_seqs = batch.indptr.size() - 1;
    if (n > lim.max_tokens || n_seqs > lim.max_seqs || batch.logit_tokens.size() > lim.max_seqs ||
        batch.indices.size() > lim.max_seqs * lim.max_blocks_per_seq) {
        return Status::invalid_argument("gpu forward_paged: the step is over the model's limits");
    }
    if (static_cast<std::size_t>(batch.indptr.back()) > batch.indices.size()) {
        return Status::invalid_argument("gpu forward_paged: indptr points past indices");
    }
    const auto vocab = config_.vocab_size;
    auto* slots = host_input<int64_t>(layout_.slots);
    auto* tiles = host_input<ulie::gpu::PrefillTile>(layout_.tiles);
    n_tiles = 0;
    max_visible_ = 0;
    for (std::size_t t = 0; t < n; ++t) {
        if (batch.token_ids[t] < 0 || batch.token_ids[t] >= vocab) {
            return Status::out_of_range("gpu forward_paged: token id " +
                                        std::to_string(batch.token_ids[t]) +
                                        " is outside the vocabulary");
        }
        const int32_t row = batch.token_seq[t];
        if (row < 0 || std::cmp_greater_equal(row, n_seqs)) {
            return Status::out_of_range("gpu forward_paged: token " + std::to_string(t) +
                                        " names a bad page-table row");
        }
        const auto s = static_cast<std::size_t>(row);
        if (batch.positions[t] >= 0) {
            max_visible_ = std::max(max_visible_, static_cast<std::size_t>(batch.positions[t]) + 1);
        }
        const int32_t begin = batch.indptr[s];
        const int32_t end = batch.indptr[s + 1];
        if (begin < 0 || end < begin) {
            return Status::invalid_argument("gpu forward_paged: bad indptr");
        }
        ULIE_ASSIGN_OR_RETURN(
            slots[t], ulie::cpu::paged_slot(batch.indices.data() + begin,
                                            static_cast<std::size_t>(end - begin), lim.num_blocks,
                                            lim.block_size, batch.positions[t]));
        const bool extend = n_tiles > 0 && batch.token_seq[t - 1] == row &&
                            tiles[n_tiles - 1].n_tokens < ulie::gpu::kPrefillTile;
        if (extend) {
            ++tiles[n_tiles - 1].n_tokens;
        } else {
            tiles[n_tiles++] =
                ulie::gpu::PrefillTile{.first_token = static_cast<int32_t>(t), .n_tokens = 1};
        }
    }
    for (const int32_t row : batch.logit_tokens) {
        if (row < 0 || std::cmp_greater_equal(row, n)) {
            return Status::out_of_range("gpu forward_paged: logit token outside the batch");
        }
    }
    const auto put = [this](std::size_t offset, std::span<const int32_t> v) {
        std::memcpy(host_input<int32_t>(offset), v.data(), v.size_bytes());
    };
    put(layout_.ids, batch.token_ids);
    put(layout_.positions, batch.positions);
    put(layout_.token_seq, batch.token_seq);
    put(layout_.logit_tokens, batch.logit_tokens);
    put(layout_.indptr, batch.indptr);
    put(layout_.indices, batch.indices);
    for (std::size_t layer = 0; layer < layers_.size(); ++layer) {
        host_input<uint32_t>(layout_.split_len)[layer] =
            static_cast<uint32_t>(ulie::gpu::split_kv_len(split_, layer_keys(layer)));
    }
    std::memset(host_input<unsigned>(layout_.counters), 0, kCounters * sizeof(unsigned));
    return {};
}

// y[rows, out] = x[rows, in] * weight[out, in]^T (+ bias), as cpu::linear: the bias is first
// copied into every row of y, then the GEMM adds with beta = 1.
Status GpuLlamaModel::linear(const float* x, std::size_t rows, std::size_t in, const Weight& weight,
                             const float* bias, std::size_t out, float* y) {
    if (bias != nullptr) {
        ULIE_RETURN_IF_ERROR(
            ulie::gpu::embedding(*device_, bias, 1, out, zero_ids_, rows, y, nullptr, *stream_));
    }
    const float beta = bias != nullptr ? 1.0F : 0.0F;
    if (weight.q4.codes != nullptr) {
        return linear_q4(x, rows, weight.q4, beta, y);
    }
    if (weight.q8 != nullptr) {
        return linear_q8(x, rows, in, weight, out, beta, y);
    }
    if (weight.half != nullptr) {
        const ulie::gpu::GemmW16Args g{.m = rows,
                                       .n = out,
                                       .k = in,
                                       .a = x,
                                       .lda = in,
                                       .w = weight.half,
                                       .ldw = in,
                                       .w_dtype = half_dtype_,
                                       .beta = beta,
                                       .c = y,
                                       .ldc = out,
                                       .a16 = a16_};
        return vendor_gemm16_ ? ulie::gpu::gemm_w16_vendor(*device_, g, *stream_)
                              : ulie::gpu::gemm_w16_generic(*device_, g, *stream_);
    }
    return gemm_f32(x, rows, in, weight.f32, out, beta, y, out);
}

// y[rows, out] (row stride ldy) = x * weight^T + beta * y in FP32, vendor or generic.
Status GpuLlamaModel::gemm_f32(const float* x, std::size_t rows, std::size_t in,
                               const float* weight, std::size_t out, float beta, float* y,
                               std::size_t ldy) {
    const ops::GemmArgs g{.trans_b = true,
                          .m = rows,
                          .n = out,
                          .k = in,
                          .a = x,
                          .lda = in,
                          .b = weight,
                          .ldb = in,
                          .beta = beta,
                          .c = y,
                          .ldc = ldy};
    return vendor_gemm_ ? ulie::gpu::gemm_vendor(*device_, g, *stream_)
                        : ulie::gpu::gemm_generic(*device_, g, *stream_);
}

// INT8 weights: few tokens multiply straight from the packed rows; more tokens widen the weight
// rows to FP32 in pieces, each used by one GEMM that fills its columns of y.
Status GpuLlamaModel::linear_q8(const float* x, std::size_t rows, std::size_t in,
                                const Weight& weight, std::size_t out, float beta, float* y) {
    if (rows <= kQ8DirectTokens) {
        return ulie::gpu::gemm_q8(*device_,
                                  {.m = rows,
                                   .n = out,
                                   .k = in,
                                   .a = x,
                                   .lda = in,
                                   .w = weight.q8,
                                   .scale = weight.q8_scale,
                                   .beta = beta,
                                   .c = y,
                                   .ldc = out},
                                  *stream_);
    }
    const std::size_t stride = q8_stride(in);
    const std::size_t step = std::max<std::size_t>(ulie::gpu::kWidenFloats / in, 1);
    for (std::size_t at = 0; at < out; at += step) {
        const std::size_t n = std::min(step, out - at);
        ULIE_RETURN_IF_ERROR(ulie::gpu::dequant_q8(*device_, weight.q8 + (at * stride),
                                                   weight.q8_scale + (at * (stride / kQ8GroupSize)),
                                                   n, in, wide_, *stream_));
        ULIE_RETURN_IF_ERROR(gemm_f32(x, rows, in, wide_, n, beta, y + at, out));
    }
    return {};
}

// INT4 weights: the kernel that ops/q4_pick.h names for this number of rows.
Status GpuLlamaModel::linear_q4(const float* x, std::size_t rows,
                                const ulie::gpu::Q4Weights& weight, float beta, float* y) {
    const ulie::gpu::GemmQ4Args g{
        .m = rows, .a = x, .lda = weight.k, .w = weight, .beta = beta, .c = y, .ldc = weight.n};
    const std::string_view kernel = q4_.kernel(rows);
    if (kernel == ops::kQ4Direct) {
        return ulie::gpu::gemm_q4_direct(*device_, g, *stream_);
    }
    if (kernel == ops::kQ4TensorCore) {
        return ulie::gpu::gemm_q4_tensor_core(*device_, g, {a16_, a16_values_}, *stream_);
    }
    if (kernel == ops::kQ4WidenBf16) {
        constexpr std::size_t kPerFloat = sizeof(float) / sizeof(uint16_t);
        return ulie::gpu::gemm_q4_widen_bf16(*device_, g,
                                             {.rows = reinterpret_cast<uint16_t*>(wide_),
                                              .values = wide_floats_ * kPerFloat,
                                              .a16 = a16_,
                                              .vendor = vendor_gemm16_},
                                             *stream_);
    }
    return ulie::gpu::gemm_q4_widen(
        *device_, g, {.rows = wide_, .floats = wide_floats_, .vendor = vendor_gemm_}, *stream_);
}

// The decode attention kernel serves a step when every tile is one token (and it is not switched
// off, T27).
bool GpuLlamaModel::runs_decode_kernel(const StepShape& step) const noexcept {
    return decode_kernel_ && step.tiles == step.tokens;
}

Status GpuLlamaModel::layer_forward(std::size_t layer, const StepShape& step) {
    const std::size_t n = step.tokens;
    const cpu::LayerShape& s = shape_;
    const cpu::LayerWeights& w = layers_[layer];
    const Projections& p = projections_[layer];
    ops::Device& d = *device_;
    ops::Stream& st = *stream_;
    const std::size_t q_dim = s.heads * s.head_dim;
    const std::size_t kv_dim = s.kv_heads * s.head_dim;
    const auto* positions = device_input<const int32_t>(layout_.positions);
    auto* counters = device_input<unsigned>(layout_.counters);

    // Attention inputs: RMSNorm, q/k/v (+ bias), per-head QK RMSNorm (Qwen3), RoPE.
    ULIE_RETURN_IF_ERROR(
        ulie::gpu::rms_norm(d, hidden_, w.input_norm, normed_, n, s.hidden, s.rms_eps, st));
    ULIE_RETURN_IF_ERROR(linear(normed_, n, s.hidden, p.q, w.q_bias, q_dim, q_));
    ULIE_RETURN_IF_ERROR(linear(normed_, n, s.hidden, p.k, w.k_bias, kv_dim, k_));
    ULIE_RETURN_IF_ERROR(linear(normed_, n, s.hidden, p.v, w.v_bias, kv_dim, v_));
    if (w.q_norm != nullptr) {
        ULIE_RETURN_IF_ERROR(
            ulie::gpu::rms_norm(d, q_, w.q_norm, q_, n * s.heads, s.head_dim, s.rms_eps, st));
    }
    if (w.k_norm != nullptr) {
        ULIE_RETURN_IF_ERROR(
            ulie::gpu::rms_norm(d, k_, w.k_norm, k_, n * s.kv_heads, s.head_dim, s.rms_eps, st));
    }
    ULIE_RETURN_IF_ERROR(ulie::gpu::rope(d, q_, n, s.heads, s.head_dim, positions, inv_freq_, st));
    ULIE_RETURN_IF_ERROR(
        ulie::gpu::rope(d, k_, n, s.kv_heads, s.head_dim, positions, inv_freq_, st));

    // KV write, then causal paged attention: the decode kernel, or the prefill kernel over the
    // tiles.
    ULIE_RETURN_IF_ERROR(ulie::gpu::paged_kv_write(
        d, kv_[layer], device_input<int64_t>(layout_.slots), n, k_, v_, counters + 1, st));
    const ulie::gpu::PagedAttentionArgs args{
        .n_tokens = n,
        .n_heads = s.heads,
        .n_kv_heads = s.kv_heads,
        .head_dim = s.head_dim,
        .scale = s.attn_scale,
        .q = q_,
        .out = attn_,
        .positions = positions,
        .token_seq = device_input<const int32_t>(layout_.token_seq),
        .n_seqs = step.seqs,
        .indptr = device_input<const int32_t>(layout_.indptr),
        .indices = device_input<const int32_t>(layout_.indices),
        .window = windows_[layer]};
    if (runs_decode_kernel(step)) {
        // Split-KV when a context is longer than one chunk and the workspace holds the step.
        if (split_.chunk > 0 && n <= limits_.max_seqs) {
            ulie::gpu::SplitKvWork split = split_;
            split.split_len = device_input<const uint32_t>(layout_.split_len) + layer;
            ULIE_RETURN_IF_ERROR(ulie::gpu::paged_attention_split(
                d, args, kv_[layer], split, layer_keys(layer), counters + 2, st));
        } else {
            ULIE_RETURN_IF_ERROR(ulie::gpu::paged_attention(d, args, kv_[layer], counters + 2, st));
        }
    } else {
        ULIE_RETURN_IF_ERROR(ulie::gpu::paged_prefill_attention(
            d, args, kv_[layer], device_input<const ulie::gpu::PrefillTile>(layout_.tiles),
            step.tiles, counters + 2, st));
    }

    // o_proj (+ bias), residual; MLP: RMSNorm, down(silu(gate(x)) * up(x)), residual.
    ULIE_RETURN_IF_ERROR(linear(attn_, n, q_dim, p.o, w.o_bias, s.hidden, proj_));
    ULIE_RETURN_IF_ERROR(ulie::gpu::add(d, hidden_, proj_, hidden_, n * s.hidden, st));
    ULIE_RETURN_IF_ERROR(
        ulie::gpu::rms_norm(d, hidden_, w.post_norm, normed_, n, s.hidden, s.rms_eps, st));
    ULIE_RETURN_IF_ERROR(linear(normed_, n, s.hidden, p.gate, nullptr, s.intermediate, gate_));
    ULIE_RETURN_IF_ERROR(linear(normed_, n, s.hidden, p.up, nullptr, s.intermediate, up_));
    ULIE_RETURN_IF_ERROR(ulie::gpu::silu_mul(d, gate_, up_, gate_, n * s.intermediate, st));
    ULIE_RETURN_IF_ERROR(linear(gate_, n, s.intermediate, p.down, nullptr, s.hidden, proj_));
    return ulie::gpu::add(d, hidden_, proj_, hidden_, n * s.hidden, st);
}

// Copies the residual stream of n tokens to the host and hands it to `trace`.
Status GpuLlamaModel::trace_hidden(const cpu::TraceFn* trace, cpu::TracePoint point, int layer,
                                   std::size_t n) {
    if (trace == nullptr) {
        return {};
    }
    const std::size_t floats = n * shape_.hidden;
    trace_rows_.resize(floats);
    ULIE_RETURN_IF_ERROR(device_->copy_to_host(trace_rows_.data(), buffers_[hidden_buffer_], 0,
                                               floats * sizeof(float), stream_.get()));
    ULIE_RETURN_IF_ERROR(stream_->synchronize());
    (*trace)(point, layer, trace_rows_, n);
    return {};
}

Status GpuLlamaModel::copy_kv_block(int32_t src, int32_t dst) {
    if (src < 0 || dst < 0) {
        return Status::out_of_range("gpu model: copy_kv_block id outside the pool");
    }
    for (const ulie::gpu::PagedKvView& layer : kv_) {
        ULIE_RETURN_IF_ERROR(
            ulie::gpu::paged_kv_copy_block(*device_, layer, static_cast<std::size_t>(src),
                                           static_cast<std::size_t>(dst), *stream_));
    }
    return {};
}

// Queues one staged step: the input copy, the forward pass, and the copies of the logits and the
// counters to pinned host memory. Depends on nothing but `step`, the model and device memory, so
// it runs eagerly or under graph capture alike (D29). `trace` (eager only) waits for the stream.
Status GpuLlamaModel::queue_step(const StepShape& step, const cpu::TraceFn* trace) {
    const auto vocab = static_cast<std::size_t>(config_.vocab_size);
    const std::size_t n = step.tokens;
    const std::size_t rows = step.logit_rows;
    ops::Device& d = *device_;
    ops::Stream& st = *stream_;
    // Queued: the staging block is not touched again before the synchronize at the end.
    ULIE_RETURN_IF_ERROR(d.copy_to_device(inputs_, 0, staging_.data(), layout_.total, &st));

    auto* counters = device_input<unsigned>(layout_.counters);
    if (embed_.half != nullptr) {
        ULIE_RETURN_IF_ERROR(ulie::gpu::embedding_w16(
            d, embed_.half, half_dtype_, vocab, shape_.hidden,
            device_input<const int32_t>(layout_.ids), n, hidden_, counters, st));
    } else {
        ULIE_RETURN_IF_ERROR(ulie::gpu::embedding(d, embed_.f32, vocab, shape_.hidden,
                                                  device_input<const int32_t>(layout_.ids), n,
                                                  hidden_, counters, st));
    }
    ULIE_RETURN_IF_ERROR(trace_hidden(trace, cpu::TracePoint::kEmbedding, -1, n));
    for (std::size_t layer = 0; layer < layers_.size(); ++layer) {
        ULIE_RETURN_IF_ERROR(layer_forward(layer, step));
        ULIE_RETURN_IF_ERROR(
            trace_hidden(trace, cpu::TracePoint::kLayerOutput, static_cast<int>(layer), n));
    }
    ULIE_RETURN_IF_ERROR(ulie::gpu::rms_norm(d, hidden_, final_norm_, hidden_, n, shape_.hidden,
                                             shape_.rms_eps, st));
    ULIE_RETURN_IF_ERROR(trace_hidden(trace, cpu::TracePoint::kFinalNorm, -1, n));
    if (rows > 0) {
        // Gather the wanted rows (the embedding op over the hidden states as a table), then the
        // LM head over them only, as one GEMM.
        ULIE_RETURN_IF_ERROR(ulie::gpu::embedding(d, hidden_, n, shape_.hidden,
                                                  device_input<const int32_t>(layout_.logit_tokens),
                                                  rows, picked_, nullptr, st));
        ULIE_RETURN_IF_ERROR(
            linear(picked_, rows, shape_.hidden, lm_head_, nullptr, vocab, logits_));
        ULIE_RETURN_IF_ERROR(d.copy_to_host(host_logits_.data(), buffers_[logits_buffer_], 0,
                                            rows * vocab * sizeof(float), &st));
    }
    std::byte* host_counters = static_cast<std::byte*>(host_logits_.data()) + host_counters_;
    return d.copy_to_host(host_counters, inputs_, layout_.counters, kCounters * sizeof(unsigned),
                          &st);
}

// The graph of `step`, captured at the shape's kCaptureAtUse-th use; null before that.
Result<ulie::gpu::StepGraph*> GpuLlamaModel::graph_for(const StepShape& step) {
    const auto older = [](const CachedGraph& a, const CachedGraph& b) {
        return a.last_used < b.last_used;
    };
    ++graph_clock_;
    auto entry = std::find_if(graphs_.begin(), graphs_.end(),
                              [&step](const CachedGraph& g) { return g.shape == step; });
    if (entry == graphs_.end()) {
        if (graphs_.size() == kMaxShapes) {
            graphs_.erase(std::min_element(graphs_.begin(), graphs_.end(), older));
        }
        entry = graphs_.insert(graphs_.end(), CachedGraph{.shape = step});
    }
    entry->last_used = graph_clock_;
    if (entry->graph != nullptr || ++entry->uses < kCaptureAtUse) {
        return entry->graph.get();
    }
    std::vector<CachedGraph*> live;
    for (CachedGraph& g : graphs_) {
        if (g.graph != nullptr) {
            live.push_back(&g);
        }
    }
    if (live.size() == kMaxGraphs) {
        // Safe to destroy: every step waits for the stream before it returns.
        CachedGraph* oldest = *std::min_element(
            live.begin(), live.end(),
            [&older](const CachedGraph* a, const CachedGraph* b) { return older(*a, *b); });
        oldest->graph.reset();
        oldest->uses = 0;
    }
    ULIE_ASSIGN_OR_RETURN(entry->graph,
                          ulie::gpu::capture_graph(*device_, *stream_, [&]() -> Status {
                              ULIE_RETURN_IF_ERROR(queue_step(step, nullptr));
                              return break_capture_ ? stream_->synchronize() : Status{};
                          }));
    ++graph_stats_.captured;
    return entry->graph.get();
}

// Queues `step` from its graph. False when it has none yet, or when graphs just failed (logged,
// and switched off for good: the next capture would most likely fail the same way). Nothing of
// the step is queued then, so the caller runs it eagerly.
bool GpuLlamaModel::queue_from_graph(const StepShape& step) {
    Result<ulie::gpu::StepGraph*> graph = graph_for(step);
    if (graph.ok() && *graph == nullptr) {
        return false;
    }
    const Status launched = graph.ok() ? (*graph)->launch(*stream_) : graph.status();
    if (launched.ok()) {
        ++graph_stats_.launches;
        return true;
    }
    graph_stats_.enabled = false;
    graphs_.clear();
    if (logger_ != nullptr) {
        logger_->warn("models", "decode graphs failed; decode steps run eagerly",
                      {{"device", device_->id()},
                       {"tokens", static_cast<int64_t>(step.tokens)},
                       {"reason", std::string(launched.message())}});
    }
    return false;
}

Status GpuLlamaModel::forward_paged(const cpu::PagedBatch& batch, std::span<float> logits,
                                    const cpu::TraceFn* trace) {
    const auto vocab = static_cast<std::size_t>(config_.vocab_size);
    const std::size_t rows = batch.logit_tokens.size();
    if (logits.size() != rows * vocab) {
        return Status::invalid_argument("gpu forward_paged: logits buffer has " +
                                        std::to_string(logits.size()) + " floats, want " +
                                        std::to_string(rows * vocab));
    }
    StepShape step{.tokens = batch.token_ids.size(), .logit_rows = rows};
    ULIE_RETURN_IF_ERROR(stage_inputs(batch, step.tiles));
    step.seqs = batch.indptr.size() - 1;
    step.splits = ulie::gpu::split_kv_count(split_, max_visible_);

    const bool use_graph = graph_stats_.enabled && trace == nullptr && runs_decode_kernel(step);
    if (!use_graph || !queue_from_graph(step)) {
        ULIE_RETURN_IF_ERROR(queue_step(step, trace));
    }
    ULIE_RETURN_IF_ERROR(stream_->synchronize());
    unsigned bad[kCounters] = {};
    std::memcpy(bad, static_cast<std::byte*>(host_logits_.data()) + host_counters_, sizeof(bad));
    if (bad[0] + bad[1] + bad[2] != 0) {
        // The host checks above make this a kernel or page-table bug, never a bad request.
        return Status::internal("gpu forward_paged: the kernels flagged " + std::to_string(bad[0]) +
                                " bad ids, " + std::to_string(bad[1]) + " bad slots, " +
                                std::to_string(bad[2]) + " bad tokens");
    }
    std::memcpy(logits.data(), host_logits_.data(), logits.size_bytes());
    return {};
}

}  // namespace ulie::models::gpu
