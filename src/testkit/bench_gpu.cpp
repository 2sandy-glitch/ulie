// SPDX-License-Identifier: Apache-2.0
// testkit/bench_gpu.cpp: GPU probes, kernel timings and the GPU engine runner for `ulie bench`.

#include "testkit/bench_gpu.h"

#include <chrono>
#include <cstddef>
#include <utility>
#include <vector>

#include "engine/gpu/gpu_model_runner.h"
#include "gpu_ops.h"
#include "models/int4_checkpoint.h"
#include "ops/gemm_args.h"
#include "ops/q4_pick.h"
#include "ulie/dtype.h"

namespace ulie::testkit {

namespace {

using Seconds = std::chrono::duration<double>;

// Runs `launch` once to warm up, then `iterations` times, and returns the seconds per run.
template <typename Launch>
Result<double> time_runs(ops::Stream& stream, int iterations, Launch launch) {
    ULIE_RETURN_IF_ERROR(launch());
    ULIE_RETURN_IF_ERROR(stream.synchronize());
    const auto start = std::chrono::steady_clock::now();
    for (int i = 0; i < iterations; ++i) {
        ULIE_RETURN_IF_ERROR(launch());
    }
    ULIE_RETURN_IF_ERROR(stream.synchronize());
    const Seconds elapsed = std::chrono::steady_clock::now() - start;
    return elapsed.count() / iterations;
}

// Device buffers of `count` floats each, set to 0.5 (finite inputs for every op).
Result<std::vector<ops::Buffer>> filled(ops::Device& device, std::size_t buffers,
                                        std::size_t count) {
    std::vector<float> host(count, 0.5F);
    std::vector<ops::Buffer> out;
    for (std::size_t i = 0; i < buffers; ++i) {
        ULIE_ASSIGN_OR_RETURN(ops::Buffer b, device.alloc(count * sizeof(float)));
        ULIE_RETURN_IF_ERROR(
            device.copy_to_device(b, 0, host.data(), count * sizeof(float), nullptr));
        out.push_back(std::move(b));
    }
    return out;
}

float* f(const ops::Buffer& b) {
    return static_cast<float*>(b.data());
}

// Bytes per weight as a GPU model of this storage type holds them.
WeightBytes stored_bytes(DType dtype, const models::CheckpointConfig& checkpoint) {
    if (dtype == DType::kI8) {  // groups of 32 with an FP16 scale
        return {.projections = 34.0 / 32.0, .tables = 2.0};
    }
    if (dtype == DType::kI4 && checkpoint.int4) {
        const int64_t group = checkpoint.int4->group_size;  // 0: a whole row, of about this length
        return {.projections = int4_weight_bytes(
                    static_cast<double>(group > 0 ? group : checkpoint.model.hidden_size),
                    checkpoint.int4->symmetric),
                .tables = 2.0};
    }
    const auto each = static_cast<double>(dtype_size(dtype));
    return {.projections = each, .tables = each};
}

}  // namespace

Result<double> gpu_copy_bandwidth(ops::Device& device) {
    constexpr std::size_t kBytes = std::size_t{256} << 20;
    ULIE_ASSIGN_OR_RETURN(ops::Buffer src, device.alloc(kBytes));
    ULIE_ASSIGN_OR_RETURN(ops::Buffer dst, device.alloc(kBytes));
    ULIE_ASSIGN_OR_RETURN(std::unique_ptr<ops::Stream> stream, device.create_stream());
    ULIE_ASSIGN_OR_RETURN(const double seconds, time_runs(*stream, 3, [&] {
                              return gpu::copy_device(device, dst.data(), src.data(), kBytes,
                                                      *stream);
                          }));
    return 2.0 * static_cast<double>(kBytes) / seconds / 1e9;
}

Result<double> gpu_gemm_tflops(ops::Device& device, std::string* which) {
    constexpr std::size_t kN = 4096;
    ULIE_ASSIGN_OR_RETURN(std::vector<ops::Buffer> m, filled(device, 3, kN * kN));
    ULIE_ASSIGN_OR_RETURN(std::unique_ptr<ops::Stream> stream, device.create_stream());
    const ops::GemmArgs g{.m = kN,
                          .n = kN,
                          .k = kN,
                          .alpha = 1.0F,
                          .a = f(m[0]),
                          .lda = kN,
                          .b = f(m[1]),
                          .ldb = kN,
                          .beta = 0.0F,
                          .c = f(m[2]),
                          .ldc = kN};
    // The vendor GEMM when it loaded (kUnsupported otherwise), as the model picks it (T21).
    bool vendor = gpu::gemm_vendor(device, g, *stream).ok();
    ULIE_RETURN_IF_ERROR(stream->synchronize());
    *which = vendor ? (device.kind() == ops::DeviceKind::kHip ? "hipblas" : "cublas") : "generic";
    ULIE_ASSIGN_OR_RETURN(const double seconds, time_runs(*stream, 5, [&] {
                              return vendor ? gpu::gemm_vendor(device, g, *stream)
                                            : gpu::gemm_generic(device, g, *stream);
                          }));
    const double flops = 2.0 * static_cast<double>(kN) * kN * kN;
    return flops / seconds / 1e12;
}

Result<double> gpu_kernel_bandwidth(ops::Device& device, std::string_view op) {
    constexpr std::size_t kCount = std::size_t{64} << 20;
    constexpr std::size_t kRow = 4096;
    ULIE_ASSIGN_OR_RETURN(std::vector<ops::Buffer> b, filled(device, 3, kCount));
    ULIE_ASSIGN_OR_RETURN(std::unique_ptr<ops::Stream> stream, device.create_stream());
    double bytes = 0;
    Result<double> seconds = Status::invalid_argument("unknown op for the kernel bench");
    if (op == "add") {
        bytes = 3.0 * kCount * sizeof(float);
        seconds = time_runs(*stream, 10, [&] {
            return gpu::add(device, f(b[0]), f(b[1]), f(b[2]), kCount, *stream);
        });
    } else if (op == "silu_mul") {
        bytes = 3.0 * kCount * sizeof(float);
        seconds = time_runs(*stream, 10, [&] {
            return gpu::silu_mul(device, f(b[0]), f(b[1]), f(b[2]), kCount, *stream);
        });
    } else if (op == "rms_norm") {
        bytes = 2.0 * kCount * sizeof(float);  // the weight row stays in cache
        seconds = time_runs(*stream, 10, [&] {
            return gpu::rms_norm(device, f(b[0]), f(b[1]), f(b[2]), kCount / kRow, kRow, 1e-6F,
                                 *stream);
        });
    }
    ULIE_RETURN_IF_ERROR(seconds.status());
    return bytes / *seconds / 1e9;
}

Result<Q4GemmBench> Q4GemmBench::create(ops::Device& device, std::size_t max_rows) {
    constexpr std::size_t kGroups = kInputs / kGroup;
    Q4GemmBench b(device);
    ULIE_ASSIGN_OR_RETURN(b.stream_, device.create_stream());
    // Every byte of a code pair and every zero point occurs; the time does not depend on them.
    std::vector<uint8_t> codes(kOutputs * kInputs / 2);
    for (std::size_t i = 0; i < codes.size(); ++i) {
        codes[i] = static_cast<uint8_t>((i * 37) % 256);
    }
    std::vector<uint8_t> zeros(kOutputs * kGroups);
    for (std::size_t i = 0; i < zeros.size(); ++i) {
        zeros[i] = static_cast<uint8_t>(i % 16);
    }
    const std::vector<uint16_t> scales(kOutputs * kGroups, f32_to_f16_bits(0.01F));
    const std::vector<float> a(max_rows * kInputs, 0.5F);
    const auto put = [&](const void* host, std::size_t bytes) -> Result<const void*> {
        ULIE_ASSIGN_OR_RETURN(ops::Buffer buffer, device.alloc(bytes));
        if (host != nullptr) {
            ULIE_RETURN_IF_ERROR(device.copy_to_device(buffer, 0, host, bytes, nullptr));
        }
        b.buffers_.push_back(std::move(buffer));
        return static_cast<const void*>(b.buffers_.back().data());
    };
    ULIE_ASSIGN_OR_RETURN(const void* d_codes, put(codes.data(), codes.size()));
    ULIE_ASSIGN_OR_RETURN(const void* d_scales, put(scales.data(), scales.size() * 2));
    ULIE_ASSIGN_OR_RETURN(const void* d_zeros, put(zeros.data(), zeros.size()));
    ULIE_ASSIGN_OR_RETURN(const void* d_a, put(a.data(), a.size() * sizeof(float)));
    b.args_.w = {.codes = static_cast<const uint8_t*>(d_codes),
                 .scales = static_cast<const uint16_t*>(d_scales),
                 .zeros = static_cast<const uint8_t*>(d_zeros),
                 .scale_type = DType::kF16,
                 .n = kOutputs,
                 .k = kInputs,
                 .stride = kInputs,
                 .group = kGroup};
    b.args_.a = static_cast<const float*>(d_a);
    b.args_.lda = kInputs;
    b.args_.ldc = kOutputs;
    ULIE_RETURN_IF_ERROR(put(nullptr, max_rows * kOutputs * sizeof(float)).status());
    b.args_.c = f(b.buffers_.back());
    ULIE_RETURN_IF_ERROR(put(nullptr, gpu::kWidenFloats * sizeof(float)).status());
    b.work_ = {.rows = f(b.buffers_.back()), .floats = gpu::kWidenFloats, .vendor = true};
    const std::size_t values = gpu::q4_tile_values(max_rows, kInputs);
    ULIE_RETURN_IF_ERROR(put(nullptr, values * sizeof(uint16_t)).status());
    b.tiles_ = {static_cast<uint16_t*>(b.buffers_.back().data()), values};
    // The vendor GEMM when it loaded (kUnsupported otherwise), as the model picks it (T21).
    b.args_.m = 1;
    b.work_.vendor = gpu::gemm_q4_widen(device, b.args_, b.work_, *b.stream_).ok();
    b.vendor16_ = true;
    b.vendor16_ = b.widen_bf16().ok();
    return b;
}

Status Q4GemmBench::widen_bf16() {
    return gpu::gemm_q4_widen_bf16(*device_, args_,
                                   {.rows = reinterpret_cast<uint16_t*>(work_.rows),
                                    .values = work_.floats * 2,
                                    .a16 = tiles_.data(),
                                    .vendor = vendor16_},
                                   *stream_);
}

Result<double> Q4GemmBench::seconds(std::string_view kernel, std::size_t rows) {
    args_.m = rows;
    return time_runs(*stream_, 5, [&] {
        if (kernel == ops::kQ4Direct) {
            return gpu::gemm_q4_direct(*device_, args_, *stream_);
        }
        if (kernel == ops::kQ4TensorCore) {
            return gpu::gemm_q4_tensor_core(*device_, args_, tiles_, *stream_);
        }
        if (kernel == ops::kQ4WidenBf16) {
            return widen_bf16();
        }
        return gpu::gemm_q4_widen(*device_, args_, work_, *stream_);
    });
}

Result<GpuBenchModel> make_gpu_bench_model(const std::filesystem::path& model_dir,
                                           ops::Device& device, const engine::EngineConfig& config,
                                           std::size_t max_model_len,
                                           std::span<const ops::ForcedImpl> forced_impls,
                                           std::string_view weight_dtype,
                                           std::string_view decode_graphs,
                                           std::string_view kv_dtype, Logger* log) {
    const auto bs = static_cast<std::size_t>(config.block_size);
    const models::gpu::GpuModelLimits limits{
        .max_tokens = static_cast<std::size_t>(config.scheduler.max_num_batched_tokens),
        .max_seqs = static_cast<std::size_t>(config.scheduler.max_num_seqs),
        .max_blocks_per_seq = ((max_model_len + bs - 1) / bs) + 1,
        .num_blocks = static_cast<std::size_t>(config.num_blocks),
        .block_size = bs};
    ULIE_ASSIGN_OR_RETURN(const models::CheckpointConfig checkpoint,
                          models::load_checkpoint_config(model_dir));
    ULIE_ASSIGN_OR_RETURN(
        const DType wdtype,
        models::gpu::pick_weight_dtype(weight_dtype, checkpoint.int4.has_value(), device, log));
    ULIE_ASSIGN_OR_RETURN(const models::gpu::DecodeGraphs graphs,
                          models::gpu::parse_decode_graphs(decode_graphs));
    ULIE_ASSIGN_OR_RETURN(const DType kv, models::gpu::parse_kv_dtype(kv_dtype));
    ULIE_ASSIGN_OR_RETURN(
        std::unique_ptr<models::gpu::GpuLlamaModel> model,
        models::gpu::GpuLlamaModel::load(model_dir, device, limits, log,
                                         models::gpu::GpuKernelOptions{.forced_impls = forced_impls,
                                                                       .weight_dtype = wdtype,
                                                                       .decode_graphs = graphs,
                                                                       .kv_dtype = kv}));
    GpuBenchModel out{
        .model = std::move(model), .weight_bytes = stored_bytes(wdtype, checkpoint), .factory = {}};
    models::gpu::GpuLlamaModel* m = out.model.get();
    const int32_t num_blocks = config.num_blocks;
    const int32_t block_size = config.block_size;
    out.factory =
        [m, num_blocks,
         block_size](const engine::RowTable& rows) -> Result<std::unique_ptr<engine::ModelRunner>> {
        ULIE_ASSIGN_OR_RETURN(std::unique_ptr<engine::GpuModelRunner> r,
                              engine::GpuModelRunner::create(*m, rows, num_blocks, block_size));
        return std::unique_ptr<engine::ModelRunner>(std::move(r));
    };
    return out;
}

}  // namespace ulie::testkit
