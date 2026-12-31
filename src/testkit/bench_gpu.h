// SPDX-License-Identifier: Apache-2.0
// testkit/bench_gpu.h: the GPU parts of `ulie bench` (T29): the device-limit probes, kernel
// timings and the engine runner on a GPU model. Built only in GPU builds.
#pragma once

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "engine/engine.h"
#include "gpu_ops.h"
#include "models/gpu/gpu_llama_model.h"
#include "ops/device.h"
#include "ops/ops_registry.h"
#include "testkit/roofline.h"
#include "ulie/log.h"
#include "ulie/status.h"

namespace ulie::testkit {

// One measurement of device-to-device copy bandwidth in GB/s (bytes read + bytes written per
// second; 3 x 256 MiB copies after a warm-up copy).
Result<double> gpu_copy_bandwidth(ops::Device& device);

// One measurement of FP32 GEMM throughput in TFLOP/s on a 4096^3 product: the vendor BLAS when it
// loaded, else ULIE's generic kernel. `which` gets "cublas", "hipblas" or "generic".
Result<double> gpu_gemm_tflops(ops::Device& device, std::string* which);

// One measurement of an op's achieved bandwidth in GB/s on a 64 Mi-element FP32 input: "add" and
// "silu_mul" (2 reads, 1 write per element), "rms_norm" (rows of 4096: 1 read, 1 write).
Result<double> gpu_kernel_bandwidth(ops::Device& device, std::string_view op);

// Times the INT4 kernels (RFC-0008) on one weight matrix: the MLP input projection of a 4B model,
// 2,560 to 9,728, in groups of 128 with zero points.
class Q4GemmBench {
public:
    static constexpr std::size_t kInputs = 2560;
    static constexpr std::size_t kOutputs = 9728;
    static constexpr std::size_t kGroup = 128;

    // Takes the device memory for products of up to `max_rows` rows of activations.
    static Result<Q4GemmBench> create(ops::Device& device, std::size_t max_rows);

    // Seconds for one product of `rows` rows with one of the kernels of ops/q4_pick.h (the mean of
    // a few, after a warm-up). kUnsupported for ops::kQ4TensorCore on a device that cannot run it.
    // ops::kQ4WidenBf16 uses the vendor's 16-bit GEMM where it works.
    Result<double> seconds(std::string_view kernel, std::size_t rows);

private:
    explicit Q4GemmBench(ops::Device& device) : device_(&device) {}

    Status widen_bf16();  // one product with ops::kQ4WidenBf16

    ops::Device* device_;
    std::unique_ptr<ops::Stream> stream_;
    std::vector<ops::Buffer> buffers_;
    gpu::GemmQ4Args args_;
    gpu::Q4WidenWork work_;
    std::span<uint16_t> tiles_;  // A in BF16, for ops::kQ4TensorCore and ops::kQ4WidenBf16
    bool vendor16_ = false;
};

// A GPU model sized for `config` and the engine factory that runs it. The factory holds a raw
// pointer: keep this struct alive while the engine runs.
struct GpuBenchModel {
    std::unique_ptr<models::gpu::GpuLlamaModel> model;
    WeightBytes weight_bytes;
    engine::Engine::RunnerFactory factory;
};

// Loads the weights of `model_dir` onto `device` (GpuLlamaModel::load: with 16-bit weights the host
// never holds an FP32 copy).
Result<GpuBenchModel> make_gpu_bench_model(const std::filesystem::path& model_dir,
                                           ops::Device& device, const engine::EngineConfig& config,
                                           std::size_t max_model_len,
                                           std::span<const ops::ForcedImpl> forced_impls,
                                           std::string_view weight_dtype,
                                           std::string_view decode_graphs,
                                           std::string_view kv_dtype, Logger* log);

}  // namespace ulie::testkit
