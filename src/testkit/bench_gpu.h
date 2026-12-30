// SPDX-License-Identifier: Apache-2.0
// testkit/bench_gpu.h: the GPU parts of `ulie bench` (T29): the device-limit probes, kernel
// timings and the engine runner on a GPU model. Built only in GPU builds.
#pragma once

#include <filesystem>
#include <memory>
#include <span>
#include <string>
#include <string_view>

#include "engine/engine.h"
#include "models/gpu/gpu_llama_model.h"
#include "ops/device.h"
#include "ops/ops_registry.h"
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

// A GPU model sized for `config` and the engine factory that runs it. The factory holds a raw
// pointer: keep this struct alive while the engine runs.
struct GpuBenchModel {
    std::unique_ptr<models::gpu::GpuLlamaModel> model;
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
