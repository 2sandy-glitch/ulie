// SPDX-License-Identifier: Apache-2.0
// testkit/bench.h: `ulie bench` without the command line (T29, docs/developer-guide/test-kit.md
// section 3): device limits, kernel bandwidth and model scenarios on one device, as % of that
// device's measured roofline, each behind a correctness gate run in the same session.
#pragma once

#include <span>
#include <string>

#include <nlohmann/json.hpp>

#include "models/model_files.h"
#include "ops/device.h"
#include "ops/ops_registry.h"
#include "testkit/golden_check.h"
#include "ulie/log.h"

namespace ulie::testkit {

struct BenchOptions {
    GoldenSet golden;            // the model's correctness gate and its id (load_golden)
    models::ModelFiles files;    // the model (golden_model_files)
    int repetitions = 5;         // measured runs per scenario, after one warm-up run
    int decode_tokens = 128;     // new tokens per request in decode-b1 and serve-8
    std::string simd_request{};  // cpu-simd setting
    std::span<const ops::ForcedImpl> forced_impls{};  // force-impl setting
    std::string gpu_weight_dtype = "f32";             // gpu-weight-dtype setting (#59)
    std::string decode_graphs = "auto";               // decode-graphs setting (ST1)
    std::string gpu_kv_dtype = "f32";                 // gpu-kv-dtype setting (ST2)
    Logger* logger = nullptr;
};

struct BenchOutcome {
    nlohmann::json section;      // the results file's "bench" object; null when setup failed
    bool model_missing = false;  // the weights could not be loaded (exit 4)
    bool out_of_memory = false;  // the model does not fit in the free memory (exit 5)
    int failed_gates = 0;        // scenarios whose correctness gate failed (exit 7)
    std::string error;           // why setup failed, when it did
};

// Runs every scenario on `device` (the CPU for a GGUF model): the device limits (bandwidth: the
// best of a copy and STREAM Add with the add kernel; FP32 GEMM peak), kernel.add, kernel.silu_mul
// and kernel.rms_norm (bandwidth as % of that limit), then decode-b1, prefill-512 and serve-8
// through the engine. A scenario whose gate fails reports no speed.
BenchOutcome run_bench(ops::Device& device, const BenchOptions& options);

// Whether something else than ULIE uses the GPU: more than 512 MiB in use besides our own buffers.
// Drivers can report more free memory than there is in total; that counts as nothing in use.
bool other_gpu_load(const ops::MemoryStats& m) noexcept;

}  // namespace ulie::testkit
