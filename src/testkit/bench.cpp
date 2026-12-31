// SPDX-License-Identifier: Apache-2.0
// testkit/bench.cpp: the `ulie bench` scenarios, their correctness gates and the bench section.

#include "testkit/bench.h"

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iterator>
#include <limits>
#include <memory>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "backends/cpu/attention/paged_kv.h"
#include "backends/cpu/cpu_features.h"
#include "backends/cpu/cpu_kernels.h"
#include "engine/engine.h"
#include "models/cpu/llama_cpu_model.h"
#include "testkit/bench_cpu.h"
#include "testkit/bench_engine.h"
#include "testkit/checks.h"
#include "testkit/cpu_checks.h"
#include "testkit/golden_check.h"
#include "testkit/golden_model.h"
#include "testkit/roofline.h"
#include "ulie/dtype.h"
#include "ulie/status.h"

#if defined(ULIE_WITH_CUDA) || defined(ULIE_WITH_HIP)
#include "ops/ops_registry.h"
#include "ops/q4_pick.h"
#include "testkit/bench_gpu.h"
#include "testkit/gpu_checks.h"
#endif

namespace ulie::testkit {

namespace {

using nlohmann::json;
using Clock = BenchClock;
using Seconds = std::chrono::duration<double>;

constexpr int kPromptTokens = 128;   // decode-b1 and serve-8 prompts
constexpr int kPrefillTokens = 512;  // prefill-512
constexpr int kUsers = 8;            // serve-8
constexpr int kBlock = 16;           // KV block size
constexpr int kProbeRuns = 3;        // device-limit probe measurements; the best is the limit

json metric(const std::vector<double>& values, const char* unit) {
    const Summary s = summarize(values);
    return {{"median", s.median}, {"min", s.min}, {"max", s.max}, {"unit", unit}};
}

json scenario(const std::string& id, const std::string& device, int repetitions, json metrics,
              json roofline, bool gate, const std::string& note) {
    json s = {{"id", id},
              {"device", device},
              {"repetitions", repetitions},
              {"metrics", gate ? std::move(metrics) : json::object()},
              {"roofline_pct", gate ? std::move(roofline) : json(nullptr)},
              {"correctness_gate", gate ? "pass" : "fail"}};
    if (!note.empty()) {
        s["note"] = note;
    }
    return s;
}

bool kernel_gate(const std::vector<Check>& checks, const std::string& op, std::string* why) {
    const std::string prefix = "kernel." + op + ".";
    bool seen = false;
    for (const Check& c : checks) {
        if (c.name.rfind(prefix, 0) == 0) {
            seen = true;
            if (c.status == "fail") {
                *why = c.name + ": " + c.detail;
                return false;
            }
        }
    }
    if (!seen) {
        *why = "no kernel check ran for " + op;
    }
    return seen;
}

#if defined(ULIE_WITH_CUDA) || defined(ULIE_WITH_HIP)
// kernel.gemm_q4: the time of the INT4 kernels that the device can run for 1 to 512 rows, and the
// two switch points of ops/q4_pick.h (0: never here). crossing_rows: from where its kernel for many
// rows is faster than q4_direct. widen_bf16_crossing_rows: from where q4_widen_bf16 is faster than
// q4_tensor_core. Roofline: the packed weights of a one-row product over the bandwidth.
json q4_scenario(ops::Device& device, const std::vector<Check>& checks, double bandwidth,
                 int reps) {
    constexpr std::size_t kRows[] = {1, 2, 4, 8, 12, 16, 24, 32, 40, 48, 56, 64, 128, 256, 512};
    constexpr std::size_t kCount = std::size(kRows);
    // The first is for few rows, kernels[many] is the one that the device uses for more.
    std::vector<std::string_view> kernels = {ops::kQ4Direct, ops::kQ4Widen};
    if (ops::missing_caps(ops::kQ4TensorCoreNeeds, device.caps()).empty()) {
        kernels.push_back(ops::kQ4TensorCore);
        kernels.push_back(ops::kQ4WidenBf16);
    }
    const bool three = kernels.size() == 4;
    const std::size_t many = three ? 2 : 1;
    std::string why;
    std::vector<double> crossing;
    std::vector<double> upper;
    // Microseconds by kernel and index of kRows.
    std::vector<std::vector<std::vector<double>>> us(kernels.size(),
                                                     std::vector<std::vector<double>>(kCount));
    const auto measure = [&]() -> Status {
        ULIE_ASSIGN_OR_RETURN(Q4GemmBench bench, Q4GemmBench::create(device, kRows[kCount - 1]));
        // The smallest number of rows from which `fast` beat `slow` at every size of this round.
        const auto from = [&](std::size_t fast, std::size_t slow) {
            std::size_t rows = 0;
            for (std::size_t i = kCount; i-- > 0 && us[fast][i].back() < us[slow][i].back();) {
                rows = kRows[i];
            }
            return static_cast<double>(rows);
        };
        for (int r = 0; r < reps; ++r) {
            for (std::size_t i = kCount; i-- > 0;) {
                for (std::size_t k = 0; k < kernels.size(); ++k) {
                    ULIE_ASSIGN_OR_RETURN(const double t, bench.seconds(kernels[k], kRows[i]));
                    us[k][i].push_back(t * 1e6);
                }
            }
            crossing.push_back(from(many, 0));
            if (three) {
                upper.push_back(from(3, many));
            }
        }
        return {};
    };
    bool ok = kernel_gate(checks, "gemm_q4", &why);
    if (ok) {
        const Status s = measure();
        ok = s.ok();
        why = ok ? "" : s.to_string();
    }
    json metrics = {{"crossing_rows", metric(crossing, "rows")}};
    if (three) {
        metrics["widen_bf16_crossing_rows"] = metric(upper, "rows");
    }
    for (std::size_t k = 0; k < kernels.size(); ++k) {
        for (std::size_t i = 0; i < kCount; ++i) {  // "direct_rows_1", without "q4_"
            const std::string key =
                std::string(kernels[k].substr(3)) + "_rows_" + std::to_string(kRows[i]);
            metrics[key] = metric(us[k][i], "us");
        }
    }
    const double one_row_bytes = static_cast<double>(Q4GemmBench::kOutputs * Q4GemmBench::kInputs) *
                                 int4_weight_bytes(Q4GemmBench::kGroup, false);
    const double pct =
        ok ? one_row_bytes / (summarize(us[0][0]).median * 1e-6) / (bandwidth * 1e9) * 100.0 : 0.0;
    return scenario("kernel.gemm_q4", device.id(), reps, std::move(metrics), pct, ok, why);
}
#endif

bool other_cpu_load() {
    std::ifstream in("/proc/loadavg");
    double load1 = 0.0;
    return (in >> load1) && load1 > 1.0;
}

}  // namespace

bool other_gpu_load(const ops::MemoryStats& m) noexcept {
    constexpr uint64_t kOtherBytes = uint64_t{512} << 20;
    const uint64_t used = m.total > m.free ? m.total - m.free : 0;
    return used > m.allocated + kOtherBytes;
}

BenchOutcome run_bench(ops::Device& device, const BenchOptions& options) {
    BenchOutcome out;
    out.section = nullptr;
    const bool gpu = device.kind() != ops::DeviceKind::kCpu;
#if !(defined(ULIE_WITH_CUDA) || defined(ULIE_WITH_HIP))
    if (gpu) {
        out.error = "this build has no GPU backend";
        return out;
    }
#endif
    const int reps = std::max(options.repetitions, 1);
    const cpu::CpuKernels kernels = cpu::select_cpu_kernels(
        cpu::detect_cpu_features(), cpu::CpuKernelOptions{.simd_request = options.simd_request,
                                                          .forced_impls = options.forced_impls,
                                                          .logger = nullptr});

    // Environment first, before ULIE takes any memory.
    json environment = {{"gpu_clocks_mhz", nullptr},
                        {"temperature_c", nullptr},
                        {"throttle_reasons", json::array()},
                        {"power_limit_w", nullptr},
                        {"other_load", gpu ? false : other_cpu_load()}};
    if (gpu) {
        environment["other_load"] = other_gpu_load(device.memory_stats());
    }

    // ---- the model -------------------------------------------------------------------------
    const GoldenSet& set = options.golden;
    const std::filesystem::path& weights = options.files.weights;
    // The engine's KV cache: every user at once, or the long prompt of prefill-512. In 64 bits,
    // because --decode-tokens can be any number until the memory check below.
    const int decode = std::max(options.decode_tokens, 2);
    const int64_t per_user = (int64_t{kPromptTokens} + decode + kBlock) / kBlock;
    const int64_t prefill_blocks = (kPrefillTokens + 2 + kBlock) / kBlock;
    const int64_t engine_blocks = std::max(kUsers * per_user, prefill_blocks) + kUsers;
    // A GPU bench needs the host copy only for the golden prompts.
    const auto golden_blocks = static_cast<int64_t>((set.longest() + kBlock - 1) / kBlock);
    const int64_t host_blocks = gpu ? golden_blocks : std::max(golden_blocks, engine_blocks);
    auto host = load_golden_model(set, options.files, static_cast<uint64_t>(host_blocks) * kBlock,
                                  kernels, options.logger);
    if (!host.ok()) {
        out.out_of_memory = host.status().code() == ErrorCode::kResourceExhausted;
        out.model_missing = !out.out_of_memory;
        out.error = host.status().to_string() + " (weights at " + weights.string() + ")";
        return out;
    }
    const json weights_info = std::move(host->weights);
    // A copy: a GPU bench frees `host` below.
    const models::ModelConfig config = host->model.config();
    const ModelShape shape = model_shape(config);

    // ---- device limits ---------------------------------------------------------------------
    double bandwidth = 0;
    double tflops = 0;
    std::string method;
    std::vector<Check> kernel_checks;
    std::function<Result<double>(const std::string&)> kernel_bw;
    if (!gpu) {
        // The bandwidth limit is the best streaming rate measured: memcpy, or STREAM Add with the
        // add kernel the model uses (empirical roofline: a kernel may stream faster than memcpy).
        for (int i = 0; i < kProbeRuns; ++i) {
            bandwidth =
                std::max({bandwidth, cpu_copy_bandwidth(), cpu_kernel_bandwidth(kernels, "add")});
            tflops = std::max(tflops, cpu_gemm_tflops(kernels));
        }
        method = "best of " + std::to_string(kProbeRuns) +
                 " on one thread: memcpy of 256 MiB and STREAM Add (3 x 256 MiB) with the add "
                 "kernel (read + write bytes); FP32 GEMM 2048^3 with the CPU GEMM the model uses";
        kernel_checks = cpu_kernel_checks(kernels, false);
        kernel_bw = [&](const std::string& op) -> Result<double> {
            return cpu_kernel_bandwidth(kernels, op);
        };
    }
#if defined(ULIE_WITH_CUDA) || defined(ULIE_WITH_HIP)
    if (gpu) {
        std::string which;
        for (int i = 0; i < kProbeRuns; ++i) {
            auto bw = gpu_copy_bandwidth(device);
            auto add = gpu_kernel_bandwidth(device, "add");
            auto tf = gpu_gemm_tflops(device, &which);
            for (const Result<double>* r : {&bw, &add, &tf}) {
                if (!r->ok()) {
                    out.error = r->status().to_string();
                    return out;
                }
            }
            bandwidth = std::max({bandwidth, *bw, *add});
            tflops = std::max(tflops, *tf);
        }
        method = "best of " + std::to_string(kProbeRuns) +
                 ": device-to-device copy of 256 MiB and STREAM Add (3 x 256 MiB) with the add "
                 "kernel (read + write bytes); FP32 GEMM 4096^3 with " +
                 which;
        kernel_checks = gpu_kernel_checks(device, false);
        kernel_bw = [&](const std::string& op) {
            return gpu_kernel_bandwidth(device, op);
        };
    }
#endif

    json scenarios = json::array();
    auto add = [&](json s) {
        if (s["correctness_gate"] == "fail") {
            ++out.failed_gates;
        }
        scenarios.push_back(std::move(s));
    };

    // ---- kernel bandwidth ------------------------------------------------------------------
    for (const std::string op : {"add", "silu_mul", "rms_norm"}) {
        std::string why;
        const bool gate = kernel_gate(kernel_checks, op, &why);
        std::vector<double> gbps;
        for (int r = 0; gate && r < reps; ++r) {
            auto v = kernel_bw(op);
            if (!v.ok()) {
                why = v.status().to_string();
                break;
            }
            gbps.push_back(*v);
        }
        const bool ok = gate && static_cast<int>(gbps.size()) == reps;
        const double pct = ok ? summarize(gbps).median / bandwidth * 100.0 : 0.0;
        add(scenario("kernel." + op, device.id(), reps, {{"bandwidth", metric(gbps, "GB/s")}}, pct,
                     ok, ok ? "" : why));
    }

#if defined(ULIE_WITH_CUDA) || defined(ULIE_WITH_HIP)
    if (gpu) {
        add(q4_scenario(device, kernel_checks, bandwidth, reps));
    }
#endif

    // ---- the model gate: golden prompts on this device, as selftest checks them -------------
    std::vector<Check> golden;
    constexpr std::size_t kGatePrompts = 2;
    if (!gpu) {
        std::unique_ptr<cpu::CpuPagedKvCache> cache;
        run_golden(
            set, kGatePrompts, static_cast<std::size_t>(config.vocab_size), kBlock,
            [&]() -> Status {
                ULIE_ASSIGN_OR_RETURN(
                    cpu::CpuPagedKvCache c,
                    host->model.new_paged_cache(static_cast<std::size_t>(golden_blocks), kBlock));
                cache = std::make_unique<cpu::CpuPagedKvCache>(std::move(c));
                return {};
            },
            [&](const models::cpu::PagedBatch& batch, std::span<float> logits) {
                return host->model.forward_paged(batch, *cache, logits);
            },
            device.id(), /*allow_near_ties=*/false, golden);
    }
#if defined(ULIE_WITH_CUDA) || defined(ULIE_WITH_HIP)
    if (gpu) {
        gpu_golden_checks(set, host->model, device, kGatePrompts, golden);
        // Only the FP32 gate needs the host copy; the benchmark model loads from the files (ST9).
        host = Status::cancelled("bench: the host copy was freed after the golden gate");
    }
#endif
    std::string gate_why;
    bool model_gate = !golden.empty();
    for (const Check& c : golden) {
        if (c.status != "pass") {
            model_gate = false;
            gate_why = c.name + ": " + c.detail;
        }
    }

    // ---- the engine on this device ---------------------------------------------------------
    engine::EngineConfig ec;
    ec.scheduler.max_num_batched_tokens = kPrefillTokens;
    ec.scheduler.max_num_seqs = kUsers;
    ec.block_size = kBlock;
    ec.num_blocks =
        static_cast<int32_t>(std::min<int64_t>(engine_blocks, std::numeric_limits<int32_t>::max()));
    const auto max_model_len = static_cast<std::size_t>(
        std::max<int64_t>(kPrefillTokens + 2, int64_t{kPromptTokens} + decode + 1));
    EngineMaker make = [&](engine::OutputSink sink) {
        return engine::Engine::create(ec, host->model, std::move(sink), options.logger);
    };
    // Bytes per weight in the decode roofline, and the dtype recorded: FP32 unless the GPU model
    // stores its weights in fewer bits (#59, T39, T47).
    WeightBytes weight_bytes;
    double kv_bytes_per_number = 4.0;
    std::string weights_dtype = "f32";
#if defined(ULIE_WITH_CUDA) || defined(ULIE_WITH_HIP)
    GpuBenchModel gpu_model;
    if (gpu) {
        auto m = make_gpu_bench_model(weights, device, ec, max_model_len, options.forced_impls,
                                      options.gpu_weight_dtype, options.decode_graphs,
                                      options.gpu_kv_dtype, options.logger);
        if (!m.ok()) {
            out.error = m.status().to_string();
            return out;
        }
        gpu_model = std::move(m).value();
        weights_dtype = std::string(dtype_name(gpu_model.model->weight_dtype()));
        weight_bytes = gpu_model.weight_bytes;
        if (gpu_model.model->kv_dtype() == DType::kI8) {
            // FP16 keys, one-byte values and 4 bytes per value row for its scale.
            kv_bytes_per_number = 1.5 + (2.0 / static_cast<double>(config.head_dim));
        }
        make = [&](engine::OutputSink sink) {
            return engine::Engine::create(ec, config, gpu_model.factory, std::move(sink),
                                          options.logger);
        };
    }
#endif
    static_cast<void>(max_model_len);

    // Runs a scenario reps + 1 times (the first is the warm-up) with fresh prompts each time, so
    // nothing is reused from an earlier run; `measure` turns one run into metric values.
    auto run_scenario = [&](const std::string& id, int users, int prompt_len, int max_tokens,
                            const std::function<void(const std::vector<Timeline>&)>& measure,
                            std::string* why) {
        for (int r = 0; r <= reps; ++r) {
            std::vector<std::vector<int32_t>> prompts;
            for (int u = 0; u < users; ++u) {
                const auto seed = static_cast<uint32_t>((std::hash<std::string>{}(id) & 0xffffU) +
                                                        (1000U * static_cast<uint32_t>(r)) +
                                                        static_cast<uint32_t>(u));
                prompts.push_back(prompt_ids(seed, prompt_len, config.vocab_size));
            }
            auto lines = run_engine(make, prompts, max_tokens);
            if (!lines.ok()) {
                *why = lines.status().to_string();
                return false;
            }
            if (!all_ok(*lines, max_tokens, why)) {
                return false;
            }
            if (r > 0) {
                measure(*lines);
            }
        }
        return true;
    };

    // decode-b1: one request, a 128-token prompt, then `decode` new tokens.
    {
        std::vector<double> tps;
        std::vector<double> itl;
        std::vector<double> ttft;
        std::string why = gate_why;
        const bool ok =
            model_gate &&
            run_scenario(
                "decode-b1", 1, kPromptTokens, decode,
                [&](const std::vector<Timeline>& l) {
                    const Timeline& t = l[0];
                    const double span = Seconds(t.tokens.back() - t.tokens.front()).count();
                    tps.push_back(static_cast<double>(t.tokens.size() - 1) / span);
                    itl.push_back(span / static_cast<double>(t.tokens.size() - 1) * 1e3);
                    ttft.push_back(Seconds(t.tokens.front() - t.submitted).count() * 1e3);
                },
                &why);
        const double limit = bandwidth * 1e9 /
                             decode_bytes_per_token(shape, kPromptTokens + (decode / 2.0),
                                                    weight_bytes, kv_bytes_per_number);
        add(scenario("decode-b1", device.id(), reps,
                     {{"decode_tokens_per_s", metric(tps, "tokens/s")},
                      {"time_per_token", metric(itl, "ms")},
                      {"ttft", metric(ttft, "ms")}},
                     ok ? summarize(tps).median / limit * 100.0 : 0.0, ok, ok ? "" : why));
    }

    // prefill-512: one request, a 512-token prompt, one new token.
    {
        std::vector<double> tps;
        std::vector<double> ttft;
        std::string why = gate_why;
        const bool ok =
            model_gate && run_scenario(
                              "prefill-512", 1, kPrefillTokens, 1,
                              [&](const std::vector<Timeline>& l) {
                                  const double s =
                                      Seconds(l[0].tokens.front() - l[0].submitted).count();
                                  tps.push_back(kPrefillTokens / s);
                                  ttft.push_back(s * 1e3);
                              },
                              &why);
        const double achieved =
            ok ? prefill_flops(shape, kPrefillTokens) / (summarize(ttft).median / 1e3) : 0.0;
        add(scenario(
            "prefill-512", device.id(), reps,
            {{"prefill_tokens_per_s", metric(tps, "tokens/s")}, {"ttft", metric(ttft, "ms")}},
            ok ? achieved / (tflops * 1e12) * 100.0 : 0.0, ok, ok ? "" : why));
    }

    // serve-8: 8 requests of 128-token prompts submitted together, `decode` new tokens each.
    {
        std::vector<double> throughput;
        std::vector<double> ttft50, ttft95, ttft99, itl50, itl95, itl99;
        std::string why = gate_why;
        const bool ok =
            model_gate &&
            run_scenario(
                "serve-8", kUsers, kPromptTokens, decode,
                [&](const std::vector<Timeline>& l) {
                    std::vector<double> ttft;
                    std::vector<double> itl;
                    Clock::time_point start = l[0].submitted;
                    Clock::time_point end = l[0].tokens.back();
                    double tokens = 0;
                    for (const Timeline& t : l) {
                        start = std::min(start, t.submitted);
                        end = std::max(end, t.tokens.back());
                        tokens += static_cast<double>(t.tokens.size());
                        ttft.push_back(Seconds(t.tokens.front() - t.submitted).count() * 1e3);
                        for (std::size_t i = 1; i < t.tokens.size(); ++i) {
                            itl.push_back(Seconds(t.tokens[i] - t.tokens[i - 1]).count() * 1e3);
                        }
                    }
                    throughput.push_back(tokens / Seconds(end - start).count());
                    ttft50.push_back(percentile(ttft, 50));
                    ttft95.push_back(percentile(ttft, 95));
                    ttft99.push_back(percentile(ttft, 99));
                    itl50.push_back(percentile(itl, 50));
                    itl95.push_back(percentile(itl, 95));
                    itl99.push_back(percentile(itl, 99));
                },
                &why);
        add(scenario("serve-8", device.id(), reps,
                     {{"throughput", metric(throughput, "tokens/s")},
                      {"ttft_p50", metric(ttft50, "ms")},
                      {"ttft_p95", metric(ttft95, "ms")},
                      {"ttft_p99", metric(ttft99, "ms")},
                      {"itl_p50", metric(itl50, "ms")},
                      {"itl_p95", metric(itl95, "ms")},
                      {"itl_p99", metric(itl99, "ms")}},
                     nullptr, ok, ok ? "" : why));
    }

    out.section = {
        {"model", set.repo + "@" + set.revision},
        {"weights", weights_info},
        {"dtype", weights_dtype},
        {"weight_bytes_per_param", weight_bytes.projections},
        {"environment", environment},
        {"device_limits",
         {{"measured_bandwidth_gbps", bandwidth}, {"measured_tflops", tflops}, {"method", method}}},
        {"scenarios", scenarios}};
    return out;
}

}  // namespace ulie::testkit
