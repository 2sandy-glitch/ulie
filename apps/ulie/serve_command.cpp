// SPDX-License-Identifier: Apache-2.0
// serve_command.cpp: `ulie serve`: load, bind, serve, drain on SIGINT/SIGTERM.

#include "serve_command.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <csignal>
#include <cstddef>
#include <cstdint>
#include <ctime>
#include <filesystem>
#include <memory>
#include <ostream>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include "backends/cpu/attention/paged_kv.h"
#include "backends/cpu/attention/paged_kv_int8.h"
#include "backends/cpu/cpu_device.h"
#include "backends/cpu/cpu_features.h"
#include "backends/cpu/cpu_kernels.h"
#include "commands.h"
#include "engine/engine.h"
#include "kv_cache/blocks/block_pool.h"
#include "model_start.h"
#include "models/cpu/llama_cpu_model.h"
#include "models/cpu/open_model.h"
#include "models/model_files.h"
#include "ops/device.h"
#include "ops/op_kind.h"
#include "ops/ops_registry.h"
#include "scheduler/scheduler_config.h"
#include "server/api_server.h"
#include "server/http/auth.h"
#include "server/http/http_server.h"
#include "server/runners/batch_engine.h"
#include "server/runners/fake_runner.h"
#include "server/runners/serial_engine.h"
#include "server/text/byte_codec.h"
#include "server/text/hf_text_codec.h"
#include "ulie/config.h"
#include "ulie/dtype.h"
#include "ulie/log.h"
#include "ulie/model_config.h"
#include "ulie/status.h"
#include "ulie/version.h"

#if defined(ULIE_WITH_CUDA) || defined(ULIE_WITH_HIP)
#include "engine/gpu/gpu_model_runner.h"
#include "gpu_device.h"
#include "gpu_stub.h"
#include "models/gpu/gpu_llama_model.h"
#define ULIE_SERVE_GPU 1
#endif

namespace ulie::app {

namespace {

// Set by the signal handler; read by the watcher thread. A lock-free atomic is signal safe.
// NOLINTNEXTLINE(cppcoreguidelines-avoid-non-const-global-variables): signal handlers need a global
std::atomic<int> g_stop_signal{0};

extern "C" void on_stop_signal(int signal_number) {
    g_stop_signal.store(signal_number);
}

int fail(std::ostream& err, int code, const std::string& message) {
    err << "ulie serve: error: " << message << '\n';
    return code;
}

bool is_loopback(const std::string& host) {
    return host == "127.0.0.1" || host == "localhost" || host == "::1" || host.starts_with("127.");
}

// What the engine side of the server is made of.
struct Backend {
    // The model keeps a pointer to its kernel table, so the table lives here, beside the runner.
    std::unique_ptr<ulie::cpu::CpuKernels> kernels;
    std::unique_ptr<server::TextCodec> codec;
    std::unique_ptr<server::SequenceRunner> runner;     // fake engine only
    std::unique_ptr<models::cpu::LlamaCpuModel> model;  // real model on the CPU: the T15 loop
#ifdef ULIE_SERVE_GPU
    // --device picked a GPU (T25): the weights go from the checkpoint to the device (ST9) and
    // `model` stays empty. gpu_model is destroyed before device.
    std::unique_ptr<ops::Device> device;
    std::unique_ptr<models::gpu::GpuLlamaModel> gpu_model;
#endif
    models::ModelConfig config;  // of the real model
    bool int4_weights = false;   // a GPTQ or AWQ checkpoint (T47)
    server::ModelCard card;
    int64_t model_max_len = 0;

    [[nodiscard]] bool on_gpu() const noexcept {
#ifdef ULIE_SERVE_GPU
        return device != nullptr;
#else
        return false;
#endif
    }
};

// Resolves `device` (T25): "cpu", or a GPU of this build's backend ("auto" takes the first GPU when
// there is one). Sets backend.card.backend/device and, for a GPU, backend.device.
int resolve_device(const Config& config, [[maybe_unused]] Backend& backend, std::ostream& err) {
    const std::string& want = config.device.empty() ? std::string("auto") : config.device;
    if (want == "cpu") {
        return kExitOk;
    }
#ifdef ULIE_SERVE_GPU
    Logger& log = global_logger();
    const std::string kind = gpu::backend_name() == std::string_view("HIP") ? "hip" : "cuda";
    if (want != "auto" && !want.starts_with(kind + ":")) {
        return fail(err, kExitUnsupported,
                    "--device " + want + ": this build's GPU backend is " + kind);
    }
    auto probe = gpu::device_probe().probe();
    if (!probe.ok()) {
        return fail(err, kExitUnsupported, "--device " + want + ": " + probe.status().to_string());
    }
    std::string found;
    for (std::unique_ptr<ops::Device>& d : probe->devices) {
        found += (found.empty() ? "" : ", ") + d->id();
        if (!backend.device && (want == "auto" || d->id() == want)) {
            backend.device = std::move(d);
        }
    }
    if (!backend.device) {
        if (want == "auto") {
            log.info("serve", "device auto: no GPU found, running on the CPU");
            return kExitOk;
        }
        return fail(err, kExitUnsupported,
                    "--device " + want +
                        " not found (GPUs: " + (found.empty() ? std::string("none") : found) + ")");
    }
    if (config.dtype && *config.dtype != DType::kF32) {
        return fail(err, kExitUnsupported,
                    "--dtype " + std::string(dtype_name(*config.dtype)) +
                        ": the GPU path runs f32 weights for now");
    }
    backend.card.backend = kind;
    backend.card.device = backend.device->id();
    log.info("serve", "device",
             {{"device", backend.card.device},
              {"name", backend.device->caps().name},
              {"arch", backend.device->caps().arch}});
    return kExitOk;
#else
    if (want != "auto") {
        return fail(err, kExitUnsupported, "--device " + want + ": this build has no GPU backend");
    }
    return kExitOk;
#endif
}

int load_backend(const Config& config, const ServeArgs& args, Backend& backend, std::ostream& err) {
    Logger& log = global_logger();
    if (args.fake_engine) {
        log.warn("serve",
                 "FAKE ENGINE: replies are fixed test text, not model output (tests only)");
        server::FakeRunnerOptions options;
        options.token_delay = std::chrono::milliseconds(args.fake_token_delay_ms);
        backend.codec = std::make_unique<server::ByteCodec>();
        backend.runner = std::make_unique<server::FakeRunner>(options);
        backend.card.id = config.served_model_name.empty() ? "ulie-fake" : config.served_model_name;
        backend.card.source = "fake";
        backend.card.architecture = "fake";
        backend.card.engine = "fake";
        backend.model_max_len = 4096;
        return kExitOk;
    }
    if (config.model.empty()) {
        return fail(err, kExitUsage,
                    "--model DIR is required, a model folder or a GGUF file (or ULIE_MODEL / the "
                    "model key)");
    }
    const Result<models::ModelFiles> files =
        models::find_model_files(config.model, config.tokenizer);
    if (!files.ok()) {
        return fail(err, files_exit_code(files.status()), files.status().to_string());
    }
    if (files->format == models::WeightFormat::kGguf) {
        if (const Status s = check_gguf_device(config.device, gpu_probe(), log); !s.ok()) {
            return fail(err, kExitUnsupported, std::string(s.message()));
        }
    } else if (const int code = resolve_device(config, backend, err); code != kExitOk) {
        return code;
    }
    // The same T19 checks as `ulie generate`: force-impl must parse, and an explicit dtype the CPU
    // kernels cannot run fails here, before any file is read (ADR-0005).
    const Result<std::vector<ops::ForcedImpl>> forced = ops::parse_force_impl(config.force_impl);
    if (!forced.ok()) {
        return fail(err, kExitUsage, std::string(forced.status().message()));
    }
    const ulie::cpu::CpuFeatures features = ulie::cpu::detect_cpu_features();
    ops::OpsRegistry registry;
    ulie::cpu::register_cpu_ops(registry);
    const Result<DType> dtype = ops::resolve_dtype(registry, ulie::cpu::cpu_device_caps(features),
                                                   "cpu", config.dtype, ops::kAllOpKinds, &log);
    if (!dtype.ok()) {
        return fail(err, kExitUnsupported, std::string(dtype.status().message()));
    }
    backend.kernels = std::make_unique<ulie::cpu::CpuKernels>(ulie::cpu::select_cpu_kernels(
        features, ulie::cpu::CpuKernelOptions{
                      .simd_request = config.cpu_simd, .forced_impls = *forced, .logger = &log}));
    // Everything small is read and checked first, the weights last.
    Result<models::cpu::OpenModel> start = open_text_model(*files);
    if (!start.ok()) {
        return fail(err, kExitModelLoad, start.status().to_string());
    }
    auto codec = server::HfTextCodec::load(files->text_dir);
    if (!codec.ok()) {
        return fail(err, kExitModelLoad, codec.status().to_string());
    }
    if (const Status s = check_text(*start, (*codec)->tokenizer(), log); !s.ok()) {
        return fail(err, kExitModelLoad, s.to_string());
    }
    if (!backend.on_gpu()) {  // for a GPU, run_serve loads the weights onto the device
        auto model = models::cpu::load_model(*start, serve_kv(start->config, config.kv_cache_mib),
                                             *backend.kernels, &log);
        if (!model.ok()) {
            return fail(err, start_exit_code(model.status(), kExitModelLoad),
                        model.status().to_string());
        }
        backend.model = std::make_unique<models::cpu::LlamaCpuModel>(std::move(model).value());
    }
    backend.config = std::move(start->config);
    backend.int4_weights = start->int4;
    backend.card.id = config.served_model_name.empty() ? default_served_name(files->weights)
                                                       : config.served_model_name;
    backend.card.source = files->weights.string();
    backend.card.architecture = backend.config.architecture;
    backend.card.engine = "batch";
    backend.model_max_len = backend.config.max_position_embeddings;
    backend.codec = std::move(codec).value();
    return kExitOk;
}

// The engine loop's settings: scheduler limits from the config, the no-evict admission
// (ADR-0017), and as many 16-token KV blocks as kv-cache-mib holds for this model (the same block
// layout on the CPU and the GPU, D30). int8 KV (ST2) exists on the GPU only.
Result<engine::EngineConfig> make_engine_config(const Config& config, const models::ModelConfig& mc,
                                                std::size_t max_queue, bool int8_kv) {
    engine::EngineConfig ec;
    ec.scheduler.max_num_seqs = static_cast<int32_t>(config.max_num_seqs);
    ec.scheduler.max_num_batched_tokens = config.max_num_batched_tokens;
    ec.scheduler.admission = scheduler::AdmissionMode::kNoEvict;
    ec.scheduler.enable_chunked_prefill = config.chunked_prefill;
    ec.scheduler.enable_prefix_caching = config.prefix_caching;
    ec.max_waiting = std::max<std::size_t>(max_queue, 1);
    ec.admission_kv_percent = config.admission_kv_percent;
    ec.block_size = 16;
    const ulie::cpu::CpuKvLayout layout{
        .num_layers = static_cast<std::size_t>(mc.num_hidden_layers),
        .num_blocks = 1,
        .block_size = static_cast<std::size_t>(ec.block_size),
        .kv_heads = static_cast<std::size_t>(mc.num_key_value_heads),
        .head_dim = static_cast<std::size_t>(mc.head_dim)};
    const std::size_t block_bytes =
        int8_kv ? layout.num_layers * layout.block_size *
                      ulie::cpu::PagedKvInt8Layer::token_bytes(layout.kv_heads, layout.head_dim)
                : layout.bytes_per_block();
    const auto budget = static_cast<uint64_t>(config.kv_cache_mib) * 1024U * 1024U;
    ULIE_ASSIGN_OR_RETURN(ec.num_blocks, kv::BlockPool::num_blocks_for_budget(budget, block_bytes));
    ULIE_RETURN_IF_ERROR(engine::validate(ec));
    return ec;
}

server::RequestLimits make_limits(const Config& config, const Backend& backend) {
    server::RequestLimits limits;
    limits.max_model_len = config.max_model_len > 0
                               ? std::min(config.max_model_len, backend.model_max_len)
                               : backend.model_max_len;
    limits.max_prompt_tokens = config.max_prompt_tokens > 0
                                   ? std::min(config.max_prompt_tokens, limits.max_model_len)
                                   : limits.max_model_len;
    limits.max_output_tokens = config.max_output_tokens > 0
                                   ? std::min(config.max_output_tokens, limits.max_model_len)
                                   : limits.max_model_len;
    limits.max_stop_strings = config.max_stop_strings;
    limits.max_stop_len = config.max_stop_len;
    limits.max_messages = config.max_messages;
    limits.vocab_size = backend.codec->vocab_size();
    limits.logprobs = config.logprobs;
    // Every choice needs a running slot of its own.
    limits.max_n = std::min(config.max_n, config.max_num_seqs);
    return limits;
}

// A sequence longer than the whole KV pool can never run, so the context ends there: such requests
// get 400 with the limit, and a chat without max_tokens asks for what the pool can hold.
void limit_to_kv_pool(const engine::EngineConfig& ec, server::RequestLimits& limits, Logger& log) {
    const int64_t pool_tokens = static_cast<int64_t>(ec.num_blocks) * ec.block_size;
    if (limits.max_model_len <= pool_tokens) {
        return;
    }
    log.warn("serve", "the KV cache holds less than the model's context; limiting requests to it",
             {{"max_model_len", limits.max_model_len},
              {"kv_tokens", pool_tokens},
              {"hint", "raise --kv-cache-mib"}});
    limits.max_model_len = pool_tokens;
    limits.max_prompt_tokens = std::min(limits.max_prompt_tokens, pool_tokens);
    limits.max_output_tokens = std::min(limits.max_output_tokens, pool_tokens);
}

}  // namespace

std::string default_served_name(const std::filesystem::path& model) {
    const std::filesystem::path dir = model.lexically_normal();
    for (const std::filesystem::path& part : dir) {
        const std::string name = part.string();
        if (name.starts_with("models--")) {
            std::string rest = name.substr(8);
            const auto sep = rest.find("--");
            if (sep != std::string::npos) {
                rest.replace(sep, 2, "/");
            }
            return rest;
        }
    }
    std::string name = dir.filename().string();
    if (name.empty()) {
        name = dir.parent_path().filename().string();
    }
    return name.empty() ? std::string("model") : name;
}

int run_serve(const Config& config, const ServeArgs& args, std::ostream& out, std::ostream& err) {
    Logger& log = global_logger();
    auto keys = server::ApiKeys::load(config.api_key, config.api_key_file);
    if (!keys.ok()) {
        return fail(err, kExitUsage, keys.status().to_string());
    }
    if (args.fake_token_delay_ms < 0 || args.fake_token_delay_ms > 60'000) {
        return fail(err, kExitUsage, "--fake-token-delay-ms must be between 0 and 60000");
    }
    Backend backend;
    if (const int code = load_backend(config, args, backend, err); code != kExitOk) {
        return code;
    }

    server::ApiServerOptions options;
    options.model = backend.card;
    options.model.created = static_cast<int64_t>(std::time(nullptr));
    options.limits = make_limits(config, backend);
    options.keys = std::move(keys).value();
    options.system_fingerprint =
        "ulie-" + std::string(ulie::version()) + "-" + backend.card.backend;
    const auto max_queue =
        static_cast<size_t>(config.max_queue > 0 ? config.max_queue : config.max_num_seqs);

    std::unique_ptr<server::EngineChannel> engine_owner;
    if (backend.runner) {  // --fake-engine: one request at a time
        auto serial =
            std::make_unique<server::SerialEngine>(std::move(backend.runner), max_queue, &log);
        serial->start();
        engine_owner = std::move(serial);
    } else {  // the T15 engine loop: continuous batching on the CPU
        const bool int8_kv = config.gpu_kv_dtype == "int8" && backend.on_gpu();
        if (config.gpu_kv_dtype == "int8" && !int8_kv) {
            log.warn("serve", "gpu-kv-dtype int8 needs a GPU; the KV cache stays f32",
                     {{"device", backend.card.device}});
        }
        const Result<engine::EngineConfig> engine_config =
            make_engine_config(config, backend.config, max_queue, int8_kv);
        if (!engine_config.ok()) {
            return fail(err, kExitUsage, std::string(engine_config.status().message()));
        }
        limit_to_kv_pool(*engine_config, options.limits, log);
        Result<std::unique_ptr<server::BatchEngine>> batch = Status::internal("no engine");
#ifdef ULIE_SERVE_GPU
        if (backend.device) {  // T25, ST9: the weights go straight to the GPU
            const auto bs = static_cast<std::size_t>(engine_config->block_size);
            const models::gpu::GpuModelLimits limits{
                .max_tokens =
                    static_cast<std::size_t>(engine_config->scheduler.max_num_batched_tokens),
                .max_seqs = static_cast<std::size_t>(engine_config->scheduler.max_num_seqs),
                .max_blocks_per_seq =
                    (static_cast<std::size_t>(options.limits.max_model_len) + bs - 1) / bs + 1,
                .num_blocks = static_cast<std::size_t>(engine_config->num_blocks),
                .block_size = bs};
            // force-impl was checked when the backend loaded; the GPU walks its own chains (T27).
            const Result<std::vector<ops::ForcedImpl>> forced =
                ops::parse_force_impl(config.force_impl);
            if (!forced.ok()) {
                return fail(err, kExitUsage, std::string(forced.status().message()));
            }
            const Result<DType> weight_dtype = models::gpu::pick_weight_dtype(
                config.gpu_weight_dtype, backend.int4_weights, *backend.device, &log);
            if (!weight_dtype.ok()) {
                return fail(err, kExitUsage, std::string(weight_dtype.status().message()));
            }
            const Result<models::gpu::DecodeGraphs> graphs =
                models::gpu::parse_decode_graphs(config.decode_graphs);
            if (!graphs.ok()) {
                return fail(err, kExitUsage, std::string(graphs.status().message()));
            }
            const Result<DType> kv_dtype = models::gpu::parse_kv_dtype(config.gpu_kv_dtype);
            if (!kv_dtype.ok()) {
                return fail(err, kExitUsage, std::string(kv_dtype.status().message()));
            }
            auto gpu_model = models::gpu::GpuLlamaModel::load(
                config.model, *backend.device, limits, &log,
                models::gpu::GpuKernelOptions{
                    .forced_impls = *forced,
                    .weight_dtype = *weight_dtype,
                    .split_kv_chunk = static_cast<std::size_t>(config.split_kv_chunk),
                    .decode_graphs = *graphs,
                    .kv_dtype = *kv_dtype});
            if (!gpu_model.ok()) {
                return fail(err, start_exit_code(gpu_model.status(), kExitModelLoad),
                            gpu_model.status().to_string());
            }
            backend.gpu_model = std::move(gpu_model).value();
            models::gpu::GpuLlamaModel& model = *backend.gpu_model;
            const int32_t num_blocks = engine_config->num_blocks;
            const int32_t block_size = engine_config->block_size;
            const engine::Engine::RunnerFactory make_runner =
                [&model, num_blocks, block_size](
                    const engine::RowTable& rows) -> Result<std::unique_ptr<engine::ModelRunner>> {
                ULIE_ASSIGN_OR_RETURN(
                    std::unique_ptr<engine::GpuModelRunner> r,
                    engine::GpuModelRunner::create(model, rows, num_blocks, block_size));
                return std::unique_ptr<engine::ModelRunner>(std::move(r));
            };
            batch = server::BatchEngine::create(*engine_config, model.config(), make_runner, &log);
        }
#endif
        if (backend.model) {
            batch = server::BatchEngine::create(*engine_config, *backend.model, &log);
        }
        if (!batch.ok()) {
            return fail(err, start_exit_code(batch.status(), kExitRuntimeError),
                        batch.status().to_string());
        }
        log.info("serve", "engine loop ready",
                 {{"device", backend.card.device},
                  {"max_num_seqs", engine_config->scheduler.max_num_seqs},
                  {"max_num_batched_tokens", engine_config->scheduler.max_num_batched_tokens},
                  {"chunked_prefill", engine_config->scheduler.enable_chunked_prefill},
                  {"prefix_caching", engine_config->scheduler.enable_prefix_caching},
                  {"admission_kv_percent", engine_config->admission_kv_percent},
                  {"kv_blocks", engine_config->num_blocks},
                  {"kv_block_size", engine_config->block_size},
                  {"kv_tokens",
                   static_cast<int64_t>(engine_config->num_blocks) * engine_config->block_size}});
        (*batch)->start();
        engine_owner = std::move(batch).value();
    }
    server::EngineChannel& engine = *engine_owner;
    const bool keys_enabled = options.keys.enabled();
    const size_t key_count = options.keys.count();
    server::ApiServer api(std::move(options), engine, *backend.codec, &log);

    server::HttpServerOptions http_options;
    http_options.max_body_bytes = static_cast<size_t>(config.max_body_bytes);
    http_options.threads =
        server::http_threads(static_cast<size_t>(config.max_num_seqs), max_queue);
    const std::unique_ptr<server::HttpServer> http = server::HttpServer::create(http_options);
    http->set_handler([&api](const server::HttpRequest& request) { return api.handle(request); });
    http->set_error_body([](int status) { return server::ApiServer::error_body(status); });
    const Result<int> port = http->bind(config.host, config.port);
    if (!port.ok()) {
        engine.shutdown(std::chrono::milliseconds(0));
        return fail(err, kExitRuntimeError, port.status().to_string());
    }

    if (!keys_enabled) {
        log.warn("serve", "no API key set (ULIE_API_KEY or --api-key-file): every route is open");
        if (!is_loopback(config.host)) {
            log.warn("serve", "listening beyond localhost with no API key",
                     {{"host", config.host}});
        }
    }
    log.info("serve", "listening",
             {{"host", config.host},
              {"port", static_cast<int64_t>(*port)},
              {"model", backend.card.id},
              {"engine", backend.card.engine},
              {"max_queue", static_cast<int64_t>(max_queue)},
              {"max_body_bytes", config.max_body_bytes},
              {"api_keys", static_cast<int64_t>(key_count)}});
    const std::string shown_host =
        config.host.find(':') != std::string::npos ? "[" + config.host + "]" : config.host;
    out << "ulie serve: listening on http://" << shown_host << ':' << *port << " (model "
        << backend.card.id << ")\n"
        << std::flush;  // tests and scripts read this line to find the port

    // SIGINT / SIGTERM: stop admitting, drain, then stop the HTTP server.
    g_stop_signal.store(0);
    const auto old_int = std::signal(SIGINT, on_stop_signal);
    const auto old_term = std::signal(SIGTERM, on_stop_signal);
    std::atomic<bool> served{false};
    std::thread watcher([&] {
        while (g_stop_signal.load() == 0 && !served.load()) {
            std::this_thread::sleep_for(std::chrono::milliseconds(50));
        }
        if (served.load()) {
            return;
        }
        log.info("serve", "draining",
                 {{"signal", static_cast<int64_t>(g_stop_signal.load())},
                  {"timeout_s", config.drain_timeout_s}});
        api.set_draining();
        const bool clean = engine.shutdown(std::chrono::seconds(config.drain_timeout_s));
        if (!clean) {
            log.warn("serve", "drain timeout: cancelled the requests still running");
        }
        // stop() before the listener runs is a no-op in some libraries: repeat until served.
        while (!served.load()) {
            http->stop();
            std::this_thread::sleep_for(std::chrono::milliseconds(50));
        }
    });
    const Status served_status = http->serve();
    served.store(true);
    watcher.join();
    static_cast<void>(std::signal(SIGINT, old_int));
    static_cast<void>(std::signal(SIGTERM, old_term));
    engine.shutdown(std::chrono::milliseconds(0));
    if (!served_status.ok()) {
        return fail(err, kExitRuntimeError, served_status.to_string());
    }
    log.info("serve", "stopped");
    return kExitOk;
}

}  // namespace ulie::app
