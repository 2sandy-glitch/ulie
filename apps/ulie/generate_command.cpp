// SPDX-License-Identifier: Apache-2.0
// generate_command.cpp: `ulie generate` on the CPU reference path (T11): load, tokenize (optionally
// through the chat template), greedy or sampled decode (T16) with stop rules and streaming text,
// print a JSON summary line.

#include "generate_command.h"

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <ostream>
#include <span>
#include <string>
#include <vector>

#include <nlohmann/json.hpp>

#include "backends/cpu/cpu_device.h"
#include "backends/cpu/cpu_features.h"
#include "backends/cpu/cpu_kernels.h"
#include "commands.h"
#include "engine/generate/sample_generate.h"
#include "model_start.h"
#include "models/cpu/open_model.h"
#include "models/model_files.h"
#include "ops/op_kind.h"
#include "ops/ops_registry.h"
#include "sampler/sampling_params.h"
#include "sampler/stop_checker.h"
#include "ulie/chat_template.h"
#include "ulie/config.h"
#include "ulie/dtype.h"
#include "ulie/log.h"
#include "ulie/status.h"
#include "ulie/tokenizer.h"

namespace ulie::app {

namespace {

double per_second(std::size_t count, double seconds) {
    return seconds > 0.0 ? static_cast<double>(count) / seconds : 0.0;
}

int fail(std::ostream& err, int code, const std::string& message) {
    err << "ulie generate: error: " << message << '\n';
    return code;
}

// The prompt as token ids: plain text with the tokenizer's special tokens (BOS for Llama 3), or
// the chat template's rendering of one user message encoded without them (as transformers does).
// `dir` holds the text files of the model.
Result<std::vector<tokenizer::TokenId>> prompt_ids(const std::filesystem::path& dir,
                                                   const tokenizer::Tokenizer& tok,
                                                   const GenerateArgs& args) {
    if (!args.chat) {
        return tok.encode(args.prompt, /*add_special=*/true);
    }
    ULIE_ASSIGN_OR_RETURN(const tokenizer::ChatTemplate tmpl,
                          tokenizer::ChatTemplate::from_model_dir(dir));
    const std::vector<tokenizer::ChatMessage> messages = {{.role = "user", .content = args.prompt}};
    tokenizer::ChatRenderOptions options;
    options.add_generation_prompt = true;
    ULIE_ASSIGN_OR_RETURN(const std::string text, tmpl.render(messages, options));
    return tok.encode(text, /*add_special=*/false);
}

sampler::SamplingParams sampling_params(const GenerateArgs& args) {
    sampler::SamplingParams p;
    p.temperature = args.temperature;
    p.top_k = args.top_k;
    p.top_p = args.top_p;
    p.min_p = args.min_p;
    p.seed = args.seed;
    p.max_tokens = args.max_new_tokens;
    p.stop = args.stop;
    p.ignore_eos = args.ignore_eos;
    return p;
}

}  // namespace

int run_generate(const Config& config, const GenerateArgs& args, std::ostream& out,
                 std::ostream& err) {
    if (config.model.empty()) {
        return fail(err, kExitUsage,
                    "--model DIR is required, a model folder or a GGUF file (or ULIE_MODEL / the "
                    "model key)");
    }
    if (args.prompt.empty()) {
        return fail(err, kExitUsage, "--prompt TEXT is required");
    }
    if (args.max_new_tokens < 1 || args.max_new_tokens > kMaxNewTokens) {
        return fail(err, kExitUsage,
                    "--max-new-tokens must be between 1 and " + std::to_string(kMaxNewTokens));
    }
    if (args.kv_cache != "paged" && args.kv_cache != "contiguous") {
        return fail(err, kExitUsage, "--kv-cache must be paged or contiguous");
    }
    const sampler::SamplingParams params = sampling_params(args);
    // Range checks before any model is read; no flag here carries a token id, so any positive
    // vocabulary size will do.
    if (const Status s = sampler::validate(params, /*vocab_size=*/1); !s.ok()) {
        return fail(err, kExitUsage, std::string(s.message()));
    }
    const Result<models::ModelFiles> files =
        models::find_model_files(config.model, config.tokenizer);
    if (!files.ok()) {
        return fail(err, files_exit_code(files.status()), files.status().to_string());
    }
    if (files->format == models::WeightFormat::kGguf) {
        if (const Status s = check_gguf_device(config.device, gpu_probe(), global_logger());
            !s.ok()) {
            return fail(err, kExitUnsupported, std::string(s.message()));
        }
    }
    const Result<std::vector<ops::ForcedImpl>> forced = ops::parse_force_impl(config.force_impl);
    if (!forced.ok()) {
        return fail(err, kExitUsage, std::string(forced.status().message()));
    }
    // This command has the CPU path only, so a named GPU is an error, never a silent change of
    // device (NFR-R14, #192). The setting's own check allows auto, cpu, cuda:N and hip:N.
    if (!config.device.empty() && config.device != "auto" && config.device != "cpu") {
        return fail(
            err, kExitUnsupported,
            "--device " + config.device +
                ": this command runs on the CPU only; use --device cpu, or ulie serve for a GPU");
    }
    Logger& log = global_logger();
    // An explicit dtype the CPU kernels cannot run fails here, before any file is read (ADR-0005).
    const cpu::CpuFeatures features = cpu::detect_cpu_features();
    ops::OpsRegistry registry;
    cpu::register_cpu_ops(registry);
    const Result<DType> dtype = ops::resolve_dtype(registry, cpu::cpu_device_caps(features), "cpu",
                                                   config.dtype, ops::kAllOpKinds, &log);
    if (!dtype.ok()) {
        return fail(err, kExitUnsupported, std::string(dtype.status().message()));
    }
    // Everything small is read and checked first, the weights last.
    Result<models::cpu::OpenModel> start = open_text_model(*files);
    if (!start.ok()) {
        return fail(err, kExitModelLoad, start.status().to_string());
    }
    auto tok = tokenizer::Tokenizer::open(files->text_dir / "tokenizer.json");
    if (!tok.ok()) {
        return fail(err, kExitModelLoad, tok.status().to_string());
    }
    if (const Status s = check_text(*start, *tok, log); !s.ok()) {
        return fail(err, kExitModelLoad, s.to_string());
    }
    auto ids = prompt_ids(files->text_dir, *tok, args);
    if (!ids.ok()) {
        return fail(
            err, ids.status().code() == ErrorCode::kNotFound ? kExitModelLoad : kExitRuntimeError,
            ids.status().to_string());
    }
    const auto max_positions = start->config.max_position_embeddings;
    const auto total = static_cast<int64_t>(ids->size()) + args.max_new_tokens;
    if (total > max_positions) {
        return fail(err, kExitUsage,
                    "prompt (" + std::to_string(ids->size()) + " tokens) plus --max-new-tokens " +
                        std::to_string(args.max_new_tokens) +
                        " exceeds the model's max_position_embeddings " +
                        std::to_string(max_positions));
    }

    // Kernels: the cpu-simd and force-impl settings (flag, env or file) steer the choice.
    const cpu::CpuKernels kernels = cpu::select_cpu_kernels(
        features, cpu::CpuKernelOptions{
                      .simd_request = config.cpu_simd, .forced_impls = *forced, .logger = &log});
    auto model = models::cpu::load_model(
        *start, generate_kv(start->config, ids->size(), args.max_new_tokens), kernels, &log);
    if (!model.ok()) {
        return fail(err, start_exit_code(model.status(), kExitModelLoad),
                    model.status().to_string());
    }

    const uint64_t seed = sampler::resolve_seed(params);
    std::vector<int32_t> eos_ids;
    for (const int64_t id : model->config().stop_token_ids()) {
        eos_ids.push_back(static_cast<int32_t>(id));
    }
    sampler::StopChecker stop(params, eos_ids);
    tokenizer::StreamingDecoder decoder(*tok, /*skip_special=*/true);
    auto result = engine::sample_generate(
        *model, *ids, params, seed, stop,
        [&](const engine::SampleStep& step) -> Status {
            if (step.emit) {
                ULIE_ASSIGN_OR_RETURN(const std::string piece, decoder.push(step.token));
                out << stop.add_text(piece) << std::flush;
            }
            return {};
        },
        engine::SampleOptions{.kv_cache = args.kv_cache == "contiguous"
                                              ? engine::KvCacheKind::kContiguous
                                              : engine::KvCacheKind::kPaged});
    if (!result.ok()) {
        out << '\n';
        return fail(err, kExitRuntimeError, result.status().to_string());
    }
    // The decoder's held bytes (earlier tokens' text) go through the stop strings too, then the
    // checker's held-back text.
    auto tail = decoder.finish();
    out << stop.add_text(tail.value_or(std::string()));
    out << stop.finish() << '\n';

    const nlohmann::json summary = {
        {"prompt_tokens", ids->size()},
        {"generated_tokens", result->tokens.size()},
        {"finish_reason", sampler::finish_reason_name(stop.reason())},
        {"seed", seed},
        {"prefill_ms", result->prefill_seconds * 1000.0},
        {"prefill_tokens_per_s", per_second(ids->size(), result->prefill_seconds)},
        {"decode_ms", result->decode_seconds * 1000.0},
        {"decode_tokens_per_s", per_second(result->decode_forwards, result->decode_seconds)},
        {"device", "cpu"},
        {"dtype", std::string(dtype_name(*dtype))},
        {"gemm", std::string(kernels.variant(ops::OpKind::kGemm))},
        {"kv_cache", args.kv_cache},
    };
    out << summary.dump() << '\n';
    return kExitOk;
}

}  // namespace ulie::app
