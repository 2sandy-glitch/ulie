// SPDX-License-Identifier: Apache-2.0
// cli.cpp: builds the CLI11 app from the config key table and the command list, then runs it.

#include "cli.h"

#include <cstddef>
#include <exception>
#include <memory>
#include <ostream>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include <CLI/CLI.hpp>

#include "bench_command.h"
#include "commands.h"
#include "doctor_command.h"
#include "generate_command.h"
#include "selftest_command.h"
#include "serve_command.h"
#include "ulie/config.h"
#include "ulie/config_keys.h"
#include "ulie/env.h"
#include "ulie/log.h"
#include "ulie/status.h"
#include "ulie/version.h"

#if defined(ULIE_WITH_CUDA) || defined(ULIE_WITH_HIP)
#include "gpu_stub.h"
#endif

namespace ulie::app {

namespace {

std::string type_name(const ConfigKeySpec& spec) {
    if (spec.type != ConfigValueType::kEnum) {
        std::string name(config_value_type_name(spec.type));
        for (char& c : name) {
            c = static_cast<char>(c - 'a' + 'A');
        }
        return name;
    }
    std::string choices;
    for (const std::string_view choice : spec.choices) {
        choices += choices.empty() ? "" : "|";
        choices += choice;
    }
    return choices;
}

std::string option_help(const ConfigKeySpec& spec) {
    std::string help(spec.help);
    help += " [env ";
    help += spec.env;
    help += "] [default ";
    help += spec.default_value.empty() ? std::string_view("none") : spec.default_value;
    help += "]";
    return help;
}

std::string footer() {
    std::string text =
        "Precedence: default < config file < ULIE_* env < flag. Unknown keys are errors.\n"
        "Exit codes: 0 ok, 1 runtime error, 2 usage error, 3 unsupported or not implemented, "
        "4 model load failure, 5 out of memory at start, 7 a check failed.\n"
        "Built backends: cpu";
#if defined(ULIE_WITH_CUDA) || defined(ULIE_WITH_HIP)
    text += ' ';
    text += ulie::gpu::backend_name();
#endif
    return text;
}

// What the command line asked for.
struct Parsed {
    std::string config_file;
    bool print_config = false;
    std::vector<std::string> values;  // one per config key, valid where the option count > 0
    std::vector<CLI::Option*> options;
    GenerateArgs generate;
    ServeArgs serve;
    DoctorArgs doctor;
    SelftestArgs selftest;
    BenchArgs bench;
};

// The flags of `ulie generate`.
void add_generate_flags(CLI::App& sub, GenerateArgs& args) {
    sub.add_option("--prompt", args.prompt, "Prompt text")->type_name("TEXT");
    sub.add_flag("--chat", args.chat,
                 "Render the prompt as one user message with the model's chat template");
    sub.add_option("--max-new-tokens", args.max_new_tokens, "Tokens to generate at most")
        ->type_name("N")
        ->capture_default_str();
    sub.add_flag("--ignore-eos", args.ignore_eos,
                 "Do not stop at the model's end-of-sequence ids (as the golden tests do)");
    sub.add_option("--kv-cache", args.kv_cache,
                   "KV cache: paged (block size 16) or contiguous (the reference); both give the "
                   "same tokens")
        ->type_name("KIND")
        ->capture_default_str();
    sub.add_option("--temperature", args.temperature,
                   "Sampling temperature in [0, 2]; 0 is greedy arg-max")
        ->type_name("T")
        ->capture_default_str();
    sub.add_option("--top-k", args.top_k, "Keep the K most likely tokens; 0 is off")
        ->type_name("K")
        ->capture_default_str();
    sub.add_option("--top-p", args.top_p,
                   "Keep the smallest set of tokens whose probability reaches P; 1 is off")
        ->type_name("P")
        ->capture_default_str();
    sub.add_option("--min-p", args.min_p,
                   "Drop tokens below P times the top token's probability; 0 is off")
        ->type_name("P")
        ->capture_default_str();
    sub.add_option_function<uint64_t>(
           "--seed", [&args](const uint64_t& seed) { args.seed = seed; },
           "Random seed; the same seed gives the same text (default: random, printed)")
        ->type_name("N");
    sub.add_option("--stop", args.stop,
                   "Stop string, not printed; repeat the flag for several (at most 16)")
        ->type_name("TEXT")
        ->allow_extra_args(false);
}

// The flags of `ulie serve`. The fake-engine flags are hidden: tests and development only.
void add_serve_flags(CLI::App& sub, ServeArgs& args) {
    sub.add_flag("--fake-engine", args.fake_engine,
                 "TESTS ONLY: serve a deterministic fake engine instead of a model")
        ->group("");
    sub.add_option("--fake-token-delay-ms", args.fake_token_delay_ms,
                   "TESTS ONLY: delay per fake token")
        ->group("");
}

// Registers --version, --help, --config, --print-config, one option per config key and the
// sub-commands. Extras are allowed so unknown flags get ULIE's own message with a hint.
std::unique_ptr<CLI::App> make_app(Parsed& parsed) {
    auto app = std::make_unique<CLI::App>("ULIE, a small LLM inference engine.", "ulie");
    app->set_version_flag("-V,--version", "ulie " + std::string(ulie::version()),
                          "Print the version and exit");
    app->add_option("--config", parsed.config_file,
                    "TOML config file with the same keys as the flags [env ULIE_CONFIG]")
        ->type_name("FILE");
    app->add_flag("--print-config", parsed.print_config,
                  "Print the final settings as JSON (value and source per key) and exit");
    app->allow_extras();
    app->fallthrough();  // `ulie serve --port 9000` works: sub-commands pass flags up
    app->require_subcommand(0, 1);
    app->footer(footer());

    const std::span<const ConfigKeySpec> keys = config_keys();
    parsed.values.resize(keys.size());
    parsed.options.reserve(keys.size());
    for (size_t i = 0; i < keys.size(); ++i) {
        CLI::Option* opt = app->add_option("--" + std::string(keys[i].name), parsed.values[i],
                                           option_help(keys[i]));
        opt->type_name(type_name(keys[i]))
            ->multi_option_policy(CLI::MultiOptionPolicy::TakeLast)
            ->group("Settings");
        parsed.options.push_back(opt);
    }
    for (const Command& command : commands()) {
        CLI::App* sub = app->add_subcommand(std::string(command.name), std::string(command.help));
        if (command.name == "generate") {
            add_generate_flags(*sub, parsed.generate);
        }
        if (command.name == "serve") {
            add_serve_flags(*sub, parsed.serve);
        }
        if (command.name == "doctor") {
            sub->add_flag("--json", parsed.doctor.json, "Print one JSON object instead of text");
            sub->add_option("--output", parsed.doctor.output,
                            "Write the devices to this results file (created if missing)")
                ->type_name("FILE");
            sub->add_option("--label", parsed.doctor.label,
                            "Machine label in the results file (no host name by default)")
                ->type_name("TEXT");
        }
        if (command.name == "selftest") {
            sub->add_option("--suite", parsed.selftest.suite, "quick (default) or full")
                ->type_name("NAME");
            sub->add_option("--golden", parsed.selftest.goldens,
                            "A golden folder (manifest.json) to check on every device; repeatable")
                ->type_name("DIR");
            sub->add_option("--model", parsed.selftest.model,
                            "The model of the one --golden: a folder or a GGUF file (default: the "
                            "golden's pinned revision in the HF cache)")
                ->type_name("PATH");
            sub->add_option("--output", parsed.selftest.output,
                            "Add the results to this results file (created if missing)")
                ->type_name("FILE");
            sub->add_option("--label", parsed.selftest.label,
                            "Machine label in the results file (no host name by default)")
                ->type_name("TEXT");
            sub->add_flag("--json", parsed.selftest.json, "Print the results section as JSON");
        }
        if (command.name == "bench") {
            sub->add_option("--golden", parsed.bench.golden,
                            "The model's golden folder (manifest.json): the correctness gate")
                ->type_name("DIR");
            sub->add_option("--model", parsed.bench.model,
                            "The model: a folder or a GGUF file (default: the golden's pinned "
                            "revision in the HF cache)")
                ->type_name("PATH");
            sub->add_option("--repetitions", parsed.bench.repetitions,
                            "Measured runs per scenario, after one warm-up (default 5)")
                ->type_name("N");
            sub->add_option("--decode-tokens", parsed.bench.decode_tokens,
                            "New tokens per request in decode-b1 and serve-8 (default 128)")
                ->type_name("N");
            sub->add_option("--output", parsed.bench.output,
                            "Add the results to this results file (created if missing)")
                ->type_name("FILE");
            sub->add_option("--label", parsed.bench.label,
                            "Machine label in the results file (no host name by default)")
                ->type_name("TEXT");
            sub->add_flag("--json", parsed.bench.json, "Print the results section as JSON");
        }
    }
    return app;
}

// Unknown flags and stray arguments, with a "did you mean" hint for flags.
std::string extras_error(const std::vector<std::string>& extras) {
    const std::string& first = extras.front();
    if (!first.starts_with("--")) {
        return "unexpected argument \"" + first + "\"";
    }
    const std::string name = first.substr(2, first.find('=') - 2);
    std::string message = "unknown flag --" + name;
    const std::string_view nearest = nearest_config_key(name);
    if (!nearest.empty()) {
        message += "; did you mean --" + std::string(nearest) + "?";
    }
    return message;
}

int exit_code_for(const Status& status) {
    switch (status.code()) {
        case ErrorCode::kInvalidArgument:
        case ErrorCode::kNotFound:
        case ErrorCode::kParseError:
            return kExitUsage;
        default:
            return kExitRuntimeError;
    }
}

int run(std::span<const std::string> args, const EnvVars& env, std::ostream& out,
        std::ostream& err) {
    Parsed parsed;
    const std::unique_ptr<CLI::App> app = make_app(parsed);
    try {  // the parse boundary: CLI11 reports through exceptions; none leaves this block
        app->parse(std::vector<std::string>(args.rbegin(), args.rend()));  // CLI11 wants reverse
    } catch (const CLI::ParseError& e) {
        const int code = app->exit(e, out, err);  // prints help, version or the error
        return code == 0 ? kExitOk : kExitUsage;
    }
    if (const std::vector<std::string> extras = app->remaining(true); !extras.empty()) {
        err << "ulie: error: " << extras_error(extras)
            << "\nRun with --help for more information.\n";
        return kExitUsage;
    }

    ConfigInputs inputs{.config_file = parsed.config_file, .env = env, .flags = {}};
    const std::span<const ConfigKeySpec> keys = config_keys();
    for (size_t i = 0; i < keys.size(); ++i) {
        if (parsed.options[i]->count() > 0) {
            inputs.flags.push_back({.key = std::string(keys[i].name), .value = parsed.values[i]});
        }
    }
    Result<Config> config = load_config(inputs);
    if (!config.ok()) {
        err << "ulie: error: " << config.status().message() << '\n';
        return exit_code_for(config.status());
    }
    global_logger().configure({.level = config->log_level,
                               .format = config->log_format,
                               .sink = {},
                               .secret_keys = default_secret_log_keys()});
    global_logger().debug(
        "cli", "config loaded",
        {{"config_file", config->config_file}, {"args", static_cast<int64_t>(args.size())}});

    if (parsed.print_config) {
        out << config_to_json(*config) << '\n';
        return kExitOk;
    }
    const std::vector<CLI::App*> chosen = app->get_subcommands();
    if (chosen.empty()) {
        out << app->help();
        return kExitOk;
    }
    if (chosen.front()->get_name() == "serve") {
        return run_serve(*config, parsed.serve, out, err);
    }
    if (chosen.front()->get_name() == "generate") {
        return run_generate(*config, parsed.generate, out, err);
    }
    if (chosen.front()->get_name() == "doctor") {
        return run_doctor(*config, parsed.doctor, out, err);
    }
    if (chosen.front()->get_name() == "selftest") {
        return run_selftest(*config, parsed.selftest, out, err);
    }
    if (chosen.front()->get_name() == "bench") {
        return run_bench(*config, parsed.bench, out, err);
    }
    for (const Command& command : commands()) {
        if (chosen.front()->get_name() == command.name && !command.built) {
            err << "ulie " << command.name << ": not implemented yet (task " << command.task
                << ")\n";
            return kExitNotImplemented;
        }
    }
    err << "ulie: error: unknown sub-command " << chosen.front()->get_name() << '\n';
    return kExitUsage;
}

}  // namespace

int run_cli(std::span<const std::string> args, const EnvVars& env, std::ostream& out,
            std::ostream& err) noexcept {
    try {
        return run(args, env, out, err);
    } catch (const std::exception& e) {
        global_logger().error("cli", "unexpected error", {{"what", std::string(e.what())}});
    } catch (...) {
        global_logger().error("cli", "unexpected error");
    }
    return kExitRuntimeError;
}

}  // namespace ulie::app
