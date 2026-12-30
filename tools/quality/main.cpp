// SPDX-License-Identifier: Apache-2.0
// main.cpp: the ulie-quality program (T50): `reference` saves the original model's pass, `compare`
// scores a quantised one against it. A development tool, not part of the ulie program.

#include <cstddef>
#include <cstdint>
#include <exception>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <memory>
#include <optional>
#include <span>
#include <sstream>
#include <string>
#include <string_view>
#include <vector>

#include <CLI/CLI.hpp>
#include <nlohmann/json.hpp>

#include "device_model.h"
#include "models/int4_checkpoint.h"
#include "models/weight_dtype.h"
#include "quality.h"
#include "reference_file.h"
#include "report.h"
#include "testkit/results.h"
#include "ulie/dtype.h"
#include "ulie/loader.h"
#include "ulie/log.h"
#include "ulie/status.h"
#include "ulie/tokenizer.h"

namespace {

using namespace ulie;           // NOLINT(google-build-using-namespace): one small program
using namespace ulie::quality;  // NOLINT(google-build-using-namespace)
using nlohmann::json;

// The pinned text; README.md says why this one and how to get it.
constexpr std::string_view kTextName = "WikiText-2 raw, test split (wiki.test.raw)";
constexpr std::string_view kTextUrl =
    "https://huggingface.co/datasets/ggml-org/ci/resolve/"
    "927b3642933080f1b0e811e2f916e14c292992f9/wikitext-2-raw-v1.zip";
constexpr std::string_view kTextSha256 =
    "173c87a53759e0201f33e0ccf978e510c2042d7f2cb78229d9a50d79b9e7dd08";

constexpr std::string_view kGguf = "gguf";  // --weights for a GGUF file
constexpr int kUsage = 2;

struct Args {
    std::string model;
    std::string model_id;
    std::string device = "cpu";
    std::string weights;
    std::string label;
    std::string force_impl;
    std::string output;
    std::size_t batch = 128;
    // reference
    std::string text;
    std::string text_sha256;
    std::size_t chunk = 512;
    std::size_t first_scored = 0;
    std::size_t chunks = 128;
    double rest_mass = 1e-2;
    // compare
    std::string reference;
    std::string positions;
};

void show_progress(std::size_t done, std::size_t chunks) {
    std::cerr << "\rchunk " << done << " of " << chunks << (done == chunks ? "\n" : "")
              << std::flush;
}

Result<std::unique_ptr<DeviceModel>> load(const Args& args, std::size_t chunk_tokens) {
    std::optional<DType> weights;
    if (args.weights != kGguf) {
        ULIE_ASSIGN_OR_RETURN(const models::WeightDtypeRequest wanted,
                              models::parse_weight_dtype(args.weights));
        if (wanted == models::WeightDtypeRequest::kAuto) {
            return Status::invalid_argument("--weights must name a type; auto depends on the card");
        }
        weights = models::resolve_weight_dtype(wanted, true, true).dtype;
    }
    return DeviceModel::load({.model = args.model,
                              .model_id = args.model_id,
                              .device = args.device,
                              .weights = weights,
                              .chunk_tokens = chunk_tokens,
                              .batch = args.batch,
                              .force_impl = args.force_impl,
                              .logger = &global_logger()});
}

Status run_reference(const Args& args) {
    if (args.weights == kGguf) {
        return Status::invalid_argument(
            "the reference comes from the original safetensors model; a GGUF file can only be "
            "compared with it");
    }
    const bool pinned = args.text_sha256.empty();
    const std::string want = pinned ? std::string(kTextSha256) : args.text_sha256;
    ULIE_RETURN_IF_ERROR(loader::verify_file(args.text, want));
    std::ifstream in(args.text, std::ios::binary);
    std::stringstream content;
    content << in.rdbuf();
    const std::filesystem::path dir = args.model;
    ULIE_ASSIGN_OR_RETURN(const tokenizer::Tokenizer tok,
                          tokenizer::Tokenizer::open(dir / "tokenizer.json"));
    ULIE_ASSIGN_OR_RETURN(const std::vector<int32_t> tokens, tok.encode(content.str(), false));
    ULIE_ASSIGN_OR_RETURN(const std::vector<int32_t> prefix, tok.encode("", true));
    ULIE_ASSIGN_OR_RETURN(const models::CheckpointConfig config,
                          models::load_checkpoint_config(dir));
    ULIE_ASSIGN_OR_RETURN(
        const ChunkPlan plan,
        cut_text(tokens, prefix, static_cast<std::size_t>(config.model.vocab_size), args.chunk,
                 args.first_scored > 0 ? args.first_scored : args.chunk / 2, args.chunks));
    const json text = {{"name", pinned ? std::string(kTextName)
                                       : std::filesystem::path(args.text).filename().string()},
                       {"url", pinned ? json(kTextUrl) : json()},
                       {"sha256", want},
                       {"tokens", tokens.size()}};
    ULIE_ASSIGN_OR_RETURN(const std::unique_ptr<DeviceModel> model, load(args, plan.chunk_tokens));
    ULIE_RETURN_IF_ERROR(write_reference(*model, plan, args.batch, args.rest_mass, text, args.label,
                                         args.output, show_progress));
    std::cout << plan.positions() << " positions, "
              << std::filesystem::file_size(args.output) / plan.positions()
              << " bytes each: " << args.output << '\n';
    return {};
}

// One line per scored position, for a closer look at where a model differs.
Status write_positions(const std::string& path, std::span<const PositionScore> scores,
                       const ChunkPlan& plan) {
    std::ofstream out(path, std::ios::trunc);
    out << "chunk,token,kl,same_top1,top2_gap,reference_logprob,candidate_logprob\n";
    out.precision(9);
    for (std::size_t i = 0; i < scores.size(); ++i) {
        const PositionScore& s = scores[i];
        out << i / plan.scored_per_chunk() << ','
            << plan.first_scored + (i % plan.scored_per_chunk()) << ',' << s.kl << ','
            << (s.same_top1 ? 1 : 0) << ',' << s.top2_gap << ',' << s.reference_logprob << ','
            << s.candidate_logprob << '\n';
    }
    return out.flush() ? Status{} : Status::io_error("cannot write " + path);
}

Status run_compare(const Args& args) {
    ULIE_ASSIGN_OR_RETURN(const ReferenceFile reference, ReferenceFile::open(args.reference));
    ULIE_ASSIGN_OR_RETURN(const std::unique_ptr<DeviceModel> model,
                          load(args, reference.plan().chunk_tokens));
    ULIE_ASSIGN_OR_RETURN(const std::vector<PositionScore> scores,
                          compare(*model, reference, args.batch, show_progress));
    const Summary summary = summarize(scores, reference.plan().chunks());
    const json report = make_report(*model, reference, summary, args.label);
    for (const char* side : {"reference", "candidate"}) {
        const json& m = report.at(side);
        std::cout << side << ": " << m.at("model").at("id").get<std::string>() << ", "
                  << m.at("weights").get<std::string>() << " weights on "
                  << m.at("device").at("id").get<std::string>() << '\n';
    }
    print_table(summary, std::cout);
    if (!args.positions.empty()) {
        ULIE_RETURN_IF_ERROR(write_positions(args.positions, scores, reference.plan()));
    }
    return args.output.empty() ? Status{} : testkit::write_results(args.output, report);
}

void add_model_options(CLI::App& cmd, Args& args) {
    cmd.add_option("--model", args.model,
                   "Folder with config.json, tokenizer.json, safetensors; or a GGUF file")
        ->required();
    cmd.add_option("--weights", args.weights,
                   "Weight type: f32, bf16, f16 or int8; int4 for a GPTQ or AWQ checkpoint; gguf "
                   "for a GGUF file")
        ->required();
    cmd.add_option("--device", args.device, "cpu, cuda:N or hip:N")->capture_default_str();
    cmd.add_option("--batch", args.batch, "Tokens per step")
        ->check(CLI::Range(1, 65536))
        ->capture_default_str();
    cmd.add_option("--force-impl", args.force_impl, "Kernels by name, such as gemm:generic")
        ->envname("ULIE_FORCE_IMPL");
    cmd.add_option("--model-id", args.model_id,
                   "Name for the report (default: from the Hugging Face cache path)");
    cmd.add_option("--label", args.label, "Machine label for the report");
}

int run(int argc, char** argv) {
    CLI::App app{"Measures how far a quantised model is from its original (T50)."};
    app.require_subcommand(1);
    Args args;
    CLI::App* reference = app.add_subcommand("reference", "Save the original model's pass");
    add_model_options(*reference, args);
    reference->add_option("--text", args.text, "The text file (README.md: how to get it)")
        ->required();
    reference->add_option("--text-sha256", args.text_sha256,
                          "Digest of another text than the pinned one");
    reference->add_option("--chunk", args.chunk, "Tokens per chunk")
        ->check(CLI::Range(2, 1 << 20))
        ->capture_default_str();
    reference->add_option("--first-scored", args.first_scored,
                          "First predicted token of a chunk (default: half the chunk)");
    reference->add_option("--chunks", args.chunks, "Chunks, spread over the text; 0: all")
        ->capture_default_str();
    reference
        ->add_option("--rest-mass", args.rest_mass,
                     "Probability per position that may be stored as one lump; 0: none")
        ->check(CLI::Range(0.0, 0.5))
        ->capture_default_str();
    reference->add_option("--output", args.output, "Reference file to write")->required();
    CLI::App* cmp = app.add_subcommand("compare", "Score a model against a saved reference");
    add_model_options(*cmp, args);
    cmp->add_option("--reference", args.reference, "File written by `reference`")->required();
    cmp->add_option("--output", args.output, "Report to write (JSON)");
    cmp->add_option("--positions", args.positions, "Also write every position's score (CSV)");
    try {
        app.parse(argc, argv);
    } catch (const CLI::ParseError& e) {
        return app.exit(e) == 0 ? 0 : kUsage;
    }
    LogOptions quiet;
    quiet.level = LogLevel::kWarn;  // the table is the output, not the kernel choices
    global_logger().configure(quiet);
    const Status s = reference->parsed() ? run_reference(args) : run_compare(args);
    if (!s.ok()) {
        std::cerr << "ulie-quality: error: " << s.message() << '\n';
        return 1;
    }
    return 0;
}

}  // namespace

int main(int argc, char** argv) {
    try {
        return run(argc, argv);
    } catch (const std::exception& e) {
        std::cerr << "ulie-quality: error: " << e.what() << '\n';
        return 1;
    }
}
