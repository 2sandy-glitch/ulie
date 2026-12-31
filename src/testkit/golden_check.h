// SPDX-License-Identifier: Apache-2.0
// testkit/golden_check.h: the golden subset of `ulie selftest`: greedy ids of golden prompts
// (tools/golden/make_goldens.py manifests, or a llama.cpp reference of a GGUF file) on each device,
// judged by the locked rules of tests/golden/tolerances.json: exact on the CPU; on a GPU exact
// except at near-ties, and the FP32 logits at the golden top-k ids within "gpu" "fp32" "logits"
// (decision #44).
#pragma once

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "models/cpu/llama_cpu_model.h"
#include "testkit/checks.h"
#include "ulie/status.h"

namespace ulie::testkit {

struct GoldenPrompt {
    std::string id;
    std::vector<int32_t> input;
    std::vector<int32_t> want;  // the reference's greedy ids
    std::vector<float> gap;     // each step's golden top-1 minus top-2 logit
    // Hugging Face's top-k ids and logits per step, [steps, k] row-major, from the prompt's
    // safetensors file. Empty (k == 0) when the manifest names no file.
    std::vector<int32_t> topk_ids;
    std::vector<float> topk_values;
    std::size_t k = 0;
};

// max |ULIE - golden| <= atol + rtol * max |golden| over a prompt's compared top-k logits.
struct LogitLimit {
    double rtol = 0.0;
    double atol = 0.0;
};

struct GoldenSet {
    std::string model;     // manifest "model", for example "qwen3-0.6b"; else the folder's name
    std::string repo;      // Hugging Face repo id
    std::string revision;  // pinned commit
    // The reference of a GGUF model (RFC-0009 section 8) names the file in the repo that it was
    // made from, and the file's SHA-256. Both are empty for a safetensors model.
    std::string file;
    std::string sha256;
    std::vector<GoldenPrompt> prompts;
    double near_tie = 0.0;  // GPU rule: a divergence at a step with gap below this is allowed
    // GPU rule for the FP32 top-k logits; nullopt when tolerances.json has none (not checked).
    std::optional<LogitLimit> gpu_logits;

    [[nodiscard]] bool is_gguf() const noexcept { return !file.empty(); }

    // Tokens of the longest prompt with its answer: the KV cache that one prompt needs.
    [[nodiscard]] std::size_t longest() const noexcept;

    // Who gave the ids, for messages.
    [[nodiscard]] std::string_view source() const noexcept {
        return is_gguf() ? "llama.cpp" : "Hugging Face";
    }
};

// `golden` is a folder with a manifest.json, or a manifest of any name. Reads it, each prompt's
// top-k logits from the file it names, and the GPU rules from tolerances.json one folder up: the
// near-tie gap ("gpu" "near_tie_gap_abs"; else the manifest's settings.near_tie_gap) and the FP32
// logit limit ("gpu" "fp32" "logits" rtol and atol, when present). kNotFound (no manifest, or a
// named file is missing) or kParseError.
Result<GoldenSet> load_golden(const std::filesystem::path& golden);

// The snapshot folder of the golden's pinned revision in the Hugging Face cache (HF_HUB_CACHE,
// HF_HOME/hub, XDG_CACHE_HOME/huggingface/hub, ~/.cache/huggingface/hub); it may not exist.
std::filesystem::path hf_snapshot(const GoldenSet& set);

// One forward step of a model on one device (the CPU model with its cache, or a GPU model).
using ForwardFn =
    std::function<Status(const models::cpu::PagedBatch& batch, std::span<float> logits)>;

// Runs the first `max_prompts` prompts greedily (prefill, then one decode step per token) with
// `forward` (a fresh cache per prompt: `reset` is called before each prompt) and adds one check
// per prompt. When the prompt has top-k logits, the check's max_error is the largest |ULIE -
// reference| logit at the golden top-k ids over the compared steps. `allow_near_ties` applies
// the GPU rules: ids exact except at near-ties, and max_error within set.gpu_logits (atol + rtol
// * the largest |golden| top-k logit of the compared steps) when both are present. Otherwise (the
// CPU rule) every id must be exact and max_error is information only.
void run_golden(const GoldenSet& set, std::size_t max_prompts, std::size_t vocab,
                std::size_t block_size, const std::function<Status()>& reset,
                const ForwardFn& forward, const std::string& device, bool allow_near_ties,
                std::vector<Check>& checks);

}  // namespace ulie::testkit
