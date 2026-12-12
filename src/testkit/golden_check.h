// SPDX-License-Identifier: Apache-2.0
// testkit/golden_check.h: the golden subset of `ulie selftest`: greedy ids of golden prompts
// (tools/golden/make_goldens.py manifests) on each device, judged by the locked rules of
// tests/golden/tolerances.json: exact on the CPU, exact except at near-ties on a GPU.
#pragma once

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <span>
#include <string>
#include <vector>

#include "models/cpu/llama_cpu_model.h"
#include "testkit/checks.h"
#include "ulie/status.h"

namespace ulie::testkit {

struct GoldenPrompt {
    std::string id;
    std::vector<int32_t> input;
    std::vector<int32_t> want;  // Hugging Face's greedy ids
    std::vector<float> gap;     // each step's golden top-1 minus top-2 logit
    // Hugging Face's top-k ids and logits per step, [steps, k] row-major, from the prompt's
    // safetensors file. Empty (k == 0) when the manifest names no file.
    std::vector<int32_t> topk_ids;
    std::vector<float> topk_values;
    std::size_t k = 0;
};

struct GoldenSet {
    std::string model;     // manifest "model", for example "qwen3-0.6b"
    std::string repo;      // Hugging Face repo id
    std::string revision;  // pinned commit
    std::vector<GoldenPrompt> prompts;
    double near_tie = 0.0;  // GPU rule: a divergence at a step with gap below this is allowed
};

// Reads <dir>/manifest.json, each prompt's top-k logits from the file it names, and the GPU
// near-tie gap from <dir>/../tolerances.json ("gpu" "near_tie_gap_abs"; else the manifest's
// settings.near_tie_gap). kNotFound (no manifest, or a named file is missing) or kParseError.
Result<GoldenSet> load_golden(const std::filesystem::path& dir);

// The snapshot folder of the golden's pinned revision in the Hugging Face cache (HF_HUB_CACHE,
// HF_HOME/hub, XDG_CACHE_HOME/huggingface/hub, ~/.cache/huggingface/hub); it may not exist.
std::filesystem::path hf_snapshot(const GoldenSet& set);

// One forward step of a model on one device (the CPU model with its cache, or a GPU model).
using ForwardFn =
    std::function<Status(const models::cpu::PagedBatch& batch, std::span<float> logits)>;

// Runs the first `max_prompts` prompts greedily (prefill, then one decode step per token) with
// `forward` (a fresh cache per prompt: `reset` is called before each prompt) and adds one check
// per prompt. `allow_near_ties` applies the GPU rule; otherwise every id must be exact. When the
// prompt has top-k logits, the check's max_error is the largest |ULIE - Hugging Face| logit at
// the golden top-k ids over the compared steps (information only: the ids decide pass or fail).
void run_golden(const GoldenSet& set, std::size_t max_prompts, std::size_t vocab,
                std::size_t block_size, const std::function<Status()>& reset,
                const ForwardFn& forward, const std::string& device, bool allow_near_ties,
                std::vector<Check>& checks);

}  // namespace ulie::testkit
