// SPDX-License-Identifier: Apache-2.0
// generate_command.h: `ulie generate`, greedy generation for one prompt on the CPU, then exit.
#pragma once

#include <cstdint>
#include <iosfwd>
#include <string>

#include "ulie/config.h"

namespace ulie::app {

// The sub-command's own flags (the model folder comes from the `model` config key).
struct GenerateArgs {
    std::string prompt;
    bool chat = false;               // render the prompt as one user message with the chat template
    int64_t max_new_tokens = 128;    // 1 .. kMaxNewTokens
    bool ignore_eos = false;         // keep going past EOS (golden mode)
    std::string kv_cache = "paged";  // "paged" (T14) or "contiguous" (the T11 reference)
};

inline constexpr int64_t kMaxNewTokens = 1 << 20;

// Loads config.model, generates greedily, streams the text to `out`, then prints one JSON summary
// line (token counts, prefill and decode speed) to `out`. Logs go to the global logger (stderr).
// Returns an exit code: kExitUsage (missing or bad flag), kExitUnsupported (dtype the CPU path
// cannot run), kExitModelLoad (model, weights or tokenizer cannot be loaded), kExitRuntimeError.
int run_generate(const Config& config, const GenerateArgs& args, std::ostream& out,
                 std::ostream& err);

}  // namespace ulie::app
