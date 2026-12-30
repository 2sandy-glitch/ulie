// SPDX-License-Identifier: Apache-2.0
// generate_command.h: `ulie generate`, greedy or sampled generation for one prompt on the CPU,
// then exit.
#pragma once

#include <cstdint>
#include <iosfwd>
#include <optional>
#include <string>
#include <vector>

#include "ulie/config.h"

namespace ulie::app {

// The sub-command's own flags (the model comes from the `model` and `tokenizer` config keys).
struct GenerateArgs {
    std::string prompt;
    bool chat = false;             // render the prompt as one user message with the chat template
    int64_t max_new_tokens = 128;  // 1 .. kMaxNewTokens
    bool ignore_eos = false;       // keep going past EOS (golden mode)
    // Sampling (T16). Temperature 0 is greedy arg-max, the T11 behaviour and the default here.
    float temperature = 0.0F;
    int32_t top_k = 0;               // 0 = off
    float top_p = 1.0F;              // 1 = off
    float min_p = 0.0F;              // 0 = off
    std::optional<uint64_t> seed;    // empty: a random seed, printed in the summary
    std::vector<std::string> stop;   // stop strings (not printed)
    std::string kv_cache = "paged";  // "paged" (T14) or "contiguous" (the T11 reference)
};

inline constexpr int64_t kMaxNewTokens = 1 << 20;

// Loads config.model (a folder or a GGUF file), generates (greedy, or sampled with the given seed),
// streams the text to `out`, then prints one JSON summary line (token counts, finish reason, seed,
// prefill and decode speed) to `out`. Logs go to the global logger (stderr).
// Returns an exit code: kExitUsage (missing or bad flag), kExitUnsupported (dtype the CPU path
// cannot run), kExitModelLoad (model, weights or tokenizer cannot be loaded), kExitOutOfMemory,
// kExitRuntimeError.
int run_generate(const Config& config, const GenerateArgs& args, std::ostream& out,
                 std::ostream& err);

}  // namespace ulie::app
