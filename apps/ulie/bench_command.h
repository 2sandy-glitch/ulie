// SPDX-License-Identifier: Apache-2.0
// bench_command.h: `ulie bench` (T29): speed on one device as % of that device's measured
// roofline, each scenario behind a correctness gate.
#pragma once

#include <iosfwd>
#include <string>

#include "ulie/config.h"

namespace ulie::app {

struct BenchArgs {
    std::string golden;   // --golden DIR: the model's golden folder (gate and model id)
    std::string model;    // --model PATH: a folder or a GGUF file; default the golden's pinned one
    int repetitions = 5;  // --repetitions N: measured runs per scenario (after a warm-up)
    int decode_tokens = 128;  // --decode-tokens N: new tokens per request
    std::string output;       // --output FILE: add the "bench" section to this results file
    std::string label;        // --label TEXT: the machine label in the results file
    bool json = false;        // print the section as JSON instead of text
};

// Runs the bench on the device of the `device` setting ("auto": the first GPU, else the CPU). A
// GGUF model runs on the CPU, and a named GPU is refused (RFC-0009).
// Exit codes (docs/developer-guide/test-kit.md): 0 every scenario ran, 7 a correctness gate
// failed (no speed is reported for it), 5 the model does not fit in memory, 4 the golden or the
// model cannot be loaded, 3 the device is not present or cannot run the model, 2 bad flags, 1 a
// run-time failure.
int run_bench(const Config& config, const BenchArgs& args, std::ostream& out, std::ostream& err);

}  // namespace ulie::app
