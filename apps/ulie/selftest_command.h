// SPDX-License-Identifier: Apache-2.0
// selftest_command.h: `ulie selftest` (T28): correctness checks on every device of this machine.
#pragma once

#include <iosfwd>
#include <string>
#include <vector>

#include "ulie/config.h"

namespace ulie::app {

struct SelftestArgs {
    std::string suite = "quick";       // quick or full
    std::vector<std::string> goldens;  // --golden DIR (repeatable): folders with a manifest.json
    std::string model;                 // --model PATH: the model of the one golden; default its own
    std::string output;                // --output FILE: add the "selftest" section to this file
    std::string label;                 // --label TEXT: the machine label in the results file
    bool json = false;                 // print the section as JSON instead of text
};

// Runs the CPU kernel grid, the GPU kernel grid on each GPU, and each --golden's prompts (2 in
// the quick suite, all in full) on every device; prints one line per check and a summary.
// Exit codes (docs/developer-guide/test-kit.md): 0 all checks pass or skip, 7 a check failed,
// 5 a golden's model does not fit in memory, 3 no usable device, 4 a golden's manifest or weights
// are missing or invalid, 2 bad flags.
int run_selftest(const Config& config, const SelftestArgs& args, std::ostream& out,
                 std::ostream& err);

}  // namespace ulie::app
