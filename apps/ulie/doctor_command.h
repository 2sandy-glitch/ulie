// SPDX-License-Identifier: Apache-2.0
// doctor_command.h: `ulie doctor` (first version, T19; T28 adds the results file): what ULIE sees
// on this machine and which kernel each op would run on each device.
#pragma once

#include <iosfwd>
#include <string>

#include "ulie/config.h"

namespace ulie::app {

struct DoctorArgs {
    bool json = false;   // one JSON object on stdout instead of text
    std::string output;  // --output FILE: write the machine facts and devices to a results file
    std::string label;   // --label TEXT: the machine label in the results file
};

// Prints the ULIE build, OS, CPU and RAM, every backend's probe result, each device's caps and
// verdict, its dtype, and the implementation each op would pick there (with skipped entries and
// reasons). Honors the dtype, cpu-simd and force-impl settings. Loads no model.
// Exit codes: kExitOk when at least one device is usable, kExitUnsupported when none is,
// kExitUsage for a malformed force-impl or an --output file that is not a results file.
// With --output, the results file (schema 1, docs/developer-guide/test-kit.md) gets the machine
// facts and its "devices" section; other sections already in the file are kept.
int run_doctor(const Config& config, const DoctorArgs& args, std::ostream& out, std::ostream& err);

}  // namespace ulie::app
