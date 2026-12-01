// SPDX-License-Identifier: Apache-2.0
// doctor_command.h: `ulie doctor` (first version, T19; T28 adds the results file): what ULIE sees
// on this machine and which kernel each op would run on each device.
#pragma once

#include <iosfwd>

#include "ulie/config.h"

namespace ulie::app {

struct DoctorArgs {
    bool json = false;  // one JSON object on stdout instead of text
};

// Prints the ULIE build, OS, CPU and RAM, every backend's probe result, each device's caps and
// verdict, its dtype, and the implementation each op would pick there (with skipped entries and
// reasons). Honors the dtype, cpu-simd and force-impl settings. Loads no model.
// Exit codes: kExitOk when at least one device is usable, kExitUnsupported when none is,
// kExitUsage for a malformed force-impl.
int run_doctor(const Config& config, const DoctorArgs& args, std::ostream& out, std::ostream& err);

}  // namespace ulie::app
