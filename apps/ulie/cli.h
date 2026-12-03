// SPDX-License-Identifier: Apache-2.0
// cli.h: run_cli(), the ulie command line: parse, load config, dispatch, return an exit code.
#pragma once

#include <iosfwd>
#include <span>
#include <string>

#include "ulie/env.h"

namespace ulie::app {

// Runs the program for `args` (without the program name) and `env`. Help, version and
// --print-config go to `out`; errors go to `err`. Never throws.
int run_cli(std::span<const std::string> args, const EnvVars& env, std::ostream& out,
            std::ostream& err) noexcept;

}  // namespace ulie::app
