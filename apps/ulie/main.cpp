// SPDX-License-Identifier: Apache-2.0
// main.cpp: the ulie program entry point: hands argv and the environment to run_cli().

#include <cstddef>
#include <iostream>
#include <span>
#include <string>
#include <vector>

#include "cli.h"
#include "commands.h"
#include "ulie/env.h"

int main(int argc, char** argv) {
    try {
        const std::span<char*> raw(argv, static_cast<std::size_t>(argc));
        const std::vector<std::string> args(raw.begin() + (raw.empty() ? 0 : 1), raw.end());
        return ulie::app::run_cli(args, ulie::process_env(), std::cout, std::cerr);
    } catch (...) {  // only std::bad_alloc while copying argv or the environment
        return ulie::app::kExitRuntimeError;
    }
}
