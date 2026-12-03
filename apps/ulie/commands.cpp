// SPDX-License-Identifier: Apache-2.0
// commands.cpp: the sub-command list. Each is a placeholder until its task lands.

#include "commands.h"

#include <array>
#include <span>

namespace ulie::app {

namespace {

constexpr std::array<Command, 5> kCommands{{
    {.name = "serve", .help = "Start the OpenAI-compatible HTTP server", .task = "T17"},
    {.name = "generate", .help = "Generate text for a prompt, then exit", .task = "T11"},
    {.name = "doctor", .help = "Report OS, CPU, GPUs and chosen kernels", .task = "T28"},
    {.name = "selftest", .help = "Run built-in correctness checks", .task = "T28"},
    {.name = "bench", .help = "Run the standard benchmarks", .task = "T29"},
}};

}  // namespace

std::span<const Command> commands() noexcept {
    return kCommands;
}

}  // namespace ulie::app
