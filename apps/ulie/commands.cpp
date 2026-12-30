// SPDX-License-Identifier: Apache-2.0
// commands.cpp: the sub-command list. Each is a placeholder until its task lands (generate: T11,
// serve: T17).

#include "commands.h"

#include <array>
#include <span>

#include "ulie/status.h"

namespace ulie::app {

namespace {

constexpr std::array<Command, 5> kCommands{{
    {.name = "serve",
     .help = "Start the OpenAI-compatible HTTP server",
     .task = "T17",
     .built = true},
    {.name = "generate",
     .help = "Generate text for a prompt on the CPU (greedy), then exit",
     .task = "T11",
     .built = true},
    {.name = "doctor",
     .help = "Report OS, CPU, GPUs, their capabilities and the kernel each op would use",
     .task = "T19",
     .built = true},
    {.name = "selftest",
     .help = "Check every kernel and golden model on every device of this machine",
     .task = "T28",
     .built = true},
    {.name = "bench",
     .help = "Measure speed on one device as % of its measured roofline, behind correctness gates",
     .task = "T29",
     .built = true},
}};

}  // namespace

int start_exit_code(const Status& status, int otherwise) noexcept {
    return status.code() == ErrorCode::kResourceExhausted ? kExitOutOfMemory : otherwise;
}

std::span<const Command> commands() noexcept {
    return kCommands;
}

}  // namespace ulie::app
